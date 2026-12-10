import numpy as np
import polars as pl
import pytest

from shoprec.data.interactions import build_interactions
from shoprec.data.splits import (
    NO_TIME, check_split, split_s1_temporal, split_s2_loo, split_s3_random,
)


def make_log(n_users=200, n_items=50, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pl.DataFrame({
        "user": rng.integers(0, n_users, n).astype(np.int32),
        "item": rng.integers(0, n_items, n).astype(np.int32),
        "ts": rng.integers(0, 1_000_000, n).astype(np.int64),
    }).unique(subset=["user", "item"], keep="first").sort("ts")
    items = df.group_by("item").agg(pl.col("ts").min().alias("first_seen"))
    return df, items


@pytest.fixture(scope="module")
def log():
    return make_log()


def test_s1_global_cutoff(log):
    inter, items = log
    sp = split_s1_temporal(inter, items, 0.8, 0.9)
    assert check_split("S1", sp, items) == []
    for st in ("val", "test"):
        s = sp[st]
        assert s.fit["ts"].max() < s.targets["ts"].min()
        assert s.fit["ts"].max() < s.info["cutoff"] <= s.targets["ts"].min()
    # val targets lie strictly before the test cutoff
    assert sp["val"].targets["ts"].max() < sp["test"].info["cutoff"]


def test_s1_targets_not_in_history_and_available(log):
    inter, items = log
    sp = split_s1_temporal(inter, items, 0.8, 0.9)
    t = sp["test"].targets.join(items, on="item")
    assert (t["first_seen"] <= t["t_pred"]).all()
    assert sp["test"].targets.join(sp["test"].fit, on=["user", "item"]).height == 0


def test_s1_unavailable_items_dropped():
    # item 9 first appears after user 0's prediction time -> dropped from targets
    inter = pl.DataFrame({
        "user": [0, 1, 0, 1, 0], "item": [1, 2, 3, 4, 9],
        "ts": [1, 2, 10, 11, 12],
    }, schema={"user": pl.Int32, "item": pl.Int32, "ts": pl.Int64})
    items = inter.group_by("item").agg(pl.col("ts").min().alias("first_seen"))
    sp = split_s1_temporal(inter, items, 0.0, 0.5)  # lower quantile -> test cutoff at ts=10
    tg = sp["test"].targets
    assert set(zip(tg["user"], tg["item"])) == {(0, 3), (1, 4)}
    assert sp["test"].info["n_targets_dropped_unavailable"] == 1
    assert tg["is_new"].all()  # items 3 and 4 never appear in fit


def test_s2_loo(log):
    inter, items = log
    sp = split_s2_loo(inter, items, min_user_interactions=3)
    assert check_split("S2", sp, items) == []
    t = sp["test"].targets
    assert t.group_by("user").len()["len"].max() == 1
    # held-out item is each user's last event
    last = inter.sort(["user", "ts", "item"]).group_by("user").last()
    j = t.join(last, on="user", suffix="_last")
    assert (j["item"] == j["item_last"]).all()
    # val target never in test-stage fit? it IS (LOO trains on it); but test target never in val fit
    assert t.join(sp["val"].fit, on=["user", "item"]).height == 0


def test_s3_random(log):
    inter, items = log
    sp = split_s3_random(inter, items, 0.1, 0.1, seed=1)
    assert check_split("S3", sp, items) == []
    assert (sp["test"].targets["t_pred"] == NO_TIME).all()
    sp2 = split_s3_random(inter, items, 0.1, 0.1, seed=1)
    assert sp["test"].targets.equals(sp2["test"].targets)


def test_min_history_filter(log):
    inter, items = log
    sp = split_s1_temporal(inter, items, 0.8, 0.9, min_user_history=3)
    h = sp["test"].fit.group_by("user").len()
    j = sp["test"].targets.select("user").unique().join(h, on="user", how="left")
    assert (j["len"] >= 3).all()


def test_check_split_detects_leak(log):
    inter, items = log
    sp = split_s1_temporal(inter, items, 0.8, 0.9)
    # inject a target into the fit set
    leak = sp["test"].targets.head(1).select("user", "item", "ts")
    sp["test"].fit = pl.concat([sp["test"].fit, leak])
    errs = check_split("S1", sp, items)
    assert any("appear in fit" in e for e in errs)
    assert any("max fit ts" in e for e in errs)


def test_dedup_keeps_earliest(tmp_path):
    import pyarrow as pa, pyarrow.parquet as pq
    from shoprec.data.ingest import REVIEW_SCHEMA
    rows = {
        "user_id": ["a", "a", "b"], "parent_asin": ["X", "X", "X"], "asin": ["x1", "x2", "x1"],
        "rating": [5, 2, 4], "timestamp": [200, 100, 50], "helpful_vote": [0, 0, 0],
        "verified_purchase": [True, False, True],
    }
    p = tmp_path / "r.parquet"
    pq.write_table(pa.table(rows, schema=REVIEW_SCHEMA), p)
    inter, users, items, info = build_interactions(p, "all")
    assert info["n_duplicates_removed"] == 1
    a = users.filter(pl.col("user_id") == "a")["user"][0]
    assert inter.filter(pl.col("user") == a)["ts"].to_list() == [100]
    assert items["first_seen"].to_list() == [50]
    inter_v, *_ = build_interactions(p, "verified")
    assert inter_v.filter(pl.col("user") == a)["ts"].to_list() == [200]

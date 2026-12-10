"""Split protocols S1 (global temporal), S2 (leave-one-out), S3 (random).

Every protocol produces, for each stage in {"val", "test"}:
  fit      interactions a model may train on and use as user history
           (columns: user, item, ts)
  targets  held-out positives to predict
           (columns: user, item, ts, t_pred, is_new)

`t_pred` is the prediction time for the user at that stage. Candidate pools are
restricted to items *available* at t_pred, where available means the item's
first observed interaction in the whole log is <= t_pred. This is a proxy:
catalog listing dates are not part of the interaction data. Inclusive (<=) so
that an item whose first-ever review is the target itself can still be a target.
S3 is the deliberately time-unaware protocol, so it uses t_pred = NO_TIME and no
availability restriction.

`is_new` marks targets whose item has no interaction in that stage's fit set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

NO_TIME = np.iinfo(np.int64).max
STAGES = ("val", "test")


@dataclass
class StageSplit:
    fit: pl.DataFrame
    targets: pl.DataFrame
    info: dict = field(default_factory=dict)


def _finalize(
    fit: pl.DataFrame,
    cand: pl.DataFrame,
    items: pl.DataFrame,
    min_user_history: int,
) -> StageSplit:
    """Apply history filter and availability rule, label new items."""
    fit = fit.select("user", "item", "ts").sort(["ts", "user", "item"])
    hist = fit.group_by("user").agg(pl.len().alias("n_hist"))
    cand = cand.join(hist, on="user", how="left").with_columns(pl.col("n_hist").fill_null(0))

    n_cand_users = cand["user"].n_unique()
    low_hist = cand.filter(pl.col("n_hist") < min_user_history)
    cand = cand.filter(pl.col("n_hist") >= min_user_history)

    cand = cand.join(items.select("item", "first_seen"), on="item")
    unavailable = cand.filter(pl.col("first_seen") > pl.col("t_pred"))
    cand = cand.filter(pl.col("first_seen") <= pl.col("t_pred"))

    fit_items = fit.select("item").unique().with_columns(pl.lit(False).alias("is_new"))
    targets = (
        cand.join(fit_items, on="item", how="left")
        .with_columns(pl.col("is_new").fill_null(True))
        .select("user", "item", "ts", "t_pred", "is_new")
        .sort(["user", "ts", "item"])
    )
    info = {
        "n_fit": fit.height,
        "n_fit_users": fit["user"].n_unique(),
        "n_fit_items": fit["item"].n_unique(),
        "n_candidate_users": n_cand_users,
        "n_users_dropped_low_history": low_hist["user"].n_unique(),
        "n_targets_dropped_low_history": low_hist.height,
        "n_targets_dropped_unavailable": unavailable.height,
        "n_eval_users": targets["user"].n_unique(),
        "n_targets": targets.height,
        "n_targets_new_item": int(targets["is_new"].sum()),
    }
    return StageSplit(fit=fit, targets=targets, info=info)


def _per_user_first_time(cand: pl.DataFrame) -> pl.DataFrame:
    return cand.with_columns(pl.col("ts").min().over("user").alias("t_pred"))


def split_s1_temporal(
    inter: pl.DataFrame, items: pl.DataFrame, val_quantile: float, test_quantile: float,
    min_user_history: int = 1,
) -> dict[str, StageSplit]:
    ts = inter["ts"].to_numpy()
    t_val = int(np.quantile(ts, val_quantile, method="lower"))
    t_test = int(np.quantile(ts, test_quantile, method="lower"))
    if not t_val < t_test:
        raise ValueError("need T_val < T_test")

    out = {}
    for stage, lo, hi in (("val", t_val, t_test), ("test", t_test, None)):
        fit = inter.filter(pl.col("ts") < lo)
        cand = inter.filter(pl.col("ts") >= lo)
        if hi is not None:
            cand = cand.filter(pl.col("ts") < hi)
        cand = _per_user_first_time(cand.select("user", "item", "ts"))
        s = _finalize(fit, cand, items, min_user_history)
        s.info.update({"cutoff": lo, "cutoff_end": hi})
        out[stage] = s
    return out


def split_s2_loo(
    inter: pl.DataFrame, items: pl.DataFrame, min_user_interactions: int = 3,
    min_user_history: int = 1,
) -> dict[str, StageSplit]:
    # Rank events within each user by (ts, item); last = test, second-last = val.
    ranked = inter.sort(["user", "ts", "item"]).with_columns(
        pl.int_range(pl.len(), 0, -1).over("user").alias("rev_rank"),  # 1 = last
        pl.len().over("user").alias("n_user"),
    )
    eligible = pl.col("n_user") >= min_user_interactions
    out = {}
    for stage, k in (("val", 2), ("test", 1)):
        held = eligible & (pl.col("rev_rank") == k)
        drop = eligible & (pl.col("rev_rank") <= k)  # never train on later held-out events
        fit = ranked.filter(~drop)
        cand = ranked.filter(held).select("user", "item", "ts").with_columns(
            pl.col("ts").alias("t_pred")
        )
        out[stage] = _finalize(fit, cand, items, min_user_history)
    return out


def split_s3_random(
    inter: pl.DataFrame, items: pl.DataFrame, val_frac: float, test_frac: float,
    seed: int = 0, min_user_history: int = 1,
) -> dict[str, StageSplit]:
    rng = np.random.default_rng(seed)
    # Assign over a canonical order so the split depends only on the seed.
    canon = inter.sort(["user", "item"])
    u = rng.random(canon.height)
    part = np.where(u < test_frac, 2, np.where(u < test_frac + val_frac, 1, 0))
    canon = canon.with_columns(pl.Series("part", part, dtype=pl.Int8))
    out = {}
    for stage, held_part, fit_parts in (("val", 1, [0]), ("test", 2, [0, 1])):
        fit = canon.filter(pl.col("part").is_in(fit_parts))
        cand = canon.filter(pl.col("part") == held_part).select("user", "item", "ts").with_columns(
            pl.lit(NO_TIME, dtype=pl.Int64).alias("t_pred")
        )
        out[stage] = _finalize(fit, cand, items, min_user_history)
    return out


# ---------------------------------------------------------------- leakage checks

def check_split(name: str, splits: dict[str, StageSplit], items: pl.DataFrame) -> list[str]:
    """Return a list of failed checks (empty = all passed)."""
    errors: list[str] = []
    for stage, s in splits.items():
        tag = f"{name}/{stage}"
        fit, tg = s.fit, s.targets

        # No target positive appears in that user's fit history.
        overlap = tg.join(fit, on=["user", "item"], how="inner").height
        if overlap:
            errors.append(f"{tag}: {overlap} targets appear in fit history")

        # Every target item is available at prediction time.
        bad = tg.join(items.select("item", "first_seen"), on="item").filter(
            pl.col("first_seen") > pl.col("t_pred")
        ).height
        if bad:
            errors.append(f"{tag}: {bad} targets unavailable at t_pred")

        # is_new is consistent with the fit set.
        fit_items = set(fit["item"].unique().to_list())
        tg_new = tg["is_new"].to_list()
        tg_items = tg["item"].to_list()
        wrong = sum((it in fit_items) == new for it, new in zip(tg_items, tg_new))
        if wrong:
            errors.append(f"{tag}: {wrong} targets with wrong is_new label")

        if name == "S1":
            # Global cutoff: everything in fit strictly precedes every target.
            if fit.height and tg.height and fit["ts"].max() >= tg["ts"].min():
                errors.append(f"{tag}: max fit ts >= min target ts")
            if tg.height and (tg["t_pred"] > tg["ts"]).any():
                errors.append(f"{tag}: t_pred after target time")

        if name in ("S1", "S2"):
            # Each evaluated user's own history precedes their prediction time.
            last = fit.group_by("user").agg(pl.col("ts").max().alias("last_ts"))
            j = tg.select("user", "t_pred").unique().join(last, on="user")
            late = j.filter(pl.col("last_ts") > pl.col("t_pred")).height
            if late:
                errors.append(f"{tag}: {late} users have history after t_pred")
    return errors

import numpy as np
import polars as pl

from shoprec.baselines.popularity import DAY_MS, RecentPopularity
from shoprec.data.splits import StageSplit
from shoprec.eval.evaluator import evaluate
from shoprec.eval.metrics import per_user_metrics, ranks_from_scores


def test_ranks_tie_break():
    S = np.array([[0.5, 0.9, 0.5, 0.1]], dtype=np.float32)
    r = ranks_from_scores(np.array([0, 0, 0]), np.array([0, 2, 3]), S)
    assert r.tolist() == [2, 3, 4]  # item 0 beats item 2 on tie


def test_per_user_metrics_hand_computed():
    df = pl.DataFrame({"user": [0, 0, 1], "rank": [1, 30, 3]})
    m = per_user_metrics(df, ks=(10,)).sort("user")
    assert m["recall@10"].to_list() == [0.5, 1.0]
    assert np.allclose(m["mrr"].to_list(), [1.0, 1 / 3])
    idcg2 = 1 + 1 / np.log2(3)
    assert np.allclose(m["ndcg@10"].to_list(), [1 / idcg2, 1 / np.log2(4)])


class RandomScorer:
    def __init__(self, n_items, seed=0):
        self.rng = np.random.default_rng(seed)
        self.n = n_items

    def score(self, users, t_pred):
        # integer scores -> many ties, exercises tie-breaking
        return self.rng.integers(0, 5, (len(users), self.n)).astype(np.float32)


def test_evaluate_matches_bruteforce():
    rng = np.random.default_rng(0)
    n_users, n_items = 30, 40
    first_seen = rng.integers(0, 50, n_items).astype(np.int64)
    fit = pl.DataFrame({"user": rng.integers(0, n_users, 100).astype(np.int32),
                        "item": rng.integers(0, n_items, 100).astype(np.int32),
                        "ts": np.zeros(100, np.int64)}).unique(["user", "item"])
    rows = []
    hist = {u: set(fit.filter(pl.col("user") == u)["item"].to_list()) for u in range(n_users)}
    for u in range(n_users):
        t = int(rng.integers(20, 60))
        cands = [i for i in range(n_items) if first_seen[i] <= t and i not in hist[u]]
        for i in rng.choice(cands, min(3, len(cands)), replace=False):
            rows.append((u, int(i), t, t, bool(rng.random() < 0.3)))
    tg = pl.DataFrame(rows, schema=["user", "item", "ts", "t_pred", "is_new"], orient="row").with_columns(
        pl.col("user").cast(pl.Int32), pl.col("item").cast(pl.Int32))
    split = StageSplit(fit, tg)

    res = evaluate(RandomScorer(n_items), split, first_seen, n_users, ks=(5, 10), batch_size=7)

    # brute force with the same scores (same RNG stream, same user order)
    sc = RandomScorer(n_items)
    ut = tg.group_by("user").agg(pl.col("t_pred").first()).sort(["t_pred", "user"])
    expected = {}
    topk_exp = []
    for start in range(0, ut.height, 7):
        ub = ut["user"].to_numpy()[start:start + 7]
        tb = ut["t_pred"].to_numpy()[start:start + 7]
        S = sc.score(ub, tb)
        for j, (u, t) in enumerate(zip(ub, tb)):
            pool = [i for i in range(n_items) if first_seen[i] <= t and i not in hist[u]]
            order = sorted(pool, key=lambda i: (-S[j, i], i))
            topk_exp.append(order[:10])
            for i in tg.filter(pl.col("user") == u)["item"].to_list():
                expected[(u, i)] = order.index(i) + 1
    got = {(u, i): r for u, i, r in res.target_ranks.select("user", "item", "rank").iter_rows()}
    assert got == expected
    for row, exp in zip(res.topk, topk_exp):
        assert row[:len(exp)].tolist() == exp


def test_recent_popularity_is_time_safe():
    fit = pl.DataFrame({"user": [0, 1, 2, 3], "item": [0, 0, 1, 2],
                        "ts": [0, 1 * DAY_MS, 10 * DAY_MS, 20 * DAY_MS]})
    m = RecentPopularity(window_days=5).fit(fit, 3)
    s = m.score(np.array([0, 0, 0]), np.array([1 * DAY_MS, 12 * DAY_MS, 20 * DAY_MS]))
    assert s[0].tolist() == [1, 0, 0]   # event at t=1d itself is excluded (strictly before)
    assert s[1].tolist() == [0, 1, 0]   # window [7d, 12d)
    assert s[2].tolist() == [0, 0, 0]   # window [15d, 20d), event at 20d excluded
    m_all = RecentPopularity(None).fit(fit, 3)
    assert m_all.score(np.array([0]), np.array([10**15]))[0].tolist() == [2, 1, 1]

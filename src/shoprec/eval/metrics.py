"""Exact ranking metrics computed from target ranks.

Rank convention: items are ordered by (-score, item index), so ties are broken
deterministically in favour of the lower item index. A target's rank counts
every candidate in the user's pool ahead of it, including other targets.

Per-user metrics (binary relevance, T = user's targets):
  Recall@K = |{t in T: rank_t <= K}| / |T|
  NDCG@K   = sum_{rank_t <= K} 1/log2(rank_t + 1) / sum_{j=1..min(|T|,K)} 1/log2(j + 1)
  MRR      = 1 / min_t rank_t            (untruncated)
Headline numbers are means over users.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def ranks_from_scores(rows: np.ndarray, target_items: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """rows[j] indexes the score row of target j; returns 1-based exact ranks."""
    s_t = scores[rows, target_items][:, None]
    r = scores[rows]
    greater = (r > s_t).sum(1)
    idx = np.arange(scores.shape[1])
    ties_before = ((r == s_t) & (idx[None, :] < target_items[:, None])).sum(1)
    return greater + ties_before + 1


def per_user_metrics(df: pl.DataFrame, ks=(10, 20, 50)) -> pl.DataFrame:
    """df has columns user, rank (one row per target). Returns one row per user."""
    aggs = [pl.len().alias("n_targets"), (1.0 / pl.col("rank").min()).alias("mrr")]
    for k in ks:
        hit = pl.col("rank") <= k
        aggs.append((hit.sum() / pl.len()).alias(f"recall@{k}"))
        aggs.append(
            pl.when(hit).then(1.0 / (pl.col("rank") + 1).log(2)).otherwise(0.0).sum().alias(f"_dcg@{k}")
        )
    out = df.group_by("user").agg(aggs)
    for k in ks:
        # idcg[n] = ideal DCG with n relevant items in the top k
        idcg = np.concatenate([[1.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])
        n_c = pl.col("n_targets").clip(upper_bound=k)
        out = out.with_columns(
            (pl.col(f"_dcg@{k}") / n_c.replace_strict(
                list(range(k + 1)), idcg.tolist(), return_dtype=pl.Float64
            )).alias(f"ndcg@{k}")
        ).drop(f"_dcg@{k}")
    return out.sort("user")


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean over users."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = values[rng.integers(0, n, n)].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Mean difference a-b over the same users, with CI and two-sided p-value."""
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed)
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return float(d.mean()), lo, hi, float(min(p, 1.0))

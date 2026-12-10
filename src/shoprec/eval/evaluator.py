"""Exact (full-pool) evaluator.

For each evaluated user u with prediction time t_u, the candidate pool is every
item available at t_u (first_seen <= t_u) that is not in u's fit history. The
model scores all items; unavailable and history items are masked to -inf; exact
ranks of the targets are computed against the whole pool.

Users are processed in order of t_pred so that time-aware models (e.g. trailing
popularity) can update their state incrementally.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import polars as pl
import scipy.sparse as sp

from shoprec.data.splits import StageSplit
from shoprec.eval.metrics import per_user_metrics, ranks_from_scores


class Scorer(Protocol):
    def score(self, users: np.ndarray, t_pred: np.ndarray) -> np.ndarray: ...


@dataclass
class EvalResult:
    per_user: pl.DataFrame          # user + metric columns, subset="all"
    per_user_new: pl.DataFrame      # restricted to new-item targets
    per_user_seen: pl.DataFrame     # restricted to seen-item targets
    target_ranks: pl.DataFrame      # user, item, is_new, rank
    topk: np.ndarray                # (n_users, max_k) recommended items, in user order
    users: np.ndarray


def history_matrix(fit: pl.DataFrame, n_users: int, n_items: int) -> sp.csr_matrix:
    u = fit["user"].to_numpy()
    i = fit["item"].to_numpy()
    return sp.csr_matrix((np.ones(len(u), dtype=np.bool_), (u, i)), shape=(n_users, n_items))


def select_users(targets: pl.DataFrame, max_users: int | None, seed: int) -> np.ndarray:
    users = np.sort(targets["user"].unique().to_numpy())
    if max_users is not None and len(users) > max_users:
        rng = np.random.default_rng(seed)
        users = np.sort(rng.choice(users, max_users, replace=False))
    return users


def evaluate(
    model: Scorer,
    split: StageSplit,
    first_seen: np.ndarray,
    n_users: int,
    ks=(10, 20, 50),
    batch_size: int = 256,
    users: np.ndarray | None = None,
) -> EvalResult:
    n_items = len(first_seen)
    max_k = max(ks)
    tg = split.targets
    if users is not None:
        tg = tg.filter(pl.col("user").is_in(users))
    # one t_pred per user; order users by it
    ut = tg.group_by("user").agg(pl.col("t_pred").first()).sort(["t_pred", "user"])
    users_o = ut["user"].to_numpy()
    tpred_o = ut["t_pred"].to_numpy()
    hist = history_matrix(split.fit, n_users, n_items)

    pos = {u: j for j, u in enumerate(users_o)}
    tg_u = tg["user"].to_numpy()
    tg_i = tg["item"].to_numpy()
    tg_row = np.fromiter((pos[u] for u in tg_u), dtype=np.int64, count=len(tg_u))
    order = np.argsort(tg_row, kind="stable")
    tg_row, tg_i_s = tg_row[order], tg_i[order]
    bounds = np.searchsorted(tg_row, np.arange(0, len(users_o) + batch_size, batch_size))

    ranks = np.empty(len(tg_row), dtype=np.int64)
    topk = np.empty((len(users_o), max_k), dtype=np.int32)
    for b, start in enumerate(range(0, len(users_o), batch_size)):
        ub = users_o[start:start + batch_size]
        tb = tpred_o[start:start + batch_size]
        S = np.asarray(model.score(ub, tb), dtype=np.float32).copy()
        S[first_seen[None, :] > tb[:, None]] = -np.inf
        h = hist[ub]
        S[np.repeat(np.arange(len(ub)), np.diff(h.indptr)), h.indices] = -np.inf

        lo, hi = bounds[b], bounds[b + 1]
        rows = tg_row[lo:hi] - start
        ranks[lo:hi] = ranks_from_scores(rows, tg_i_s[lo:hi], S)

        topk[start:start + len(ub)] = topk_tiebreak(S, max_k)

    tr = pl.DataFrame({
        "user": users_o[tg_row], "item": tg_i_s.astype(np.int32), "rank": ranks,
    }).join(tg.select("user", "item", "is_new"), on=["user", "item"])
    pu = per_user_metrics(tr, ks)
    pu_new = per_user_metrics(tr.filter(pl.col("is_new")), ks)
    pu_seen = per_user_metrics(tr.filter(~pl.col("is_new")), ks)
    return EvalResult(pu, pu_new, pu_seen, tr, topk, users_o)


def topk_tiebreak(S: np.ndarray, k: int) -> np.ndarray:
    """Top-k per row ordered by (-score, item index), consistent with ranks_from_scores."""
    v = -np.partition(-S, k - 1, axis=1)[:, k - 1:k]      # k-th largest score per row
    gt = S > v
    need = k - gt.sum(1, keepdims=True)
    eq = S == v
    sel = gt | (eq & (np.cumsum(eq, axis=1) <= need))      # lowest-index ties first
    cols = np.nonzero(sel)[1].reshape(len(S), k)
    sc = np.take_along_axis(S, cols, 1)
    o = np.lexsort((cols, -sc), axis=1)
    return np.take_along_axis(cols, o, 1)


def list_stats(topk: np.ndarray, item_pop: np.ndarray, n_available: int, k: int) -> dict:
    """Coverage and mean popularity of the top-k lists."""
    top = topk[:, :k]
    return {
        f"coverage@{k}": len(np.unique(top)) / max(n_available, 1),
        f"mean_pop@{k}": float(item_pop[top].mean()),
    }

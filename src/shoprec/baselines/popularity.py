"""Recent-popularity baseline.

score(u, t) = number of fit interactions with the item in [t - window, t).
Only fit-set events are counted, so under S1 nothing after the global cutoff is
used. window=None means all-time popularity before t. Under S3 (t = NO_TIME) the
reference time is clipped to just after the last fit event.

Requires calls in non-decreasing t order (the evaluator guarantees this); the
counts are maintained with a two-pointer sliding window over sorted fit events.
"""
from __future__ import annotations

import numpy as np
import polars as pl

DAY_MS = 86_400_000


class RecentPopularity:
    def __init__(self, window_days: float | None = None):
        self.window_days = window_days

    def fit(self, fit: pl.DataFrame, n_items: int) -> "RecentPopularity":
        f = fit.sort("ts")
        self.ts = f["ts"].to_numpy()
        self.items = f["item"].to_numpy()
        self.n_items = n_items
        self.t_max = int(self.ts[-1]) + 1 if len(self.ts) else 0
        self._reset()
        return self

    def _reset(self):
        self.counts = np.zeros(self.n_items, dtype=np.float32)
        self.hi = 0  # events [lo, hi) are in the window
        self.lo = 0
        self.last_t = None

    def _advance(self, t: int) -> None:
        if self.last_t is not None and t < self.last_t:
            self._reset()
        self.last_t = t
        hi = int(np.searchsorted(self.ts, t, side="left"))
        np.add.at(self.counts, self.items[self.hi:hi], 1)
        self.hi = hi
        if self.window_days is not None:
            lo = int(np.searchsorted(self.ts, t - int(self.window_days * DAY_MS), side="left"))
            np.add.at(self.counts, self.items[self.lo:lo], -1)
            self.lo = lo

    def score(self, users: np.ndarray, t_pred: np.ndarray) -> np.ndarray:
        out = np.empty((len(users), self.n_items), dtype=np.float32)
        t_eff = np.minimum(t_pred, self.t_max)
        prev = None
        for j, t in enumerate(t_eff):
            if t != prev:
                self._advance(int(t))
                prev = t
            out[j] = self.counts
        return out

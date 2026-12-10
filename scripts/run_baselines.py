"""Run baselines under each split protocol with exact metrics.

Per method: grid of hyperparameters scored on the validation stage (selection
metric NDCG@20), then the selected config is run once on the test stage.
All runs (val grid and test) are appended to results/runs.csv.

Usage:
  python scripts/run_baselines.py --config configs/data/amazon2023_Musical_Instruments.yaml \
      --protocols S1 S2 S3 --methods pop [--max-users 20000]
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from shoprec.baselines.popularity import RecentPopularity
from shoprec.data.splits import StageSplit
from shoprec.eval.evaluator import evaluate, list_stats, select_users
from shoprec.eval.metrics import bootstrap_ci
from shoprec.utils.tracking import append_rows, env_info, peak_rss_gb

KS = (10, 20, 50)
SELECT_METRIC = "ndcg@20"
RESULTS = Path("results/runs.csv")

METHODS = {
    "pop": {
        "grid": [{"window_days": w} for w in (7, 30, 90, 365, None)],
        "build": lambda cfg, fit, n_items: RecentPopularity(**cfg).fit(fit, n_items),
    },
}


def load_stage(d: Path, stage: str) -> StageSplit:
    return StageSplit(pl.read_parquet(d / f"{stage}_fit.parquet"), pl.read_parquet(d / f"{stage}_targets.parquet"))


def summarize(res, fit: pl.DataFrame, first_seen, n_items, users_t_pred_max) -> list[tuple[str, str, float, float, float, int]]:
    rows = []
    for subset, pu in (("all", res.per_user), ("new", res.per_user_new), ("seen", res.per_user_seen)):
        for m in ["mrr"] + [f"{x}@{k}" for k in KS for x in ("recall", "ndcg")]:
            v = pu[m].to_numpy()
            lo, hi = bootstrap_ci(v) if len(v) else (np.nan, np.nan)
            rows.append((subset, m, float(v.mean()) if len(v) else np.nan, lo, hi, len(v)))
    pop = np.bincount(fit["item"].to_numpy(), minlength=n_items).astype(np.float64)
    n_avail = int((first_seen <= users_t_pred_max).sum())
    for k in (10, 50):
        for m, v in list_stats(res.topk, pop, n_avail, k).items():
            rows.append(("all", m, v, np.nan, np.nan, len(res.users)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--protocols", nargs="+", default=["S1", "S2", "S3"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--max-users", type=int, default=None, help="subsample test-stage users (dev only)")
    ap.add_argument("--tune-users", type=int, default=20000, help="subsample val-stage users for tuning")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    idir = Path(cfg["processed_dir"]) / cfg["interaction"]
    items = pl.read_parquet(idir / "items.parquet")
    n_users = pl.read_parquet(idir / "users.parquet").height
    n_items = items.height
    first_seen = items.sort("item")["first_seen"].to_numpy()
    data_hash = json.loads(Path("data/MANIFEST.json").read_text())[cfg["category"]]["processed"]["interactions_sha256"][:12]
    env = env_info()

    for proto in args.protocols:
        d = idir / "splits" / proto
        stages = {st: load_stage(d, st) for st in ("val", "test")}
        eval_users = {
            st: select_users(s.targets, args.tune_users if st == "val" else args.max_users, args.seed)
            for st, s in stages.items()
        }
        for meth in args.methods:
            spec = METHODS[meth]
            best = None
            plan = [("val", c) for c in spec["grid"]]
            for stage, hp in plan + [("test", None)]:
                if stage == "test":
                    hp = best[1]
                s = stages[stage]
                t0 = time.time()
                model = spec["build"](hp, s.fit, n_items)
                res = evaluate(model, s, first_seen, n_users, KS, users=eval_users[stage])
                wall = time.time() - t0
                rows = summarize(res, s.fit, first_seen, n_items, int(s.targets["t_pred"].max()))
                sel = next(r[2] for r in rows if r[0] == "all" and r[1] == SELECT_METRIC)
                if stage == "val" and (best is None or sel > best[0]):
                    best = (sel, hp)
                run_id = uuid.uuid4().hex[:8]
                base = {
                    "run_id": run_id,
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "category": cfg["category"], "interaction": cfg["interaction"],
                    "protocol": proto, "stage": stage, "method": meth,
                    "hparams": json.dumps(hp, sort_keys=True), "seed": args.seed,
                    "max_users": (args.tune_users if stage == "val" else args.max_users) or "", "data_hash": data_hash,
                    **env, "wall_s": round(wall, 1), "peak_rss_gb": round(peak_rss_gb(), 2),
                }
                append_rows(RESULTS, [
                    base | {"subset": sub, "metric": m, "value": v, "ci_lo": lo, "ci_hi": hi, "n_users": n}
                    for sub, m, v, lo, hi, n in rows
                ])
                print(f"{proto} {stage:4s} {meth} {json.dumps(hp)}: {SELECT_METRIC}={sel:.4f} "
                      f"recall@20={next(r[2] for r in rows if r[:2]==('all','recall@20')):.4f} "
                      f"users={len(res.users)} {wall:.0f}s")


if __name__ == "__main__":
    main()

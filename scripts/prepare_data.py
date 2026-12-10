"""Reproduce processed data for one category: download -> parquet -> interactions -> splits.

Usage: python scripts/prepare_data.py --config configs/data/amazon2023_Musical_Instruments.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import polars as pl
import yaml

from shoprec.data.ingest import convert_meta, convert_reviews
from shoprec.data.interactions import build_interactions
from shoprec.data.splits import check_split, split_s1_temporal, split_s2_loo, split_s3_random
from shoprec.data.stats import interaction_stats, meta_coverage

MANIFEST = Path("data/MANIFEST.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dst.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--splits", default="configs/eval/splits.yaml")
    ap.add_argument("--delete-raw", action="store_true", help="delete .jsonl.gz after conversion")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    scfg = yaml.safe_load(open(args.splits))
    cat = cfg["category"]
    raw = Path(cfg["raw_dir"])
    out = Path(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    files = {
        "reviews": (f"{cfg['base_url']}/review_categories/{cat}.jsonl.gz", raw / f"{cat}.jsonl.gz"),
        "meta": (f"{cfg['base_url']}/meta_categories/meta_{cat}.jsonl.gz", raw / f"meta_{cat}.jsonl.gz"),
    }
    raw_info = {}
    for k, (url, p) in files.items():
        pq_path = out / f"{k}.parquet"
        if not pq_path.exists():
            download(url, p)
            raw_info[k] = {"url": url, "bytes": p.stat().st_size, "sha256": sha256(p)}
            print(f"converting {k}")
            n = (convert_reviews if k == "reviews" else convert_meta)(p, pq_path, cfg["chunk_lines"])
            raw_info[k]["n_records"] = n
            if args.delete_raw:
                p.unlink()
        else:
            print(f"{pq_path} exists, skipping conversion")

    print("building interactions")
    inter, users, items, build_info = build_interactions(out / "reviews.parquet", cfg["interaction"])
    idir = out / cfg["interaction"]
    idir.mkdir(exist_ok=True)
    inter.write_parquet(idir / "interactions.parquet")
    users.write_parquet(idir / "users.parquet")
    items.write_parquet(idir / "items.parquet")

    meta = pl.read_parquet(out / "meta.parquet")
    stats = {
        "build": build_info,
        "interactions": interaction_stats(inter),
        "metadata": meta_coverage(items, meta),
    }

    mu = scfg["min_user_history"]
    protocols = {
        "S1": split_s1_temporal(inter, items, **scfg["s1_temporal"], min_user_history=mu),
        "S2": split_s2_loo(inter, items, **scfg["s2_loo"], min_user_history=mu),
        "S3": split_s3_random(inter, items, **scfg["s3_random"], seed=scfg["seed"], min_user_history=mu),
    }
    split_info, all_errors = {}, []
    for name, sp in protocols.items():
        errs = check_split(name, sp, items)
        all_errors += errs
        split_info[name] = {st: s.info for st, s in sp.items()}
        d = idir / "splits" / name
        d.mkdir(parents=True, exist_ok=True)
        for st, s in sp.items():
            s.fit.write_parquet(d / f"{st}_fit.parquet")
            s.targets.write_parquet(d / f"{st}_targets.parquet")
    stats["splits"] = split_info
    stats["leakage_checks"] = "passed" if not all_errors else all_errors

    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    entry = man.get(cat, {})
    entry.setdefault("raw", {}).update(raw_info)
    entry["processed"] = {
        "interaction_definition": cfg["interaction"],
        "interactions_sha256": sha256(idir / "interactions.parquet"),
        "split_config": scfg,
    }
    entry.setdefault("stats", {})[cfg["interaction"]] = stats
    man[cat] = entry
    MANIFEST.write_text(json.dumps(man, indent=2) + "\n")

    print(json.dumps(stats, indent=2))
    print(f"done in {time.time() - t0:.0f}s")
    if all_errors:
        print("LEAKAGE CHECKS FAILED:\n  " + "\n  ".join(all_errors), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

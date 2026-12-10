"""Build the cleaned interaction log from converted reviews.

Steps (all deterministic):
1. Filter by interaction definition (all / rating>=4 / verified).
2. Deduplicate (user, item) pairs, keeping the earliest event. Ties on timestamp
   are broken by rating, then asin, so the result does not depend on file order.
3. Map user_id and parent_asin to dense int32 ids in sorted string order.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

INTERACTION_DEFS = ("all", "pos", "verified")


def build_interactions(reviews_path: Path, definition: str = "all") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    if definition not in INTERACTION_DEFS:
        raise ValueError(f"unknown interaction definition {definition!r}")

    lf = pl.scan_parquet(reviews_path).select(
        "user_id", "parent_asin", "asin", "rating", "timestamp", "verified_purchase"
    )
    n_raw = lf.select(pl.len()).collect().item()
    if definition == "pos":
        lf = lf.filter(pl.col("rating") >= 4)
    elif definition == "verified":
        lf = lf.filter(pl.col("verified_purchase"))

    df = (
        lf.sort(["user_id", "parent_asin", "timestamp", "rating", "asin"])
        .unique(subset=["user_id", "parent_asin"], keep="first", maintain_order=True)
        .collect()
    )
    n_filtered = (lf.select(pl.len()).collect().item())

    users = (
        df.select("user_id").unique().sort("user_id")
        .with_row_index("user").with_columns(pl.col("user").cast(pl.Int32))
    )
    items = (
        df.select("parent_asin").unique().sort("parent_asin")
        .with_row_index("item").with_columns(pl.col("item").cast(pl.Int32))
    )
    inter = (
        df.join(users, on="user_id").join(items, on="parent_asin")
        .select(
            "user", "item",
            pl.col("timestamp").alias("ts"),
            "rating",
            pl.col("verified_purchase").alias("verified"),
        )
        .sort(["ts", "user", "item"])
    )
    item_stats = inter.group_by("item").agg(
        pl.col("ts").min().alias("first_seen"),
        pl.len().cast(pl.Int32).alias("n_interactions"),
    )
    items = items.join(item_stats, on="item").sort("item")

    info = {
        "definition": definition,
        "n_reviews_raw": n_raw,
        "n_after_definition_filter": n_filtered,
        "n_duplicates_removed": n_filtered - inter.height,
        "n_interactions": inter.height,
        "n_users": users.height,
        "n_items": items.height,
    }
    return inter, users, items, info

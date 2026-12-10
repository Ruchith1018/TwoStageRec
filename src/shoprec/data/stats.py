"""Dataset statistics for the data audit table."""
from __future__ import annotations

from datetime import datetime, timezone

import polars as pl


def _date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def interaction_stats(inter: pl.DataFrame) -> dict:
    n_u = inter["user"].n_unique()
    n_i = inter["item"].n_unique()
    per_user = inter.group_by("user").len()["len"]
    per_item = inter.group_by("item").len()["len"]
    q = lambda s: {f"p{int(p*100)}": float(s.quantile(p)) for p in (0.5, 0.9, 0.99)} | {
        "mean": float(s.mean()), "max": int(s.max())
    }
    years = (
        inter.with_columns(pl.from_epoch("ts", time_unit="ms").dt.year().alias("y"))
        .group_by("y").len().sort("y")
    )
    return {
        "n_users": n_u,
        "n_items": n_i,
        "n_interactions": inter.height,
        "density": inter.height / (n_u * n_i),
        "time_min": _date(inter["ts"].min()),
        "time_max": _date(inter["ts"].max()),
        "interactions_per_user": q(per_user),
        "interactions_per_item": q(per_item),
        "frac_users_with_1_interaction": float((per_user == 1).mean()),
        "frac_users_with_ge5": float((per_user >= 5).mean()),
        "rating_distribution": {
            str(r): c for r, c in inter.group_by("rating").len().sort("rating").iter_rows()
        },
        "frac_verified": float(inter["verified"].mean()),
        "interactions_per_year": {str(y): c for y, c in years.iter_rows()},
    }


def meta_coverage(items: pl.DataFrame, meta: pl.DataFrame) -> dict:
    """Coverage of content fields over items that appear in the interaction log."""
    m = items.select("item", "parent_asin").join(meta, on="parent_asin", how="left")
    n = items.height
    frac = lambda e: float(m.select(e.mean()).item())
    return {
        "n_meta_rows": meta.height,
        "frac_items_with_meta": frac(pl.col("main_category").is_not_null() | pl.col("title").is_not_null()),
        "frac_title": frac(pl.col("title").is_not_null()),
        "frac_description": frac(pl.col("description_text").is_not_null()),
        "frac_features": frac(pl.col("features_text").is_not_null()),
        "frac_price": frac(pl.col("price").is_not_null()),
        "frac_store": frac(pl.col("store").is_not_null()),
        "frac_categories": frac(pl.col("categories").list.len().fill_null(0) > 0),
        "frac_date_first_available": frac(pl.col("date_first_available").is_not_null()),
        "n_items": n,
        "n_stores": m["store"].n_unique(),
        "price_quantiles": {
            f"p{int(p*100)}": float(m["price"].drop_nulls().quantile(p)) for p in (0.1, 0.5, 0.9)
        },
    }

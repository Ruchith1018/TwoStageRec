"""Chunked conversion of raw Amazon Reviews 2023 .jsonl.gz files to Parquet.

Reviews keep only the columns needed for interactions (review text is dropped).
Metadata keeps the fields used for content features later (text, price, store,
categories) plus the raw "Date First Available" string from `details`.
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Iterator

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

REVIEW_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("parent_asin", pa.string()),
        ("asin", pa.string()),
        ("rating", pa.int8()),
        ("timestamp", pa.int64()),  # milliseconds since epoch
        ("helpful_vote", pa.int32()),
        ("verified_purchase", pa.bool_()),
    ]
)

META_SCHEMA = pa.schema(
    [
        ("parent_asin", pa.string()),
        ("title", pa.string()),
        ("main_category", pa.string()),
        ("store", pa.string()),
        ("price", pa.float32()),
        ("average_rating", pa.float32()),
        ("rating_number", pa.int32()),
        ("categories", pa.list_(pa.string())),
        ("features_text", pa.string()),
        ("description_text", pa.string()),
        ("date_first_available", pa.string()),
        ("n_images", pa.int16()),
    ]
)


def _iter_chunks(path: Path, chunk_lines: int) -> Iterator[list[dict]]:
    buf: list[dict] = []
    with gzip.open(path, "rb") as f:
        for line in f:
            buf.append(orjson.loads(line))
            if len(buf) >= chunk_lines:
                yield buf
                buf = []
    if buf:
        yield buf


def parse_price(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("$", "").replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None  # e.g. "None", "—", price ranges


def _join(v) -> str | None:
    if not v:
        return None
    if isinstance(v, list):
        s = " ".join(str(x) for x in v if x)
        return s or None
    return str(v)


def convert_reviews(src: Path, dst: Path, chunk_lines: int = 500_000) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with pq.ParquetWriter(dst, REVIEW_SCHEMA, compression="zstd") as w:
        for chunk in _iter_chunks(src, chunk_lines):
            cols = {
                "user_id": [r["user_id"] for r in chunk],
                "parent_asin": [r["parent_asin"] for r in chunk],
                "asin": [r.get("asin") for r in chunk],
                "rating": [int(r["rating"]) for r in chunk],
                "timestamp": [int(r["timestamp"]) for r in chunk],
                "helpful_vote": [int(r.get("helpful_vote") or 0) for r in chunk],
                "verified_purchase": [bool(r.get("verified_purchase")) for r in chunk],
            }
            w.write_table(pa.table(cols, schema=REVIEW_SCHEMA))
            n += len(chunk)
    return n


def convert_meta(src: Path, dst: Path, chunk_lines: int = 200_000) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with pq.ParquetWriter(dst, META_SCHEMA, compression="zstd") as w:
        for chunk in _iter_chunks(src, chunk_lines):
            details = [r.get("details") or {} for r in chunk]
            cols = {
                "parent_asin": [r["parent_asin"] for r in chunk],
                "title": [r.get("title") or None for r in chunk],
                "main_category": [r.get("main_category") for r in chunk],
                "store": [r.get("store") or None for r in chunk],
                "price": [parse_price(r.get("price")) for r in chunk],
                "average_rating": [r.get("average_rating") for r in chunk],
                "rating_number": [r.get("rating_number") for r in chunk],
                "categories": [r.get("categories") or [] for r in chunk],
                "features_text": [_join(r.get("features")) for r in chunk],
                "description_text": [_join(r.get("description")) for r in chunk],
                "date_first_available": [
                    d.get("Date First Available") if isinstance(d, dict) else None
                    for d in details
                ],
                "n_images": [len(r.get("images") or []) for r in chunk],
            }
            w.write_table(pa.table(cols, schema=META_SCHEMA))
            n += len(chunk)
    return n

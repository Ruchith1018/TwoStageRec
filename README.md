# ShopRec (TwoStageRec)

Independent research project: a reproducible two-stage product recommender
(retrieval + ranking) on Amazon Reviews 2023, with content-aware cold start,
Semantic IDs and protocol-sensitivity analysis. CPU-only (Codespaces, 16 GB RAM).

Reviews are treated as implicit interactions (a purchase-or-experience proxy).
This is product recommendation, not ad click prediction.

## Quick start

```bash
make install
make data                      # download + convert + splits + leakage checks (~1 min)
make test
make data CATEGORY=Video_Games # secondary category
```

`make data` downloads raw files from the original McAuley Lab host (not a
Hugging Face mirror), writes Parquet to `data/processed/<category>/`, and records
file hashes and dataset statistics in [data/MANIFEST.json](data/MANIFEST.json).

## Data (primary: Musical_Instruments)

| | value |
|---|---|
| raw reviews | 3,017,439 |
| interactions after (user, item) dedup | 2,975,551 |
| users / items | 1,762,679 / 213,571 |
| time range | 1999-08-26 to 2023-09-12 |
| users with exactly 1 interaction | 74.9% |
| items with title / description / price / store | 100% / 72% / 40% / 98% |

## Split protocols

Defined in [src/shoprec/data/splits.py](src/shoprec/data/splits.py), configured in
[configs/eval/splits.yaml](configs/eval/splits.yaml).

- **S1 global temporal (primary).** Cutoffs at the 90% / 95% quantiles of
  interaction time (2022-06-12 / 2022-12-12). Fit on events before the cutoff;
  each user's prediction time is their first event after it.
- **S2 leave-one-out.** Users with >= 3 interactions; last event = test,
  second-to-last = validation.
- **S3 random.** 5% / 5% of interactions held out at random (time-unaware, for comparison).

Candidate items are restricted to those *available* at prediction time, meaning
first observed interaction <= t. This is a proxy, because listing dates are not in the
interaction log. Targets are labeled **new** if the item never appears in the
fit set. Users need >= 1 history event to be evaluated.

| test stage | eval users | targets | new-item targets |
|---|---|---|---|
| S1 temporal | 30,012 | 45,792 | 5,061 (11.1%) |
| S2 leave-one-out | 208,995 | 208,995 | 6,996 (3.3%) |
| S3 random | 70,743 | 81,654 | 2,489 (3.0%) |

Leakage checks (no target in history, global cutoff respected, availability,
new-item labels) run on every `make data` and in `tests/`.

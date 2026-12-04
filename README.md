# CedarIndex

**An experimental price-index pipeline for Lebanon**

CedarIndex explores whether frequently collected product prices can reveal changes in the cost of everyday goods. The current prototype collects selected supermarket bread listings and fuel tariffs, maps noisy listings to a canonical catalog, standardizes prices, and compares alternative basket-weighting approaches.

> **Scope:** This is a research prototype, not an official consumer price index. The sources and products currently covered are limited, so the results should not be interpreted as a complete measure of inflation or the cost of living in Lebanon.

## Pipeline

1. **Collect snapshots** from Spinneys bread listings and IPT fuel-price tariffs.
2. **Normalize listings** by extracting prices, pack sizes, units, and product identities. Deterministic catalog aliases handle clear matches; a local PyTorch transformer classifier can handle less uniform descriptions and abstains when confidence is low.
3. **Calculate price indices** using Jevons elementary indices, then aggregate categories with Laspeyres-style weights. The pipeline compares CAS basket weights with an alternative modern weighting set and reports their divergence.
4. **Save results** as normalized data and a JSON summary for inspection.

## What the project explores

- Turning messy retail descriptions into comparable product-level prices
- Standardizing pack sizes before comparing prices
- Combining scraped product data with published fuel tariffs
- Comparing index results under different category weights
- Using a local classifier with an explicit low-confidence abstention path

## Current limitations

- Coverage is limited to the sources and product categories currently implemented; it is not representative of the full Lebanese household basket.
- The LBP-to-USD conversion rate is configured in the source code rather than fetched dynamically. Validate that assumption before interpreting newly collected prices.
- The local classifier expects model artifacts and label data in the paths used by the source. A fresh clone may need training/setup before the full normalization path is available.
- Website changes can break the collectors, and collected snapshots reflect only the times at which they were captured.

## Code map

| File | Purpose |
| --- | --- |
| `src/collect.py` | Collect source snapshots |
| `src/run_pipeline.py` | Normalize snapshots and produce the index summary |
| `src/normalize.py` | Extract prices and match listings to canonical products |
| `src/train_model.py` | Train the local retail classifier |
| `src/evaluate.py` | Evaluate classifier behavior |
| `src/index.py` | Compute elementary and weighted indices |
| `data/canonical_catalog.json` | Canonical products and weighting inputs |

## Running the pipeline

The main entry points are:

```bash
python src/collect.py
python src/run_pipeline.py
```

The collector writes raw snapshots under `data/raw/`; the pipeline reads the latest snapshots and writes normalized output under `data/processed/`. Python dependencies and model artifacts must be installed or prepared according to the imports and paths in the source before running the full workflow.

## Project status

This repository is an exploratory codebase. Before using its output for policy, business, or personal financial decisions, the source coverage, exchange-rate assumption, product matching, and basket weights need broader validation.

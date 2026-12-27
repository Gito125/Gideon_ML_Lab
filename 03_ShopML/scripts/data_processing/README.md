# Data Processing Pipeline (`scripts/data_processing/`)

Run stages `01` through `05` in order for the active `SHOP_PHASE` (`1`, `2`, or `3`):

1. `01_download_data.py`: Streams public HTTPS archives into `data/raw/` and writes a SHA-256 provenance manifest.
2. `02_load_data.py`: Parses UCI Online Retail II Excel sheets or UCSD Amazon 2023 gzipped JSONL files into standardized staging Parquet tables.
3. `03_validate_data.py`: Audits timestamps, price and quantity bounds, cancellations, duplicates, matrix sparsity, and Lorenz popularity concentration.
4. `04_clean_interactions.py`: Filters invalid records, collapses same-session duplicate line items while preserving distinct repeat dates, and separates the active k-core cohort from 1-2 event cold-start shoppers.
5. `05_build_interaction_tables.py`: Builds contiguous-indexed `users_clean`, `items_clean` (including zero-history cold catalog items), and chronologically ordered `interactions_clean` Parquet tables.

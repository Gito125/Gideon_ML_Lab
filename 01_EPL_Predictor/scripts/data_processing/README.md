# Data Processing Pipeline (Phase 1)

Run these scripts in strict numerical order to go from raw downloads to a single clean, validated match table:

1. `01_download_data.py` — Download untouched raw files from OpenFootball, Football-Data (`E0` + `E1`), ClubElo, and Understat; write `data/raw/provenance_manifest.json`.
2. `02_load_data.py` — Read raw files from all 4 sources into standardized raw DataFrames and audit schemas.
3. `03_validate_data.py` — Verify 380 matches/season, 20 teams/season, no duplicates, valid scores/dates, and log a PASS/FAIL data quality report.
4. `04_clean_matches.py` — Harmonize club names across all 4 sources, standardize dates to UTC/ISO, handle postponed fixtures, and log every transformation.
5. `05_build_match_table.py` — Perform 1-to-1 merges across all 4 sources and export `data/processed/matches_clean.parquet` (plus `championship_priors.parquet`).

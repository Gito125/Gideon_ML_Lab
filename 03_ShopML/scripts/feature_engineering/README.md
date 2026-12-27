# Feature Engineering (`scripts/feature_engineering/`)

- `01_item_content_features.py`: Product catalog TF-IDF + L2-normalized `TruncatedSVD` text representations and strictly cutoff-bounded item popularity, recency velocity, repeat rate, and price tier features.
- `02_user_behavioral_features.py`: Strictly historical Shopper RFM (`Recency`, `Frequency`, `Monetary`), price affinity, Shannon category entropy, repeat propensity, and recency-weighted SVD user preference vectors.
- `03_build_features.py`: Builds Train-cutoff feature tables, runs a 5-point automated temporal zero-leakage audit, and saves `feature_bundle_phase{1|2}.joblib`.

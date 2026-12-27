# Model Families & Locked Test Showdown (`scripts/models/`)

1. `popularity/train.py`: Trains `Global Popularity`, `Time-Decayed Trending`, `Price & Category Segment Popularity`, and `Basket & Session Co-Purchase` (`--reset-leaderboard` resets only the active `SHOP_PHASE`).
2. `content_based/train.py`: Trains `TF-IDF Cosine Item-kNN` and `SVD & Metadata User-Profile` content recommenders capable of scoring zero-history cold catalog items.
3. `collaborative_filtering/train.py`: Trains `BM25 Item-Item CF`, `Cosine User-User CF`, `TruncatedSVD Latent CF`, `Implicit ALS`, and `Implicit BPR`.
4. `hybrid/train.py`: Trains `Convex Score & Rank Fusion` and `Two-Stage XGBoost Hybrid LTR` (fit out-of-time on `Train_Base -> Train_LTR` to prevent memorization and validation leakage). Passing `--evaluate-test` executes the **Locked Test Finalist Showdown** (`Best Pure` vs. `Best Hybrid`) and `20% to 100%` Interaction-Volume Learning Curve.

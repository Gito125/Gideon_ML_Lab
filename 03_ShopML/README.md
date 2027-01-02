# 03: ShopML (E-Commerce Product Discovery & Two-Stage Hybrid Ranking Benchmark)

## Problem, Research Question & Test Finding

- **Problem:** Real e-commerce catalogues are `98.4%` to `99.999%` sparse and suffer from constant new-item churn, causing popularity baselines to repeat bestsellers while pure collaborative filtering ignores zero-history cold products.
- **Research Question:** *Does a two-stage hybrid recommender (multi-source Stage-1 retrieval with reserved content slots + out-of-time Stage-2 `XGBRanker`) outperform popularity, pure content, and pure collaborative models on strict new-item discovery (`NDCG@10`) and catalog coverage across contrasting retail sparsity regimes?*
- **Test Finding (Locked Temporal Test Splits):** **Confirmed across all 3 marketplaces.** `Two-Stage XGBoost Hybrid LTR` beats both global popularity and the best pure baseline on Online Retail (`0.1202` vs. `0.0385` Pop / `0.0761` User-User CF, `20.8%` Cov@10), Beauty (`0.0342` vs. `0.0007` Pop / `0.0083` Trending, `23.9%` Cov@10), and Appliances (`0.0439` vs. `0.0107` Pop / `0.0289` ALS, `29.2%` Cov@10).

## 1. Project overview

`03_ShopML` is an educational e-commerce recommendation and learning-to-rank benchmark studying new-item discovery, repeat-purchase behavior, catalog cold start, popularity bias, counterfactual shopping-cart re-ranking, and two-stage hybrid retrieval across three contrasting real-world online retail regimes:

| Phase | E-Commerce Regime & Public Source | Raw Scale | Matrix Sparsity | Signals Available | Primary ML Question |
|---|---|---:|---:|---|---|
| **Phase 1** | Multi-Item Basket & Repeat Retail (`UCI Online Retail II`, `UCI ID 502`, `CC BY 4.0`) | `1,067,371` invoice line items (`~5.9k` shoppers, `~5.1k` products) | `~98.42%` (moderate, dense repeat baskets) | Implicit purchase quantities, `InvoiceNo` baskets, unit prices, product descriptions, exact timestamps | How well do collaborative filtering, basket co-occurrence, and two-stage `XGBoost` hybrid re-ranking predict future product discovery vs. repeat replenishment? |
| **Phase 2** | High-Sparsity Marketplace Discovery (`UCSD Amazon Reviews 2023 All_Beauty + Catalog Metadata`) | `701,528` timestamped interactions + `112,590` catalog products | `~99.999%` (ultra-sparse marketplace) | Explicit `1-5` star ratings, verified-purchase flags, timestamps, product titles, brands, categories, prices, attributes | Under extreme marketplace sparsity and cold-start churn, how much do TF-IDF/SVD content representations and two-stage hybrid re-ranking rescue long-tail discovery and catalog coverage? |
| **Phase 3** *(default)* | Modern 5-Year High-Volume Marketplace (`UCSD Amazon Reviews 2023 Appliances`, `2019-2023`) | `1,341,915` in-window reviews (`2019-2023`, from `~2.13M` raw) + `94,327` appliance products | `~99.9988%` (ultra-sparse 5-year catalog) | Explicit `1-5` star ratings, verified-purchase flags, timestamps, brand, manufacturer, model/part specs, prices | At 2x to 3x volume over a clean modern 5-year window (`2019-2023`), how well do hybrid retrieval and structured product metadata scale with recent catalog turnover? |

> **Locked Test Headline (`Two-Stage XGBoost Hybrid LTR` across all 3 phases):** Phase 1 Online Retail `Discovery NDCG@10 = 0.1202` (`20.8%` Cov@10, vs. `0.0385` Popularity and `0.0761` Best Pure); Phase 2 Beauty `0.0342` (`23.9%` Cov@10, vs. `0.0007` Popularity and `0.0083` Best Pure); Phase 3 Appliances `0.0439` (`29.2%` Cov@10, vs. `0.0107` Popularity and `0.0289` Best Pure).

> **Important scope notice:** This repository is for educational offline ranking research only. Offline Top-K metrics (`NDCG@10`, `Recall@10`, `Catalog Coverage@10`) measure alignment with historical shopper interactions and do not substitute for randomized online A/B testing or guarantee live conversion lift.

---

## 2. Environment setup & quickstart

Requires `uv` and **Python `3.15`**:

```bash
cd 03_ShopML

# 1. Create Python 3.15 virtual environment and install dependencies
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Verify pipeline execution plan (--dry-run modifies zero files)
SHOP_PHASE=1 .venv/bin/python scripts/run_pipeline.py --dry-run
SHOP_PHASE=2 .venv/bin/python scripts/run_pipeline.py --dry-run
SHOP_PHASE=3 .venv/bin/python scripts/run_pipeline.py --dry-run

# 3. Run Phase 1 (Online Retail II), Phase 2 (Beauty), and Phase 3 (Appliances)
SHOP_PHASE=1 .venv/bin/python scripts/run_pipeline.py
SHOP_PHASE=2 .venv/bin/python scripts/run_pipeline.py
SHOP_PHASE=3 .venv/bin/python scripts/run_pipeline.py
```

Switching between **Phase 1** (`1.07M` UCI Online Retail II baskets), **Phase 2** (`701k` UCSD Amazon 2023 `All_Beauty`), and **Phase 3** (`2.13M` UCSD Amazon 2023 `Appliances`, `2019-2023` 5-year window) is controlled in one place at line 29 of `scripts/config.py` (`ACTIVE_PHASE = os.getenv("SHOP_PHASE", "3")`), or by prefixing any command with `SHOP_PHASE=1`, `SHOP_PHASE=2`, or `SHOP_PHASE=3`. Every processed Parquet dataset, `.joblib` model bundle, log file, generated report, and visualization directory (`visualizations/phase1/`, `visualizations/phase2/`, `visualizations/phase3/`, `visualizations/cross_phase/`) is phase-scoped so phases never overwrite one another.

---

## 3. End-to-end pipeline commands

### A. Data download, hygiene validation & canonical table construction (`scripts/data_processing/`)

```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_interactions.py \
  && uv run python scripts/data_processing/05_build_interaction_tables.py
```

### B. Feature engineering, 5-point temporal zero-leakage audit & EDA figures (`Charts 01-07`)

```bash
uv run python scripts/feature_engineering/03_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_catalog_and_features.py
```

### C. Model training (4 popularity/basket baselines, 2 content models, 5 CF models, 2 hybrids) & Validation leaderboard (`Charts 08-10`)

```bash
uv run python scripts/models/popularity/train.py --reset-leaderboard \
  && uv run python scripts/models/content_based/train.py \
  && uv run python scripts/models/collaborative_filtering/train.py \
  && uv run python scripts/models/hybrid/train.py \
  && uv run python scripts/visualization/03_plot_model_comparison.py
```

### D. Locked Test finalist showdown (`Best Pure` vs. `Best Hybrid`) & `20% to 100%` Learning Curve (`Charts 11-12`)

```bash
uv run python scripts/models/hybrid/train.py --evaluate-test \
  && uv run python scripts/visualization/04_plot_test_and_learning_curve.py
```

### E. Practical product recommender, live cart "What-If" simulator, cold-start & bias audit, and Shopper Report Card (`Charts 13-16`)

```bash
uv run python scripts/recommender/recommend_products.py \
  && uv run python scripts/recommender/cart_what_if_simulator.py \
  && uv run python scripts/recommender/cold_start_and_bias_audit.py \
  && uv run python scripts/visualization/05_plot_cold_start_and_bias.py \
  && uv run python scripts/visualization/06_plot_shopper_report_card.py
```

### F. Cross-phase regime benchmark (`Phase 1` vs. `Phase 2`, `Charts 17-18`)

Run anytime (especially after completing both Phase 1 and Phase 2) to generate `visualizations/cross_phase/17..18_*.png` and `reports/generated/cross_phase_comparison_report.md`:

```bash
uv run python scripts/visualization/07_plot_phase_comparison.py
```

### G. Entire pipeline in one go

From inside `03_ShopML/`, run the complete active phase from raw HTTPS download through 13-model training, locked Test evaluation, live-cart simulations, cold-start and popularity-bias audits, and cross-phase comparison in one continuous chain:

```bash
uv run python scripts/data_processing/01_download_data.py \
  && uv run python scripts/data_processing/02_load_data.py \
  && uv run python scripts/data_processing/03_validate_data.py \
  && uv run python scripts/data_processing/04_clean_interactions.py \
  && uv run python scripts/data_processing/05_build_interaction_tables.py \
  && uv run python scripts/feature_engineering/03_build_features.py \
  && uv run python scripts/visualization/01_plot_eda.py \
  && uv run python scripts/visualization/02_plot_catalog_and_features.py \
  && uv run python scripts/models/popularity/train.py --reset-leaderboard \
  && uv run python scripts/models/content_based/train.py \
  && uv run python scripts/models/collaborative_filtering/train.py \
  && uv run python scripts/models/hybrid/train.py \
  && uv run python scripts/visualization/03_plot_model_comparison.py \
  && uv run python scripts/models/hybrid/train.py --evaluate-test \
  && uv run python scripts/visualization/04_plot_test_and_learning_curve.py \
  && uv run python scripts/recommender/recommend_products.py \
  && uv run python scripts/recommender/cart_what_if_simulator.py \
  && uv run python scripts/recommender/cold_start_and_bias_audit.py \
  && uv run python scripts/visualization/05_plot_cold_start_and_bias.py \
  && uv run python scripts/visualization/06_plot_shopper_report_card.py \
  && uv run python scripts/visualization/07_plot_phase_comparison.py
```

*(Prefix the chain with `SHOP_PHASE=2` for Amazon 2023 `All_Beauty`, or `SHOP_PHASE=3` for the 5-year `2019-2023` Amazon 2023 `Appliances` pipeline.)*

---

## 4. Practical CLI recommendation & cart counterfactual use cases (zero retraining)

Once `champion_phase{1|2}.joblib` is saved in `models/`, you can query personalized slates, onboard brand-new cold-start shoppers, inspect complementary product recommendations, score external batch CSVs, or simulate live shopping-cart shifts without retraining:

```bash
# 1. Score an existing Phase 1 shopper with Top-10 new-item discovery picks and plain-English drivers:
uv run python scripts/recommender/recommend_products.py --user-id CUST-12375 --top-k 10

# 2. Onboard a brand-new cold-start shopper using free-text preferences and a budget ceiling (Phase 1 or Phase 2):
uv run python scripts/recommender/recommend_products.py \
  --cold-query "ceramic tea mug vintage gift" --max-price 8.0 --top-k 5

SHOP_PHASE=2 uv run python scripts/recommender/recommend_products.py \
  --cold-query "hydrating vitamin c facial serum fragrance free" --max-price 30.0 --top-k 5

# 3. Query complementary & similar items for a specific product SKU ("Frequently Bought Together"):
uv run python scripts/recommender/recommend_products.py --similar-to-item 85099B --top-k 5

# 4. Score an external batch CSV (columns: user_id or cold_query,max_price):
uv run python scripts/recommender/recommend_products.py \
  --input-csv path/to/shopper_queries.csv \
  --output-csv reports/generated/scored_shopper_slates.csv

# 5. Simulate counterfactual live shopping-cart edits on any shopper and render their visual report card:
uv run python scripts/recommender/cart_what_if_simulator.py --user-id CUST-12375 \
  && uv run python scripts/visualization/06_plot_shopper_report_card.py
```

---

## 5. Methodological principles & architecture standards

- **Strict temporal ordering (zero future leakage):** Interactions are split chronologically by global timestamp quantiles (`70% Train`, `15% Validation`, `15% Locked Test`). User RFM profiles, item velocities, price quartiles, and collaborative matrices use only timestamps at or before the active cutoff, verified automatically by a 5-point zero-leakage audit in `03_build_features.py`.
- **Out-of-time Two-Stage Hybrid Learning-to-Rank:** `TwoStageXGBoostHybridRecommender` splits `Train` chronologically into `Train_Base (82%)` and `Train_LTR (18%)` to fit `XGBRanker` (`objective="rank:ndcg"`) on genuinely out-of-time Stage-1 candidate pools before refitting Stage-1 retrievers on `100%` of `Train`, preventing in-sample memorization bias and preserving `Validation` strictly for model selection.
- **Discovery vs. repeat transparency:** Primary leaderboards optimize **New-Item Discovery `NDCG@10`** (masking items already in a shopper's historical profile) while tracking **Repeat-Inclusive `NDCG@10`** alongside to quantify repeat replenishment vs. catalog discovery.
- **Honest cold-start & popularity-bias auditing:** `04_clean_interactions.py` and `05_build_interaction_tables.py` preserve `1-2` event light/singleton shoppers in `cold_start_interactions_phase{1|2}.parquet` and include zero-history cold catalog items in `items_clean_phase{1|2}.parquet` so `cold_start_and_bias_audit.py` measures performance across `0-Prior`, `1-Seed Holdout`, `Light`, `Warm`, and `Heavy` shoppers as well as `Zero-History Cold`, `Long-Tail`, `Mid-Tail`, and `Head` products.
- **Shared editorial visual standard:** Figures in `scripts/visualization/` use `viz_style.py` (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray) with plain-English domain labels and zero em dashes, decorative emojis, Unicode directional arrows, or raw `snake_case` variable names.

---

## 6. Directory guide

- `data/raw/`: cached UCI / UCSD archives and SHA-256 `provenance_manifest_phase{1|2}.json`.
- `data/processed/`: canonical `users_clean`, `items_clean`, `interactions_clean`, `cold_start_interactions`, `item_features`, `user_features`, and `feature_bundle_phase{1|2}.joblib`.
- `scripts/config.py`: single source of truth for `SHOP_PHASE`, URLs, cutoffs, `K_VALUES`, and phase-scoped paths.
- `scripts/utils/`: `logging_setup.py` and `Rich` CLI helpers in `terminal_ui.py`.
- `scripts/data_processing/`: `01_download_data.py` through `05_build_interaction_tables.py`.
- `scripts/evaluation/`: `splits.py`, `metrics.py`, and `beyond_accuracy.py`.
- `scripts/feature_engineering/`: `01_item_content_features.py`, `02_user_behavioral_features.py`, and `03_build_features.py`.
- `scripts/models/`: `common.py` plus `popularity/`, `content_based/`, `collaborative_filtering/`, and `hybrid/` (`--evaluate-test` runs the Locked Test Finalist Showdown and Learning Curve).
- `scripts/recommender/`: `recommend_products.py`, `cart_what_if_simulator.py`, and `cold_start_and_bias_audit.py`.
- `scripts/visualization/`: `viz_style.py` and `01_plot_eda.py` through `07_plot_phase_comparison.py` (Charts `01` through `18`).
- `models/`: phase-scoped `*_phase{1|2}.joblib` bundles including `champion_phase{1|2}.joblib`.
- `visualizations/`: 300-DPI editorial PNGs under `phase1/`, `phase2/`, and `cross_phase/`.
- `reports/generated/`: validation audits, `model_leaderboard_all_phases.csv`, finalist JSON summaries, learning curves, cold-start bias audits, and cart What-If outputs.

---

## 7. How it works in simple terms

- **Why the models differ from Projects 01 and 02:** Projects 01 and 02 solve *classification* (picking 1 label out of 2 or 3 classes). `03_ShopML` solves *ranking* (picking and ordering the best 10 products out of 5,100 to 112,590 products from a mostly empty `Users x Products` interaction grid).
- **The 2 phases (`SHOP_PHASE=1|2`):** Phase 1 (UCI Online Retail II, 1.07M rows) represents a repeat-customer online gift store where shoppers buy multi-item baskets and often re-order favorites. Phase 2 (UCSD Amazon Reviews 2023 `All_Beauty`, 701k reviews + 112k product catalog) represents an ultra-sparse marketplace (`99.999%` empty) with rich product text, brands, and prices where cold-start discovery dominates.
- **Key features:** Product titles, brands, categories, and descriptions are converted into numeric vectors (`TF-IDF` + `SVD`) so similar products sit close together even with zero sales. Shopper histories are summarized strictly before the time cutoff using `RFM` (Recency, Frequency, Monetary/value), price preference, and category diversity.
- **The 4 model families & hyperparameters:**
  - *Popularity & Basket Baselines:* All-time bestsellers, recent trending items (`half_life_days`), price/category segment popularity, and "Frequently Bought Together" co-purchase counts (`shrinkage`).
  - *Content-Based:* Recommends products whose text, brand, and price match a shopper's past items (`TF-IDF Item-kNN`, `SVD User-Profile`), which works even for brand-new zero-history products.
  - *Collaborative Filtering:* Learns purely from "who bought what" using nearest neighbors (`BM25 Item-kNN`, `User-User CF`, tuned via `top_neighbors`) and Matrix Factorization (`TruncatedSVD`, `Implicit ALS`, `Implicit BPR`, tuned via latent `factors` and `regularization`).
  - *Two-Stage `XGBoost` Hybrid LTR (Champion):* Stage 1 uses fast base models to shortlist 100 candidate products per shopper (reserving 12 seats for Content picks so cold products enter). Stage 2 uses `XGBRanker` (trained out-of-time on 24 clues like model agreement, 30-day velocity, price match, and cold-item content boost, tuned via `max_depth` and `n_estimators`) to sort the best 10 to the top.
- **How we grade recommenders:** `NDCG@10` rewards putting true future purchases near Rank #1 (not just anywhere in Top 10); `Recall@10` and `HitRate@10` measure how many relevant items and shoppers we hit; `Catalog Coverage@10` and `Exposure Gini` check that the system surfaces diverse products instead of repeating the same 10 bestsellers to everyone.

---

## 8. Honest Limitations & Weak Spots

1. **Low absolute discovery `NDCG@10` under extreme sparsity:** On `99.999%`-sparse marketplaces (`Beauty` `0.0342`, `Appliances` `0.0439`), absolute discovery scores remain modest; relative percentage lifts over near-zero popularity (`0.0007`) must never be presented without absolute scores.
2. **Beauty 4-item challenge calibration fallback:** Under ultra-high sparsity on `Beauty`, validation temperature calibration did not beat uniform log loss (`1.3911` vs. `1.3863`), so the 4-item web challenge scores Beauty rounds by top-1 pick instead of Brier score.
3. **Offline historical alignment only:** Offline Top-K metrics measure past purchase alignment without live session clickstream, price elasticity, inventory state, or randomized online A/B conversion testing.
4. **Generic per-item explanations omitted:** Automated per-item reason strings collapsed to identical boilerplate across top-ranked items, so interactive views expose rank, category, price, and score rather than repetitive explanations.

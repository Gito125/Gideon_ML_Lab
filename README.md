# Gideon ML Lab

**Live interactive dossier:** [gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)

A practical, reproducible machine-learning laboratory spanning five real-world ML projects: **multiclass sports forecasting and Monte Carlo simulation**, **clinical risk screening and fairness auditing**, **e-commerce product discovery and learning-to-rank**, **East African agricultural price forecasting**, and **cassava leaf and root disease image classification**.

The projects compare models on held-out test data, document data provenance and limitations, and provide reproducible pipelines and practical tools. The interactive **You vs Model vs Reality** web dossier brings all five projects together with saved examples and local model-backed simulators.

![Gideon ML Lab Web Interface](assets/readme/00_web_home.png)

---

## Portfolio At A Glance

| Project | ML Paradigm | Multi-Phase Scope | Test Champion | Headline Test Result |
|---|---|---|---|---|
| [`01_EPL_Predictor`](01_EPL_Predictor/README.md) | 3-Class Probabilistic Forecasting + 10,000-Run Season Simulation | `EPL_PHASE=1\|2\|3` (5, 10, and 20 EPL seasons; locked `2025-26` Test) | `Ensemble: Stacking (Time-OOF)` (P3, 20 seasons) | `Log Loss = 1.0256`, `Brier = 0.6171`, `ECE = 0.0394`, Table MAE `6.33 pts` (Bookmakers `1.0153` / `0.6100` / `0.0400`) |
| [`02_HealthML`](02_HealthML/README.md) | Imbalanced Binary Risk Classification + Threshold & Fairness Auditing | `HEALTH_PHASE=1\|2` (70k Clinical Exam vs. 253k CDC Survey) | `Stacking (Logit-OOF)` (P1) / `Optimal Weighted (OOF)` (P2) | `ROC-AUC = 0.8001`, `Brier = 0.1808` (P1) / `ROC-AUC = 0.8383`, `Brier = 0.0764` (P2), `~90%` screening sensitivity |
| [`03_ShopML`](03_ShopML/README.md) | Top-K E-Commerce Ranking + Two-Stage Hybrid Retrieval & LTR | `SHOP_PHASE=1\|2\|3` (1.07M Retail II, 701k Beauty, 1.34M Appliances 2019-2023) | `Two-Stage XGBoost Hybrid LTR` (All 3 Phases) | `Discovery NDCG@10`: `0.1202` (P1, `20.8%` Cov), `0.0342` (P2, `23.9%` Cov), `0.0439` (P3, `29.2%` Cov) |
| [`04_AgriPrices`](04_AgriPrices/README.md) | Multi-Series Agricultural Price Forecasting | `AGRI_PHASE=1\|2` (Uganda; then five East African countries) | Optimal Non-Negative Weighted Ensemble (both phases, selected on validation) | 1-month test MASE: `0.6145` (Uganda) and `1.6537` (East Africa); sMAPE: `12.21%` and `7.99%` |
| [`05_CropDisease`](05_CropDisease/README.md) | Cassava Disease Computer Vision | `CROP_PHASE=1\|2` (leaf disease; then root necrosis severity) | Stacking Balanced Logit-OOF (leaves); MobileViT-S (roots) | Test Macro-F1: `0.6785` (leaves) and `0.6977` (roots) |

---

## Project 01: EPL Predictor (Football Analytics & Season Simulation)

**Read full documentation:** [`01_EPL_Predictor/README.md`](01_EPL_Predictor/README.md)

### How it works (plain-English summary)
- **The task:** Predict honest pre-match probabilities for **Home Win (`H`)**, **Draw (`D`)**, and **Away Win (`A`)** using only information known before kick-off, then feed those probabilities into a **10,000-run Monte Carlo season simulator** and Gamma-Poisson + Dixon-Coles scoreline model to project the final 380-match league table.
- **Data & phases (`EPL_PHASE=1|2|3`):** Combines OpenFootball fixtures and Football-Data match stats (plus Championship priors for newly promoted clubs) across 5-, 10-, and 20-season historical windows while locking `2024-25` (Validation) and `2025-26` (Test) for apples-to-apples benchmarking.
- **Models & key features:** Pre-match Elo ratings, rolling recent form (goals, shots, shots on target), attack/defense strength, and home advantage power 4 baselines, 7 tuned classifiers (`Logistic Regression`, `KNN`, `SVM`, `Decision Tree`, `Random Forest`, `Gradient Boosting`, `XGBoost`), and 3 out-of-fold ensembles.
- **Everyday CLI tools:** Run `predict_fixtures.py` for any head-to-head matchup or matchday slate, and `live_season_updater.py` to refresh ongoing `2026-27` season odds and broadcast graphics with zero retraining.

### Visual highlights

![01 EPL Predictor Locked Test Finalist Showdown](assets/readme/01_epl_test_showdown.png)

![01 EPL Predictor 2025-26 Broadcast Projected Premier League Table](assets/readme/01_epl_prem_table_broadcast.png)

---

## Project 02: HealthML (Cardiovascular Risk Screening & Fairness Benchmark)

**Read full documentation:** [`02_HealthML/README.md`](02_HealthML/README.md)

### How it works (plain-English summary)
- **The task:** Estimate calibrated cardiovascular disease risk (`0` or `1`) on public research cohorts, tune high-sensitivity (`>=90%`) screening cutoffs, audit performance across demographic subgroups, and run counterfactual "What-If" risk-factor trajectories.
- **Data & phases (`HEALTH_PHASE=1|2`):** Contrasts two distinct public cohorts: **Phase 1** (`70,000` clinical exam patients, OpenML ID 45547, ~49.5% positive prevalence) vs. **Phase 2** (`253,680` CDC BRFSS survey records, UCI ID 891, ~10.3% cleaned prevalence) to show how `PR-AUC`, probability calibration, and threshold specificity behave under population-scale class imbalance.
- **Models & key features:** Engineered clinical indices (BMI, pulse pressure, mean arterial pressure, AHA blood pressure stages, cardiometabolic risk counts) feed 3 baselines, 7 tuned classifiers, and 3 out-of-fold calibrated ensembles after deduplication and stratified `heart_disease x sex x age_group` splitting.
- **Everyday CLI tools:** Score custom profiles or batch CSVs with `predict_patient_risk.py`, explore modifiable factor shifts with `what_if_simulator.py`, and run demographic error-rate checks with `subgroup_fairness_audit.py`.

### Visual highlights

![02 HealthML Cross-Phase Locked Test Finalist Showdown](assets/readme/02_health_cross_phase_test.png)

![02 HealthML Clinical Risk and Modifiable Counterfactual Report Card](assets/readme/02_health_clinical_report_card.png)

> **Responsible-use notice:** `02_HealthML` is strictly for educational research. It is **not** a medical device, diagnostic system, treatment recommender, or substitute for a qualified healthcare professional.

---

## Project 03: ShopML (E-Commerce Product Discovery & Two-Stage Hybrid Ranking)

**Read full documentation:** [`03_ShopML/README.md`](03_ShopML/README.md)

### How it works (plain-English summary)
- **The task:** Unlike Projects 01 and 02 (which classify 2 to 3 fixed labels), `03_ShopML` solves **Top-K Ranking**: selecting and ordering the best 10 new products for each shopper out of `5,100` to `112,590` catalog items from a mostly empty interaction grid.
- **Data & phases (`SHOP_PHASE=1|2|3`):** Contrasts three online retail regimes: **Phase 1** (`1.07M` UCI Online Retail II basket transactions, `98.42%` sparsity, strong repeat purchasing), **Phase 2** (`701k` UCSD Amazon Reviews 2023 `All_Beauty` across `112,590` products, `99.999%` sparsity), and **Phase 3** (`1.34M` modern 5-year `2019-2023` interactions from UCSD Amazon Reviews 2023 `Appliances` across `94,327` products, `99.9988%` sparsity, where `Two-Stage XGBoost Hybrid LTR` reaches `0.0439` `NDCG@10` and `29.2%` catalog coverage vs. `0.0289` for `Implicit ALS` and `0.0107` for `Global Popularity`).
- **Models & key features:** Combines product text embeddings (`TF-IDF` + `SVD`), strictly historical shopper `RFM` (Recency, Frequency, Monetary/value), and 4 model families (Popularity/Basket baselines, Content-Based kNN/Profiles, Collaborative Filtering `BM25`/`User-kNN`/`SVD`/`Implicit ALS`/`BPR`, and a **Two-Stage `XGBoost` Hybrid LTR Re-Ranker** trained out-of-time on 24 candidate clues).
- **Everyday CLI tools:** Generate personalized Top-K slates, onboard brand-new cold-start shoppers via free-text queries, query complementary products, or simulate live shopping-cart edits using `recommend_products.py` and `cart_what_if_simulator.py` with zero retraining.

### Visual highlights

![03 ShopML Cross-Phase Locked Test Showdown and Personalization Lift](assets/readme/03_shop_cross_phase_showdown.png)

![03 ShopML Shopper Personalization and Counterfactual Live-Cart Report Card](assets/readme/03_shop_report_card.png)

---

## Project 04: AgriPrices (East African Agricultural Price Forecasting)

**Read full documentation:** [`04_AgriPrices/README.md`](04_AgriPrices/README.md)

- **The task:** Forecast monthly food prices at 1-, 3-, and 6-month horizons from historical market prices and cross-market signals.
- **Data progression:** Phase 1 models 43 Ugandan markets; Phase 2 pools 574 markets across Uganda, Kenya, Tanzania, Rwanda, and Ethiopia. Both use WFP Food Prices data via HDX.
- **Test result:** At the 1-month horizon, the validation-selected ensemble reached MASE `0.6145` in Uganda and `1.6537` across East Africa. At 6 months, the pooled East Africa model improved on its seasonal-naive baseline by `30.8%`; Uganda-only data did not beat that baseline at this horizon.
- **Scope:** Forecasts use price-history and spatial features. They do not include rainfall, satellite vegetation, fuel prices, or exchange rates.

![04 AgriPrices cross-phase test comparison](assets/readme/04_agri_cross_phase_comparison.png)

![04 AgriPrices East Africa market forecast report cards](assets/readme/04_agri_market_forecast_report_card.png)

---

## Project 05: CropDisease (Ugandan Cassava Leaf & Root Disease Diagnostics)

**Read full documentation:** [`05_CropDisease/README.md`](05_CropDisease/README.md)

- **The task:** Classify disease in field photos of cassava leaves and grade necrosis in cassava root cross-sections.
- **Data progression:** Phase 1 covers 21,397 leaf photos across five classes. Phase 2 covers 1,036 root images across four severity grades.
- **Test result:** The leaf stacking model reached Macro-F1 `0.6785`; the root MobileViT-S model reached Macro-F1 `0.6977`. The root dataset is small, with 156 held-out test images.
- **Scope:** The models are limited to the documented East African cassava image datasets and are not agronomic or phytosanitary advice.

![05 CropDisease cassava leaf diagnostic examples and Grad-CAM](assets/readme/05_crop_leaf_gradcam_report_card.png)

![05 CropDisease cassava root diagnostic examples and Grad-CAM](assets/readme/05_crop_root_gradcam_report_card.png)

---

## Shared Engineering & Editorial Standards

The projects share several working principles:

1. **Document data and evaluation:** Project READMEs describe dataset sources, split choices, metrics, and known limits; results are reported from held-out test data.
2. **Prevent leakage:** Time-ordered projects use chronological cutoffs; clinical cohorts remove exact duplicates before stratified splitting; fitted preprocessing and ensemble components stay within their training windows.
3. **Compare against baselines:** Model results are assessed alongside domain baselines and task-specific checks such as calibration, subgroup performance, catalog coverage, forecast intervals, and image robustness.

---

## Interactive Web Interface & Local Live API (`web/` + `api/`)

The static web dossier is deployed at **[gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)** with saved test challenges, pre-computed simulator examples, and interactive documentation charts for all five projects. To run the live models and open the development site from another device on the same network:

```bash
# Run from the repository root; install web dependencies once if needed.
cd web
pnpm install
WEB_PORT=3001 API_PORT=8001 pnpm dev:all
```

The launcher detects the current network address each time it starts and binds both servers for network access. Open the printed **WEB** address on this computer or another device on the same network. If you are already in `web/`, run `WEB_PORT=3001 API_PORT=8001 pnpm dev:all`. Press `Ctrl+C` to stop it; `Ctrl+Z` also triggers cleanup. If either port is occupied, stop the existing server or choose a different pair.

Your operating system firewall must allow connections to those ports.

---

## Quick Start (Independent Project Environments)

Each project maintains its own independent virtual environment via [uv](https://docs.astral.sh/uv/). Use the Python version and setup commands documented in that project's README:

```bash
# Example: set up a project (use the Python version documented in that project's README)
cd 03_ShopML
uv venv
uv pip install -r requirements.txt

# Run any script inside that project's isolated environment:
uv run python scripts/recommender/recommend_products.py --top-k 10
```

## Repository Conventions

- `assets/readme/`: curated, version-controlled showcase visuals embedded in this root README.
- `<project>/data/raw/`: untouched raw downloads and SHA-256 provenance manifests (git-ignored).
- `<project>/data/processed/`: fast compressed `.parquet` tables and feature bundles (git-ignored).
- `<project>/scripts/`: modular Python pipelines (`config.py`, `data_processing/`, `feature_engineering/`, `evaluation/`, `models/`, application CLI layer, and `visualization/`).
- `<project>/models/`, `<project>/visualizations/`, `<project>/reports/generated/`, `<project>/logs/`: phase-scoped generated artefacts (git-ignored).

## Data Ethics & Scope

Only public datasets whose licenses and terms permit educational research are used, with source URLs, download dates, and license notes documented inside each project. None of these projects should be used for real-world clinical diagnosis, financial wagering, or production deployment without independent domain validation.

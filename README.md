# Gideon ML Lab

**Live interactive dossier:** [gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)

A practical, reproducible machine-learning laboratory spanning three distinct real-world ML paradigms: **multiclass sports forecasting and Monte Carlo simulation**, **calibrated binary clinical risk screening and fairness auditing**, and **two-stage e-commerce product discovery and learning-to-rank**.

Every project in this repository is built around the same engineering backbone: automated public HTTPS data provenance with SHA-256 checksums, multi-phase dataset scaling, strict leakage prevention, principled Locked Test finalist showdowns, zero-retraining CLI applications, publication-grade 300-DPI editorial visuals, and an interactive **You vs Model vs Reality** web interface.

![Gideon ML Lab Web Interface](assets/readme/00_web_home.png)

---

## Portfolio At A Glance

| Project | ML Paradigm | Multi-Phase Scope | Crowned Test Champion | Headline Locked Test Result |
|---|---|---|---|---|
| [`01_EPL_Predictor`](01_EPL_Predictor/README.md) | 3-Class Probabilistic Forecasting + 10,000-Run Season Simulation | `EPL_PHASE=1\|2\|3` (5, 10, and 20 EPL seasons; locked `2025-26` Test) | `Ensemble: Stacking (Time-OOF)` (P3, 20 seasons) | `Log Loss = 1.0256`, `Brier = 0.6171`, `ECE = 0.0394`, Table MAE `6.33 pts` (Bookmakers `1.0153` / `0.6100` / `0.0400`) |
| [`02_HealthML`](02_HealthML/README.md) | Imbalanced Binary Risk Classification + Threshold & Fairness Auditing | `HEALTH_PHASE=1\|2` (70k Clinical Exam vs. 253k CDC Survey) | `Stacking (Logit-OOF)` (P1) / `Optimal Weighted (OOF)` (P2) | `ROC-AUC = 0.8001`, `Brier = 0.1808` (P1) / `ROC-AUC = 0.8383`, `Brier = 0.0764` (P2), `~90%` screening sensitivity |
| [`03_ShopML`](03_ShopML/README.md) | Top-K E-Commerce Ranking + Two-Stage Hybrid Retrieval & LTR | `SHOP_PHASE=1\|2\|3` (1.07M Retail II, 701k Beauty, 1.34M Appliances 2019-2023) | `Two-Stage XGBoost Hybrid LTR` (All 3 Phases) | `Discovery NDCG@10`: `0.1202` (P1, `20.8%` Cov), `0.0342` (P2, `23.9%` Cov), `0.0439` (P3, `29.2%` Cov) |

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

## Shared Engineering & Editorial Standards

All three projects follow a unified set of working principles:

1. **Understand and audit data before modelling:** Every pipeline downloads public datasets via direct HTTPS, writes SHA-256 provenance manifests, and exports structured validation reports before cleaning.
2. **Prevent data leakage strictly:** Time-ordered problems (`01_EPL_Predictor`, `03_ShopML`) use strict chronological cutoffs; tabular clinical cohorts (`02_HealthML`) purge exact duplicates before stratified splitting; all feature scalers, embeddings, and out-of-fold ensemble/LTR weights are fit strictly inside training windows.
3. **Compare against honest baselines:** Every leaderboard benchmarks complex models against simple domain baselines (historical priors, bookmaker odds, global popularity) and evaluates beyond-accuracy health checks (calibration `ECE`, subgroup fairness, catalog coverage, and exposure Gini).
4. **Shared publication visual standard:** All 300-DPI figures use the shared editorial palette (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray) with `#E2E8F0` hairline gridlines, plain-English domain axis labels, and clean typography (no em dashes, decorative emojis, Unicode directional arrows, or raw `snake_case` labels).

---

## Interactive Web Interface & Local Live API (`web/` + `api/`)

The static web dossier is deployed at **[gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)** with saved test challenges, pre-computed simulator examples, and interactive documentation charts. To run **live model inference** locally (custom head-to-head matches, live Monte Carlo season runs, live patient risk sliders, and live shopping-cart re-ranking):

```bash
# 1. Start the local FastAPI model server (Python 3.15 + uv, requires trained models in 01/02/03)
cd api
uv sync
uv run uvicorn serve.main:app --host 127.0.0.1 --port 8000

# 2. In a second terminal, start the Next.js web app (Node 20.9+ + pnpm)
cd web
pnpm install
echo "NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" > .env.local
pnpm dev
```

Open `http://localhost:3000`. Without `NEXT_PUBLIC_API_URL` (or if the local API is stopped), the web app automatically falls back to its saved examples.

---

## Quick Start (Independent Project Environments)

Each project maintains its own independent virtual environment via [uv](https://docs.astral.sh/uv/) and `requirements.txt` (Python 3.11+):

```bash
# Example: set up any project (01_EPL_Predictor, 02_HealthML, or 03_ShopML)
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

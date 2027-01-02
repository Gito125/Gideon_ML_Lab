# Gideon ML Lab

**Live interactive dossier:** [gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)

A practical, reproducible machine-learning laboratory spanning five real-world ML problems: **multiclass sports forecasting and Monte Carlo simulation**, **clinical risk screening and subgroup fairness auditing**, **two-stage e-commerce product discovery and learning-to-rank**, **multi-series East African agricultural price forecasting**, and **CPU-deployable cassava leaf and root disease computer vision**.

Each project states its problem and empirical research question up front, verifies raw data provenance with SHA-256 checksums, enforces leak-free splits, benchmarks models on held-out test sets, documents honest weak spots and limitations, and ships both standalone CLI tools and a 3-tab interactive **You vs Model vs Reality** web dossier.

![Gideon ML Lab Web Interface](assets/readme/00_web_home.png)

---

## Portfolio At A Glance

| Project | ML Paradigm | Multi-Phase Scope | Test Champion | Headline Locked Test Result |
|---|---|---|---|---|
| [`01_EPL_Predictor`](01_EPL_Predictor/README.md) | 3-Class Probabilistic Forecasting + 10,000-Run Season Simulation | `EPL_PHASE=1\|2\|3` (5, 10, and 20 EPL seasons; locked `2025-26` Test) | `Ensemble: Stacking (Time-OOF)` (20 seasons) | `Log Loss = 1.0256`, `Brier = 0.6171`, `ECE = 0.0394`, Table MAE `6.33 pts` (Bookmakers `1.0153` / `0.6100`) |
| [`02_HealthML`](02_HealthML/README.md) | Binary Risk Classification + Threshold & Fairness Auditing | `HEALTH_PHASE=1\|2` (70k Clinical Exam vs. 253k CDC Survey) | `Stacking (Logit-OOF)` (P1) / `Optimal Weighted (OOF)` (P2) | `ROC-AUC = 0.8001`, `Brier = 0.1808` (P1) / `ROC-AUC = 0.8383`, `Brier = 0.0764` (P2) at `~90%` sensitivity |
| [`03_ShopML`](03_ShopML/README.md) | Top-K Product Discovery + Two-Stage Hybrid Retrieval & LTR | `SHOP_PHASE=1\|2\|3` (1.07M Retail II, 701k Beauty, 1.34M Appliances) | `Two-Stage XGBoost Hybrid LTR` (All 3 Phases) | `Discovery NDCG@10`: `0.1202` (`20.8%` Cov), `0.0342` (`23.9%` Cov), `0.0439` (`29.2%` Cov) |
| [`04_AgriPrices`](04_AgriPrices/README.md) | Multi-Series Food Price Forecasting + Conformal Intervals | `AGRI_PHASE=1\|2` (43 Ugandan markets; 574 East African markets across 5 countries) | `Optimal Non-Negative Weighted Ensemble` | `h=1m` Test MASE: `0.6145` (`+47.2%` vs SNaive, `12.21%` sMAPE) in Uganda; `1.6537` (`+52.1%`, `7.99%` sMAPE, `82.3%` 80%-cov) across East Africa |
| [`05_CropDisease`](05_CropDisease/README.md) | Field Smartphone Computer Vision + ONNX CPU & Cross-Organ Transfer | `CROP_PHASE=1\|2` (21,397 Ugandan cassava leaves; 1,036 pixel-masked roots) | `Stacking Balanced Logit-OOF` (leaves) / `MobileViT-S` (roots) | Test Macro-F1: `0.6785` (`7.15 ms` ONNX) on leaves; `0.6977` (`4.13x` Grad-CAM necrosis focus) on roots; Leaf->Root transfer `0.5878` vs `0.5546` ImageNet |

---

## Project 01: EPL Predictor (Football Analytics & Season Simulation)

**Read full documentation:** [`01_EPL_Predictor/README.md`](01_EPL_Predictor/README.md) | **Web dossier:** [`/football`](https://gideon-ml-lab.vercel.app/football)

- **Research question:** Can a strictly pre-match calibrated ensemble trained on 20 seasons (`7,600` matches, `147` leakage-checked features, excluding bookmaker odds as inputs) approach market calibration and accurately simulate the 380-match league table?
- **Data & phases (`EPL_PHASE=1|2|3`):** OpenFootball fixtures and Football-Data match stats (plus Championship priors for promoted clubs) across 5-, 10-, and 20-season windows with `2024-25` locked for validation and `2025-26` locked for test.
- **Test finding & honest limits:** Time-OOF Stacking beats the prior floor (`1.0256` vs. `1.0820` log loss) and projects the table to `6.33 pts` MAE across `10,000` Dixon-Coles Monte Carlo runs, trailing closing bookmaker odds (`1.0153`) because the pipeline has no live injury, starting-XI, or transfer feeds.
- **CLI tools:** `scripts/run_pipeline.py`, `scripts/simulation/predict_fixtures.py`, and `scripts/simulation/live_season_updater.py`.

![01 EPL Predictor Locked Test Finalist Showdown](assets/readme/01_epl_test_showdown.png)

![01 EPL Predictor 2025-26 Broadcast Projected Premier League Table](assets/readme/01_epl_prem_table_broadcast.png)

---

## Project 02: HealthML (Cardiovascular Risk Screening & Fairness Benchmark)

**Read full documentation:** [`02_HealthML/README.md`](02_HealthML/README.md) | **Web dossier:** [`/health`](https://gideon-ml-lab.vercel.app/health)

- **Research question:** Can calibrated tabular ensembles maintain strong discrimination (`ROC-AUC`, `Brier`, `ECE`) and `~90%` screening sensitivity across both a balanced clinical cohort (`70k`) and an imbalanced population survey (`253k`), and how do error rates shift across sex and age subgroups?
- **Data & phases (`HEALTH_PHASE=1|2`):** Contrasts OpenML 45547 clinical exams (`~49.5%` positive) against CDC BRFSS survey records (`UCI ID 891`, `~10.3%` cleaned positive) after duplicate removal and joint `heart_disease x sex x age_group` stratification.
- **Test finding & honest limits:** Calibrated ensembles hit `0.8001` and `0.8383` test ROC-AUC (`0.0108` and `0.0008` ECE), tying single `XGBoost` on ROC-AUC while exposing lower sensitivity for under-45 adults (`66.2%` clinic, `41.1%` survey) under a single global cutoff and non-additive observational interactions.
- **CLI tools:** `scripts/run_pipeline.py`, `scripts/screening/predict_patient_risk.py`, `what_if_simulator.py`, and `subgroup_fairness_audit.py`.

![02 HealthML Cross-Phase Locked Test Finalist Showdown](assets/readme/02_health_cross_phase_test.png)

![02 HealthML Clinical Risk and Modifiable Counterfactual Report Card](assets/readme/02_health_clinical_report_card.png)

> **Responsible-use notice:** `02_HealthML` is for educational research only and is not medical advice or a clinical diagnostic device.

---

## Project 03: ShopML (E-Commerce Product Discovery & Two-Stage Hybrid Ranking)

**Read full documentation:** [`03_ShopML/README.md`](03_ShopML/README.md) | **Web dossier:** [`/shop`](https://gideon-ml-lab.vercel.app/shop)

- **Research question:** Does a two-stage hybrid recommender (multi-source Stage-1 retrieval with 12 reserved content slots + out-of-time Stage-2 `XGBRanker`) beat popularity, pure content, and pure collaborative models on strict new-item discovery (`NDCG@10`) and catalog coverage across contrasting sparsity regimes?
- **Data & phases (`SHOP_PHASE=1|2|3`):** UCI Online Retail II (`1.07M` invoice lines, `98.42%` sparse), UCSD Amazon `All_Beauty` (`701k` interactions across `112,590` items, `99.999%` sparse), and UCSD Amazon `Appliances` (`1.34M` in-window `2019-2023` events across `94,327` items).
- **Test finding & honest limits:** Two-Stage `XGBoost` Hybrid LTR wins across all three locked temporal test splits (`0.1202`, `0.0342`, `0.0439` `NDCG@10` with `20.8%` to `29.2%` catalog coverage), while documenting modest absolute `NDCG@10` under `99.999%` sparsity and a top-1 scoring fallback on Beauty's 4-item challenge.
- **CLI tools:** `scripts/run_pipeline.py`, `scripts/recommender/recommend_products.py`, `cart_what_if_simulator.py`, and `cold_start_and_bias_audit.py`.

![03 ShopML Cross-Phase Locked Test Showdown and Personalization Lift](assets/readme/03_shop_cross_phase_showdown.png)

![03 ShopML Shopper Personalization and Counterfactual Live-Cart Report Card](assets/readme/03_shop_report_card.png)

---

## Project 04: AgriPrices (East African Agricultural Price Forecasting)

**Read full documentation:** [`04_AgriPrices/README.md`](04_AgriPrices/README.md) | **Web dossier:** [`/prices`](https://gideon-ml-lab.vercel.app/prices)

- **Research question:** Does a global multi-series log-return ensemble outperform per-market statistical and linear forecasters at 1- and 3-month horizons, and does pooling cross-border East African markets improve accuracy over Uganda-only modeling?
- **Data & phases (`AGRI_PHASE=1|2`, `AGRI_HORIZON=1|3|6`):** World Food Programme (WFP) monthly market quotes via HDX (`CC BY-IGO`) covering 43 Ugandan markets (`25,527` clean actual rows) in Phase 1 and 574 markets across Uganda, Kenya, Tanzania, Rwanda, and Ethiopia (`359.5k` raw rows) in Phase 2, predicting horizon log-returns across 11 model families (`20+` candidates) with Split-Conformal 80% and 90% price bands.
- **Test finding & honest limits:** Confirmed at `h=1m` and `h=3m` (`+47.2%` and `+52.1%` over Seasonal Naive). On the exact `5,106`-row Uganda overlap at `h=1m`, the 5-country pooled model ties the Uganda-only model (`0.6178` vs. `0.6145` MASE) while serving all 5 countries and unlocking `+30.8%` gains at `h=6m` where Uganda-only data plateaued (`-2.6%`). Single GBDTs tie the ensemble on point MASE, and the pipeline uses price and spatial features without exogenous rainfall, satellite NDVI, fuel, or FX feeds.
- **CLI tools:** `scripts/run_pipeline.py`, `scripts/forecasting/predict_market_prices.py`, `shock_what_if_simulator.py`, and `horizon_comparison.py`.

![04 AgriPrices cross-phase test comparison](assets/readme/04_agri_cross_phase_comparison.png)

![04 AgriPrices East Africa market forecast report cards](assets/readme/04_agri_market_forecast_report_card.png)

---

## Project 05: CropDisease (Ugandan Cassava Leaf & Root Disease Diagnostics)

**Read full documentation:** [`05_CropDisease/README.md`](05_CropDisease/README.md) | **Web dossier:** [`/crop`](https://gideon-ml-lab.vercel.app/crop)

- **Research question:** Can a calibrated, CPU-deployable deep vision pipeline outperform classical computer vision on real Ugandan smartphone photos of cassava leaves and root cross-sections, and does transferring cassava-leaf weights improve root necrosis diagnosis over generic ImageNet pretraining?
- **Data & phases (`CROP_PHASE=1|2`):** Makerere AI Lab, NaCRRI Uganda, and TARI Tanzania field smartphone datasets (`CC BY 4.0`): `21,397` leaf images across 5 classes in Phase 1 and `1,036` root cross-sections with pixel necrosis masks across 4 severity grades in Phase 2, deduplicated via 64-bit perceptual hashing (`pHash`) and benchmarked across 44-feature Classical CV, 12 frozen probes, and 6 progressive CPU fine-tuned architectures (`MobileNetV3-Large`, `ResNet-34`, `DenseNet-121`, `EfficientNet-B0`, `ConvNeXt-Tiny`, `MobileViT-S`).
- **Test finding & honest limits:** Confirmed. Leaf stacking reaches `0.6785` Macro-F1 (`80.03%` Acc; `7.15 ms/img` FP32 ONNX on `MobileNetV3-Large`, `4.78x` faster than PyTorch) vs. `0.4213` Classical CV. Root `MobileViT-S` reaches `0.6977` Macro-F1 (`29.68 ms/img` ONNX), weakly-supervised Grad-CAM localizes true necrotic tissue at `4.13x` background intensity (`55.0%` Pointing-Game hit rate) with zero pixel-mask training supervision, and transferring `310/312` cassava-leaf tensors to roots beats generic ImageNet (`0.5878` vs. `0.5546` Test F1). Honest limits include leaf focus-blur sensitivity (`r=2.0` drops F1 to `0.1433`), small-sample stacking overfit on `156` test roots (`0.6697` vs. `0.6977`), and INT8 quantization degradation on depthwise/Transformer layers.
- **CLI tools:** `scripts/run_pipeline.py`, `scripts/diagnostics/predict_crop_disease.py`, `export_and_benchmark_onnx.py`, `gradcam_explainability.py`, `field_stress_what_if.py`, and `cross_organ_transfer.py`.

![05 CropDisease cassava leaf diagnostic examples and Grad-CAM](assets/readme/05_crop_leaf_gradcam_report_card.png)

![05 CropDisease cassava root diagnostic examples and Grad-CAM](assets/readme/05_crop_root_gradcam_report_card.png)

> **Responsible-use notice:** `05_CropDisease` is for educational research on East African cassava datasets only and does not constitute agronomic or phytosanitary advice.

---

## Shared Engineering & Editorial Standards

1. **Explicit scientific framing & honest limits:** Every project README and web dossier states the problem, research question, held-out test verdict, and empirical weak spots openly.
2. **Data provenance & strict leakage prevention:** Direct HTTPS downloads write SHA-256 provenance manifests; time-ordered problems use chronological splits; clinical cohorts purge duplicates before stratification; field imagery groups 64-bit `pHash` bursts before splitting.
3. **Standardized one-command pipelines:** Every project (`01` through `05`) ships `scripts/run_pipeline.py` with `--dry-run` plan inspection and Rich terminal progress tables.
4. **Flat-paper Evidence File web design & per-page OpenGraph cards:** Zero raw hex values in components (`tokens.css` only), responsive down to `320px` width, keyboard accessible, offline-capable challenges, and 16 route-specific `1200x630` OpenGraph social preview cards (`pnpm og:generate`).

---

## Interactive Web Interface & Local / LAN Live API (`web/` + `api/`)

The static web dossier is deployed at **[gideon-ml-lab.vercel.app](https://gideon-ml-lab.vercel.app/)** with saved test challenges, pre-computed simulator scenarios, and interactive documentation charts for all five projects.

To run **all five live model workers** locally and open the site on your computer or another device on the same Wi-Fi/LAN:

```bash
# 1. One-time API router setup (individual ML workers run in their own project .venv)
cd api && uv sync && cd ..

# 2. Install web dependencies once and start both FastAPI + Next.js together
cd web
pnpm install
WEB_PORT=3000 API_PORT=8000 pnpm dev:all
```

The launcher detects your active LAN IPv4 address at startup, boots FastAPI on `0.0.0.0:8000`, verifies local and LAN `/health` plus CORS preflight across all 5 isolated project workers, and starts Next.js on `0.0.0.0:3000`. Open the printed **LOCAL** (`http://localhost:3000`) or **LAN** (`http://<LAN_IP>:3000`) address on any device on your network. Press `Ctrl+C` to stop (`Ctrl+Z` also triggers full child cleanup). If port `3000` or `8000` is busy, pick another pair (for example `WEB_PORT=3001 API_PORT=8001 pnpm dev:all`), and ensure your OS firewall allows incoming connections on those ports for LAN devices.

---

## Quick Start (Independent Project Pipelines)

Each project (`01` through `05`) runs in its own pinned [uv](https://docs.astral.sh/uv/) virtual environment (`Python 3.15` for `01`-`04`, `Python 3.12` for `05_CropDisease` due to `onnxruntime` CPU wheels):

```bash
# Example: preview and run any project's full pipeline
cd 04_AgriPrices
uv venv --python 3.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Inspect all queued steps without modifying any files
AGRI_PHASE=1 AGRI_HORIZON=1 .venv/bin/python scripts/run_pipeline.py --dry-run
```

## Repository Conventions

- `assets/readme/`: version-controlled showcase visuals embedded in this README.
- `api/`: FastAPI router (`serve/main.py`), isolated project worker subprocesses (`serve/*_worker.py`), and verified web JSON/WebP exporters (`export/export_*.py`).
- `web/`: Next.js 16 Evidence File app, Vitest scoring suite, `scripts/dev-all.mjs` unified launcher, and `scripts/generate-og-images.mjs` OpenGraph generator.
- `<project>/data/`, `<project>/models/`, `<project>/visualizations/`, `<project>/reports/generated/`, `<project>/logs/`: phase-scoped generated artefacts (git-ignored).

## Data Ethics & Scope

Only public datasets whose licenses permit educational research are used, with source URLs, timestamps, SHA-256 hashes, and attribution documented inside each project. None of these projects should be used for clinical diagnosis, financial wagering, commodity trading, or automated phytosanitary decisions without independent domain validation.

# 03: ShopML

## 1. Project overview

ShopML is an educational e-commerce recommendation project. Its purpose is to explore how a system can recommend products that may be relevant to a user based on product information and, where available, user-item interactions.

A recommendation system is different from ordinary classification: it often ranks a set of candidate items rather than predicting one fixed label.

## 2. Recommendation approaches to explore

### Popularity baseline
Recommend generally popular or highly interacted-with items. This gives us a simple baseline.

### Content-based recommendation
Use product attributes such as category, description, brand, and price range to find items similar to products a user has liked or interacted with.

### Collaborative filtering
Use patterns across user-item interactions. For example, users with similar interaction histories may be interested in overlapping products.

### Hybrid recommendation
Combine content and collaborative signals. This can help when one approach has limitations, but it adds complexity and must be evaluated.

## 3. Data requirements

A useful dataset may contain:
- Product identifiers and metadata.
- User or session identifiers, preferably anonymised.
- Interactions such as views, clicks, ratings, carts, or purchases.
- Timestamps, if temporal evaluation is possible.

Document the source, licence, collection period, schema, and limitations. Do not use real customer data unless access and processing are explicitly authorised. Do not commit credentials or personal information.

## 4. Cold-start challenges

- **New user:** little or no interaction history. Use onboarding preferences, popular items, or contextual defaults where appropriate.
- **New product:** no interaction history. Use product metadata and content-based similarity.
- **Sparse interactions:** many users interact with only a small fraction of the catalogue. Measure sparsity and choose methods accordingly.

## 5. Evaluation

Use a validation design that reflects the intended use. For timestamped interactions, a chronological split is often more realistic than a random split.

Possible ranking metrics:
- Precision@K
- Recall@K
- MAP@K
- NDCG@K
- Coverage and catalogue diversity

Also inspect recommendation quality, popularity bias, and whether the system repeatedly recommends only a narrow group of products. Offline metrics do not guarantee better real-world user experience.

## 6. Directory guide

- `data/raw/`: original permitted datasets.
- `data/processed/`: cleaned interactions and product tables.
- `notebooks/`: EDA and recommendation experiments.
- `scripts/data_processing/`: data loading, cleaning, and interaction preparation.
- `scripts/feature_engineering/`: product and user features.
- `scripts/models/`: popularity, content-based, collaborative, and hybrid approaches.
- `scripts/evaluation/`: ranking metrics and validation.
- `models/`: saved experimental artefacts.
- `visualizations/`: charts and recommendation-analysis plots.
- `reports/`: experiment summaries and limitations.

## 7. First milestones

1. Choose a public dataset with clear usage terms.
2. Inspect users, items, interactions, timestamps, and sparsity.
3. Build a popularity baseline.
4. Implement a simple content-based recommender.
5. Evaluate recommendations with a suitable ranking metric.
6. Explore collaborative filtering.
7. Compare hybrid approaches and cold-start behaviour.

## 8. Architecture and visual standards

When building `03_ShopML`, follow the established workspace conventions from `01_EPL_Predictor` and `02_HealthML`:

- Centralize paths and phase switches in `scripts/config.py` so phase-scoped datasets, `.joblib` models, reports, and charts never overwrite another phase.
- Drive CLI execution through `scripts/utils/terminal_ui.py` and structured file logs in `logs/`.
- Use the shared editorial chart style in `scripts/visualization/viz_style.py` (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray) with clean domain axis labels.
- Avoid em dashes, decorative emojis, Unicode arrow symbols, and literal Markdown backticks across figures, banners, and generated reports.

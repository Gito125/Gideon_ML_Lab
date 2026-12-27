# Practical Zero-Retraining Recommender CLI (`scripts/recommender/`)

- `recommend_products.py`: Score any existing `--user-id`, onboard a brand-new cold-start shopper via `--cold-query` and `--max-price`, query complementary items via `--similar-to-item`, or batch-score `--input-csv`.
- `cart_what_if_simulator.py`: Run counterfactual shopping-cart trajectories (live cart anchor item addition, budget ceiling filter, and replenishment + discovery mix) and export JSON/CSV payloads for the Shopper Report Card.
- `cold_start_and_bias_audit.py`: Audit `NDCG@10`, `Recall@10`, and exposure concentration (`Gini`, `Catalog Coverage`, `Novelty`) across cold/light/warm/heavy shoppers and zero-history/long-tail/head products.

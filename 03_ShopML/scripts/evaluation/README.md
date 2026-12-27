# Evaluation Suite (`scripts/evaluation/`)

- `splits.py`: Chronological timestamp splitting (`70% Train`, `15% Validation`, `15% Locked Test`), out-of-time `Train_Base -> Train_LTR` hybrid split, and leak-free ground-truth builders for New-Item Discovery and Repeat-Inclusive evaluation.
- `metrics.py`: Top-K ranking metrics (`NDCG@K`, `Recall@K`, `Precision@K`, `MAP@K`, `HitRate@K`, `MRR@K` across `K = 5, 10, 20`).
- `beyond_accuracy.py`: Catalog coverage, self-information novelty, popularity exposure Gini, intra-list content diversity, and cold-start user and long-tail item slice audits.

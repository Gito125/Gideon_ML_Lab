# ==============================================================================
# FILE: scripts/evaluation/metrics.py
# PURPOSE: Honest probabilistic & classification metrics + experiment logging
# ==============================================================================
#
# WHY ACCURACY ALONE IS NOT ENOUGH IN FOOTBALL PREDICTION:
#   Predicting "Home Win" every match already gets ~45% accuracy!
#   Because our Level B season simulator uses predicted PROBABILITIES (P(H), P(D),
#   P(A)), our PRIMARY selection metric must reward accurate, well-calibrated
#   probabilities: **Multiclass Log Loss** (and **Multiclass Brier Score**).
#
# ==============================================================================
# STEP 1 — CORE METRICS FUNCTION (`evaluate_predictions(y_true, y_proba, class_names)`)
# ==============================================================================
# - Verify `y_proba` has shape `(n_samples, 3)`, all values in [0, 1], and rows
#   sum to 1.0 (within 1e-6 tolerance).
# - Derive hard predictions `y_pred = np.argmax(y_proba, axis=1)`.
# - Compute and return a dictionary containing:
#     1. `log_loss`         (PRIMARY — lower is better; sklearn.metrics.log_loss)
#     2. `brier_score`      (lower is better; mean squared error across all 3
#                            one-hot class probabilities: mean(sum((p - y_onehot)^2)))
#     3. `accuracy`         (overall % correct)
#     4. `macro_f1`         (treats H, D, A equally — catches models that ignore Draws!)
#     5. `weighted_f1`
#     6. `roc_auc_ovr`      (multiclass ROC-AUC, one-vs-rest, macro average)
#     7. Per-class precision, recall, F1 for H, D, and A
#     8. Confusion matrix (raw counts + row-normalized percentages)
#     9. Predicted class distribution vs. actual class distribution
#        (Check: does your model predict 0 Draws? Huge red flag in football!)
#
# ==============================================================================
# STEP 2 — BOOKMAKER IMPLIED PROBABILITIES BENCHMARK (`odds_to_implied_probs`)
# ==============================================================================
# - Bookmaker odds (`odds_avg_h`, `odds_avg_d`, `odds_avg_a`) represent a strong
#   real-world upper-bound reference (NOT necessarily a feature in your pure model).
# - Convert decimal odds to normalized implied probabilities (removing overround):
#     raw_p = 1.0 / odds
#     implied_p = raw_p / (raw_p_h + raw_p_d + raw_p_a)
# - Compute log_loss and brier_score of `implied_p` on Val (2024-25) and Test
#   (2025-26) so you know the realistic "ceiling" of predictability in EPL!
#   (Typical EPL market log loss is ~0.95–1.00; naive majority baseline is ~1.06–1.10.)
#
# ==============================================================================
# STEP 3 — APPEND TO CENTRAL EXPERIMENT LEDGER (`record_experiment`)
# ==============================================================================
# - Append every model run to `reports/generated/experiment_leaderboard.csv` (or .jsonl):
#     timestamp, model_name, split ("val" or "test"), feature_set_version,
#     hyperparameters_json, log_loss, brier_score, accuracy, macro_f1, roc_auc_ovr,
#     draw_recall, notes
# - Log every recorded run cleanly via `log_experiment_metrics()`.

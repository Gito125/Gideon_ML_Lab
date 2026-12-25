# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Diversity-Regularized OOF Ensembles, Logit Stacking & Final Test
# ==============================================================================

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import LOGS_DIR, MODELS_DIR, RANDOM_SEED
from scripts.evaluation.calibration import (
    apply_temperature_scaling,
    compute_ece,
    fit_temperature_scaling,
)
from scripts.evaluation.metrics import (
    evaluate_predictions,
    odds_to_implied_probs,
    record_experiment,
    validate_probabilities,
)
from scripts.evaluation.splits import WarmExpandingSplit, get_phase1_splits
from scripts.models.common import save_model_artifact, save_val_predictions
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

# Backwards-compat shim in case svm_phase1.joblib was pickled when WarmExpandingSplit lived in __main__
if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "WarmExpandingSplit"):
    setattr(sys.modules["__main__"], "WarmExpandingSplit", WarmExpandingSplit)

CANDIDATE_SLUGS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "xgboost": "XGBoost",
    "gradient_boosting": "Gradient Boosting",
    "knn": "KNN",
    "random_forest": "Random Forest",
    "svm": "SVM",
}
OOF_PRUNE_THRESHOLD = 1.000  # Drop base models with Train-OOF log loss >= 1.000 so weak models don't drag down blends
WEIGHT_DIVERSITY_PENALTY = 0.015  # Gentle L2 shrinkage toward uniform weights to prevent [1, 0, 0, ...] corner collapse
FloatArray = npt.NDArray[np.float64]


def _load_available_models(logger) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for slug, display_name in CANDIDATE_SLUGS.items():
        pred_path = MODELS_DIR / f"val_preds_{slug}.csv"
        model_path = MODELS_DIR / f"{slug}_phase1.joblib"
        if pred_path.exists() and model_path.exists():
            pred_df = pd.read_csv(pred_path)
            proba = pred_df.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64)
            artifact: dict[str, Any] = joblib.load(model_path)
            loaded[slug] = {"name": display_name, "proba": proba, "artifact": artifact}
            logger.info("Loaded candidate model '%s' from %s", slug, model_path)
    return loaded


def _blend_probas(weights: FloatArray, proba_list: list[FloatArray]) -> FloatArray:
    weighted = np.stack([float(w) * p for w, p in zip(weights, proba_list)], axis=0)
    return validate_probabilities(np.sum(weighted, axis=0))


def _centered_log_probs(proba_list: list[FloatArray]) -> FloatArray:
    """Transform probabilities into centered log-odds meta-features for stable linear stacking."""
    blocks: list[FloatArray] = []
    for p in proba_list:
        lp = np.log(np.clip(p, 1e-6, 1.0))
        lp = lp - lp.mean(axis=1, keepdims=True)
        blocks.append(lp)
    return np.hstack(blocks)


def _fit_simplex_weights(
    proba_list: list[FloatArray],
    y_true: npt.NDArray[np.int_],
    diversity_penalty: float = WEIGHT_DIVERSITY_PENALTY,
) -> FloatArray:
    k = len(proba_list)
    uniform = np.ones(k, dtype=np.float64) / k

    def _obj(weights: FloatArray) -> float:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        blend = _blend_probas(w, proba_list)
        nll = float(log_loss(y_true, blend, labels=[0, 1, 2]))
        reg = float(diversity_penalty * np.sum((w - uniform) ** 2))
        return nll + reg

    res: Any = minimize(
        _obj,
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    return np.asarray(w / np.sum(w), dtype=np.float64)


def _compute_warm_oof_predictions(
    X_train: pd.DataFrame,
    y_train: npt.NDArray[np.int_],
    loaded: dict[str, dict[str, Any]],
    slugs: list[str],
    logger,
) -> tuple[dict[str, FloatArray], npt.NDArray[np.int_]]:
    """Compute 3-chunk chronological OOF predictions inside Train starting after 380 warm-up matches."""
    n = len(X_train)
    warm = 380
    n_chunks = 3
    step = (n - warm) // n_chunks

    per_model_oof: dict[str, list[FloatArray]] = {s: [] for s in slugs}
    oof_targets: list[npt.NDArray[np.int_]] = []

    for i in range(n_chunks):
        tr_end = warm + i * step
        va_end = n if i == n_chunks - 1 else tr_end + step
        X_tr = pd.DataFrame(X_train.iloc[:tr_end])
        y_tr = y_train[:tr_end]
        X_va = pd.DataFrame(X_train.iloc[tr_end:va_end])
        oof_targets.append(y_train[tr_end:va_end])

        for slug in slugs:
            art = loaded[slug]["artifact"]
            cols: list[str] = art["features"]
            est: Any = clone(art["pipeline"])
            est.fit(X_tr.loc[:, cols], y_tr)
            preds = np.asarray(est.predict_proba(X_va.loc[:, cols]), dtype=np.float64)
            per_model_oof[slug].append(preds)

    oof_by_slug = {s: np.vstack(per_model_oof[s]) for s in slugs}
    y_oof = np.concatenate(oof_targets)
    logger.info("Computed 3-chunk chronological Train OOF predictions (n=%d) across %s", len(y_oof), slugs)
    return oof_by_slug, y_oof


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 1 Ensembles and optional final Test (2025-26) evaluation")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="UNLOCK final one-time Test (2025-26) evaluation using the true Validation winner",
    )
    args = parser.parse_args()

    started = time.monotonic()
    logger = get_file_logger("train_ensemble", "train_ensemble")
    print_banner(
        "ensemble/train.py — Pruned & Diversity-Regularized OOF Ensembles",
        ["[cyan]Auto-prunes weak OOF models -> Fits smooth OOF weights & centered-logit stacking[/cyan]"],
        border_style="bright_magenta",
    )

    loaded = _load_available_models(logger)
    if len(loaded) < 2:
        console.print(
            "\n[bold red]✖ Need at least 2 trained base models in models/ before running ensemble/train.py.[/bold red]\n"
        )
        return

    split = get_phase1_splits(allow_test=args.evaluate_test, logger=logger)
    y_train = split.y_train.to_numpy(dtype=int)
    y_val = split.y_val.to_numpy(dtype=int)
    all_slugs = list(loaded.keys())

    # 1. Compute strictly chronological Train OOF predictions & prune underperforming base models
    oof_by_slug, y_oof = _compute_warm_oof_predictions(split.X_train, y_train, loaded, all_slugs, logger)
    oof_scores = {s: float(log_loss(y_oof, validate_probabilities(oof_by_slug[s]), labels=[0, 1, 2])) for s in all_slugs}
    logger.info("Base model Train-OOF log_loss: %s", {s: round(v, 4) for s, v in oof_scores.items()})

    kept_slugs = [s for s in all_slugs if oof_scores[s] < OOF_PRUNE_THRESHOLD]
    if len(kept_slugs) < 2:
        kept_slugs = sorted(all_slugs, key=lambda s: oof_scores[s])[:max(2, min(4, len(all_slugs)))]
    pruned = [s for s in all_slugs if s not in kept_slugs]
    if pruned:
        console.print(f"[dim yellow]ℹ Pruned weak OOF base models (>={OOF_PRUNE_THRESHOLD:.3f}): {pruned}[/dim yellow]")

    oof_proba_list: list[FloatArray] = [oof_by_slug[s] for s in kept_slugs]
    val_proba_list: list[FloatArray] = [loaded[s]["proba"] for s in kept_slugs]

    summary_rows: list[tuple[str, dict[str, Any], float]] = []
    candidates_val: dict[str, dict[str, Any]] = {}
    for s in all_slugs:
        m_s = evaluate_predictions(y_val, loaded[s]["proba"])
        candidates_val[loaded[s]["name"]] = {"kind": "single", "slug": s, "val_proba": loaded[s]["proba"], "val_ll": m_s["log_loss"]}

    # Ensemble A: Pruned Equal-Weight Soft Voting
    eq_weights = np.ones(len(kept_slugs), dtype=np.float64) / len(kept_slugs)
    p_eq = _blend_probas(eq_weights, val_proba_list)
    m_eq = evaluate_predictions(y_val, p_eq)
    e_eq = float(compute_ece(y_val, p_eq)["macro_ece"])
    save_val_predictions("ensemble_soft_vote_equal", split.meta_val, y_val, p_eq)
    record_experiment("Ensemble: Soft-Vote (Equal)", "val", m_eq, {"models": kept_slugs}, ece=e_eq, logger=logger)
    summary_rows.append(("Soft-Vote (Equal)", m_eq, e_eq))
    candidates_val["Ensemble: Soft-Vote (Equal)"] = {"kind": "blend", "slugs": kept_slugs, "weights": eq_weights, "val_proba": p_eq, "val_ll": m_eq["log_loss"]}

    # Ensemble B: Diversity-Regularized OOF-Weighted Soft Voting
    oof_weights = _fit_simplex_weights(oof_proba_list, y_oof)
    p_wt = _blend_probas(oof_weights, val_proba_list)
    m_wt = evaluate_predictions(y_val, p_wt)
    e_wt = float(compute_ece(y_val, p_wt)["macro_ece"])
    weight_dict = {s: round(float(w), 3) for s, w in zip(kept_slugs, oof_weights)}
    save_model_artifact("ensemble_soft_vote_weighted", {"weights": oof_weights, "base_slugs": kept_slugs})
    save_val_predictions("ensemble_soft_vote_weighted", split.meta_val, y_val, p_wt)
    record_experiment("Ensemble: Soft-Vote (OOF-Weighted)", "val", m_wt, weight_dict, ece=e_wt, logger=logger)
    summary_rows.append(("Soft-Vote (OOF-Weighted)", m_wt, e_wt))
    candidates_val["Ensemble: Soft-Vote (OOF-Weighted)"] = {"kind": "blend", "slugs": kept_slugs, "weights": oof_weights, "val_proba": p_wt, "val_ll": m_wt["log_loss"]}

    # Ensemble C: Centered-Logit Time-OOF Stacking (strong L2 alpha=80.0 prevents collinear meta-overfit)
    X_meta_train = _centered_log_probs(oof_proba_list)
    X_meta_val = _centered_log_probs(val_proba_list)
    meta_clf = LogisticRegression(alpha=80.0, max_iter=1000, random_state=RANDOM_SEED)
    meta_clf.fit(X_meta_train, y_oof)
    p_stack = validate_probabilities(np.asarray(meta_clf.predict_proba(X_meta_val), dtype=np.float64))
    m_stack = evaluate_predictions(y_val, p_stack)
    e_stack = float(compute_ece(y_val, p_stack)["macro_ece"])
    save_model_artifact("ensemble_stacking", {"meta_clf": meta_clf, "base_slugs": kept_slugs})
    save_val_predictions("ensemble_stacking", split.meta_val, y_val, p_stack)
    record_experiment("Ensemble: Stacking (Time-OOF)", "val", m_stack, {"models": kept_slugs, "meta_alpha": 80.0}, ece=e_stack, logger=logger)
    summary_rows.append(("Stacking (Time-OOF)", m_stack, e_stack))
    candidates_val["Ensemble: Stacking (Time-OOF)"] = {"kind": "stack", "slugs": kept_slugs, "meta_clf": meta_clf, "val_proba": p_stack, "val_ll": m_stack["log_loss"]}

    table = make_table(
        f"Out-of-Sample Ensemble Comparison on Validation 2024-25 ({time.monotonic() - started:.2f}s)",
        [
            ("Ensemble", "left", "bold"),
            ("Log Loss ↓", "right", "bold cyan"),
            ("Brier ↓", "right", "cyan"),
            ("Accuracy ↑", "right", "white"),
            ("Macro F1 ↑", "right", "white"),
            ("ROC-AUC ↑", "right", "green"),
            ("ECE ↓", "right", "yellow"),
        ],
    )
    for name, m, ece in summary_rows:
        table.add_row(
            name,
            f"{m['log_loss']:.4f}",
            f"{m['brier_score']:.4f}",
            f"{m['accuracy'] * 100:.1f}%",
            f"{m['macro_f1']:.4f}",
            f"{m['roc_auc_ovr']:.4f}",
            f"{ece:.4f}",
        )
    console.print()
    console.print(table)
    console.print(f"[cyan]Diversified Train-OOF soft-vote weights:[/cyan] {weight_dict}")

    winner_name, winner_info = min(candidates_val.items(), key=lambda kv: float(kv[1]["val_ll"]))
    console.print(
        f"[bold green]🏆 Overall Validation Winner:[/bold green] {winner_name} "
        f"[dim](Val Log Loss = {winner_info['val_ll']:.4f})[/dim]"
    )

    # Optional FINAL TEST UNLOCK (2025-26) — evaluates BOTH the single winner AND diversified ensemble if requested
    if args.evaluate_test:
        assert split.X_test is not None and split.y_test is not None and split.meta_test is not None
        console.print(
            f"\n[bold yellow]🔓 UNLOCKING FINAL TEST EVALUATION ON 2025-26 USING '{winner_name}'[/bold yellow]"
        )
        X_dev = pd.concat([split.X_train, split.X_val], ignore_index=True)
        y_dev = np.concatenate([y_train, y_val])
        y_test = split.y_test.to_numpy(dtype=int)

        best_temp = fit_temperature_scaling(y_val, winner_info["val_proba"], logger=logger)

        if winner_info["kind"] == "single":
            win_slug: str = winner_info["slug"]
            art = loaded[win_slug]["artifact"]
            cols: list[str] = art["features"]
            est: Any = clone(art["pipeline"])
            est.fit(X_dev.loc[:, cols], y_dev)
            p_test_raw = validate_probabilities(np.asarray(est.predict_proba(split.X_test.loc[:, cols]), dtype=np.float64))
        else:
            use_slugs: list[str] = winner_info["slugs"]
            test_probas: list[FloatArray] = []
            for slug in use_slugs:
                art = loaded[slug]["artifact"]
                cols = art["features"]
                est = clone(art["pipeline"])
                est.fit(X_dev.loc[:, cols], y_dev)
                test_probas.append(np.asarray(est.predict_proba(split.X_test.loc[:, cols]), dtype=np.float64))

            if winner_info["kind"] == "blend":
                p_test_raw = _blend_probas(winner_info["weights"], test_probas)
            else:
                p_test_raw = validate_probabilities(
                    np.asarray(winner_info["meta_clf"].predict_proba(_centered_log_probs(test_probas)), dtype=np.float64)
                )

        p_test_cal = apply_temperature_scaling(p_test_raw, best_temp)
        m_test = evaluate_predictions(y_test, p_test_cal)
        e_test = float(compute_ece(y_test, p_test_cal)["macro_ece"])
        m_test_odds = evaluate_predictions(y_test, odds_to_implied_probs(split.meta_test))

        test_path = save_val_predictions("final_2025_26", split.meta_test, y_test, p_test_cal, split_prefix="test")
        record_experiment(
            f"Final Test: {winner_name}", "test", m_test,
            {"winner": winner_name, "temperature": round(best_temp, 3)}, ece=e_test, logger=logger,
        )

        t_tbl = make_table(
            "FINAL TEST EVALUATION — Untouched 2025-26 Season (n = 380)",
            [
                ("Model", "left", "bold"),
                ("Log Loss ↓", "right", "bold green"),
                ("Brier ↓", "right", "cyan"),
                ("Accuracy ↑", "right", "white"),
                ("Macro F1 ↑", "right", "white"),
                ("ROC-AUC ↑", "right", "green"),
                ("ECE ↓", "right", "yellow"),
            ],
        )
        t_tbl.add_row(
            f"{winner_name} (T={best_temp:.2f})",
            f"{m_test['log_loss']:.4f}", f"{m_test['brier_score']:.4f}",
            f"{m_test['accuracy'] * 100:.1f}%", f"{m_test['macro_f1']:.4f}",
            f"{m_test['roc_auc_ovr']:.4f}", f"{e_test:.4f}",
        )
        t_tbl.add_row(
            "Bookmaker Odds (2025-26)",
            f"{m_test_odds['log_loss']:.4f}", f"{m_test_odds['brier_score']:.4f}",
            f"{m_test_odds['accuracy'] * 100:.1f}%", f"{m_test_odds['macro_f1']:.4f}",
            f"{m_test_odds['roc_auc_ovr']:.4f}", "-",
        )
        console.print(t_tbl)
        console.print(f"[bold green]✔ Saved final Test predictions ->[/bold green] {test_path}")

    console.print(f"[dim]Full log -> {LOGS_DIR / 'train_ensemble.log'}[/dim]\n")


if __name__ == "__main__":
    main()

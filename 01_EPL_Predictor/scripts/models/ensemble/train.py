# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Leakage-free OOF Soft-Voting, Time-Respecting Stacking & Final Test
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
from scripts.evaluation.splits import get_expanding_season_folds, get_phase1_splits
from scripts.models.common import save_model_artifact, save_val_predictions
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

CANDIDATE_SLUGS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "svm": "SVM",
    "xgboost": "XGBoost",
}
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


def _fit_simplex_weights(proba_list: list[FloatArray], y_true: npt.NDArray[np.int_]) -> FloatArray:
    k = len(proba_list)
    init = np.ones(k, dtype=np.float64) / k

    def _obj(weights: FloatArray) -> float:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        blend = _blend_probas(w, proba_list)
        return float(log_loss(y_true, blend, labels=[0, 1, 2]))

    res: Any = minimize(
        _obj,
        init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
    )
    w = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
    return np.asarray(w / np.sum(w), dtype=np.float64)


def _compute_train_oof_predictions(
    loaded: dict[str, dict[str, Any]],
    slugs: list[str],
    logger,
) -> tuple[list[FloatArray], npt.NDArray[np.int_]]:
    """Generate strictly chronological OOF predictions inside Train (2022-23 & 2023-24, n=760)."""
    folds = get_expanding_season_folds(include_val_as_last_fold=False)
    per_model_oof: dict[str, list[FloatArray]] = {s: [] for s in slugs}
    oof_targets: list[npt.NDArray[np.int_]] = []

    for fold in folds:
        X_tr: pd.DataFrame = fold["X_train"]
        y_tr = fold["y_train"].to_numpy(dtype=int)
        X_va: pd.DataFrame = fold["X_val"]
        oof_targets.append(fold["y_val"].to_numpy(dtype=int))

        for slug in slugs:
            art = loaded[slug]["artifact"]
            cols: list[str] = art["features"]
            est: Any = clone(art["pipeline"])
            est.fit(X_tr.loc[:, cols], y_tr)
            preds = np.asarray(est.predict_proba(X_va.loc[:, cols]), dtype=np.float64)
            per_model_oof[slug].append(preds)

    oof_probas = [np.vstack(per_model_oof[s]) for s in slugs]
    y_oof = np.concatenate(oof_targets)
    logger.info("Computed strictly chronological Train OOF predictions (n=%d) across %s", len(y_oof), slugs)
    return oof_probas, y_oof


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
        "ensemble/train.py — Leakage-Free OOF Soft-Voting, Stacking & Final Test",
        ["[cyan]Weights & meta-learner fit strictly on Train OOF (n=760) -> Evaluated out-of-sample on Val (2024-25)[/cyan]"],
        border_style="bright_magenta",
    )

    loaded = _load_available_models(logger)
    if len(loaded) < 2:
        console.print(
            "\n[bold red]✖ Need at least 2 trained base models in models/ before running ensemble/train.py.[/bold red]\n"
            "Run logistic_regression, random_forest, gradient_boosting, or svm first!\n"
        )
        return

    split = get_phase1_splits(allow_test=args.evaluate_test, logger=logger)
    y_val = split.y_val.to_numpy(dtype=int)
    slugs = list(loaded.keys())
    val_proba_list: list[FloatArray] = [loaded[s]["proba"] for s in slugs]

    # Generate strictly chronological Train OOF predictions (NEVER touches Validation 2024-25!)
    oof_proba_list, y_oof = _compute_train_oof_predictions(loaded, slugs, logger)

    summary_rows: list[tuple[str, dict[str, Any], float]] = []
    candidates_val: dict[str, dict[str, Any]] = {}
    for s in slugs:
        m_s = evaluate_predictions(y_val, loaded[s]["proba"])
        candidates_val[loaded[s]["name"]] = {"kind": "single", "slug": s, "val_proba": loaded[s]["proba"], "val_ll": m_s["log_loss"]}

    # 1. Equal-weight Soft Voting
    eq_weights = np.ones(len(slugs), dtype=np.float64) / len(slugs)
    p_eq = _blend_probas(eq_weights, val_proba_list)
    m_eq = evaluate_predictions(y_val, p_eq)
    e_eq = float(compute_ece(y_val, p_eq)["macro_ece"])
    save_val_predictions("ensemble_soft_vote_equal", split.meta_val, y_val, p_eq)
    record_experiment("Ensemble: Soft-Vote (Equal)", "val", m_eq, {"models": slugs}, ece=e_eq, logger=logger)
    summary_rows.append(("Soft-Vote (Equal)", m_eq, e_eq))
    candidates_val["Ensemble: Soft-Vote (Equal)"] = {"kind": "blend", "weights": eq_weights, "val_proba": p_eq, "val_ll": m_eq["log_loss"]}

    # 2. Out-Of-Fold Weighted Soft Voting (weights fit on Train OOF — 100% honest on Val!)
    oof_weights = _fit_simplex_weights(oof_proba_list, y_oof)
    p_wt = _blend_probas(oof_weights, val_proba_list)
    m_wt = evaluate_predictions(y_val, p_wt)
    e_wt = float(compute_ece(y_val, p_wt)["macro_ece"])
    weight_dict = {s: round(float(w), 3) for s, w in zip(slugs, oof_weights)}
    save_model_artifact("ensemble_soft_vote_weighted", {"weights": oof_weights, "base_slugs": slugs})
    save_val_predictions("ensemble_soft_vote_weighted", split.meta_val, y_val, p_wt)
    record_experiment("Ensemble: Soft-Vote (OOF-Weighted)", "val", m_wt, weight_dict, ece=e_wt, logger=logger)
    summary_rows.append(("Soft-Vote (OOF-Weighted)", m_wt, e_wt))
    candidates_val["Ensemble: Soft-Vote (OOF-Weighted)"] = {"kind": "blend", "weights": oof_weights, "val_proba": p_wt, "val_ll": m_wt["log_loss"]}

    # 3. Time-Respecting Stacking (meta-learner fit on Train OOF, alpha=10.0 strong L2 regularization)
    X_meta_train = np.hstack(oof_proba_list)
    X_meta_val = np.hstack(val_proba_list)
    meta_clf = LogisticRegression(alpha=10.0, max_iter=1000, random_state=RANDOM_SEED)
    meta_clf.fit(X_meta_train, y_oof)
    p_stack = validate_probabilities(np.asarray(meta_clf.predict_proba(X_meta_val), dtype=np.float64))
    m_stack = evaluate_predictions(y_val, p_stack)
    e_stack = float(compute_ece(y_val, p_stack)["macro_ece"])
    save_model_artifact("ensemble_stacking", {"meta_clf": meta_clf, "base_slugs": slugs})
    save_val_predictions("ensemble_stacking", split.meta_val, y_val, p_stack)
    record_experiment("Ensemble: Stacking (Time-OOF)", "val", m_stack, {"models": slugs, "meta_alpha": 10.0}, ece=e_stack, logger=logger)
    summary_rows.append(("Stacking (Time-OOF)", m_stack, e_stack))
    candidates_val["Ensemble: Stacking (Time-OOF)"] = {"kind": "stack", "meta_clf": meta_clf, "val_proba": p_stack, "val_ll": m_stack["log_loss"]}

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
    console.print(f"[cyan]Train-OOF soft-vote weights:[/cyan] {weight_dict}")

    winner_name, winner_info = min(candidates_val.items(), key=lambda kv: float(kv[1]["val_ll"]))
    console.print(
        f"[bold green]🏆 Overall Validation Winner:[/bold green] {winner_name} "
        f"[dim](Val Log Loss = {winner_info['val_ll']:.4f})[/dim]"
    )

    # Optional FINAL TEST UNLOCK (2025-26)
    if args.evaluate_test:
        assert split.X_test is not None and split.y_test is not None and split.meta_test is not None
        console.print(
            f"\n[bold yellow]🔓 UNLOCKING FINAL TEST EVALUATION ON 2025-26 USING '{winner_name}'[/bold yellow]"
        )
        X_dev = pd.concat([split.X_train, split.X_val], ignore_index=True)
        y_dev = np.concatenate([split.y_train.to_numpy(dtype=int), y_val])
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
            test_probas: list[FloatArray] = []
            for slug in slugs:
                art = loaded[slug]["artifact"]
                cols = art["features"]
                est = clone(art["pipeline"])
                est.fit(X_dev.loc[:, cols], y_dev)
                test_probas.append(np.asarray(est.predict_proba(split.X_test.loc[:, cols]), dtype=np.float64))

            if winner_info["kind"] == "blend":
                p_test_raw = _blend_probas(winner_info["weights"], test_probas)
            else:
                p_test_raw = validate_probabilities(
                    np.asarray(winner_info["meta_clf"].predict_proba(np.hstack(test_probas)), dtype=np.float64)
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

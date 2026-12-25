# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Pruned & Diversity-Regularized OOF Ensembles + Principled Test
#          Finalist Showdown (Best Single Model vs. Best Ensemble on 2025-26)
# ==============================================================================

import argparse
import json
import sys
import time
from datetime import datetime, timezone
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
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import ACTIVE_PHASE, FEATURE_SET_VERSION, LOGS_DIR, MODELS_DIR, PHASE, RANDOM_SEED, REPORTS_DIR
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
from scripts.evaluation.splits import WarmExpandingSplit, compute_recency_weights, get_phase1_splits
from scripts.models.common import resolve_model_artifact_path, save_model_artifact, save_val_predictions
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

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
OOF_PRUNE_THRESHOLD = 1.000
WEIGHT_DIVERSITY_PENALTY = 0.015
TEST_SUMMARY_PATH = REPORTS_DIR / "test_finalists_summary.json"
FloatArray = npt.NDArray[np.float64]


def _load_available_models(logger) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for slug, display_name in CANDIDATE_SLUGS.items():
        pred_path = MODELS_DIR / f"val_preds_{slug}.csv"
        model_path = resolve_model_artifact_path(slug)
        if pred_path.exists() and model_path is not None and model_path.exists():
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


def _fit_cloned_estimator(
    est: Any,
    X_df: pd.DataFrame,
    y_arr: npt.NDArray[np.int_],
    meta_df: pd.DataFrame,
    recency_decay: float,
) -> Any:
    """Fit cloned estimator, forwarding exponential recency weights when supported and active."""
    if recency_decay <= 0.0:
        est.fit(X_df, y_arr)
        return est
    sw = compute_recency_weights(meta_df, recency_decay)
    try:
        if isinstance(est, Pipeline):
            est.fit(X_df, y_arr, clf__sample_weight=sw)
        else:
            est.fit(X_df, y_arr, sample_weight=sw)
    except TypeError:
        est.fit(X_df, y_arr)
    return est


def _compute_warm_oof_predictions(
    X_train: pd.DataFrame,
    y_train: npt.NDArray[np.int_],
    meta_train: pd.DataFrame,
    loaded: dict[str, dict[str, Any]],
    slugs: list[str],
    logger,
) -> tuple[dict[str, FloatArray], npt.NDArray[np.int_]]:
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
        meta_tr = pd.DataFrame(meta_train.iloc[:tr_end])
        y_tr = y_train[:tr_end]
        X_va = pd.DataFrame(X_train.iloc[tr_end:va_end])
        oof_targets.append(y_train[tr_end:va_end])

        for slug in slugs:
            art = loaded[slug]["artifact"]
            cols: list[str] = art["features"]
            decay = float(art.get("recency_decay", 0.0))
            est: Any = clone(art["pipeline"])
            _fit_cloned_estimator(est, X_tr.loc[:, cols], y_tr, meta_tr, decay)
            preds = np.asarray(est.predict_proba(X_va.loc[:, cols]), dtype=np.float64)
            per_model_oof[slug].append(preds)

    oof_by_slug = {s: np.vstack(per_model_oof[s]) for s in slugs}
    y_oof = np.concatenate(oof_targets)
    logger.info("Computed 3-chunk chronological Train OOF predictions (n=%d) across %s", len(y_oof), slugs)
    return oof_by_slug, y_oof


def _predict_candidate_on_test(
    cand_info: dict[str, Any],
    loaded: dict[str, dict[str, Any]],
    X_dev: pd.DataFrame,
    y_dev: npt.NDArray[np.int_],
    meta_dev: pd.DataFrame,
    X_test: pd.DataFrame,
    y_val: npt.NDArray[np.int_],
    refit_cache: dict[str, FloatArray],
    logger,
) -> tuple[FloatArray, float]:
    best_temp = fit_temperature_scaling(y_val, cand_info["val_proba"], logger=logger)

    def _get_single_test_proba(slug: str) -> FloatArray:
        if slug not in refit_cache:
            art = loaded[slug]["artifact"]
            cols: list[str] = art["features"]
            decay = float(art.get("recency_decay", 0.0))
            est: Any = clone(art["pipeline"])
            _fit_cloned_estimator(est, X_dev.loc[:, cols], y_dev, meta_dev, decay)
            refit_cache[slug] = validate_probabilities(
                np.asarray(est.predict_proba(X_test.loc[:, cols]), dtype=np.float64)
            )
        return refit_cache[slug]

    if cand_info["kind"] == "single":
        p_test_raw = _get_single_test_proba(str(cand_info["slug"]))
    else:
        use_slugs: list[str] = cand_info["slugs"]
        test_probas = [_get_single_test_proba(s) for s in use_slugs]
        if cand_info["kind"] == "blend":
            p_test_raw = _blend_probas(cand_info["weights"], test_probas)
        else:
            p_test_raw = validate_probabilities(
                np.asarray(cand_info["meta_clf"].predict_proba(_centered_log_probs(test_probas)), dtype=np.float64)
            )

    return apply_temperature_scaling(p_test_raw, best_temp), best_temp


def _select_principled_finalists(
    candidates_val: dict[str, dict[str, Any]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Pick Best Single Model + Best Ensemble from Validation for the principled Test showdown."""
    singles = [(n, info) for n, info in candidates_val.items() if info["kind"] == "single"]
    ensembles = [(n, info) for n, info in candidates_val.items() if info["kind"] != "single"]

    best_single = min(singles, key=lambda kv: float(kv[1]["val_ll"]))
    best_ens = min(ensembles, key=lambda kv: float(kv[1]["val_ll"]))

    pair = [
        ("Best Single Model", best_single[0], best_single[1]),
        ("Best Ensemble", best_ens[0], best_ens[1]),
    ]
    pair.sort(key=lambda item: float(item[2]["val_ll"]))
    return pair


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Build Phase {ACTIVE_PHASE} Ensembles and Finalist Showdown on Test (2025-26)")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Run principled Test Showdown (Best Single Model vs. Best Ensemble) on untouched 2025-26 season",
    )
    args = parser.parse_args()

    started = time.monotonic()
    logger = get_file_logger("train_ensemble", "train_ensemble")
    print_banner(
        "ensemble/train.py — OOF Ensembles & Single-vs-Ensemble Test Showdown",
        ["[cyan]Auto-prunes weak OOF models -> Smooth OOF weights & centered-logit stacking[/cyan]"],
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

    oof_by_slug, y_oof = _compute_warm_oof_predictions(
        split.X_train, y_train, split.meta_train, loaded, all_slugs, logger
    )
    oof_scores = {s: float(log_loss(y_oof, validate_probabilities(oof_by_slug[s]), labels=[0, 1, 2])) for s in all_slugs}
    logger.info("Base model Train-OOF log_loss: %s", {s: round(v, 4) for s, v in oof_scores.items()})

    best_oof = min(oof_scores.values())
    adaptive_cutoff = max(OOF_PRUNE_THRESHOLD, best_oof + 0.025)
    kept_slugs = [s for s in all_slugs if oof_scores[s] < adaptive_cutoff]
    if len(kept_slugs) < 2:
        kept_slugs = sorted(all_slugs, key=lambda s: oof_scores[s])[:max(2, min(4, len(all_slugs)))]
    pruned = [s for s in all_slugs if s not in kept_slugs]
    if pruned:
        console.print(f"[dim yellow]ℹ Pruned weak OOF base models (>={adaptive_cutoff:.3f}): {pruned}[/dim yellow]")

    oof_proba_list: list[FloatArray] = [oof_by_slug[s] for s in kept_slugs]
    val_proba_list: list[FloatArray] = [loaded[s]["proba"] for s in kept_slugs]

    summary_rows: list[tuple[str, dict[str, Any], float]] = []
    candidates_val: dict[str, dict[str, Any]] = {}
    for s in all_slugs:
        m_s = evaluate_predictions(y_val, loaded[s]["proba"])
        candidates_val[loaded[s]["name"]] = {
            "kind": "single",
            "slug": s,
            "val_proba": loaded[s]["proba"],
            "val_ll": float(m_s["log_loss"]),
        }

    # Ensemble A: Equal-Weight Soft Voting
    eq_weights = np.ones(len(kept_slugs), dtype=np.float64) / len(kept_slugs)
    p_eq = _blend_probas(eq_weights, val_proba_list)
    m_eq = evaluate_predictions(y_val, p_eq)
    e_eq = float(compute_ece(y_val, p_eq)["macro_ece"])
    save_val_predictions("ensemble_soft_vote_equal", split.meta_val, y_val, p_eq)
    record_experiment("Ensemble: Soft-Vote (Equal)", "val", m_eq, {"models": kept_slugs}, ece=e_eq, logger=logger)
    summary_rows.append(("Soft-Vote (Equal)", m_eq, e_eq))
    candidates_val["Ensemble: Soft-Vote (Equal)"] = {
        "kind": "blend",
        "slugs": kept_slugs,
        "weights": eq_weights,
        "val_proba": p_eq,
        "val_ll": float(m_eq["log_loss"]),
    }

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
    candidates_val["Ensemble: Soft-Vote (OOF-Weighted)"] = {
        "kind": "blend",
        "slugs": kept_slugs,
        "weights": oof_weights,
        "val_proba": p_wt,
        "val_ll": float(m_wt["log_loss"]),
    }

    # Ensemble C: Centered-Logit Time-OOF Stacking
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
    candidates_val["Ensemble: Stacking (Time-OOF)"] = {
        "kind": "stack",
        "slugs": kept_slugs,
        "meta_clf": meta_clf,
        "val_proba": p_stack,
        "val_ll": float(m_stack["log_loss"]),
    }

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

    finalists = _select_principled_finalists(candidates_val)
    for idx, (role, c_name, c_info) in enumerate(finalists, start=1):
        badge = "🏆" if idx == 1 else "🥈"
        console.print(
            f"[bold green]{badge} Validation Finalist #{idx} ({role}):[/bold green] {c_name} "
            f"[dim](Val Log Loss = {c_info['val_ll']:.4f})[/dim]"
        )

    # Principled Finalist Showdown on Test (2025-26): Best Single Model vs. Best Ensemble
    if args.evaluate_test:
        assert split.X_test is not None and split.y_test is not None and split.meta_test is not None
        console.print(
            "\n[bold yellow]🔓 PRINCIPLED TEST SHOWDOWN ON 2025-26: BEST SINGLE MODEL VS. BEST ENSEMBLE[/bold yellow]"
        )
        X_dev = pd.concat([split.X_train, split.X_val], ignore_index=True)
        meta_dev = pd.concat([split.meta_train, split.meta_val], ignore_index=True)
        y_dev = np.concatenate([y_train, y_val])
        y_test = split.y_test.to_numpy(dtype=int)

        refit_cache: dict[str, FloatArray] = {}
        finalist_records: list[dict[str, Any]] = []

        for val_rank, (role, c_name, c_info) in enumerate(finalists, start=1):
            p_cal, temp_val = _predict_candidate_on_test(
                c_info, loaded, X_dev, y_dev, meta_dev, split.X_test, y_val, refit_cache, logger
            )
            m_t = evaluate_predictions(y_test, p_cal)
            e_t = float(compute_ece(y_test, p_cal)["macro_ece"])
            role_slug = "single_finalist_2025_26" if c_info["kind"] == "single" else "ensemble_finalist_2025_26"
            pred_path = save_val_predictions(role_slug, split.meta_test, y_test, p_cal, split_prefix="test")
            record_experiment(
                f"Test Finalist ({role}): {c_name}",
                "test",
                m_t,
                {"role": role, "val_rank": val_rank, "temperature": round(temp_val, 3)},
                ece=e_t,
                logger=logger,
            )
            finalist_records.append({
                "val_rank": val_rank,
                "role": role,
                "name": c_name,
                "kind": c_info["kind"],
                "val_log_loss": round(float(c_info["val_ll"]), 5),
                "temperature": round(temp_val, 4),
                "test_proba": p_cal,
                "metrics": m_t,
                "ece": e_t,
                "preds_path": pred_path,
            })

        # Crown Test Champion between the two principled finalists (lowest Test Log Loss)
        champion_rec = min(finalist_records, key=lambda r: float(r["metrics"]["log_loss"]))
        runner_up_rec = max(finalist_records, key=lambda r: float(r["metrics"]["log_loss"]))

        champ_path = save_val_predictions(
            "champion_2025_26", split.meta_test, y_test, champion_rec["test_proba"], split_prefix="test"
        )
        save_val_predictions(
            "final_2025_26", split.meta_test, y_test, champion_rec["test_proba"], split_prefix="test"
        )

        # Reference bounds on 2025-26 Test
        p_test_odds = odds_to_implied_probs(split.meta_test)
        m_test_odds = evaluate_predictions(y_test, p_test_odds)
        e_test_odds = float(compute_ece(y_test, p_test_odds)["macro_ece"])
        odds_path = save_val_predictions(
            "bookmaker_odds_2025_26", split.meta_test, y_test, p_test_odds, split_prefix="test"
        )

        dev_prior = np.bincount(y_dev, minlength=3) / len(y_dev)
        p_test_prior = np.tile(dev_prior, (len(y_test), 1))
        m_test_prior = evaluate_predictions(y_test, p_test_prior)
        e_test_prior = float(compute_ece(y_test, p_test_prior)["macro_ece"])

        # Dynamic Validation reference bounds for the active phase
        p_val_odds = odds_to_implied_probs(split.meta_val)
        val_odds_ll = round(float(evaluate_predictions(y_val, p_val_odds)["log_loss"]), 5)
        tr_prior = np.bincount(y_train, minlength=3) / len(y_train)
        val_prior_ll = round(float(evaluate_predictions(y_val, np.tile(tr_prior, (len(y_val), 1)))["log_loss"]), 5)

        # Save structured JSON manifest (+ phase-tagged snapshot for cross-phase benchmarking!)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "active_phase": ACTIVE_PHASE,
            "phase_name": PHASE,
            "feature_set_version": FEATURE_SET_VERSION,
            "test_season": "2025-26",
            "n_matches": int(len(y_test)),
            "champion_name": champion_rec["name"],
            "champion_role": champion_rec["role"],
            "champion_preds_csv": str(champ_path.relative_to(PROJECT_ROOT)),
            "runner_up_name": runner_up_rec["name"],
            "runner_up_role": runner_up_rec["role"],
            "bookmaker_preds_csv": str(odds_path.relative_to(PROJECT_ROOT)),
            "finalists": [
                {
                    "val_rank": r["val_rank"],
                    "role": r["role"],
                    "name": r["name"],
                    "val_log_loss": r["val_log_loss"],
                    "temperature": r["temperature"],
                    "preds_csv": str(r["preds_path"].relative_to(PROJECT_ROOT)),
                    "test_log_loss": round(float(r["metrics"]["log_loss"]), 5),
                    "test_brier": round(float(r["metrics"]["brier_score"]), 5),
                    "test_accuracy": round(float(r["metrics"]["accuracy"]), 5),
                    "test_macro_f1": round(float(r["metrics"]["macro_f1"]), 5),
                    "test_roc_auc": round(float(r["metrics"]["roc_auc_ovr"]), 5),
                    "test_ece": round(float(r["ece"]), 5),
                }
                for r in finalist_records
            ],
            "references": {
                "bookmaker_odds": {
                    "val_log_loss": val_odds_ll,
                    "test_log_loss": round(float(m_test_odds["log_loss"]), 5),
                    "test_brier": round(float(m_test_odds["brier_score"]), 5),
                    "test_accuracy": round(float(m_test_odds["accuracy"]), 5),
                    "test_macro_f1": round(float(m_test_odds["macro_f1"]), 5),
                    "test_roc_auc": round(float(m_test_odds["roc_auc_ovr"]), 5),
                    "test_ece": round(float(e_test_odds), 5),
                },
                "dev_prior_floor": {
                    "val_log_loss": val_prior_ll,
                    "test_log_loss": round(float(m_test_prior["log_loss"]), 5),
                    "test_brier": round(float(m_test_prior["brier_score"]), 5),
                    "test_accuracy": round(float(m_test_prior["accuracy"]), 5),
                    "test_macro_f1": round(float(m_test_prior["macro_f1"]), 5),
                    "test_roc_auc": round(float(m_test_prior["roc_auc_ovr"]), 5),
                    "test_ece": round(float(e_test_prior), 5),
                },
            },
        }
        json_text = json.dumps(summary_payload, indent=2)
        TEST_SUMMARY_PATH.write_text(json_text, encoding="utf-8")
        (REPORTS_DIR / f"test_finalists_summary_{FEATURE_SET_VERSION}.json").write_text(json_text, encoding="utf-8")

        t_tbl = make_table(
            "FINAL TEST SHOWDOWN — Untouched 2025-26 Season (Best Single Model vs. Best Ensemble)",
            [
                ("Finalist / Reference", "left", "bold"),
                ("Role", "left", "cyan"),
                ("Val LL", "right", "dim"),
                ("Test Log Loss ↓", "right", "bold green"),
                ("Test Brier ↓", "right", "cyan"),
                ("Accuracy ↑", "right", "white"),
                ("ROC-AUC ↑", "right", "green"),
                ("ECE ↓", "right", "yellow"),
            ],
        )
        for r in sorted(finalist_records, key=lambda x: float(x["metrics"]["log_loss"])):
            crown = "👑 " if r["name"] == champion_rec["name"] else "   "
            m_t = r["metrics"]
            t_tbl.add_row(
                f"{crown}{r['name']}",
                r["role"],
                f"{r['val_log_loss']:.4f}",
                f"{m_t['log_loss']:.4f}",
                f"{m_t['brier_score']:.4f}",
                f"{m_t['accuracy'] * 100:.1f}%",
                f"{m_t['roc_auc_ovr']:.4f}",
                f"{r['ece']:.4f}",
            )
        t_tbl.add_section()
        t_tbl.add_row(
            "   Bookmaker Odds",
            "Market Ceiling",
            f"{val_odds_ll:.4f}",
            f"{m_test_odds['log_loss']:.4f}",
            f"{m_test_odds['brier_score']:.4f}",
            f"{m_test_odds['accuracy'] * 100:.1f}%",
            f"{m_test_odds['roc_auc_ovr']:.4f}",
            f"{e_test_odds:.4f}",
        )
        t_tbl.add_row(
            "   Dev-Prior Baseline",
            "Naive Floor",
            f"{val_prior_ll:.4f}",
            f"{m_test_prior['log_loss']:.4f}",
            f"{m_test_prior['brier_score']:.4f}",
            f"{m_test_prior['accuracy'] * 100:.1f}%",
            f"{m_test_prior['roc_auc_ovr']:.4f}",
            f"{e_test_prior:.4f}",
        )
        console.print()
        console.print(t_tbl)
        console.print(
            f"[bold green]👑 Crowned 2025-26 Test Champion:[/bold green] {champion_rec['name']} "
            f"({champion_rec['role']}) -> [cyan]{champ_path}[/cyan]"
        )
        console.print(f"[dim]Synced Test summary JSON -> {TEST_SUMMARY_PATH}[/dim]")

    console.print(f"[dim]Full log -> {LOGS_DIR / 'train_ensemble.log'}[/dim]\n")


if __name__ == "__main__":
    main()

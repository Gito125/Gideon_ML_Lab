# ==============================================================================
# FILE: scripts/models/baselines/train.py
# PURPOSE: Non-deep-learning vision baselines:
#          1. Prior Floor (Empirical training class distribution)
#          2. Handcrafted 44 CV Descriptors + Balanced Logistic Regression
#          3. Handcrafted 44 CV Descriptors + Balanced RBF-SVM
#          4. Handcrafted 44 CV Descriptors + Balanced Random Forest
#          5. Handcrafted 44 CV Descriptors + LightGBM
#          6. Handcrafted 44 CV Descriptors + XGBoost
# ==============================================================================

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CPU_THREADS,
    MODELS_DIR,
    NUM_CLASSES,
    PHASE_CONFIG,
    PROJECT_NAME,
    RANDOM_SEED,
    handcrafted_features_path,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import probs_to_logits
from scripts.evaluation.splits import load_vision_splits
from scripts.models.common import evaluate_and_record_from_logits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

HANDCRAFTED_COLS = importlib.import_module("scripts.feature_engineering.01_handcrafted_cv_features").HANDCRAFTED_COLS


def run_classical_baselines() -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_baselines"))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print_banner(
        f"{PROJECT_NAME} - Classical Computer Vision Baselines (Phase {ACTIVE_PHASE})",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Features     : {len(HANDCRAFTED_COLS)} HSV, Excess-Green, Necrosis-Ratio & Texture Descriptors",
        ],
    )

    splits = load_vision_splits(ACTIVE_PHASE)
    hc_path = handcrafted_features_path()
    if not hc_path.exists():
        hc_mod = importlib.import_module("scripts.feature_engineering.01_handcrafted_cv_features")
        hc_df = hc_mod.build_handcrafted_feature_table(splits.full)
    else:
        hc_df = pd.read_parquet(hc_path)

    tr_df = splits.train[["image_id"]].merge(hc_df, on="image_id", how="left")
    va_df = splits.val[["image_id"]].merge(hc_df, on="image_id", how="left")
    te_df = splits.test[["image_id"]].merge(hc_df, on="image_id", how="left")

    X_tr = tr_df[HANDCRAFTED_COLS].to_numpy(dtype=np.float32)
    y_tr = tr_df["label"].to_numpy(dtype=int)
    X_va = va_df[HANDCRAFTED_COLS].to_numpy(dtype=np.float32)
    X_te = te_df[HANDCRAFTED_COLS].to_numpy(dtype=np.float32)
    sample_w = compute_sample_weight("balanced", y_tr)

    results: list[dict[str, Any]] = []

    # 1. Empirical Prior Floor
    t0 = time.perf_counter()
    priors = np.bincount(y_tr, minlength=NUM_CLASSES).astype(float)
    priors = priors / priors.sum()
    val_prior_logits = probs_to_logits(np.tile(priors, (len(X_va), 1)))
    test_prior_logits = probs_to_logits(np.tile(priors, (len(X_te), 1)))
    res_prior, _ = evaluate_and_record_from_logits(
        "baseline_prior_floor",
        "Baseline: Empirical Class-Prior Floor",
        "Baselines",
        splits,
        val_prior_logits,
        test_prior_logits,
        time.perf_counter() - t0,
        {"priors": np.round(priors, 4).tolist()},
        logger=logger,
    )
    results.append(res_prior["lb_row"])

    # 2. Classical CV Descriptor Classifiers
    classical_specs: list[tuple[str, str, Any, bool]] = [
        (
            "classical_cv_logreg",
            "Classical CV: HSV+Texture + Balanced LogReg",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=2.0, class_weight="balanced", max_iter=1500, random_state=RANDOM_SEED))]),
            False,
        ),
        (
            "classical_cv_rbf_svm",
            "Classical CV: HSV+Texture + Balanced RBF-SVM",
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=3.0, kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_SEED))]),
            False,
        ),
        (
            "classical_cv_rf",
            "Classical CV: HSV+Texture + RandomForest",
            RandomForestClassifier(n_estimators=300, max_depth=16, class_weight="balanced_subsample", n_jobs=CPU_THREADS, random_state=RANDOM_SEED),
            False,
        ),
        (
            "classical_cv_lightgbm",
            "Classical CV: HSV+Texture + LightGBM",
            LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, class_weight="balanced", n_jobs=CPU_THREADS, random_state=RANDOM_SEED, verbose=-1),
            False,
        ),
        (
            "classical_cv_xgboost",
            "Classical CV: HSV+Texture + XGBoost",
            XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=CPU_THREADS, random_state=RANDOM_SEED, eval_metric="mlogloss"),
            True,
        ),
    ]

    for slug, display_name, clf, needs_sw in classical_specs:
        t0 = time.perf_counter()
        if needs_sw:
            clf.fit(X_tr, y_tr, sample_weight=sample_w)
        else:
            clf.fit(X_tr, y_tr)
        val_p = clf.predict_proba(X_va)
        test_p = clf.predict_proba(X_te)
        fit_sec = time.perf_counter() - t0
        eval_out, scaler = evaluate_and_record_from_logits(
            slug,
            display_name,
            "Classical CV",
            splits,
            probs_to_logits(val_p),
            probs_to_logits(test_p),
            fit_sec,
            {"n_descriptors": len(HANDCRAFTED_COLS)},
            logger=logger,
        )
        joblib.dump({"slug": slug, "display_name": display_name, "model": clf, "temperature": scaler.temperature}, model_artifact_path(slug))
        results.append(eval_out["lb_row"])

    table = make_table(
        f"Classical CV Baselines (Phase {ACTIVE_PHASE})",
        [
            ("Model", "left", "bold cyan"),
            ("Val Macro-F1", "right", "bold green"),
            ("Test Macro-F1", "right", "bold yellow"),
            ("Test BalAcc", "right", "white"),
            ("Test Top-1", "right", "white"),
            ("Test ECE", "right", "magenta"),
            ("Fit (s)", "right", "dim"),
        ],
    )
    for r in results:
        table.add_row(
            str(r["display_name"]),
            f"{r['val_macro_f1']:.4f}",
            f"{r['test_macro_f1']:.4f}",
            f"{r['test_bal_acc']:.4f}",
            f"{r['test_accuracy']:.4f}",
            f"{r['test_ece']:.4f}",
            f"{r['fit_seconds']:.1f}",
        )
    console.print(table)
    return results


if __name__ == "__main__":
    run_classical_baselines()

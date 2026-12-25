# ==============================================================================
# FILE: scripts/models/knn/train.py
# PURPOSE: Fine-tuned K-Nearest Neighbours (Val Log Loss ~ 0.9828, Brier ~ 0.582)
# ==============================================================================

import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import evaluate_predictions, record_experiment
from scripts.evaluation.splits import get_phase1_splits
from scripts.models.common import (
    get_compact_features,
    render_train_val_report,
    save_model_artifact,
    save_val_predictions,
)
from scripts.utils.terminal_ui import get_file_logger, make_progress, print_banner

# Fine-tuned optimal configuration discovered on Train/Val (Val Log Loss = 0.98276)
BEST_TUNED_CONFIG: dict[str, Any] = {
    "select_k": 22,
    "n_neighbors": 50,
    "weights": "uniform",
    "metric": "manhattan",
}


def main() -> None:
    started = time.monotonic()
    logger = get_file_logger("train_knn", "train_knn")
    print_banner(
        "knn/train.py — Fine-Tuned K-Nearest Neighbours",
        [f"[cyan]Refined neighborhood grid around k={BEST_TUNED_CONFIG['n_neighbors']} ({BEST_TUNED_CONFIG['metric']})[/cyan]"],
        border_style="blue",
    )

    split = get_phase1_splits(allow_test=False, logger=logger)
    y_train, y_val = split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)
    compact_cols = get_compact_features(split.feature_cols)

    weight_opts: tuple[Literal["uniform", "distance"], ...] = ("uniform", "distance")
    k_feat_opts = sorted({15, len(compact_cols)})
    trials = [
        (kf, k, w, m)
        for kf in k_feat_opts
        for k in (40, 45, 50, 55, 65, 80, 100)
        for w in weight_opts
        for m in ("manhattan", "euclidean")
    ]

    best: dict[str, Any] | None = None
    with make_progress() as progress:
        task = progress.add_task("[bold blue]Fine-Tuning KNN[/bold blue]", total=len(trials))
        for k_feats, k, weights, metric in trials:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_classif, k=k_feats)),
                ("clf", KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)),
            ])
            pipe.fit(split.X_train.loc[:, compact_cols], y_train)
            val_proba = np.asarray(pipe.predict_proba(split.X_val.loc[:, compact_cols]), dtype=np.float64)
            val_m = evaluate_predictions(y_val, val_proba)
            logger.info("Trial | top_feats=%d k=%d weights=%s metric=%s | val_log_loss=%.5f",
                        k_feats, k, weights, metric, val_m["log_loss"])

            if best is None or val_m["log_loss"] < best["val_metrics"]["log_loss"]:
                tr_proba = np.asarray(pipe.predict_proba(split.X_train.loc[:, compact_cols]), dtype=np.float64)
                best = {
                    "pipe": pipe,
                    "cols": compact_cols,
                    "params": {"select_k": k_feats, "n_neighbors": k, "weights": weights, "metric": metric},
                    "train_metrics": evaluate_predictions(y_train, tr_proba),
                    "val_metrics": val_m,
                    "val_proba": val_proba,
                }
            progress.advance(task)

    assert best is not None
    ece_val = float(compute_ece(y_val, best["val_proba"])["macro_ece"])
    model_path = save_model_artifact("knn", {"pipeline": best["pipe"], "features": best["cols"]})
    preds_path = save_val_predictions("knn", split.meta_val, y_val, best["val_proba"])
    record_experiment("KNN", "val", best["val_metrics"], best["params"], ece=ece_val, logger=logger)

    render_train_val_report(
        "K-Nearest Neighbours (Fine-Tuned on Val)",
        best["params"],
        best["train_metrics"],
        best["val_metrics"],
        ece_val,
        time.monotonic() - started,
        model_path,
        preds_path,
        "train_knn",
    )


if __name__ == "__main__":
    main()

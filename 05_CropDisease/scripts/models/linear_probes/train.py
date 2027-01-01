# ==============================================================================
# FILE: scripts/models/linear_probes/train.py
# PURPOSE: Fast multi-architecture deep representation benchmark on cached
#          embeddings across all 6 pretrained backbones (MobileNetV3-Large,
#          ResNet-34, DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny, MobileViT-S)
#          using balanced Logistic Regression & Regularized MLP heads.
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    MODELS_DIR,
    PHASE_CONFIG,
    PROJECT_NAME,
    RANDOM_SEED,
    embedding_cache_path,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import probs_to_logits
from scripts.evaluation.splits import load_vision_splits
from scripts.models.common import evaluate_and_record_from_logits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def run_linear_probes(families: list[str] | None = None) -> list[dict[str, Any]]:
    logger = get_file_logger(__name__, phase_log_stem("train_linear_probes"))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_fams = list(BACKBONE_REGISTRY.keys()) if families is None else families

    print_banner(
        f"{PROJECT_NAME} - 6-Backbone Frozen Representation Probes (Phase {ACTIVE_PHASE})",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    splits = load_vision_splits(ACTIVE_PHASE)
    results: list[dict[str, Any]] = []

    for fam in target_fams:
        spec = BACKBONE_REGISTRY[fam]
        npz_path = embedding_cache_path(spec["slug"])
        if not npz_path.exists():
            console.print(f"[yellow]Skipping {spec['timm_name']} probe (missing {npz_path.name}).[/yellow]")
            continue

        with np.load(npz_path, allow_pickle=False) as d:
            emb = d["embeddings"]
            img_ids = d["image_ids"]

        idx_map = {str(iid): i for i, iid in enumerate(img_ids)}
        X_tr = emb[[idx_map[str(i)] for i in splits.train["image_id"]]]
        y_tr = splits.train["label"].to_numpy(dtype=int)
        X_va = emb[[idx_map[str(i)] for i in splits.val["image_id"]]]
        X_te = emb[[idx_map[str(i)] for i in splits.test["image_id"]]]

        # Balanced L2 Linear Probe
        t0 = time.perf_counter()
        lin_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
            ]
        )
        lin_clf.fit(X_tr, y_tr)
        vp = lin_clf.predict_proba(X_va)
        tp = lin_clf.predict_proba(X_te)
        slug_lin = f"probe_linear_{fam}"
        disp_lin = f"Probe (Linear): {spec['timm_name']}"
        eval_lin, sc_lin = evaluate_and_record_from_logits(
            slug_lin, disp_lin, "Linear Probes", splits, probs_to_logits(vp), probs_to_logits(tp),
            time.perf_counter() - t0, {"backbone": spec["timm_name"], "head": "linear"}, logger=logger,
        )
        joblib.dump({"slug": slug_lin, "backbone": spec["timm_name"], "model": lin_clf, "temperature": sc_lin.temperature}, model_artifact_path(slug_lin))
        results.append(eval_lin["lb_row"])

        # MLP Probe on deep embeddings
        t0 = time.perf_counter()
        mlp_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(256,),
                        alpha=0.1,
                        max_iter=80,
                        early_stopping=True,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        mlp_clf.fit(X_tr, y_tr)
        vp_m = mlp_clf.predict_proba(X_va)
        tp_m = mlp_clf.predict_proba(X_te)
        slug_mlp = f"probe_mlp_{fam}"
        disp_mlp = f"Probe (MLP-256): {spec['timm_name']}"
        eval_mlp, sc_mlp = evaluate_and_record_from_logits(
            slug_mlp, disp_mlp, "Linear Probes", splits, probs_to_logits(vp_m), probs_to_logits(tp_m),
            time.perf_counter() - t0, {"backbone": spec["timm_name"], "head": "mlp_256"}, logger=logger,
        )
        joblib.dump({"slug": slug_mlp, "backbone": spec["timm_name"], "model": mlp_clf, "temperature": sc_mlp.temperature}, model_artifact_path(slug_mlp))
        results.append(eval_mlp["lb_row"])

    table = make_table(
        f"6-Backbone Representation Probes (Phase {ACTIVE_PHASE})",
        [
            ("Probe Model", "left", "bold cyan"),
            ("Val Macro-F1", "right", "bold green"),
            ("Test Macro-F1", "right", "bold yellow"),
            ("Test BalAcc", "right", "white"),
            ("Test ECE", "right", "magenta"),
            ("Fit (s)", "right", "dim"),
        ],
    )
    for r in sorted(results, key=lambda x: x["val_macro_f1"], reverse=True):
        table.add_row(
            str(r["display_name"]),
            f"{r['val_macro_f1']:.4f}",
            f"{r['test_macro_f1']:.4f}",
            f"{r['test_bal_acc']:.4f}",
            f"{r['test_ece']:.4f}",
            f"{r['fit_seconds']:.1f}",
        )
    console.print(table)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Linear & MLP probes across cached backbone embeddings.")
    parser.add_argument("--families", nargs="+", default=None)
    args = parser.parse_args()
    run_linear_probes(args.families)


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/visualization/04_plot_test_and_calibration.py
# PURPOSE: Normalized Test Confusion Matrix, Reliability Diagram (Calibration),
#          and Label-Efficiency Learning Curve.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEARNING_CURVE_CSV,
    NUM_CLASSES,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SHORT_CLASS_NAMES,
    oof_predictions_path,
)
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    apply_style()
    preds = pd.read_parquet(oof_predictions_path("champion"))
    test = preds[preds["split"] == "test"]
    pcols = [f"prob_{k}" for k in range(NUM_CLASSES)]
    yt = test["label"].to_numpy(dtype=int)
    pr = test[pcols].to_numpy(dtype=float)
    yp = np.argmax(pr, axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # 1. Row-normalized confusion matrix
    labels = list(range(NUM_CLASSES))
    names = [SHORT_CLASS_NAMES[k] for k in labels]
    cm = confusion_matrix(yt, yp, labels=labels, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="YlOrRd", xticklabels=names, yticklabels=names, cbar=False, ax=axes[0])
    axes[0].set_title(f"Normalized Test Confusion Matrix: {PHASE_CONFIG['short_label']}")
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")

    # 2. Reliability diagram
    conf = np.max(pr, axis=1)
    correct = (yp == yt).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    b_conf, b_acc = [], []
    for i in range(10):
        m = (conf >= bins[i]) & (conf <= bins[i + 1] if i == 9 else conf < bins[i + 1])
        if np.sum(m) >= 5:
            b_conf.append(float(np.mean(conf[m])))
            b_acc.append(float(np.mean(correct[m])))
    axes[1].plot([0, 1], [0, 1], linestyle="--", color=PALETTE["muted"], label="Perfect Calibration")
    axes[1].plot(b_conf, b_acc, marker="o", linewidth=2, color=PALETTE["teal"], label="Champion (Temp-Scaled)")
    axes[1].set_title("Test Reliability Curve")
    axes[1].set_xlabel("Predicted Confidence")
    axes[1].set_ylabel("Empirical Accuracy")
    axes[1].legend(frameon=False)

    # 3. Learning curve
    if LEARNING_CURVE_CSV.exists():
        lc = pd.read_csv(LEARNING_CURVE_CSV)
        if not lc.empty:
            axes[2].plot(lc["train_fraction"] * 100.0, lc["val_macro_f1"], marker="o", color=PALETTE["teal"], linewidth=2, label="Val Macro-F1")
            axes[2].plot(lc["train_fraction"] * 100.0, lc["test_macro_f1"], marker="s", color=PALETTE["accent"], linewidth=2, label="Test Macro-F1")
            axes[2].set_title("Label-Efficiency Learning Curve")
            axes[2].set_xlabel("Training Set Used (%)")
            axes[2].set_ylabel("Macro-F1")
            axes[2].legend(frameon=False)

    fig.tight_layout()
    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"04_confusion_calibration_learning_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

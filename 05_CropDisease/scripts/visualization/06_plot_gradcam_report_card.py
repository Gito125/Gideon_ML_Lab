# ==============================================================================
# FILE: scripts/visualization/06_plot_gradcam_report_card.py
# PURPOSE: Diagnostic visual report cards: original 224x224 crop, Grad-CAM
#          saliency overlay, and calibrated class probability bar chart.
# ==============================================================================

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CACHE_IMAGE_SIZE,
    MODEL_INPUT_SIZE,
    NUM_CLASSES,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SHORT_CLASS_NAMES,
)
from scripts.diagnostics.common import CalibratedVisionModel, load_best_finetuned_pytorch_model
from scripts.diagnostics.gradcam_explainability import compute_gradcam_heatmap, find_target_spatial_layer
from scripts.evaluation.splits import load_vision_splits
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure

build_eval_transforms = importlib.import_module("scripts.feature_engineering.02_augmentations").build_eval_transforms


def main() -> None:
    apply_style()
    raw_model, ckpt, _ = load_best_finetuned_pytorch_model(ACTIVE_PHASE)
    wrapped = CalibratedVisionModel(raw_model, temperature=float(ckpt.get("temperature", 1.0))).eval()
    target_layer = find_target_spatial_layer(raw_model)

    splits = load_vision_splits(ACTIVE_PHASE)
    samples = splits.test.groupby("label", as_index=False).first().head(min(NUM_CLASSES, 5))
    tf = build_eval_transforms()
    crop_tf = transforms.Compose([transforms.Resize(CACHE_IMAGE_SIZE), transforms.CenterCrop(MODEL_INPUT_SIZE)])

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.5, 2.9 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, (_, row) in enumerate(samples.iterrows()):
        with Image.open(PROJECT_ROOT / str(row["cache_path"])) as im:
            rgb = im.convert("RGB")
            disp_img = np.asarray(crop_tf(rgb), dtype=np.float32) / 255.0
            x1 = tf(rgb).unsqueeze(0)

        cam, pred_idx, probs = compute_gradcam_heatmap(wrapped, target_layer, x1)
        jet = matplotlib.colormaps["jet"](cam)[:, :, :3]
        overlay = np.clip(0.58 * disp_img + 0.42 * jet, 0.0, 1.0)

        axes[idx, 0].imshow(disp_img)
        axes[idx, 0].set_title(f"True: {SHORT_CLASS_NAMES[int(row['label'])]} ({row['image_id']})", fontsize=9.5)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(overlay)
        axes[idx, 1].set_title(f"Grad-CAM -> Pred: {SHORT_CLASS_NAMES[pred_idx]} ({probs[pred_idx]*100:.1f}%)", fontsize=9.5)
        axes[idx, 1].axis("off")

        names = [SHORT_CLASS_NAMES[k] for k in range(NUM_CLASSES)]
        colors = [PALETTE["accent"] if k == pred_idx else PALETTE["teal"] for k in range(NUM_CLASSES)]
        axes[idx, 2].barh(names[::-1], probs[::-1] * 100.0, color=colors[::-1])
        axes[idx, 2].set_xlim(0, 105)
        axes[idx, 2].set_xlabel("Calibrated Probability (%)")

    fig.suptitle(f"Diagnostic Report Cards & Grad-CAM Saliency: {PHASE_CONFIG['short_label']}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"06_gradcam_report_card_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

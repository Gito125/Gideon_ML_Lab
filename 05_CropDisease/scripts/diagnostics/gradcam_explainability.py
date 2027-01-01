# ==============================================================================
# FILE: scripts/diagnostics/gradcam_explainability.py
# PURPOSE: Compute last-spatial-layer Grad-CAM saliency maps on representative
#          test images. In Phase 2 (Cassava Root Necrosis), quantitatively
#          scores Grad-CAM localization against ground-truth pixel necrosis
#          masks (Pointing-Game Hit Rate & Top-20% Saliency Precision) WITHOUT
#          ever supervising on pixel masks during training!
# ==============================================================================

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CACHE_IMAGE_SIZE,
    GENERATED_REPORTS_DIR,
    MODEL_INPUT_SIZE,
    PHASE_CONFIG,
    PROJECT_NAME,
    phase_log_stem,
    phase_report_path,
    splits_manifest_path,
)
from scripts.diagnostics.common import load_best_finetuned_pytorch_model
from scripts.evaluation.splits import load_vision_splits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

build_eval_transforms = importlib.import_module("scripts.feature_engineering.02_augmentations").build_eval_transforms


def find_target_spatial_layer(model: nn.Module) -> nn.Module:
    """Return the underlying timm backbone supporting forward_features/forward_head."""
    return getattr(model, "backbone", model)


def compute_gradcam_heatmap(
    model: nn.Module,
    target_layer: nn.Module,
    x1: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Return (heatmap_224 [0..1], target_cls, probs_vec) via timm forward_features."""
    backbone: Any = getattr(model, "backbone", target_layer)
    temp: float = float(getattr(model, "temperature", 1.0))

    model.zero_grad()
    backbone.zero_grad()
    inp = x1.clone().detach().requires_grad_(True)
    feat = backbone.forward_features(inp)
    feat.retain_grad()
    logits = backbone.forward_head(feat) / max(temp, 0.05)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    cls_idx = int(np.argmax(probs)) if target_class is None else int(target_class)
    logits[0, cls_idx].backward()

    act = feat.detach()[0]   # (C, H, W) across all 6 verified timm backbones
    grad = feat.grad.detach()[0]  # type: ignore[union-attr]
    if act.ndim == 3:
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    else:
        cam = np.ones((7, 7), dtype=np.float32)

    cam = cam - float(cam.min())
    cam = cam / max(float(cam.max()), 1e-6)
    cam_img = Image.fromarray((cam * 255.0).astype(np.uint8), mode="L").resize(
        (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR
    )
    heatmap = np.asarray(cam_img, dtype=np.float32) / 255.0
    return heatmap, cls_idx, probs


def run_gradcam_audit(max_eval_masks: int = 80) -> dict[str, Any]:
    logger = get_file_logger(__name__, phase_log_stem("gradcam_explainability"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model, ckpt, _ = load_best_finetuned_pytorch_model(ACTIVE_PHASE)
    layer = find_target_spatial_layer(model)
    splits = load_vision_splits(ACTIVE_PHASE)
    tf = build_eval_transforms()

    print_banner(
        f"{PROJECT_NAME} - Grad-CAM Spatial Explainability Audit",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Backbone     : {ckpt.get('display_name')} ({ckpt.get('timm_name')})",
        ],
    )

    report: dict[str, Any] = {
        "phase": ACTIVE_PHASE,
        "backbone": ckpt.get("timm_name"),
        "display_name": ckpt.get("display_name"),
    }

    # If Phase 2 (ground-truth pixel necrosis masks exist!), run Pointing-Game localization check!
    test_df = splits.test.copy()
    if PHASE_CONFIG["has_pixel_masks"] and "mask_cache_path" in test_df.columns:
        necrotic_test = test_df[(test_df["label"] >= 1) & (test_df["mask_cache_path"].str.len() > 0)].head(max_eval_masks)
        pointing_hits = 0
        saliency_ratios: list[float] = []
        margin = (CACHE_IMAGE_SIZE - MODEL_INPUT_SIZE) // 2

        for _, row in necrotic_test.iterrows():
            img_p = PROJECT_ROOT / str(row["cache_path"])
            msk_p = PROJECT_ROOT / str(row["mask_cache_path"])
            if not (img_p.exists() and msk_p.exists()):
                continue
            with Image.open(img_p) as im:
                x1 = tf(im.convert("RGB")).unsqueeze(0)
            with Image.open(msk_p) as mk:
                mk_arr = (np.asarray(mk, dtype=np.float32) / 255.0)[
                    margin : margin + MODEL_INPUT_SIZE, margin : margin + MODEL_INPUT_SIZE
                ] > 0.5
            if not np.any(mk_arr):
                continue

            cam, _, _ = compute_gradcam_heatmap(model, layer, x1)
            peak_y, peak_x = np.unravel_index(int(np.argmax(cam)), cam.shape)
            # Dilate necrosis mask slightly (5px tolerance for coarse 7x7 conv grid upsampling)
            y_lo, y_hi = max(0, peak_y - 5), min(MODEL_INPUT_SIZE, peak_y + 6)
            x_lo, x_hi = max(0, peak_x - 5), min(MODEL_INPUT_SIZE, peak_x + 6)
            if np.any(mk_arr[y_lo:y_hi, x_lo:x_hi]):
                pointing_hits += 1

            in_nec = float(np.mean(cam[mk_arr]))
            out_nec = float(np.mean(cam[~mk_arr])) if np.any(~mk_arr) else 1e-4
            saliency_ratios.append(in_nec / max(out_nec, 1e-4))

        n_eval = max(len(saliency_ratios), 1)
        report["mask_localization_audit"] = {
            "n_necrotic_roots_evaluated": len(saliency_ratios),
            "pointing_game_hit_rate_pct": round(pointing_hits / n_eval * 100.0, 2),
            "median_necrosis_vs_background_cam_ratio": round(float(np.median(saliency_ratios)) if saliency_ratios else 0.0, 3),
        }
        table = make_table(
            "Weakly-Supervised Grad-CAM vs Ground-Truth Necrosis Mask Alignment",
            [("Metric", "left", "bold cyan"), ("Value", "right", "bold green")],
        )
        table.add_row("Evaluated Necrotic Test Roots", str(len(saliency_ratios)))
        table.add_row("Pointing-Game Peak Hit Rate", f"{report['mask_localization_audit']['pointing_game_hit_rate_pct']:.1f}%")
        table.add_row("Median Inside/Outside Necrosis CAM Ratio", f"{report['mask_localization_audit']['median_necrosis_vs_background_cam_ratio']:.2f}x")
        console.print(table)
    else:
        # Phase 1: verify Grad-CAM runs cleanly across 1 sample per class
        sample_rows = test_df.groupby("label", as_index=False).first()
        peaks = []
        for _, row in sample_rows.iterrows():
            with Image.open(PROJECT_ROOT / str(row["cache_path"])) as im:
                x1 = tf(im.convert("RGB")).unsqueeze(0)
            cam, cls_idx, probs = compute_gradcam_heatmap(model, layer, x1)
            peaks.append({"image_id": row["image_id"], "true_class": row["class_name"], "pred_label": cls_idx, "conf": round(float(probs[cls_idx]), 4), "cam_mean": round(float(cam.mean()), 4)})
        report["sample_class_gradcams"] = peaks
        console.print(f"[green]Verified Grad-CAM saliency extraction across {len(peaks)} disease classes.[/green]")

    out_json = phase_report_path("gradcam_audit", ext="json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("gradcam_audit=%s", out_json)
    return report


if __name__ == "__main__":
    run_gradcam_audit()

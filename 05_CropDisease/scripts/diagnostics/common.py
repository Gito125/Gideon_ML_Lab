# ==============================================================================
# FILE: scripts/diagnostics/common.py
# PURPOSE: Helpers to load the best fine-tuned PyTorch backbone checkpoint
#          for ONNX export, Grad-CAM explainability, and field stress tests.
# ==============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import timm
import torch
import torch.nn as nn

from scripts.config import ACTIVE_PHASE, BACKBONE_REGISTRY, MODELS_DIR, NUM_CLASSES, model_artifact_path, model_checkpoint_path


class CalibratedVisionModel(nn.Module):
    """Wraps a timm classifier so forward() emits temperature-scaled logits."""

    def __init__(self, backbone: nn.Module, temperature: float = 1.0) -> None:
        super().__init__()
        self.backbone = backbone
        self.temperature = max(float(temperature), 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x) / self.temperature


def load_best_finetuned_pytorch_model(phase: str = ACTIVE_PHASE) -> tuple[nn.Module, dict[str, Any], Path]:
    """Locate and load the best fine-tuned PyTorch checkpoint for the phase."""
    champ_art_path = model_artifact_path("champion", phase=phase)
    ckpt_path: Path | None = None
    if champ_art_path.exists():
        champ_meta = joblib.load(champ_art_path)
        ft_name = champ_meta.get("best_finetuned_checkpoint")
        if ft_name and (MODELS_DIR / str(ft_name)).exists():
            ckpt_path = MODELS_DIR / str(ft_name)

    if ckpt_path is None:
        candidates = [
            model_checkpoint_path(spec["slug"], phase=phase, tag="best")
            for spec in BACKBONE_REGISTRY.values()
        ]
        existing = [p for p in candidates if p.exists()]
        if not existing:
            raise FileNotFoundError(
                f"No fine-tuned PyTorch checkpoints (*_phase{phase}_best.pt) found in {MODELS_DIR}."
            )
        # Pick highest best_val_f1
        best_pair = max(
            ((p, torch.load(p, map_location="cpu", weights_only=False)) for p in existing),
            key=lambda item: float(item[1].get("best_val_f1", -1.0)),
        )
        ckpt_path = best_pair[0]

    ckpt = dict(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    num_c = int(ckpt.get("num_classes", NUM_CLASSES))
    timm_name = str(ckpt["timm_name"])
    model = timm.create_model(timm_name, pretrained=False, num_classes=num_c)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt, ckpt_path

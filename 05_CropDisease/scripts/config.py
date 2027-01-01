# ==============================================================================
# FILE: scripts/config.py
# PURPOSE: Single source of truth for 05_CropDisease across two East African
#          cassava pathology phases:
#          - Phase 1: Ugandan Cassava Leaf Disease (21,397 field photos, 5 classes)
#          - Phase 2: Ugandan & Tanzanian Cassava Root Necrosis (1,036 masked roots)
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

# ------------------------------------------------------------------------------
# 1. PROJECT METADATA & RESEARCH FRAMING
# ------------------------------------------------------------------------------
PROJECT_NAME: Final[str] = "05_CropDisease"
PROJECT_SLUG: Final[str] = "05_crop_disease"
RANDOM_SEED: Final[int] = 42

PROBLEM_STATEMENT: Final[str] = (
    "Cassava is a staple food-security crop across Uganda and East Africa, yet "
    "viral/bacterial leaf diseases (CMD, CBSD, CGM, CBB) and subterranean root "
    "necrosis destroy harvests while smallholder smartphone photos suffer from "
    "harsh glare, clutter, blur, and 12:1 class imbalance."
)
RESEARCH_QUESTION: Final[str] = (
    "Can a calibrated, CPU-deployable deep vision pipeline outperform classical "
    "computer vision and single backbones on real Ugandan smartphone imagery "
    "across both above-ground leaves (Phase 1) and harvested root cross-sections "
    "(Phase 2), and does transferring cassava-leaf weights improve or accelerate "
    "root necrosis diagnosis over generic ImageNet pretraining?"
)
RESPONSIBLE_USE_NOTICE: Final[str] = (
    "RESEARCH & EXTENSION DECISION-SUPPORT ONLY: Always confirm severe disease "
    "outbreaks with local agricultural extension officers (NaCRRI / TARI)."
)

# ------------------------------------------------------------------------------
# 2. ACTIVE PHASE SWITCH (Edit default below OR pass CROP_PHASE=1|2 in shell)
# ------------------------------------------------------------------------------
ACTIVE_PHASE: Final[str] = os.getenv("CROP_PHASE", "1").strip()
if ACTIVE_PHASE not in {"1", "2"}:
    raise ValueError(f"Unsupported CROP_PHASE='{ACTIVE_PHASE}'. Must be '1' or '2'.")

# Hardware auto-tuning (adapts seamlessly between 4-thread i3 and 8-thread i5 ThinkPad L480)
CPU_THREADS: Final[int] = int(os.getenv("CROP_THREADS", str(max(1, min(os.cpu_count() or 4, 8)))))
DEFAULT_BATCH_SIZE: Final[int] = int(os.getenv("CROP_BATCH_SIZE", "32" if CPU_THREADS >= 8 else "16"))
DEFAULT_NUM_WORKERS: Final[int] = int(os.getenv("CROP_NUM_WORKERS", "4" if CPU_THREADS >= 8 else "2"))

CACHE_IMAGE_SIZE: Final[int] = 256
MODEL_INPUT_SIZE: Final[int] = 224
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

PHASE1_CLASSES: Final[dict[int, str]] = {
    0: "Cassava Bacterial Blight (CBB)",
    1: "Cassava Brown Streak Disease (CBSD)",
    2: "Cassava Green Mottle (CGM)",
    3: "Cassava Mosaic Disease (CMD)",
    4: "Healthy",
}
PHASE1_SHORT_CLASSES: Final[dict[int, str]] = {
    0: "CBB",
    1: "CBSD",
    2: "CGM",
    3: "CMD",
    4: "Healthy",
}

# Phase 2 severity grades derived from exact root necrosis pixel ratio:
# mask: 0 = background, 1 = necrosis, 2 = healthy_root
# necrosis_pct = 100 * count(mask==1) / max(count(mask==1) + count(mask==2), 1)
PHASE2_CLASSES: Final[dict[int, str]] = {
    0: "Healthy / Trace (<1% necrosis)",
    1: "Mild Necrosis (1-5% root area)",
    2: "Moderate Necrosis (5-15% root area)",
    3: "Severe Necrosis (>=15% root area)",
}
PHASE2_SHORT_CLASSES: Final[dict[int, str]] = {
    0: "Healthy/Trace",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
}

PHASE_SPECS: Final[dict[str, dict[str, Any]]] = {
    "1": {
        "phase": "1",
        "name": "Phase 1: Ugandan Cassava Leaf Disease (Makerere AI Lab / NaCRRI, 21.4k)",
        "short_label": "Phase 1 (Cassava Leaf)",
        "hf_dataset": "Engineer101/cassava-leaf-disease-classification",
        "license": "MIT / CC0 (Makerere University AI Lab & NaCRRI Uganda)",
        "raw_subdir": "phase1_cassava_leaf",
        "num_classes": 5,
        "class_names": PHASE1_CLASSES,
        "short_class_names": PHASE1_SHORT_CLASSES,
        "has_pixel_masks": False,
        "default_epochs": 10,
    },
    "2": {
        "phase": "2",
        "name": "Phase 2: Ugandan & Tanzanian Cassava Root Necrosis (Makerere / TARI, 1,036 Masked)",
        "short_label": "Phase 2 (Root Necrosis)",
        "hf_dataset": "InriaXagriscienceFM/cassava_tapioca_cassavaroot_cassava_root_necrosis_segmen_seg",
        "license": "CC BY 4.0 (Makerere AI Lab, NaCRRI Uganda & TARI Tanzania; DOI 10.17632/gvp7vshvnh)",
        "raw_subdir": "phase2_root_necrosis",
        "num_classes": 4,
        "class_names": PHASE2_CLASSES,
        "short_class_names": PHASE2_SHORT_CLASSES,
        "has_pixel_masks": True,
        "default_epochs": 15,
    },
}

PHASE_CONFIG: Final[dict[str, Any]] = PHASE_SPECS[ACTIVE_PHASE]
NUM_CLASSES: Final[int] = int(PHASE_CONFIG["num_classes"])
CLASS_NAMES: Final[dict[int, str]] = dict(PHASE_CONFIG["class_names"])
SHORT_CLASS_NAMES: Final[dict[int, str]] = dict(PHASE_CONFIG["short_class_names"])

# ------------------------------------------------------------------------------
# 3. DIRECTORY PATHS (Phase-scoped processed/report outputs prevent overwrites)
# ------------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
RAW_PHASE_DIR: Final[Path] = RAW_DATA_DIR / str(PHASE_CONFIG["raw_subdir"])
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
CHECKPOINTS_DIR: Final[Path] = MODELS_DIR / f"checkpoints_phase{ACTIVE_PHASE}"
VISUALIZATIONS_DIR: Final[Path] = PROJECT_ROOT / "visualizations"
PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / f"phase{ACTIVE_PHASE}"
CROSS_PHASE_VISUALIZATIONS_DIR: Final[Path] = VISUALIZATIONS_DIR / "cross_phase"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
GENERATED_REPORTS_DIR: Final[Path] = REPORTS_DIR / "generated"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"


def cache_image_dir(phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"cache_256_phase{p}"


def cache_mask_dir(phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"masks_256_phase{p}"


def profile_manifest_path(phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"image_profile_phase{p}.parquet"


def splits_manifest_path(phase: str | None = None, ext: str = "parquet") -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"splits_phase{p}.{ext.lstrip('.')}"


def handcrafted_features_path(phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"handcrafted_features_phase{p}.parquet"


def embedding_cache_path(backbone_slug: str, phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"embeddings_{backbone_slug}_phase{p}.npz"


def model_checkpoint_path(slug: str, phase: str | None = None, tag: str = "best") -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return MODELS_DIR / f"{slug}_phase{p}_{tag}.pt"


def model_artifact_path(slug: str, phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return MODELS_DIR / f"{slug}_phase{p}.joblib"


def oof_predictions_path(slug: str, phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return PROCESSED_DATA_DIR / f"preds_{slug}_phase{p}.parquet"


def onnx_model_path(quantized: bool = False, phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    suffix = "_int8" if quantized else ""
    return MODELS_DIR / f"champion_phase{p}{suffix}.onnx"


def phase_report_path(stem: str, ext: str = "csv", phase: str | None = None) -> Path:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return GENERATED_REPORTS_DIR / f"{stem}_phase{p}.{ext.lstrip('.')}"


def phase_log_stem(script_name: str, phase: str | None = None) -> str:
    p = ACTIVE_PHASE if phase is None else str(phase).strip()
    return f"{script_name}_phase{p}"


PROVENANCE_MANIFEST_PATH: Final[Path] = RAW_DATA_DIR / f"provenance_manifest_phase{ACTIVE_PHASE}.json"
VALIDATION_REPORT_MD: Final[Path] = GENERATED_REPORTS_DIR / f"data_validation_report_phase{ACTIVE_PHASE}.md"
LEADERBOARD_CSV: Final[Path] = GENERATED_REPORTS_DIR / "model_leaderboard_all_phases.csv"
TEST_FINALISTS_SUMMARY_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"test_finalists_summary_phase{ACTIVE_PHASE}.json"
LEARNING_CURVE_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"learning_curve_phase{ACTIVE_PHASE}.csv"
ROBUSTNESS_AUDIT_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"robustness_audit_phase{ACTIVE_PHASE}.csv"
ROBUSTNESS_AUDIT_MD: Final[Path] = GENERATED_REPORTS_DIR / f"robustness_audit_phase{ACTIVE_PHASE}.md"
ONNX_BENCHMARK_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"onnx_benchmark_phase{ACTIVE_PHASE}.json"
WHAT_IF_CSV: Final[Path] = GENERATED_REPORTS_DIR / f"what_if_simulation_phase{ACTIVE_PHASE}.csv"
WHAT_IF_JSON: Final[Path] = GENERATED_REPORTS_DIR / f"what_if_simulation_phase{ACTIVE_PHASE}.json"

# ------------------------------------------------------------------------------
# 4. DEEP VISION BACKBONE REGISTRY (6 Diverse Families across CNNs + Hybrid ViT)
# ------------------------------------------------------------------------------
BACKBONE_REGISTRY: Final[dict[str, dict[str, Any]]] = {
    "mobilenet": {
        "slug": "cnn_mobilenetv3_large",
        "timm_name": "mobilenetv3_large_100",
        "display_name": "CNN: MobileNetV3-Large",
        "family": "MobileNet",
        "lr_head": 1.5e-3,
        "lr_backbone": 2.0e-4,
    },
    "resnet": {
        "slug": "cnn_resnet34",
        "timm_name": "resnet34",
        "display_name": "CNN: ResNet-34",
        "family": "ResNet",
        "lr_head": 1.2e-3,
        "lr_backbone": 1.5e-4,
    },
    "densenet": {
        "slug": "cnn_densenet121",
        "timm_name": "densenet121",
        "display_name": "CNN: DenseNet-121",
        "family": "DenseNet",
        "lr_head": 1.2e-3,
        "lr_backbone": 1.5e-4,
    },
    "efficientnet": {
        "slug": "cnn_efficientnet_b0",
        "timm_name": "efficientnet_b0",
        "display_name": "CNN: EfficientNet-B0",
        "family": "EfficientNet",
        "lr_head": 1.5e-3,
        "lr_backbone": 2.0e-4,
    },
    "convnext": {
        "slug": "cnn_convnext_tiny",
        "timm_name": "convnext_tiny",
        "display_name": "ConvNeXt: ConvNeXt-Tiny",
        "family": "ConvNeXt",
        "lr_head": 1.0e-3,
        "lr_backbone": 1.0e-4,
    },
    "vision_transformer": {
        "slug": "vit_mobilevit_s",
        "timm_name": "mobilevit_s",
        "display_name": "ViT: MobileViT-S (Hybrid Attention)",
        "family": "VisionTransformer",
        "lr_head": 1.2e-3,
        "lr_backbone": 1.5e-4,
    },
}

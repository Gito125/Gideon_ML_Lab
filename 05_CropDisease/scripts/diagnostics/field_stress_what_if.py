# ==============================================================================
# FILE: scripts/diagnostics/field_stress_what_if.py
# PURPOSE: Photometric field-stress simulator: apply realistic smartphone
#          degradations (harsh sun glare, deep shadow, motion/focus blur, low-
#          end JPEG compression, off-center framing) to untouched test images
#          and measure how ONNX CPU Macro-F1 & ECE respond.
# ==============================================================================

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import softmax

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLASS_NAMES,
    CPU_THREADS,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PROJECT_NAME,
    RANDOM_SEED,
    WHAT_IF_CSV,
    WHAT_IF_JSON,
    onnx_model_path,
    phase_log_stem,
)
from scripts.evaluation.metrics import compute_classification_metrics
from scripts.evaluation.splits import load_vision_splits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

build_eval_transforms = importlib.import_module("scripts.feature_engineering.02_augmentations").build_eval_transforms


def _jpeg_compress(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def run_field_stress_what_if(max_test_images: int = 400) -> pd.DataFrame:
    logger = get_file_logger(__name__, phase_log_stem("field_stress_what_if"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    onnx_path = onnx_model_path(quantized=False)
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing {onnx_path}. Run export_and_benchmark_onnx.py first.")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CPU_THREADS
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    splits = load_vision_splits(ACTIVE_PHASE)
    test_df = splits.test
    if len(test_df) > max_test_images:
        test_df = pd.concat(
            [
                g.sample(max(5, int(round(len(g) / len(splits.test) * max_test_images))), random_state=RANDOM_SEED)
                for _, g in test_df.groupby("label", sort=True)
            ],
            ignore_index=True,
        )

    tf = build_eval_transforms()
    y_true = test_df["label"].to_numpy(dtype=int)
    raw_imgs = [Image.open(PROJECT_ROOT / str(p)).convert("RGB") for p in test_df["cache_path"]]

    scenarios: list[tuple[str, Callable[[Image.Image], Image.Image]]] = [
        ("Baseline (Clean Field Capture)", lambda im: im),
        ("Harsh Midday Sun Glare (+45% Brightness)", lambda im: ImageEnhance.Brightness(im).enhance(1.45)),
        ("Deep Canopy Shadow (-45% Brightness)", lambda im: ImageEnhance.Brightness(im).enhance(0.55)),
        ("Hand-Held Focus Blur (Gaussian r=2.0)", lambda im: im.filter(ImageFilter.GaussianBlur(radius=2.0))),
        ("Severe Motion/Defocus Blur (Gaussian r=3.5)", lambda im: im.filter(ImageFilter.GaussianBlur(radius=3.5))),
        ("2G WhatsApp Low-Bitrate Compression (JPEG q=15)", lambda im: _jpeg_compress(im, 15)),
    ]

    rows: list[dict[str, Any]] = []
    base_f1: float | None = None
    for name, perturb in scenarios:
        tensors = np.stack([tf(perturb(im)).numpy() for im in raw_imgs], axis=0)
        chunks = []
        for i in range(0, len(tensors), 32):
            chunks.append(softmax(sess.run(None, {"input": tensors[i : i + 32]})[0], axis=1))
        probs = np.vstack(chunks)
        m = compute_classification_metrics(y_true, probs, CLASS_NAMES)
        if base_f1 is None:
            base_f1 = m["macro_f1"]
        rows.append(
            {
                "scenario": name,
                "n_images": len(y_true),
                "macro_f1": m["macro_f1"],
                "delta_macro_f1": round(m["macro_f1"] - base_f1, 5),
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
                "ece": m["ece"],
            }
        )

    for im in raw_imgs:
        im.close()

    res_df = pd.DataFrame(rows)
    res_df.to_csv(WHAT_IF_CSV, index=False)
    WHAT_IF_JSON.write_text(json.dumps({"phase": ACTIVE_PHASE, "scenarios": rows}, indent=2), encoding="utf-8")

    print_banner(
        f"{PROJECT_NAME} - Photometric Field-Stress What-If Simulator",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]", f"Sample Size  : {len(y_true)} stratified test images"],
    )
    table = make_table(
        f"Field-Stress Resilience Curve (Phase {ACTIVE_PHASE})",
        [
            ("Scenario", "left", "bold cyan"),
            ("Macro-F1", "right", "bold green"),
            ("Delta F1", "right", "magenta"),
            ("Top-1 Acc", "right", "white"),
            ("ECE", "right", "yellow"),
        ],
    )
    for r in rows:
        table.add_row(
            str(r["scenario"]),
            f"{r['macro_f1']:.4f}",
            f"{r['delta_macro_f1']:+.4f}",
            f"{r['accuracy']:.4f}",
            f"{r['ece']:.4f}",
        )
    console.print(table)
    logger.info("field_stress_scenarios=%d | saved=%s", len(rows), WHAT_IF_JSON)
    return res_df


if __name__ == "__main__":
    run_field_stress_what_if()

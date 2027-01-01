# ==============================================================================
# FILE: scripts/diagnostics/predict_crop_disease.py
# PURPOSE: Pure ONNXRuntime CPU inference CLI (supports single image path or
#          sample test images, plus optional 4-view TTA and low-confidence
#          extension-officer warning).
# ==============================================================================

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.special import softmax

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLASS_NAMES,
    CPU_THREADS,
    PHASE_CONFIG,
    PROJECT_NAME,
    RESPONSIBLE_USE_NOTICE,
    onnx_model_path,
    splits_manifest_path,
)
from scripts.utils.terminal_ui import console, make_table, print_banner

_aug = importlib.import_module("scripts.feature_engineering.02_augmentations")
build_eval_transforms = _aug.build_eval_transforms
build_tta_tensor_stack = _aug.build_tta_tensor_stack


def predict_single_image_onnx(
    image_path: Path,
    sess: ort.InferenceSession,
    use_tta: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        if use_tta:
            x_np = build_tta_tensor_stack(rgb).numpy()
        else:
            x_np = build_eval_transforms()(rgb).unsqueeze(0).numpy()

    logits = sess.run(None, {"input": x_np})[0]
    probs_views = softmax(logits, axis=1)
    probs = np.mean(probs_views, axis=0)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(np.argmax(probs))
    conf = float(probs[pred_idx])
    return {
        "image": image_path.name,
        "pred_label": pred_idx,
        "pred_class": CLASS_NAMES[pred_idx],
        "confidence": round(conf, 4),
        "needs_human_review": conf < 0.55,
        "latency_ms": round(latency_ms, 2),
        "probabilities": {CLASS_NAMES[k]: round(float(probs[k]), 4) for k in range(len(probs))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose crop leaf or root images on CPU via ONNXRuntime.")
    parser.add_argument("--image", type=str, default="", help="Path to an image file (defaults to 6 test samples).")
    parser.add_argument("--tta", action="store_true", help="Enable 4-view Test-Time Augmentation.")
    parser.add_argument("--top", type=int, default=6, help="Number of sample test images when --image is omitted.")
    args = parser.parse_args()

    onnx_path = onnx_model_path(quantized=False)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}. Run export_and_benchmark_onnx.py first.")

    meta_path = onnx_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CPU_THREADS
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    print_banner(
        f"{PROJECT_NAME} - ONNX CPU Disease Diagnostic CLI",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"ONNX Model   : {onnx_path.name} ({meta.get('display_name', 'Champion')})",
            f"Notice       : {RESPONSIBLE_USE_NOTICE}",
        ],
    )

    targets: list[tuple[Path, str]] = []
    if args.image:
        targets.append((Path(args.image), "User Input"))
    else:
        df = pd.read_parquet(splits_manifest_path())
        test_df = df[df["split"] == "test"].groupby("label", group_keys=False).head(max(1, args.top // 4)).head(args.top)
        for _, r in test_df.iterrows():
            targets.append((PROJECT_ROOT / str(r["cache_path"]), str(r["class_name"])))

    table = make_table(
        f"ONNX CPU Predictions ({'4-View TTA' if args.tta else 'Single Center-Crop'})",
        [
            ("Image", "left", "cyan"),
            ("True Class", "left", "dim"),
            ("Predicted Diagnosis", "left", "bold green"),
            ("Confidence", "right", "yellow"),
            ("Review Flag", "center", "magenta"),
            ("Latency", "right", "white"),
        ],
    )
    for img_p, true_cls in targets:
        res = predict_single_image_onnx(img_p, sess, use_tta=args.tta)
        flag = "REVIEW" if res["needs_human_review"] else "OK"
        table.add_row(
            res["image"],
            true_cls,
            str(res["pred_class"]),
            f"{res['confidence'] * 100.0:.1f}%",
            flag,
            f"{res['latency_ms']:.1f} ms",
        )
    console.print(table)


if __name__ == "__main__":
    main()

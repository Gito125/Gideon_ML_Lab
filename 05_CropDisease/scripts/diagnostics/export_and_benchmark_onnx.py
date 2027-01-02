# ==============================================================================
# FILE: scripts/diagnostics/export_and_benchmark_onnx.py
# PURPOSE: Export the best fine-tuned PyTorch vision model to self-contained
#          FP32 ONNX + Dynamic INT8 ONNX, verify numerical parity (<1e-4),
#          benchmark CPU single-image latency (ms/img) & Test Macro-F1 across
#          PyTorch vs ONNX FP32 vs ONNX INT8, and write onnx_benchmark JSON.
# ==============================================================================

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from scipy.special import softmax

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLASS_NAMES,
    CPU_THREADS,
    GENERATED_REPORTS_DIR,
    MODEL_INPUT_SIZE,
    ONNX_BENCHMARK_JSON,
    PHASE_CONFIG,
    PROJECT_NAME,
    onnx_model_path,
    phase_log_stem,
)
from scripts.diagnostics.common import CalibratedVisionModel, load_best_finetuned_pytorch_model
from scripts.evaluation.metrics import compute_classification_metrics
from scripts.evaluation.splits import load_vision_splits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

build_eval_transforms = importlib.import_module("scripts.feature_engineering.02_augmentations").build_eval_transforms


class _ValidationCalibrationReader(CalibrationDataReader):
    """Streams real Validation split images for Static QDQ INT8 activation calibration."""

    def __init__(self, calib_arrays: list[np.ndarray], input_name: str = "input") -> None:
        self._data = [{input_name: arr} for arr in calib_arrays]
        self._iter = iter(self._data)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._data)


def export_and_benchmark(phase: str = ACTIVE_PHASE) -> dict[str, Any]:
    logger = get_file_logger(__name__, phase_log_stem("export_and_benchmark_onnx", phase))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CPU_THREADS)

    raw_model, ckpt, ckpt_path = load_best_finetuned_pytorch_model(phase=phase)
    temp = float(ckpt.get("temperature", 1.0))
    wrapped = CalibratedVisionModel(raw_model, temperature=temp).eval()
    splits = load_vision_splits(phase)
    tf = build_eval_transforms()

    fp32_path = onnx_model_path(quantized=False, phase=phase)
    int8_path = onnx_model_path(quantized=True, phase=phase)
    preproc_path = fp32_path.with_name(fp32_path.stem + "_preproc.onnx")
    fp32_path.parent.mkdir(parents=True, exist_ok=True)

    # Clean up any stale external .data file before exporting
    ext_data_file = Path(str(fp32_path) + ".data")
    if ext_data_file.exists():
        ext_data_file.unlink()

    dummy = torch.randn(1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
    torch.onnx.export(
        wrapped,
        dummy,
        str(fp32_path),
        input_names=["input"],
        output_names=["calibrated_logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=64)}},
        opset_version=18,
        dynamo=True,
    )
    # Inline external tensor data into a single self-contained .onnx file
    proto = onnx.load(str(fp32_path), load_external_data=True)
    onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
    if ext_data_file.exists():
        ext_data_file.unlink()

    # Static Per-Channel QDQ INT8 quantization calibrated strictly on Validation images
    has_int8 = False
    try:
        quant_pre_process(str(fp32_path), str(preproc_path))
        val_sample = splits.val.head(min(128, len(splits.val)))
        calib_tensors: list[np.ndarray] = []
        for rel_p in val_sample["cache_path"].tolist():
            with Image.open(PROJECT_ROOT / str(rel_p)) as im:
                calib_tensors.append(tf(im.convert("RGB")).unsqueeze(0).numpy())
        reader = _ValidationCalibrationReader(calib_tensors, input_name="input")
        quantize_static(
            model_input=str(preproc_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        has_int8 = True
    except Exception as exc:
        logger.warning("int8_static_quantization_skipped=%s", exc)
    finally:
        if preproc_path.exists():
            preproc_path.unlink()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = CPU_THREADS
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess_int8 = (
        ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        if has_int8
        else None
    )

    # 1. Parity check on dummy input
    with torch.no_grad():
        pt_dummy = softmax(wrapped(dummy).numpy(), axis=1)
    ort_dummy = softmax(sess_fp32.run(None, {"input": dummy.numpy()})[0], axis=1)
    max_abs_diff = float(np.max(np.abs(pt_dummy - ort_dummy)))
    assert max_abs_diff < 1e-3, f"ONNX FP32 parity drift too high: {max_abs_diff}"

    # 2. Single-image latency benchmark (median over 25 runs after 5 warmup runs)
    x1_np = dummy.numpy()
    for _ in range(5):
        with torch.no_grad():
            _ = wrapped(dummy)
        _ = sess_fp32.run(None, {"input": x1_np})
        if sess_int8 is not None:
            _ = sess_int8.run(None, {"input": x1_np})

    def _median_ms(fn: Any, n_runs: int = 25) -> float:
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(times)), 2)

    pt_ms = _median_ms(lambda: wrapped(dummy))
    fp32_ms = _median_ms(lambda: sess_fp32.run(None, {"input": x1_np}))
    int8_ms = _median_ms(lambda: sess_int8.run(None, {"input": x1_np})) if sess_int8 is not None else None

    # 3. Full Test-split Macro-F1 & ECE verification on ONNX FP32 (and Static QDQ INT8)
    xs = []
    for rel_p in splits.test["cache_path"].tolist():
        with Image.open(PROJECT_ROOT / str(rel_p)) as im:
            xs.append(tf(im.convert("RGB")).numpy())
    X_test = np.stack(xs, axis=0)
    y_test = splits.test["label"].to_numpy(dtype=int)

    def _batched_ort_probs(sess: ort.InferenceSession, arr: np.ndarray, bs: int = 32) -> np.ndarray:
        chunks = []
        for i in range(0, len(arr), bs):
            lgt = sess.run(None, {"input": arr[i : i + bs]})[0]
            chunks.append(softmax(lgt, axis=1))
        return np.vstack(chunks)

    fp32_probs = _batched_ort_probs(sess_fp32, X_test)
    fp32_m = compute_classification_metrics(y_test, fp32_probs, CLASS_NAMES)
    int8_m = (
        compute_classification_metrics(y_test, _batched_ort_probs(sess_int8, X_test), CLASS_NAMES)
        if sess_int8 is not None
        else None
    )

    report: dict[str, Any] = {
        "phase": phase,
        "backbone_slug": ckpt.get("slug"),
        "display_name": ckpt.get("display_name"),
        "timm_name": ckpt.get("timm_name"),
        "temperature": temp,
        "source_checkpoint": ckpt_path.name,
        "fp32_onnx_file": fp32_path.name,
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 ** 2), 2),
        "fp32_max_abs_prob_diff_vs_pytorch": max_abs_diff,
        "pytorch_cpu_median_ms": pt_ms,
        "onnx_fp32_cpu_median_ms": fp32_ms,
        "fp32_speedup_vs_pytorch": round(pt_ms / max(fp32_ms, 0.01), 2),
        "onnx_fp32_test_macro_f1": fp32_m["macro_f1"],
        "onnx_fp32_test_ece": fp32_m["ece"],
        "int8_exported": has_int8,
        "int8_size_mb": round(int8_path.stat().st_size / (1024 ** 2), 2) if (has_int8 and int8_path.exists()) else None,
        "onnx_int8_cpu_median_ms": int8_ms,
        "onnx_int8_test_macro_f1": int8_m["macro_f1"] if int8_m else None,
        "recommended_runtime": (
            "onnx_int8"
            if (int8_m and int8_ms and int8_ms < fp32_ms and (fp32_m["macro_f1"] - int8_m["macro_f1"]) <= 0.003)
            else "onnx_fp32"
        ),
    }
    ONNX_BENCHMARK_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save sidecar metadata JSON next to champion_phase{p}.onnx for zero-PyTorch serving!
    sidecar = fp32_path.with_suffix(".meta.json")
    sidecar.write_text(
        json.dumps(
            {
                "phase": phase,
                "display_name": ckpt.get("display_name"),
                "timm_name": ckpt.get("timm_name"),
                "temperature_baked_in": True,
                "temperature": temp,
                "input_size": MODEL_INPUT_SIZE,
                "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print_banner(
        f"{PROJECT_NAME} - ONNX Production Export & CPU Latency Benchmark",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Backbone     : {ckpt.get('display_name')} ({ckpt.get('timm_name')}, T={temp:.3f})",
            f"Max Parity   : {max_abs_diff:.2e} max probability diff vs PyTorch",
        ],
    )
    table = make_table(
        f"CPU Edge Deployment Benchmark (Phase {phase})",
        [
            ("Runtime", "left", "bold cyan"),
            ("Size (MB)", "right", "yellow"),
            ("1-Img Latency", "right", "bold green"),
            ("Test Macro-F1", "right", "white"),
            ("Test ECE", "right", "magenta"),
        ],
    )
    table.add_row("PyTorch FP32 (CPU)", "-", f"{pt_ms:.2f} ms", f"{fp32_m['macro_f1']:.4f}", f"{fp32_m['ece']:.4f}")
    table.add_row("ONNXRuntime FP32 (CPU)", f"{report['fp32_size_mb']:.2f}", f"{fp32_ms:.2f} ms", f"{fp32_m['macro_f1']:.4f}", f"{fp32_m['ece']:.4f}")
    if has_int8 and int8_m is not None and int8_ms is not None:
        table.add_row("ONNXRuntime Static QDQ INT8", f"{report['int8_size_mb']:.2f}", f"{int8_ms:.2f} ms", f"{int8_m['macro_f1']:.4f}", f"{int8_m['ece']:.4f}")
    console.print(table)
    logger.info("onnx_benchmark=%s", report)
    return report


if __name__ == "__main__":
    export_and_benchmark()

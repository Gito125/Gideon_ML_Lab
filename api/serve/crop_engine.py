"""Live ONNX CPU inference engine for 05_CropDisease (Phases 1 & 2).

Runs inside 05_CropDisease/.venv (Python 3.12 with onnxruntime, Pillow, scipy)
to serve sub-40ms leaf and root disease diagnostics plus real-time photometric
field-stress perturbations (glare, shadow, focus blur, 2G JPEG compression).
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import softmax

REPO_ROOT = Path(__file__).resolve().parents[2]
CROP_ROOT = REPO_ROOT / "05_CropDisease"
WEB_SAMPLES_DIR = REPO_ROOT / "web/public/data/crop/samples"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "leaf": {
        "phase": "1",
        "onnx_file": "champion_phase1.onnx",
        "meta_file": "champion_phase1.meta.json",
        "classes": [
            {"index": 0, "code": "CBB", "label": "Cassava Bacterial Blight (CBB)"},
            {"index": 1, "code": "CBSD", "label": "Cassava Brown Streak Disease (CBSD)"},
            {"index": 2, "code": "CGM", "label": "Cassava Green Mottle (CGM)"},
            {"index": 3, "code": "CMD", "label": "Cassava Mosaic Disease (CMD)"},
            {"index": 4, "code": "Healthy", "label": "Healthy"},
        ],
    },
    "root": {
        "phase": "2",
        "onnx_file": "champion_phase2.onnx",
        "meta_file": "champion_phase2.meta.json",
        "classes": [
            {"index": 0, "code": "Healthy", "label": "Healthy / Trace (<1% necrosis)"},
            {"index": 1, "code": "Mild", "label": "Mild Necrosis (1-5% root area)"},
            {"index": 2, "code": "Moderate", "label": "Moderate Necrosis (5-15% root area)"},
            {"index": 3, "code": "Severe", "label": "Severe Necrosis (>=15% root area)"},
        ],
    },
}


def _preprocess_center_crop(im: Image.Image, image_size: int = 224) -> np.ndarray:
    resize_to = int(round(image_size * 256 / 224))
    resized = im.resize((resize_to, resize_to), Image.Resampling.BILINEAR)
    left = (resize_to - image_size) // 2
    top = (resize_to - image_size) // 2
    cropped = resized.crop((left, top, left + image_size, top + image_size))
    arr = np.asarray(cropped, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def _build_tensor_batch(im: Image.Image, use_tta: bool = False) -> np.ndarray:
    base = _preprocess_center_crop(im)
    if not use_tta:
        return base[np.newaxis, ...]
    views = [
        base,
        _preprocess_center_crop(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        _preprocess_center_crop(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)),
        _preprocess_center_crop(im.rotate(90)),
    ]
    return np.stack(views, axis=0)


def apply_photometric_stress(
    im: Image.Image,
    brightness_factor: float = 1.0,
    blur_radius: float = 0.0,
    jpeg_quality: int = 100,
) -> Image.Image:
    out = im.convert("RGB")
    if abs(brightness_factor - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(float(np.clip(brightness_factor, 0.35, 1.85)))
    if blur_radius > 1e-3:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(np.clip(blur_radius, 0.0, 4.0))))
    if int(jpeg_quality) < 100:
        q = int(np.clip(jpeg_quality, 10, 100))
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


class CropEngine:
    """Lazy-cached ONNXRuntime CPU diagnostic engine for leaf and root models."""

    def __init__(self) -> None:
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._metas: dict[str, dict[str, Any]] = {}

    def loaded_datasets(self) -> list[str]:
        return sorted(self._sessions.keys())

    def _get_session(self, dataset: str) -> tuple[ort.InferenceSession, dict[str, Any]]:
        if dataset not in DATASET_SPECS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected 'leaf' or 'root'.")
        if dataset not in self._sessions:
            spec = DATASET_SPECS[dataset]
            onnx_p = CROP_ROOT / "models" / spec["onnx_file"]
            meta_p = CROP_ROOT / "models" / spec["meta_file"]
            if not onnx_p.exists():
                raise FileNotFoundError(f"ONNX model not found: {onnx_p}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._sessions[dataset] = ort.InferenceSession(
                str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._metas[dataset] = (
                json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            )
        return self._sessions[dataset], self._metas[dataset]

    def _resolve_image(self, dataset: str, sample_id: str | None, image_base64: str | None) -> Image.Image:
        if image_base64:
            raw = image_base64.split(",", 1)[-1]
            data = base64.b64decode(raw)
            if len(data) > 6 * 1024 * 1024:
                raise ValueError("Uploaded image exceeds 6 MB limit.")
            return Image.open(io.BytesIO(data)).convert("RGB")

        if not sample_id:
            raise ValueError("Provide either sample_id or image_base64.")

        safe_id = Path(sample_id).name
        web_sample = WEB_SAMPLES_DIR / f"{safe_id}.webp"
        if web_sample.exists():
            return Image.open(web_sample).convert("RGB")

        phase = DATASET_SPECS[dataset]["phase"]
        cache_p = CROP_ROOT / f"data/processed/cache_256_phase{phase}" / safe_id
        if cache_p.exists():
            return Image.open(cache_p).convert("RGB")

        raise ValueError(f"Sample image '{safe_id}' not found for dataset '{dataset}'.")

    def _infer_probs(self, sess: ort.InferenceSession, im: Image.Image, use_tta: bool) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        batch = _build_tensor_batch(im, use_tta=use_tta)
        logits = sess.run(None, {"input": batch})[0]
        probs = np.mean(softmax(logits, axis=1), axis=0)
        ms = (time.perf_counter() - t0) * 1000.0
        return probs, ms

    def diagnose(
        self,
        dataset: str,
        sample_id: str | None = None,
        image_base64: str | None = None,
        brightness_factor: float = 1.0,
        blur_radius: float = 0.0,
        jpeg_quality: int = 100,
        use_tta: bool = False,
    ) -> dict[str, Any]:
        sess, meta = self._get_session(dataset)
        spec = DATASET_SPECS[dataset]
        clean_im = self._resolve_image(dataset, sample_id=sample_id, image_base64=image_base64)

        base_probs, base_ms = self._infer_probs(sess, clean_im, use_tta=use_tta)
        stressed_im = apply_photometric_stress(
            clean_im,
            brightness_factor=brightness_factor,
            blur_radius=blur_radius,
            jpeg_quality=jpeg_quality,
        )
        adj_probs, adj_ms = self._infer_probs(sess, stressed_im, use_tta=use_tta)

        def _format_pred(p: np.ndarray, ms: float) -> dict[str, Any]:
            top_idx = int(np.argmax(p))
            conf = float(p[top_idx])
            return {
                "pred_index": top_idx,
                "pred_code": spec["classes"][top_idx]["code"],
                "pred_label": spec["classes"][top_idx]["label"],
                "confidence": round(conf, 4),
                "needs_human_review": conf < 0.55,
                "latency_ms": round(ms, 2),
                "probs": [round(float(x), 5) for x in p],
            }

        return {
            "dataset": dataset,
            "sample_id": sample_id or "uploaded_photo",
            "model_name": str(meta.get("display_name", f"ONNX FP32 ({spec['onnx_file']})")),
            "use_tta": bool(use_tta),
            "stress": {
                "brightness_factor": round(float(np.clip(brightness_factor, 0.35, 1.85)), 2),
                "blur_radius": round(float(np.clip(blur_radius, 0.0, 4.0)), 2),
                "jpeg_quality": int(np.clip(jpeg_quality, 10, 100)),
            },
            "baseline": _format_pred(base_probs, base_ms),
            "stressed": _format_pred(adj_probs, adj_ms),
        }

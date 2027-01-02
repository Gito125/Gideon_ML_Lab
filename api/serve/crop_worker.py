"""Isolated worker subprocess for 05_CropDisease (Phases 1 & 2, ONNX CPU).

Executed under 05_CropDisease/.venv/bin/python (Python 3.12 with onnxruntime)
by api/serve/main.py so ONNXRuntime runs cleanly alongside Python 3.15 workers.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from api.serve.crop_engine import CropEngine  # noqa: E402


def main() -> None:
    engine: CropEngine | None = None

    def get_engine() -> CropEngine:
        nonlocal engine
        if engine is None:
            engine = CropEngine()
        return engine

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            payload = req.get("payload") or {}
            if op == "ping":
                eng = get_engine()
                resp = {"ok": True, "data": {"loaded_datasets": eng.loaded_datasets()}}
            elif op == "diagnose":
                eng = get_engine()
                data = eng.diagnose(
                    dataset=str(payload.get("dataset", "leaf")),
                    sample_id=payload.get("sample_id"),
                    image_base64=payload.get("image_base64"),
                    brightness_factor=float(payload.get("brightness_factor", 1.0)),
                    blur_radius=float(payload.get("blur_radius", 0.0)),
                    jpeg_quality=int(payload.get("jpeg_quality", 100)),
                    use_tta=bool(payload.get("use_tta", False)),
                )
                resp = {"ok": True, "data": data}
            else:
                resp = {"ok": False, "status": 400, "error": f"Unknown operation '{op}'."}
        except ValueError as exc:
            resp = {"ok": False, "status": 422, "error": str(exc)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "status": 500, "error": f"Diagnosis failed: {exc}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

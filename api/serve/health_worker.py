"""Isolated worker subprocess for 02_HealthML (Phases 1 & 2).

Reads newline-delimited JSON commands from stdin and writes JSON responses to stdout.
Isolates 02_HealthML's `scripts` package from 01_EPL_Predictor and 03_ShopML.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from api.serve.health_engine import HealthEngine  # noqa: E402


def main() -> None:
    engine: HealthEngine | None = None

    def get_engine() -> HealthEngine:
        nonlocal engine
        if engine is None:
            engine = HealthEngine()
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
            elif op == "predict":
                eng = get_engine()
                data = eng.predict(
                    dataset=str(payload.get("dataset", "")),
                    fields=dict(payload.get("fields") or {}),
                )
                resp = {"ok": True, "data": data}
            else:
                resp = {"ok": False, "status": 400, "error": f"Unknown operation '{op}'."}
        except ValueError as exc:
            resp = {"ok": False, "status": 422, "error": str(exc)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "status": 500, "error": f"Prediction failed: {exc}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

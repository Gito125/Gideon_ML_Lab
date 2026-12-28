"""Isolated worker subprocess for 03_ShopML (Phases 1, 2 & 3).

Reads newline-delimited JSON commands from stdin and writes JSON responses to stdout.
Isolates 03_ShopML's `scripts` package from 01_EPL_Predictor and 02_HealthML.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from api.serve.shop_engine import ShopEngine  # noqa: E402


def main() -> None:
    engine: ShopEngine | None = None

    def get_engine() -> ShopEngine:
        nonlocal engine
        if engine is None:
            engine = ShopEngine()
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
            elif op == "recommend":
                eng = get_engine()
                data = eng.recommend(
                    dataset=str(payload.get("dataset", "")),
                    item_indices=list(payload.get("item_indices") or []),
                    k=int(payload.get("k", 8)),
                )
                resp = {"ok": True, "data": data}
            else:
                resp = {"ok": False, "status": 400, "error": f"Unknown operation '{op}'."}
        except ValueError as exc:
            resp = {"ok": False, "status": 422, "error": str(exc)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "status": 500, "error": f"Recommendation failed: {exc}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

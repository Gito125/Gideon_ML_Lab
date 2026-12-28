"""Isolated worker subprocess for 01_EPL_Predictor (Phase 3).

Reads newline-delimited JSON commands from stdin and writes JSON responses to stdout.
Isolates 01_EPL_Predictor's `scripts` package from 02_HealthML and 03_ShopML.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from api.serve.football_engine import FootballEngine  # noqa: E402


def main() -> None:
    engine: FootballEngine | None = None

    def get_engine() -> FootballEngine:
        nonlocal engine
        if engine is None:
            engine = FootballEngine()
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
                resp = {
                    "ok": True,
                    "data": {
                        "loaded": True,
                        "model_name": eng.champion_name,
                        "season": "2025-26",
                        "cutoff_date": eng.cutoff_date,
                        "n_clubs": len(eng.clubs),
                    },
                }
            elif op == "match":
                eng = get_engine()
                data = eng.predict_match(**payload)
                resp = {"ok": True, "data": data}
            elif op == "season":
                eng = get_engine()
                data = eng.simulate_season(**payload)
                resp = {"ok": True, "data": data}
            elif op == "refresh_projection":
                eng = get_engine()
                data = eng.refresh_live_projection(**payload)
                resp = {"ok": True, "data": data}
            else:
                resp = {"ok": False, "error": f"Unknown operation '{op}'."}
        except ValueError as exc:
            resp = {"ok": False, "status": 422, "error": str(exc)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "status": 500, "error": f"Prediction failed: {exc}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

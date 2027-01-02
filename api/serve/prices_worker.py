"""Isolated worker subprocess for 04_AgriPrices (Phases 1 & 2, horizons 1, 3, 6).

Reads newline-delimited JSON commands from stdin and writes JSON responses to stdout.
Isolates 04_AgriPrices's `scripts` package from all other ML projects.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from api.serve.prices_engine import PricesEngine  # noqa: E402


def main() -> None:
    engine: PricesEngine | None = None

    def get_engine() -> PricesEngine:
        nonlocal engine
        if engine is None:
            engine = PricesEngine()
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
                resp = {"ok": True, "data": {"loaded_keys": eng.loaded_keys()}}
            elif op == "forecast":
                eng = get_engine()
                data = eng.forecast(
                    dataset=str(payload.get("dataset", "uganda")),
                    series_id=str(payload.get("series_id", "")),
                    horizon=int(payload.get("horizon", 1)),
                    local_shock_pct=float(payload.get("local_shock_pct", 0.0)),
                    regional_shock_pct=float(payload.get("regional_shock_pct", 0.0)),
                    fx_shock_pct=float(payload.get("fx_shock_pct", 0.0)),
                )
                resp = {"ok": True, "data": data}
            else:
                resp = {"ok": False, "status": 400, "error": f"Unknown operation '{op}'."}
        except ValueError as exc:
            resp = {"ok": False, "status": 422, "error": str(exc)}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "status": 500, "error": f"Forecast failed: {exc}"}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

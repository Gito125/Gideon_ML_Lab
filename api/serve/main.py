"""Local FastAPI server for Gideon ML Lab (port 8000).

Allows local browser clients on the same machine or private LAN.
Delegates each ML project to its own lazy-loaded worker subprocess so the
project `scripts` packages never collide in memory.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
FOOTBALL_WORKER_SCRIPT = Path(__file__).resolve().parent / "football_worker.py"
HEALTH_WORKER_SCRIPT = Path(__file__).resolve().parent / "health_worker.py"
SHOP_WORKER_SCRIPT = Path(__file__).resolve().parent / "shop_worker.py"
PRICES_WORKER_SCRIPT = Path(__file__).resolve().parent / "prices_worker.py"
CROP_WORKER_SCRIPT = Path(__file__).resolve().parent / "crop_worker.py"

PRICES_VENV_PYTHON = REPO_ROOT / "04_AgriPrices/.venv/bin/python"
CROP_VENV_PYTHON = REPO_ROOT / "05_CropDisease/.venv/bin/python"


class SubprocessWorker:
    """Thread-safe persistent JSON-line worker subprocess."""

    def __init__(self, script_path: Path, python_executable: Path | None = None) -> None:
        self._script_path = script_path
        self._python = (
            str(python_executable)
            if python_executable is not None and python_executable.exists()
            else sys.executable
        )
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.loaded = False

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [self._python, str(self._script_path)],
                cwd=str(REPO_ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._proc

    def call(self, op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"op": op, "payload": payload or {}}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise HTTPException(status_code=500, detail=f"Worker exited unexpectedly: {err[:300]}")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise HTTPException(
                    status_code=int(resp.get("status", 500)),
                    detail=str(resp.get("error", "Unknown worker error")),
                )
            self.loaded = True
            return resp["data"]

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            self._proc = None


football_worker = SubprocessWorker(FOOTBALL_WORKER_SCRIPT)
health_worker = SubprocessWorker(HEALTH_WORKER_SCRIPT)
shop_worker = SubprocessWorker(SHOP_WORKER_SCRIPT)
prices_worker = SubprocessWorker(PRICES_WORKER_SCRIPT, python_executable=PRICES_VENV_PYTHON)
crop_worker = SubprocessWorker(CROP_WORKER_SCRIPT, python_executable=CROP_VENV_PYTHON)

_extra_lan_host = os.environ.get("LAB_LAN_HOST", "").strip()
_extra_host_pat = f"|{re.escape(_extra_lan_host)}" if _extra_lan_host else ""

app = FastAPI(title="Gideon ML Lab Local API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_origin_regex=(
        r"^https?://(?:"
        r"(?:localhost|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|\[::1\])|"
        r"(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3})|"
        r"(?:192\.168\.\d{1,3}\.\d{1,3})|"
        r"(?:172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})|"
        r"(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})|"
        r"(?:[a-zA-Z0-9-]+\.local)"
        f"{_extra_host_pat}"
        r")(?::\d+)?$"
    ),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
def _shutdown() -> None:
    football_worker.close()
    health_worker.close()
    shop_worker.close()
    prices_worker.close()
    crop_worker.close()


class FootballMatchRequest(BaseModel):
    home_team: str
    away_team: str
    home_elo_delta: float = Field(default=0.0, ge=-250.0, le=250.0)
    away_elo_delta: float = Field(default=0.0, ge=-250.0, le=250.0)
    home_form_delta: float = Field(default=0.0, ge=-1.5, le=1.5)
    away_form_delta: float = Field(default=0.0, ge=-1.5, le=1.5)


class ClubDelta(BaseModel):
    elo_delta: float = Field(default=0.0, ge=-250.0, le=250.0)
    form_delta: float = Field(default=0.0, ge=-1.5, le=1.5)


class FootballSeasonRequest(BaseModel):
    club_changes: dict[str, ClubDelta] = Field(default_factory=dict)
    seed: int = Field(default=42, ge=0, le=999_999)
    n_runs: int = Field(default=2000, ge=200, le=10_000)


class FootballProjectionRefreshRequest(BaseModel):
    n_runs: int = Field(default=2000, ge=200, le=10_000)
    download: bool = True


class HealthPredictRequest(BaseModel):
    dataset: str = Field(pattern="^(clinic|survey)$")
    fields: dict[str, float]


class ShopRecommendRequest(BaseModel):
    dataset: str = Field(pattern="^(retail|beauty|appliances)$")
    item_indices: list[int] = Field(min_length=1, max_length=20)
    k: int = Field(default=8, ge=1, le=20)


class PricesForecastRequest(BaseModel):
    dataset: str = Field(pattern="^(uganda|east_africa)$")
    series_id: str = Field(min_length=3, max_length=180)
    horizon: int = Field(default=1, ge=1, le=6)
    local_shock_pct: float = Field(default=0.0, ge=-40.0, le=60.0)
    regional_shock_pct: float = Field(default=0.0, ge=-40.0, le=60.0)
    fx_shock_pct: float = Field(default=0.0, ge=-30.0, le=50.0)


class CropDiagnoseRequest(BaseModel):
    dataset: str = Field(pattern="^(leaf|root)$")
    sample_id: str | None = None
    image_base64: str | None = None
    brightness_factor: float = Field(default=1.0, ge=0.35, le=1.85)
    blur_radius: float = Field(default=0.0, ge=0.0, le=4.0)
    jpeg_quality: int = Field(default=100, ge=10, le=100)
    use_tta: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models": {
            "football": {
                "available": True,
                "loaded": football_worker.loaded,
                "phase": 3,
                "model_name": "Ensemble: Stacking (Time-OOF)",
            },
            "health": {
                "available": True,
                "loaded": health_worker.loaded,
                "datasets": ["clinic", "survey"],
            },
            "shop": {
                "available": True,
                "loaded": shop_worker.loaded,
                "datasets": ["retail", "beauty", "appliances"],
            },
            "prices": {
                "available": True,
                "loaded": prices_worker.loaded,
                "datasets": ["uganda", "east_africa"],
                "horizons": [1, 3, 6],
            },
            "crop": {
                "available": True,
                "loaded": crop_worker.loaded,
                "datasets": ["leaf", "root"],
                "runtime": "onnx_fp32",
            },
        },
    }


@app.post("/health/predict")
def health_predict(req: HealthPredictRequest) -> dict[str, Any]:
    return health_worker.call("predict", req.model_dump())


@app.post("/shop/recommend")
def shop_recommend(req: ShopRecommendRequest) -> dict[str, Any]:
    return shop_worker.call("recommend", req.model_dump())


@app.post("/football/match")
def football_match(req: FootballMatchRequest) -> dict[str, Any]:
    return football_worker.call("match", req.model_dump())


@app.post("/football/season")
def football_season(req: FootballSeasonRequest) -> dict[str, Any]:
    payload = {
        "club_changes": {k: v.model_dump() for k, v in req.club_changes.items()},
        "seed": req.seed,
        "n_runs": req.n_runs,
    }
    return football_worker.call("season", payload)


@app.post("/football/projection/refresh")
def football_projection_refresh(
    req: FootballProjectionRefreshRequest | None = None,
) -> dict[str, Any]:
    body = req or FootballProjectionRefreshRequest()
    return football_worker.call("refresh_projection", body.model_dump())


@app.post("/prices/forecast")
def prices_forecast(req: PricesForecastRequest) -> dict[str, Any]:
    return prices_worker.call("forecast", req.model_dump())


@app.post("/crop/diagnose")
def crop_diagnose(req: CropDiagnoseRequest) -> dict[str, Any]:
    return crop_worker.call("diagnose", req.model_dump())

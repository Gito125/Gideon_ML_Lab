"""Local FastAPI server for Gideon ML Lab (port 8000).

Allows requests from http://localhost:3000 and http://127.0.0.1:3000.
Delegates each ML project to its own lazy-loaded worker subprocess so the
three `scripts` packages never collide in memory.
"""

from __future__ import annotations

import json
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


class SubprocessWorker:
    """Thread-safe persistent JSON-line worker subprocess."""

    def __init__(self, script_path: Path) -> None:
        self._script_path = script_path
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.loaded = False

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [sys.executable, str(self._script_path)],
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

app = FastAPI(title="Gideon ML Lab Local API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("shutdown")
def _shutdown() -> None:
    football_worker.close()
    health_worker.close()
    shop_worker.close()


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

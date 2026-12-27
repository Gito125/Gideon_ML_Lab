"""Shared Football (01_EPL_Predictor Phase 3) live inference and simulation engine.

Used by both api/serve (live local FastAPI) and api/export (saved examples.json)
so saved examples come from the exact same prediction code as live simulation.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EPL_ROOT = REPO_ROOT / "01_EPL_Predictor"

# Validation bounds derived from 20-season training ranges
ELO_DELTA_MIN = -250.0
ELO_DELTA_MAX = 250.0
FORM_DELTA_MIN = -1.5
FORM_DELTA_MAX = 1.5
SIM_RUNS_MIN = 200
SIM_RUNS_MAX = 10_000


def _ensure_epl_on_path() -> None:
    os.environ["EPL_PHASE"] = "3"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    for p in (str(EPL_ROOT), str(EPL_ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


class FootballEngine:
    """Lazy-loaded Phase 3 Stacking predictor and 10,000-run Monte Carlo engine."""

    def __init__(self) -> None:
        _ensure_epl_on_path()
        from scripts.simulation.predict_fixtures import load_live_predictor

        self.logger = logging.getLogger("gideon.football")
        self.champion_name, self.temperature, self._predict_fn = load_live_predictor(self.logger)
        self.features_df = pd.read_parquet(EPL_ROOT / "data/processed/matches_features.parquet")
        clean_df = pd.read_parquet(EPL_ROOT / "data/processed/matches_clean.parquet")
        test_raw = (
            self.features_df[self.features_df["season"] == "2025-26"]
            .sort_values(["date", "match_id"])
            .reset_index(drop=True)
        )
        if "home_goals" not in test_raw.columns or "away_goals" not in test_raw.columns:
            goals_cols = [c for c in ("match_id", "home_goals", "away_goals") if c in clean_df.columns]
            test_raw = test_raw.merge(clean_df[goals_cols], on="match_id", how="left", validate="one_to_one")
        self.test_df = test_raw
        self.clubs: list[str] = sorted(self.test_df["home_team"].unique().tolist())
        self.cutoff_date: str = str(self.test_df["date"].max())[:10]

    def _apply_deltas_to_df(
        self,
        df: pd.DataFrame,
        elo_deltas: dict[str, float],
        form_deltas: dict[str, float],
    ) -> pd.DataFrame:
        """Apply Elo and rolling-5 form deltas to home/away columns and recompute derived diffs."""
        out = df.copy()
        for idx, row in out.iterrows():
            ht = str(row["home_team"])
            at = str(row["away_team"])
            dh_elo = float(elo_deltas.get(ht, 0.0))
            da_elo = float(elo_deltas.get(at, 0.0))
            dh_form = float(form_deltas.get(ht, 0.0))
            da_form = float(form_deltas.get(at, 0.0))

            if dh_elo != 0.0 or da_elo != 0.0:
                h_elo = float(row["home_elo_pre"]) + dh_elo
                a_elo = float(row["away_elo_pre"]) + da_elo
                out.at[idx, "home_elo_pre"] = h_elo
                out.at[idx, "away_elo_pre"] = a_elo
                diff = h_elo - a_elo
                if "elo_diff_pre" in out.columns:
                    out.at[idx, "elo_diff_pre"] = diff
                if "elo_expected_home" in out.columns:
                    # Standard Elo expected score with 65-pt home advantage (matching 01_elo.py)
                    out.at[idx, "elo_expected_home"] = 1.0 / (1.0 + 10.0 ** (-(diff + 65.0) / 400.0))
                if "home_elo_change_last5" in out.columns:
                    out.at[idx, "home_elo_change_last5"] = float(row["home_elo_change_last5"]) + dh_elo * 0.25
                if "away_elo_change_last5" in out.columns:
                    out.at[idx, "away_elo_change_last5"] = float(row["away_elo_change_last5"]) + da_elo * 0.25
                if "diff_elo_change_last5" in out.columns:
                    out.at[idx, "diff_elo_change_last5"] = (
                        float(out.at[idx, "home_elo_change_last5"]) - float(out.at[idx, "away_elo_change_last5"])
                    )

            if dh_form != 0.0 or da_form != 0.0:
                if "home_roll5_points" in out.columns:
                    h_pts = float(np.clip(float(row["home_roll5_points"]) + dh_form, 0.0, 3.0))
                    a_pts = float(np.clip(float(row["away_roll5_points"]) + da_form, 0.0, 3.0))
                    out.at[idx, "home_roll5_points"] = h_pts
                    out.at[idx, "away_roll5_points"] = a_pts
                    if "diff_roll5_points" in out.columns:
                        out.at[idx, "diff_roll5_points"] = h_pts - a_pts
                if "home_roll3_points" in out.columns:
                    h3 = float(np.clip(float(row["home_roll3_points"]) + dh_form, 0.0, 3.0))
                    a3 = float(np.clip(float(row["away_roll3_points"]) + da_form, 0.0, 3.0))
                    out.at[idx, "home_roll3_points"] = h3
                    out.at[idx, "away_roll3_points"] = a3
                    if "diff_roll3_points" in out.columns:
                        out.at[idx, "diff_roll3_points"] = h3 - a3
                if "home_roll5_gd" in out.columns:
                    h_gd = float(row["home_roll5_gd"]) + dh_form * 0.6
                    a_gd = float(row["away_roll5_gd"]) + da_form * 0.6
                    out.at[idx, "home_roll5_gd"] = h_gd
                    out.at[idx, "away_roll5_gd"] = a_gd
                    if "diff_roll5_gd" in out.columns:
                        out.at[idx, "diff_roll5_gd"] = h_gd - a_gd
        return out

    def _top_scorelines(self, grid: np.ndarray, top_n: int = 5) -> list[dict[str, Any]]:
        flat = grid.ravel()
        top_idx = np.argsort(flat)[::-1][:top_n]
        cols = grid.shape[1]
        res: list[dict[str, Any]] = []
        for idx in top_idx:
            hg, ag = divmod(int(idx), cols)
            res.append({"score": f"{hg}-{ag}", "prob": round(float(flat[idx]), 4)})
        return res

    def predict_match(
        self,
        home_team: str,
        away_team: str,
        home_elo_delta: float = 0.0,
        away_elo_delta: float = 0.0,
        home_form_delta: float = 0.0,
        away_form_delta: float = 0.0,
    ) -> dict[str, Any]:
        if home_team not in self.clubs:
            raise ValueError(f"Unknown home club '{home_team}'.")
        if away_team not in self.clubs:
            raise ValueError(f"Unknown away club '{away_team}'.")
        if home_team == away_team:
            raise ValueError("Home and away clubs must be different.")
        for label, val, lo, hi in (
            ("home_elo_delta", home_elo_delta, ELO_DELTA_MIN, ELO_DELTA_MAX),
            ("away_elo_delta", away_elo_delta, ELO_DELTA_MIN, ELO_DELTA_MAX),
            ("home_form_delta", home_form_delta, FORM_DELTA_MIN, FORM_DELTA_MAX),
            ("away_form_delta", away_form_delta, FORM_DELTA_MIN, FORM_DELTA_MAX),
        ):
            if not math.isfinite(val) or val < lo or val > hi:
                raise ValueError(f"{label} must be between {lo} and {hi}.")

        from scripts.simulation.monte_carlo import calibrate_match_scoreline_distributions
        from scripts.simulation.predict_fixtures import synthesize_upcoming_feature_rows

        base_row = synthesize_upcoming_feature_rows([(home_team, away_team)], self.logger)
        adj_row = self._apply_deltas_to_df(
            base_row,
            elo_deltas={home_team: home_elo_delta, away_team: away_elo_delta},
            form_deltas={home_team: home_form_delta, away_team: away_form_delta},
        )

        # Predict original & adjusted probabilities ([prob_A, prob_D, prob_H] -> home/draw/away)
        p_orig = self._predict_fn(base_row)
        p_adj = self._predict_fn(adj_row)

        meta_orig = base_row[["home_team", "away_team"]].copy()
        meta_orig["season"] = "2025-26"
        grids_orig, _ = calibrate_match_scoreline_distributions(meta_orig, p_orig)
        grids_adj, _ = calibrate_match_scoreline_distributions(meta_orig, p_adj)

        def _fmt_probs(arr: np.ndarray) -> dict[str, float]:
            return {
                "home": round(float(arr[0, 2]), 5),
                "draw": round(float(arr[0, 1]), 5),
                "away": round(float(arr[0, 0]), 5),
            }

        return {
            "home_team": home_team,
            "away_team": away_team,
            "model_name": self.champion_name,
            "season": "2025-26",
            "cutoff_date": self.cutoff_date,
            "original": {
                "probs": _fmt_probs(p_orig),
                "home_elo": round(float(base_row["home_elo_pre"].iloc[0]), 1),
                "away_elo": round(float(base_row["away_elo_pre"].iloc[0]), 1),
                "home_form_pts5": round(float(base_row["home_roll5_points"].iloc[0]), 2),
                "away_form_pts5": round(float(base_row["away_roll5_points"].iloc[0]), 2),
                "scorelines": self._top_scorelines(grids_orig[0], 5),
            },
            "adjusted": {
                "probs": _fmt_probs(p_adj),
                "home_elo": round(float(adj_row["home_elo_pre"].iloc[0]), 1),
                "away_elo": round(float(adj_row["away_elo_pre"].iloc[0]), 1),
                "home_form_pts5": round(float(adj_row["home_roll5_points"].iloc[0]), 2),
                "away_form_pts5": round(float(adj_row["away_roll5_points"].iloc[0]), 2),
                "scorelines": self._top_scorelines(grids_adj[0], 5),
            },
            "deltas": {
                "home_elo_delta": home_elo_delta,
                "away_elo_delta": away_elo_delta,
                "home_form_delta": home_form_delta,
                "away_form_delta": away_form_delta,
            },
        }

    def simulate_season(
        self,
        club_changes: dict[str, dict[str, float]] | None = None,
        seed: int = 42,
        n_runs: int = 2000,
    ) -> dict[str, Any]:
        if n_runs < SIM_RUNS_MIN or n_runs > SIM_RUNS_MAX:
            raise ValueError(f"n_runs must be between {SIM_RUNS_MIN} and {SIM_RUNS_MAX}.")

        elo_deltas: dict[str, float] = {}
        form_deltas: dict[str, float] = {}
        for club, changes in (club_changes or {}).items():
            if club not in self.clubs:
                raise ValueError(f"Unknown club '{club}'.")
            ed = float(changes.get("elo_delta", 0.0))
            fd = float(changes.get("form_delta", 0.0))
            if not math.isfinite(ed) or ed < ELO_DELTA_MIN or ed > ELO_DELTA_MAX:
                raise ValueError(f"elo_delta for {club} must be between {ELO_DELTA_MIN} and {ELO_DELTA_MAX}.")
            if not math.isfinite(fd) or fd < FORM_DELTA_MIN or fd > FORM_DELTA_MAX:
                raise ValueError(f"form_delta for {club} must be between {FORM_DELTA_MIN} and {FORM_DELTA_MAX}.")
            if ed != 0.0:
                elo_deltas[club] = ed
            if fd != 0.0:
                form_deltas[club] = fd

        from scripts.simulation.monte_carlo import (
            calibrate_match_scoreline_distributions,
            run_vectorized_monte_carlo,
        )

        adj_df = (
            self._apply_deltas_to_df(self.test_df, elo_deltas, form_deltas)
            if (elo_deltas or form_deltas)
            else self.test_df
        )
        probs = self._predict_fn(adj_df)
        meta = adj_df[["match_id", "season", "date", "home_team", "away_team", "home_goals", "away_goals"]].copy()
        grids, _ = calibrate_match_scoreline_distributions(meta, probs)
        table_df, _, _, _, _ = run_vectorized_monte_carlo(meta, grids, n_sims=n_runs, seed=seed)

        rows: list[dict[str, Any]] = []
        for _, r in table_df.iterrows():
            rows.append(
                {
                    "rank": int(r["sim_rank"]),
                    "team": str(r["team"]),
                    "exp_points": round(float(r["exp_points"]), 2),
                    "pts_p05": int(r["pts_p05"]),
                    "pts_p95": int(r["pts_p95"]),
                    "exp_gd": round(float(r["exp_gd"]), 1),
                    "title_pct": round(float(r["title_pct"]), 2),
                    "top4_pct": round(float(r["top4_pct"]), 2),
                    "relegation_pct": round(float(r["relegation_pct"]), 2),
                }
            )

        return {
            "model_name": self.champion_name,
            "season": "2025-26",
            "cutoff_date": self.cutoff_date,
            "seed": seed,
            "n_runs": n_runs,
            "club_changes": club_changes or {},
            "table": rows,
        }

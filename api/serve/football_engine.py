"""Shared Football (01_EPL_Predictor Phase 3) live inference and simulation engine.

Used by both api/serve (live local FastAPI) and api/export (saved examples.json)
so saved examples come from the exact same prediction code as live simulation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import sys
from datetime import datetime, timezone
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

    def refresh_live_projection(
        self,
        n_runs: int = 2000,
        download: bool = True,
        persist_examples: bool = True,
    ) -> dict[str, Any]:
        """Refresh the 2026-27 projection from latest OpenFootball/Football-Data results.

        Redirects raw downloads into api/.cache/live_2026_27/ so 01_EPL_Predictor/
        remains strictly read-only, and optionally updates projection_2026_27 in
        web/public/data/football/examples.json so the snapshot persists.
        """
        if n_runs < SIM_RUNS_MIN or n_runs > SIM_RUNS_MAX:
            raise ValueError(f"n_runs must be between {SIM_RUNS_MIN} and {SIM_RUNS_MAX}.")

        import scripts.simulation.live_season_updater as lsu
        from scripts.simulation.monte_carlo import calibrate_match_scoreline_distributions

        cache_of = REPO_ROOT / "api/.cache/live_2026_27/openfootball"
        cache_fd = REPO_ROOT / "api/.cache/live_2026_27/football_data"
        cache_of.mkdir(parents=True, exist_ok=True)
        cache_fd.mkdir(parents=True, exist_ok=True)

        # Seed cache from read-only project files so offline refresh still works cleanly
        orig_of = lsu.RAW_OPENFOOTBALL_DIR / f"{lsu.LIVE_SEASON}_en.1.json"
        orig_fd = lsu.RAW_FOOTBALL_DATA_DIR / f"{lsu.LIVE_SEASON_FD_CODE}_E0.csv"
        if orig_of.exists() and not (cache_of / orig_of.name).exists():
            shutil.copy2(orig_of, cache_of / orig_of.name)
        if orig_fd.exists() and not (cache_fd / orig_fd.name).exists():
            shutil.copy2(orig_fd, cache_fd / orig_fd.name)

        prev_of_dir, prev_fd_dir = lsu.RAW_OPENFOOTBALL_DIR, lsu.RAW_FOOTBALL_DATA_DIR
        try:
            lsu.RAW_OPENFOOTBALL_DIR = cache_of
            lsu.RAW_FOOTBALL_DATA_DIR = cache_fd
            played_df, rem_df = lsu.fetch_and_parse_live_season(download=download, logger=self.logger)
        finally:
            lsu.RAW_OPENFOOTBALL_DIR = prev_of_dir
            lsu.RAW_FOOTBALL_DATA_DIR = prev_fd_dir

        all_380 = (
            pd.concat([played_df, rem_df], ignore_index=True)
            .sort_values(by=["matchday", "date", "home_team"], kind="mergesort")
            .reset_index(drop=True)
        )
        clubs_2627 = sorted(
            set(all_380["home_team"].astype(str).unique())
            | set(all_380["away_team"].astype(str).unique())
        )

        hist_matches = pd.read_parquet(EPL_ROOT / "data/processed/matches_clean.parquet")
        hist_matches = (
            pd.DataFrame(hist_matches.loc[hist_matches["season"] != lsu.LIVE_SEASON])
            .sort_values(by=["date", "season", "home_team"], kind="mergesort")
            .reset_index(drop=True)
        )
        priors_path = EPL_ROOT / "data/processed/championship_priors.parquet"
        priors_df = pd.read_parquet(priors_path) if priors_path.exists() else None
        prev_epl_clubs = set(
            hist_matches.loc[hist_matches["season"] == "2025-26", "home_team"].astype(str).unique()
        )
        promoted_2627 = {c for c in clubs_2627 if c not in prev_epl_clubs}

        if not played_df.empty:
            aligned_played = pd.DataFrame(index=played_df.index)
            for col in hist_matches.columns:
                aligned_played[col] = played_df[col] if col in played_df.columns else np.nan
            hg_arr = np.nan_to_num(
                np.asarray(pd.to_numeric(aligned_played["home_goals"], errors="coerce"), dtype=np.float64),
                nan=1.0,
            )
            ag_arr = np.nan_to_num(
                np.asarray(pd.to_numeric(aligned_played["away_goals"], errors="coerce"), dtype=np.float64),
                nan=1.0,
            )
            defaults = {
                "home_shots": np.maximum(11.0, 4.5 + 3.0 * hg_arr),
                "away_shots": np.maximum(9.5, 4.0 + 2.8 * ag_arr),
                "home_sot": np.maximum(3.5, 1.5 + 1.4 * hg_arr),
                "away_sot": np.maximum(3.0, 1.2 + 1.3 * ag_arr),
                "home_corners": np.full(len(aligned_played), 5.4, dtype=float),
                "away_corners": np.full(len(aligned_played), 4.6, dtype=float),
                "home_fouls": np.full(len(aligned_played), 10.8, dtype=float),
                "away_fouls": np.full(len(aligned_played), 11.2, dtype=float),
                "home_yellow": np.full(len(aligned_played), 1.7, dtype=float),
                "away_yellow": np.full(len(aligned_played), 1.9, dtype=float),
                "home_red": np.zeros(len(aligned_played), dtype=float),
                "away_red": np.zeros(len(aligned_played), dtype=float),
            }
            for s_col, fb_arr in defaults.items():
                if s_col in aligned_played.columns:
                    col_vals = pd.to_numeric(aligned_played[s_col], errors="coerce")
                    aligned_played[s_col] = np.where(col_vals.notna(), col_vals, fb_arr)
            combined_hist = pd.concat([hist_matches, aligned_played], ignore_index=True)
            as_of_ts = pd.Timestamp(played_df["date"].max())
        else:
            combined_hist = hist_matches
            as_of_ts = pd.Timestamp("2026-08-15")

        if not rem_df.empty:
            rem_feats = lsu._build_club_snapshot_features(
                combined_hist, priors_df, rem_df, lsu.LIVE_SEASON, as_of_ts, self.logger
            )
            rem_probs = self._predict_fn(rem_feats)
            rem_grids, _ = calibrate_match_scoreline_distributions(rem_feats, rem_probs)
            live_elo = {
                str(r["home_team"]): float(r["home_elo_pre"])
                for r in rem_feats.drop_duplicates(subset=["home_team"]).to_dict(orient="records")
            }
        else:
            rem_grids = np.zeros((0, 7, 7), dtype=np.float64)
            live_elo = {c: 1500.0 for c in clubs_2627}

        live_table_df, _, _ = lsu.simulate_season_with_locked_results(
            clubs_2627, played_df, rem_df, rem_grids, live_elo, promoted_2627, n_sims=n_runs
        )

        now_utc = datetime.now(timezone.utc).isoformat()
        rows: list[dict[str, Any]] = []
        for _, r in live_table_df.iterrows():
            rows.append(
                {
                    "rank": int(r["sim_rank"]),
                    "team": str(r["team"]),
                    "played": int(r["played"]),
                    "current_points": int(r["current_points"]),
                    "exp_points": round(float(r["exp_points"]), 2),
                    "pts_p05": int(r["pts_p05"]),
                    "pts_p95": int(r["pts_p95"]),
                    "title_pct": round(float(r["title_pct"]), 2),
                    "top4_pct": round(float(r["top4_pct"]), 2),
                    "relegation_pct": round(float(r["relegation_pct"]), 2),
                }
            )

        projection = {
            "as_of_utc": now_utc,
            "as_of_date": now_utc[:10],
            "matches_played": int(len(played_df)),
            "matches_remaining": int(len(rem_df)),
            "model_name": self.champion_name,
            "table": rows,
        }

        if persist_examples:
            ex_path = REPO_ROOT / "web/public/data/football/examples.json"
            if ex_path.exists():
                ex_data = json.loads(ex_path.read_text(encoding="utf-8"))
                ex_data["projection_2026_27"] = projection
                ex_path.write_text(json.dumps(ex_data, indent=2) + "\n", encoding="utf-8")

        return projection

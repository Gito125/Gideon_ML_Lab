# ==============================================================================
# FILE: scripts/simulation/live_season_updater.py
# PURPOSE: Two-Layer 2026-27 Premier League Forecaster & Live Auto-Updater
#          (Zero Retraining — Uses Best Saved Champion Model Across Phases 1-3!)
#
#          Layer 1 (Pre-Season Baseline — Frozen Before Matchday 1):
#            Predetermined predictions for ALL 380 matches of 2026-27 + Day-0 Table.
#          Layer 2 (Live Updating Forecast — Re-run After Every Matchweek):
#            Downloads latest 2026-27 scores & stats, locks in real points/GD,
#            updates live Elo & rolling form up to today, simulates remaining
#            fixtures 10,000 times, logs week-over-week Title % shifts, and
#            exports broadcast Premier League table + Title/Relegation graphics!
# ==============================================================================

import argparse
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    DATA_PROCESSED_DIR,
    FOOTBALL_DATA_URL_TEMPLATE,
    LIVE_SEASON,
    LIVE_SEASON_FD_CODE,
    LOGS_DIR,
    MODELS_DIR,
    OPENFOOTBALL_URL_TEMPLATE,
    PHASE_DEFINITIONS,
    RANDOM_SEED,
    RAW_FOOTBALL_DATA_DIR,
    RAW_OPENFOOTBALL_DIR,
    REPORTS_DIR,
    STANDARDIZED_TARGET_ENCODING,
    TEAM_NAME_MAP,
    VISUALIZATIONS_DIR,
)
from scripts.evaluation.calibration import apply_temperature_scaling
from scripts.evaluation.metrics import evaluate_predictions, validate_probabilities
from scripts.evaluation.splits import WarmExpandingSplit
from scripts.simulation.monte_carlo import (
    _short,
    calibrate_match_scoreline_distributions,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import apply_pub_style

if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "WarmExpandingSplit"):
    setattr(sys.modules["__main__"], "WarmExpandingSplit", WarmExpandingSplit)

FloatArray = npt.NDArray[np.float64]
CANDIDATE_SLUGS = [
    "xgboost",
    "logistic_regression",
    "gradient_boosting",
    "random_forest",
    "knn",
    "svm",
]
SLUG_BY_DISPLAY = {
    "XGBoost": "xgboost",
    "Logistic Regression": "logistic_regression",
    "Gradient Boosting": "gradient_boosting",
    "Random Forest": "random_forest",
    "KNN": "knn",
    "SVM": "svm",
}


def _import_module(rel_path: str) -> Any:
    path = SCRIPTS_DIR / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _map_club(raw: str) -> str:
    clean = str(raw).strip()
    if clean in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[clean]
    lower_map = {k.lower(): v for k, v in TEAM_NAME_MAP.items()}
    if clean.lower() in lower_map:
        return lower_map[clean.lower()]
    stripped = re.sub(r"\s+(FC|AFC)$", "", clean, flags=re.IGNORECASE).strip()
    if stripped.lower() in lower_map:
        return lower_map[stripped.lower()]
    return stripped


def _centered_log_probs(proba_list: list[FloatArray]) -> FloatArray:
    blocks: list[FloatArray] = []
    for p in proba_list:
        lp = np.log(np.clip(p, 1e-6, 1.0))
        lp = lp - lp.mean(axis=1, keepdims=True)
        blocks.append(lp)
    return np.hstack(blocks)


def select_and_load_champion_predictor(
    phase_choice: str = "auto",
    reports_dir: Path = REPORTS_DIR,
    logger: Any = None,
) -> dict[str, Any]:
    """
    Pick the winning phase (or explicit --phase 1|2|3) based on locked 2025-26 Test Log Loss
    and load its already-saved .joblib models with ZERO retraining!
    """
    candidates: list[dict[str, Any]] = []
    target_phases = (1, 2, 3) if phase_choice == "auto" else (int(phase_choice),)

    for pid in target_phases:
        tag = str(PHASE_DEFINITIONS[pid]["tag"])
        has_any_model = any((MODELS_DIR / f"{slug}_phase{pid}.joblib").exists() for slug in CANDIDATE_SLUGS)
        if not has_any_model:
            continue
        summary_path = reports_dir / f"test_finalists_summary_{tag}.json"
        if summary_path.exists():
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            finalists = sorted(payload.get("finalists", []), key=lambda r: float(r["test_log_loss"]))
            champ = finalists[0]
            candidates.append({
                "phase_id": pid,
                "tag": tag,
                "champ_name": str(champ["name"]),
                "test_log_loss": float(champ["test_log_loss"]),
                "temperature": float(champ.get("temperature", 1.0)),
            })
        else:
            candidates.append({
                "phase_id": pid,
                "tag": tag,
                "champ_name": "Ensemble: Soft-Vote (Equal)",
                "test_log_loss": 9.99,
                "temperature": 1.0,
            })

    if not candidates:
        raise FileNotFoundError(
            f"No saved *_phase*.joblib models found in {MODELS_DIR} for --phase {phase_choice}!"
        )

    best = min(candidates, key=lambda c: float(c["test_log_loss"]))
    pid = int(best["phase_id"])
    champ_name = str(best["champ_name"])
    temperature = float(best["temperature"])

    base_artifacts: dict[str, dict[str, Any]] = {}
    for slug in CANDIDATE_SLUGS:
        p = MODELS_DIR / f"{slug}_phase{pid}.joblib"
        if p.exists():
            base_artifacts[slug] = joblib.load(p)

    def _predict_base(slug: str, df: pd.DataFrame) -> FloatArray:
        art = base_artifacts[slug]
        cols: list[str] = art["features"]
        raw = np.asarray(art["pipeline"].predict_proba(df.loc[:, cols]), dtype=np.float64)
        return validate_probabilities(raw)

    weighted_path = MODELS_DIR / f"ensemble_soft_vote_weighted_phase{pid}.joblib"
    stack_path = MODELS_DIR / f"ensemble_stacking_phase{pid}.joblib"

    if champ_name in SLUG_BY_DISPLAY and SLUG_BY_DISPLAY[champ_name] in base_artifacts:
        chosen_slug = SLUG_BY_DISPLAY[champ_name]

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            return apply_temperature_scaling(_predict_base(chosen_slug, df), temperature)

    elif "OOF-Weighted" in champ_name and weighted_path.exists():
        w_art = joblib.load(weighted_path)
        slugs = [s for s in w_art["base_slugs"] if s in base_artifacts]
        weights = np.asarray(w_art["weights"], dtype=np.float64)[: len(slugs)]
        weights = weights / weights.sum()

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            blend = validate_probabilities(np.sum([w * p for w, p in zip(weights, probas)], axis=0))
            return apply_temperature_scaling(blend, temperature)

    elif "Stacking" in champ_name and stack_path.exists():
        s_art = joblib.load(stack_path)
        slugs = [s for s in s_art["base_slugs"] if s in base_artifacts]
        meta_clf = s_art["meta_clf"]

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            raw = validate_probabilities(
                np.asarray(meta_clf.predict_proba(_centered_log_probs(probas)), dtype=np.float64)
            )
            return apply_temperature_scaling(raw, temperature)

    else:
        if weighted_path.exists():
            w_art = joblib.load(weighted_path)
            slugs = [s for s in w_art["base_slugs"] if s in base_artifacts]
        else:
            slugs = list(base_artifacts.keys())

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            blend = validate_probabilities(np.mean(probas, axis=0))
            return apply_temperature_scaling(blend, temperature)

    if logger is not None:
        logger.info(
            "Loaded Champion predictor | phase=%d (%s) | model=%s | T=%.4f | 2025-26 Test LL=%.5f",
            pid, best["tag"], champ_name, temperature, best["test_log_loss"],
        )

    return {
        "phase_id": pid,
        "tag": best["tag"],
        "champ_name": champ_name,
        "temperature": temperature,
        "test_log_loss": best["test_log_loss"],
        "predict_fn": _predict_fn,
    }


def _unpack_of_score(score_obj: Any) -> tuple[float, float, float, float]:
    if isinstance(score_obj, dict):
        ft = score_obj.get("ft")
        ht = score_obj.get("ht")
        hg = float(ft[0]) if isinstance(ft, list) and len(ft) == 2 and ft[0] is not None else np.nan
        ag = float(ft[1]) if isinstance(ft, list) and len(ft) == 2 and ft[1] is not None else np.nan
        ht_h = float(ht[0]) if isinstance(ht, list) and len(ht) == 2 and ht[0] is not None else np.nan
        ht_a = float(ht[1]) if isinstance(ht, list) and len(ht) == 2 and ht[1] is not None else np.nan
        return hg, ag, ht_h, ht_a
    if isinstance(score_obj, list) and len(score_obj) == 2 and score_obj[0] is not None:
        return float(score_obj[0]), float(score_obj[1]), np.nan, np.nan
    return np.nan, np.nan, np.nan, np.nan


def _parse_matchday(round_str: Any) -> int:
    m = re.search(r"(\d+)", str(round_str))
    return int(m.group(1)) if m else 1


def fetch_and_parse_live_season(
    season: str = LIVE_SEASON,
    fd_code: str = LIVE_SEASON_FD_CODE,
    download: bool = True,
    logger: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download (when download=True) and parse the ongoing season's played + unplayed fixtures.
    Returns (played_df, remaining_df) with standardized canonical club names & match_ids.
    """
    of_path = RAW_OPENFOOTBALL_DIR / f"{season}_en.1.json"
    fd_path = RAW_FOOTBALL_DATA_DIR / f"{fd_code}_E0.csv"

    if download:
        session = requests.Session()
        session.headers.update({"User-Agent": "Gideon-ML-Lab/1.0 (live EPL updater)"})
        for label, url, dest in (
            ("OpenFootball", OPENFOOTBALL_URL_TEMPLATE.format(season=season), of_path),
            ("Football-Data E0", FOOTBALL_DATA_URL_TEMPLATE.format(code=fd_code, division="E0"), fd_path),
        ):
            try:
                resp = session.get(url, timeout=(8, 18))
                if resp.status_code == 200 and len(resp.content) > 200:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(resp.content)
                    if logger:
                        logger.info("Fetched live %s %s (%d bytes)", label, season, len(resp.content))
                elif logger:
                    logger.warning("Live %s %s returned HTTP %s", label, season, resp.status_code)
            except Exception as exc:
                if logger:
                    logger.warning("Live fetch failed for %s %s: %s", label, season, exc)

    # Parse OpenFootball JSON (full 380-match schedule: played + remaining)
    of_rows: list[dict[str, Any]] = []
    if of_path.exists():
        raw_json = json.loads(of_path.read_text(encoding="utf-8"))
        for m in raw_json.get("matches", []):
            hg, ag, ht_h, ht_a = _unpack_of_score(m.get("score"))
            h_team = _map_club(m.get("team1", ""))
            a_team = _map_club(m.get("team2", ""))
            of_rows.append({
                "match_id": f"{season}__{h_team}__{a_team}",
                "season": season,
                "matchday": _parse_matchday(m.get("round", "1")),
                "date": pd.to_datetime(m.get("date"), errors="coerce"),
                "home_team": h_team,
                "away_team": a_team,
                "home_goals": hg,
                "away_goals": ag,
                "ht_home_goals": ht_h,
                "ht_away_goals": ht_a,
            })
    of_df = pd.DataFrame(of_rows)

    # Parse Football-Data E0 CSV (live played matches + shots, SOT, corners, fouls, cards, odds)
    fd_df = pd.DataFrame()
    if fd_path.exists():
        raw_fd = pd.read_csv(fd_path, encoding="utf-8-sig")
        raw_fd = raw_fd.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        if not raw_fd.empty:
            fd_df = pd.DataFrame({
                "season": season,
                "date": pd.to_datetime(raw_fd["Date"], dayfirst=True, format="mixed", errors="coerce"),
                "home_team": raw_fd["HomeTeam"].astype(str).map(_map_club),
                "away_team": raw_fd["AwayTeam"].astype(str).map(_map_club),
                "fd_home_goals": pd.to_numeric(raw_fd["FTHG"], errors="coerce"),
                "fd_away_goals": pd.to_numeric(raw_fd["FTAG"], errors="coerce"),
                "fd_ht_home_goals": pd.to_numeric(raw_fd["HTHG"], errors="coerce") if "HTHG" in raw_fd.columns else np.nan,
                "fd_ht_away_goals": pd.to_numeric(raw_fd["HTAG"], errors="coerce") if "HTAG" in raw_fd.columns else np.nan,
                "home_shots": pd.to_numeric(raw_fd["HS"], errors="coerce") if "HS" in raw_fd.columns else np.nan,
                "away_shots": pd.to_numeric(raw_fd["AS"], errors="coerce") if "AS" in raw_fd.columns else np.nan,
                "home_sot": pd.to_numeric(raw_fd["HST"], errors="coerce") if "HST" in raw_fd.columns else np.nan,
                "away_sot": pd.to_numeric(raw_fd["AST"], errors="coerce") if "AST" in raw_fd.columns else np.nan,
                "home_corners": pd.to_numeric(raw_fd["HC"], errors="coerce") if "HC" in raw_fd.columns else np.nan,
                "away_corners": pd.to_numeric(raw_fd["AC"], errors="coerce") if "AC" in raw_fd.columns else np.nan,
                "home_fouls": pd.to_numeric(raw_fd["HF"], errors="coerce") if "HF" in raw_fd.columns else np.nan,
                "away_fouls": pd.to_numeric(raw_fd["AF"], errors="coerce") if "AF" in raw_fd.columns else np.nan,
                "home_yellow": pd.to_numeric(raw_fd["HY"], errors="coerce") if "HY" in raw_fd.columns else np.nan,
                "away_yellow": pd.to_numeric(raw_fd["AY"], errors="coerce") if "AY" in raw_fd.columns else np.nan,
                "home_red": pd.to_numeric(raw_fd["HR"], errors="coerce") if "HR" in raw_fd.columns else np.nan,
                "away_red": pd.to_numeric(raw_fd["AR"], errors="coerce") if "AR" in raw_fd.columns else np.nan,
                "odds_avg_h": pd.to_numeric(raw_fd["AvgH"], errors="coerce") if "AvgH" in raw_fd.columns else np.nan,
                "odds_avg_d": pd.to_numeric(raw_fd["AvgD"], errors="coerce") if "AvgD" in raw_fd.columns else np.nan,
                "odds_avg_a": pd.to_numeric(raw_fd["AvgA"], errors="coerce") if "AvgA" in raw_fd.columns else np.nan,
            })
            fd_df["match_id"] = (
                fd_df["season"].astype(str) + "__" + fd_df["home_team"].astype(str) + "__" + fd_df["away_team"].astype(str)
            )
            fd_df = fd_df.drop_duplicates(subset=["match_id"], keep="first").reset_index(drop=True)

    if of_df.empty and fd_df.empty:
        raise FileNotFoundError(
            f"Could not find or download live {season} data (neither {of_path.name} nor {fd_path.name}). "
            f"Check your internet connection or place {season}_en.1.json / {fd_code}_E0.csv in data/raw/."
        )

    # Combine OpenFootball schedule with Football-Data stats (or synthesize remaining round-robin if OF unavailable)
    if not of_df.empty:
        full_df = of_df.copy()
        if not fd_df.empty:
            stat_cols = [c for c in fd_df.columns if c not in ("season", "home_team", "away_team")]
            full_df = full_df.merge(
                pd.DataFrame(fd_df.loc[:, stat_cols]).rename(columns={"date": "fd_date"}),
                on="match_id",
                how="left",
                validate="one_to_one",
            )
            full_df["home_goals"] = full_df["home_goals"].fillna(full_df["fd_home_goals"])
            full_df["away_goals"] = full_df["away_goals"].fillna(full_df["fd_away_goals"])
            full_df["ht_home_goals"] = full_df["ht_home_goals"].fillna(full_df["fd_ht_home_goals"])
            full_df["ht_away_goals"] = full_df["ht_away_goals"].fillna(full_df["fd_ht_away_goals"])
            full_df["date"] = full_df["fd_date"].fillna(full_df["date"])
            full_df = full_df.drop(columns=["fd_date", "fd_home_goals", "fd_away_goals", "fd_ht_home_goals", "fd_ht_away_goals"], errors="ignore")
    else:
        # Football-Data E0 only: lock in played matches and synthesize missing home/away round-robin fixtures
        played_only = fd_df.rename(
            columns={
                "fd_home_goals": "home_goals",
                "fd_away_goals": "away_goals",
                "fd_ht_home_goals": "ht_home_goals",
                "fd_ht_away_goals": "ht_away_goals",
            }
        ).copy()
        played_only = played_only.sort_values(by=["date", "home_team"], kind="mergesort").reset_index(drop=True)
        played_only["matchday"] = np.arange(len(played_only)) // 10 + 1
        clubs = sorted(set(played_only["home_team"].unique()) | set(played_only["away_team"].unique()))
        played_pairs = set(zip(played_only["home_team"], played_only["away_team"]))
        last_dt: Any = pd.to_datetime(played_only["date"]).max()
        max_md = int(played_only["matchday"].to_numpy(dtype=int).max())
        rem_rows: list[dict[str, Any]] = []
        idx_r = 0
        for h_c in clubs:
            for a_c in clubs:
                if h_c != a_c and (h_c, a_c) not in played_pairs:
                    md_est = min(38, max_md + 1 + idx_r // 10)
                    rem_rows.append({
                        "match_id": f"{season}__{h_c}__{a_c}",
                        "season": season,
                        "matchday": md_est,
                        "date": last_dt + pd.Timedelta(days=7 * (1 + idx_r // 10)),
                        "home_team": h_c,
                        "away_team": a_c,
                        "home_goals": np.nan,
                        "away_goals": np.nan,
                        "ht_home_goals": np.nan,
                        "ht_away_goals": np.nan,
                    })
                    idx_r += 1
        full_df = pd.concat([played_only, pd.DataFrame(rem_rows)], ignore_index=True)

    full_df["date"] = pd.to_datetime(full_df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    is_played = full_df["home_goals"].notna() & full_df["away_goals"].notna()

    played_df = pd.DataFrame(full_df.loc[is_played]).copy().sort_values(by=["date", "home_team"], kind="mergesort").reset_index(drop=True)
    rem_df = pd.DataFrame(full_df.loc[~is_played]).copy().sort_values(by=["date", "matchday", "home_team"], kind="mergesort").reset_index(drop=True)

    if not played_df.empty:
        conds = [
            played_df["home_goals"] > played_df["away_goals"],
            played_df["home_goals"] == played_df["away_goals"],
            played_df["home_goals"] < played_df["away_goals"],
        ]
        played_df["result"] = np.select(conds, ["H", "D", "A"], default="D")
        played_df["target"] = [STANDARDIZED_TARGET_ENCODING.get(str(v), 1) for v in played_df["result"]]

    return played_df, rem_df


def _build_club_snapshot_features(
    history_matches: pd.DataFrame,
    priors_df: pd.DataFrame | None,
    target_fixtures: pd.DataFrame,
    season_label: str,
    probe_date: Any,
    logger: Any,
) -> pd.DataFrame:
    """
    Compute leak-free pre-match feature vectors for any set of upcoming fixtures (e.g., all 380 Day-0
    fixtures OR all remaining live fixtures) from each club's exact snapshot state after `history_matches`
    — WITHOUT letting fake placeholder scores bleed from one upcoming fixture into another!
    """
    clubs = sorted(
        set(target_fixtures["home_team"].astype(str).unique())
        | set(target_fixtures["away_team"].astype(str).unique())
    )
    if len(clubs) % 2 == 1:
        clubs = clubs + [clubs[0]]

    # Create 2 synthetic probe rounds (each club appears once at Home and once Away on probe_date)
    # Wait: run TWO separate mini-probes (Round A: club i at Home vs club j; Round B: reversed) so
    # EVERY club's home_* snapshot and away_* snapshot are computed cleanly with ZERO contamination!
    elo_mod = _import_module("feature_engineering/01_elo.py")
    roll_mod = _import_module("feature_engineering/02_rolling_form.py")
    str_mod = _import_module("feature_engineering/03_team_strength.py")

    def _run_probe(pairs: list[tuple[str, str]]) -> pd.DataFrame:
        probe_rows: list[dict[str, Any]] = []
        for idx, (hc, ac) in enumerate(pairs):
            row: dict[str, Any] = {str(col): np.nan for col in history_matches.columns}
            row.update({
                "match_id": f"PROBE_{idx:02d}_{hc[:3]}_{ac[:3]}",
                "season": season_label,
                "matchday": 1,
                "date": probe_date,
                "home_team": hc,
                "away_team": ac,
                "home_goals": 0,
                "away_goals": 0,
                "ht_home_goals": 0,
                "ht_away_goals": 0,
                "result": "D",
                "target": 1,
                "home_shots": 12.0,
                "away_shots": 10.0,
                "home_sot": 4.0,
                "away_sot": 3.5,
            })
            probe_rows.append(row)
        aug = pd.concat([history_matches, pd.DataFrame(probe_rows)], ignore_index=True)
        e_df = elo_mod.compute_elo_features(aug, priors_df=priors_df, logger=logger)
        r_df = roll_mod.compute_rolling_form_features(aug, logger=logger)
        s_df = str_mod.compute_team_strength_features(aug, priors_df=priors_df, logger=logger)

        p_ids = [r["match_id"] for r in probe_rows]
        base = pd.DataFrame(aug.loc[aug["match_id"].isin(p_ids), ["match_id", "home_team", "away_team"]]).copy()
        for blk in (e_df, r_df.drop(columns=["matchday"], errors="ignore"), s_df):
            base = base.merge(blk, on="match_id", how="inner", validate="one_to_one")
        return base

    half = len(clubs) // 2
    pairs_a = [(clubs[i], clubs[i + half]) for i in range(half)]
    pairs_b = [(clubs[i + half], clubs[i]) for i in range(half)]
    probe_a = _run_probe(pairs_a)
    probe_b = _run_probe(pairs_b)
    all_probes = pd.concat([probe_a, probe_b], ignore_index=True)

    home_cols = [c for c in all_probes.columns if c.startswith("home_") and c != "home_team"]
    away_cols = [c for c in all_probes.columns if c.startswith("away_") and c != "away_team"]

    home_snap = pd.DataFrame(all_probes.drop_duplicates(subset=["home_team"]).set_index("home_team").loc[:, home_cols]).to_dict(orient="index")
    away_snap = pd.DataFrame(all_probes.drop_duplicates(subset=["away_team"]).set_index("away_team").loc[:, away_cols]).to_dict(orient="index")

    # Assemble exact feature rows for every target fixture
    rows: list[dict[str, Any]] = []
    for r in target_fixtures.to_dict(orient="records"):
        hc = str(r["home_team"])
        ac = str(r["away_team"])
        hs = home_snap[hc]
        as_ = away_snap[ac]

        feat: dict[str, Any] = {
            "match_id": str(r["match_id"]),
            "season": str(r["season"]),
            "matchday": int(r["matchday"]),
            "date": r["date"],
            "home_team": hc,
            "away_team": ac,
        }
        feat.update(hs)
        feat.update(as_)

        # Recompute pairwise matchup & differential features exactly as in 01_elo / 02_rolling_form / 03_team_strength
        h_elo = float(feat.get("home_elo_pre", 1500.0))
        a_elo = float(feat.get("away_elo_pre", 1500.0))
        feat["elo_diff_pre"] = h_elo - a_elo
        feat["elo_expected_home"] = 1.0 / (1.0 + 10.0 ** (-(h_elo + 60.0 - a_elo) / 400.0))

        # Generic home_X - away_X differentials matching 01_elo, 02_rolling_form & 03_team_strength
        for h_col in home_cols:
            suffix = h_col[len("home_"):]
            a_col = f"away_{suffix}"
            if a_col in feat:
                hv = feat[h_col]
                av = feat[a_col]
                if isinstance(hv, (int, float, np.number)) and isinstance(av, (int, float, np.number)):
                    feat[f"diff_{suffix}"] = float(hv) - float(av)

        # Matchup goal & SOT threat features (matching 03_team_strength.py)
        h_att_g = float(feat.get("home_attack_goals_10", 1.35))
        a_def_g = float(feat.get("away_defense_goals_10", 1.35))
        a_att_g = float(feat.get("away_attack_goals_10", 1.15))
        h_def_g = float(feat.get("home_defense_goals_10", 1.15))
        feat["expected_home_goal_threat"] = 0.5 * (h_att_g + a_def_g)
        feat["expected_away_goal_threat"] = 0.5 * (a_att_g + h_def_g)
        feat["expected_goal_threat_diff"] = feat["expected_home_goal_threat"] - feat["expected_away_goal_threat"]

        h_att_s = float(feat.get("home_attack_sot_10", 4.5))
        a_def_s = float(feat.get("away_defense_sot_10", 4.5))
        a_att_s = float(feat.get("away_attack_sot_10", 3.8))
        h_def_s = float(feat.get("home_defense_sot_10", 3.8))
        feat["expected_home_sot_threat"] = 0.5 * (h_att_s + a_def_s)
        feat["expected_away_sot_threat"] = 0.5 * (a_att_s + h_def_s)
        feat["expected_sot_threat_diff"] = feat["expected_home_sot_threat"] - feat["expected_away_sot_threat"]

        rows.append(feat)

    return pd.DataFrame(rows)


def simulate_season_with_locked_results(
    clubs: list[str],
    played_df: pd.DataFrame,
    remaining_df: pd.DataFrame,
    remaining_grids: FloatArray,
    club_elo_map: dict[str, float],
    promoted_set: set[str],
    n_sims: int = 10_000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    """
    Lock in actual played 2026-27 points/GD/GF and simulate ONLY remaining fixtures n_sims times
    from each remaining fixture's exact 64-cell calibrated Gamma-Poisson + Dixon-Coles grid!
    """
    rng = np.random.default_rng(seed)
    n_clubs = len(clubs)
    club_to_idx = {c: i for i, c in enumerate(clubs)}

    # 1. Exact locked-in reality from played_df
    cur_pld = np.zeros(n_clubs, dtype=np.int32)
    cur_w = np.zeros(n_clubs, dtype=np.int32)
    cur_d = np.zeros(n_clubs, dtype=np.int32)
    cur_l = np.zeros(n_clubs, dtype=np.int32)
    cur_gf = np.zeros(n_clubs, dtype=np.int32)
    cur_ga = np.zeros(n_clubs, dtype=np.int32)
    cur_pts = np.zeros(n_clubs, dtype=np.int32)

    if not played_df.empty:
        for r in played_df.to_dict(orient="records"):
            hi = club_to_idx[str(r["home_team"])]
            ai = club_to_idx[str(r["away_team"])]
            hg, ag = int(r["home_goals"]), int(r["away_goals"])
            cur_pld[hi] += 1
            cur_pld[ai] += 1
            cur_gf[hi] += hg
            cur_ga[hi] += ag
            cur_gf[ai] += ag
            cur_ga[ai] += hg
            if hg > ag:
                cur_w[hi] += 1
                cur_l[ai] += 1
                cur_pts[hi] += 3
            elif hg < ag:
                cur_w[ai] += 1
                cur_l[hi] += 1
                cur_pts[ai] += 3
            else:
                cur_d[hi] += 1
                cur_d[ai] += 1
                cur_pts[hi] += 1
                cur_pts[ai] += 1

    # 2. Simulate remaining fixtures
    n_rem = len(remaining_df)
    pts = np.tile(cur_pts, (n_sims, 1))
    gf = np.tile(cur_gf, (n_sims, 1))
    ga = np.tile(cur_ga, (n_sims, 1))

    sample_hg = np.zeros(n_rem, dtype=int)
    sample_ag = np.zeros(n_rem, dtype=int)

    if n_rem > 0:
        n_side = remaining_grids.shape[1]
        home_idx = np.array([club_to_idx[str(t)] for t in remaining_df["home_team"]], dtype=int)
        away_idx = np.array([club_to_idx[str(t)] for t in remaining_df["away_team"]], dtype=int)

        flat_pmf = remaining_grids.reshape(n_rem, n_side * n_side)
        cdf = np.cumsum(flat_pmf, axis=1)
        cdf[:, -1] = 1.0

        sim_hg = np.empty((n_sims, n_rem), dtype=np.int16)
        sim_ag = np.empty((n_sims, n_rem), dtype=np.int16)
        batch_size = 2_500
        for start in range(0, n_sims, batch_size):
            end = min(start + batch_size, n_sims)
            u = rng.random((end - start, n_rem))
            cells = (u[:, :, None] > cdf[None, :, :]).sum(axis=2)
            sim_hg[start:end] = (cells // n_side).astype(np.int16)
            sim_ag[start:end] = (cells % n_side).astype(np.int16)

        h_pts_m = np.where(sim_hg > sim_ag, 3, np.where(sim_hg == sim_ag, 1, 0))
        a_pts_m = np.where(sim_ag > sim_hg, 3, np.where(sim_hg == sim_ag, 1, 0))

        for c_i in range(n_clubs):
            hm = home_idx == c_i
            am = away_idx == c_i
            pts[:, c_i] += h_pts_m[:, hm].sum(axis=1) + a_pts_m[:, am].sum(axis=1)
            gf[:, c_i] += sim_hg[:, hm].sum(axis=1) + sim_ag[:, am].sum(axis=1)
            ga[:, c_i] += sim_ag[:, hm].sum(axis=1) + sim_hg[:, am].sum(axis=1)

        sample_hg = sim_hg[0].astype(int)
        sample_ag = sim_ag[0].astype(int)

    gd = gf - ga
    jitter = rng.random((n_sims, n_clubs)) * 1e-3
    composite = pts.astype(np.float64) * 1e6 + gd.astype(np.float64) * 1e3 + gf.astype(np.float64) + jitter
    order = np.argsort(-composite, axis=1)
    positions = np.empty_like(order)
    positions[np.arange(n_sims)[:, None], order] = np.arange(1, n_clubs + 1)[None, :]

    table_df = pd.DataFrame({
        "team": clubs,
        "is_promoted": [1 if c in promoted_set else 0 for c in clubs],
        "seed_elo": [round(float(club_elo_map.get(c, 1500.0)), 1) for c in clubs],
        "played": cur_pld,
        "won": cur_w,
        "drawn": cur_d,
        "lost": cur_l,
        "current_gd": cur_gf - cur_ga,
        "current_points": cur_pts,
        "exp_points": np.round(pts.mean(axis=0), 2),
        "pts_p05": np.percentile(pts, 5, axis=0).astype(int),
        "pts_p95": np.percentile(pts, 95, axis=0).astype(int),
        "exp_gd": np.round(gd.mean(axis=0), 1),
        "exp_gf": np.round(gf.mean(axis=0), 1),
        "exp_ga": np.round(ga.mean(axis=0), 1),
        "exp_position": np.round(positions.mean(axis=0), 2),
        "title_pct": np.round((positions == 1).mean(axis=0) * 100.0, 2),
        "top4_pct": np.round((positions <= 4).mean(axis=0) * 100.0, 2),
        "top6_pct": np.round((positions <= 6).mean(axis=0) * 100.0, 2),
        "relegation_pct": np.round((positions >= 18).mean(axis=0) * 100.0, 2),
    })

    sort_idx = np.lexsort((-table_df["exp_gd"].to_numpy(), -table_df["exp_points"].to_numpy()))
    table_df = table_df.iloc[sort_idx].reset_index(drop=True)
    table_df.insert(0, "sim_rank", np.arange(1, n_clubs + 1))
    return table_df, sample_hg, sample_ag


def _build_fixture_predictions_df(
    fixtures_df: pd.DataFrame,
    probs: FloatArray,
    summaries: list[dict[str, Any]],
    sample_hg: npt.NDArray[np.int_],
    sample_ag: npt.NDArray[np.int_],
) -> pd.DataFrame:
    code_map = {0: "A", 1: "D", 2: "H"}
    pred_code = [code_map[int(c)] for c in np.argmax(probs, axis=1)]
    sampled_scores = [f"{int(h)}-{int(a)}" for h, a in zip(sample_hg, sample_ag)]
    sampled_res = ["H" if int(h) > int(a) else ("D" if int(h) == int(a) else "A") for h, a in zip(sample_hg, sample_ag)]

    return pd.DataFrame({
        "match_id": fixtures_df["match_id"].astype(str),
        "matchday": fixtures_df["matchday"].astype(int),
        "date": pd.to_datetime(fixtures_df["date"]).dt.strftime("%Y-%m-%d"),
        "home_team": fixtures_df["home_team"].astype(str),
        "away_team": fixtures_df["away_team"].astype(str),
        "prob_H": np.round(probs[:, 2], 4),
        "prob_D": np.round(probs[:, 1], 4),
        "prob_A": np.round(probs[:, 0], 4),
        "upset_risk_pct": np.round([s["upset_risk_pct"] for s in summaries], 1),
        "exp_home_goals": np.round([s["exp_home_goals"] for s in summaries], 2),
        "exp_away_goals": np.round([s["exp_away_goals"] for s in summaries], 2),
        "prob_over_2_5": np.round([s["prob_over_2_5"] for s in summaries], 4),
        "prob_btts": np.round([s["prob_btts"] for s in summaries], 4),
        "pred_result": pred_code,
        "pred_scoreline": [s["modal_scoreline"] for s in summaries],
        "pred_scoreline_prob": np.round([s["modal_scoreline_prob"] for s in summaries], 4),
        "sampled_sim_scoreline": sampled_scores,
        "sampled_sim_result": sampled_res,
    })


def run_live_season_update(
    phase_choice: str = "auto",
    n_sims: int = 10_000,
    download: bool = True,
    rebuild_preseason: bool = False,
    reports_dir: Path = REPORTS_DIR,
    viz_dir: Path = VISUALIZATIONS_DIR,
    show_ui: bool = True,
) -> dict[str, Any]:
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("live_season_updater", "live_season_updater")
    plot_mod = _import_module("visualization/07_plot_prem_table_graphics.py")

    predictor = select_and_load_champion_predictor(phase_choice=phase_choice, reports_dir=reports_dir, logger=logger)
    played_df, rem_df = fetch_and_parse_live_season(download=download, logger=logger)
    all_380 = pd.concat([played_df, rem_df], ignore_index=True).sort_values(
        by=["matchday", "date", "home_team"], kind="mergesort"
    ).reset_index(drop=True)

    clubs_2627 = sorted(set(all_380["home_team"].astype(str).unique()) | set(all_380["away_team"].astype(str).unique()))

    # Historical matches strictly before 2026-27 + 2025-26 Championship priors
    hist_matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    hist_matches = pd.DataFrame(hist_matches.loc[hist_matches["season"] != LIVE_SEASON]).sort_values(
        by=["date", "season", "home_team"], kind="mergesort"
    ).reset_index(drop=True)
    priors_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
    priors_df = pd.read_parquet(priors_path) if priors_path.exists() else None

    prev_epl_clubs = set(
        hist_matches.loc[hist_matches["season"] == "2025-26", "home_team"].astype(str).unique()
    )
    promoted_2627 = {c for c in clubs_2627 if c not in prev_epl_clubs}

    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    pre_fixtures_csv = reports_dir / "preseason_2026_27_all_380_fixtures.csv"
    pre_table_csv = reports_dir / "preseason_2026_27_table.csv"

    # ==========================================================================
    # LAYER 1: FROZEN PRE-SEASON 2026-27 BASELINE (ALL 380 MATCHES — DAY 0)
    # ==========================================================================
    if rebuild_preseason or (not pre_fixtures_csv.exists()) or (not pre_table_csv.exists()):
        day0_date = pd.Timestamp("2026-08-15")
        pre_feats = _build_club_snapshot_features(hist_matches, priors_df, all_380, LIVE_SEASON, day0_date, logger)
        pre_probs = predictor["predict_fn"](pre_feats)
        pre_grids, pre_summaries = calibrate_match_scoreline_distributions(pre_feats, pre_probs)

        day0_elo = {
            str(r["home_team"]): float(r["home_elo_pre"])
            for r in pre_feats.drop_duplicates(subset=["home_team"]).to_dict(orient="records")
        }
        pre_table_df, pre_shg, pre_sag = simulate_season_with_locked_results(
            clubs_2627, pd.DataFrame(), all_380, pre_grids, day0_elo, promoted_2627, n_sims=n_sims
        )
        pre_ledger_df = _build_fixture_predictions_df(all_380, pre_probs, pre_summaries, pre_shg, pre_sag)
        pre_ledger_df.to_csv(pre_fixtures_csv, index=False)
        pre_table_df.to_csv(pre_table_csv, index=False)

        plot_mod.plot_broadcast_prem_table(
            pre_table_df,
            "2026-27 Pre-Season Projected Premier League Table (Frozen Before Matchday 1)",
            f"Predetermined Day-0 forecast | Model: Phase {predictor['phase_id']} {predictor['champ_name']} | 10,000 Monte Carlo runs",
            viz_dir / "preseason_2026_27_prem_table.png",
            mode="preseason",
            footer=f"Source: OpenFootball & Football-Data.co.uk | Model: Phase {predictor['phase_id']} Champion (Zero Retraining)",
            logger=logger,
        )
        preseason_created = True
    else:
        pre_table_df = pd.read_csv(pre_table_csv)
        pre_ledger_df = pd.read_csv(pre_fixtures_csv)
        preseason_created = False

    # ==========================================================================
    # LAYER 2: LIVE UPDATING 2026-27 REST-OF-SEASON PREDICTION
    # ==========================================================================
    if not played_df.empty:
        # Align columns to hist_matches; backfill any not-yet-published live shot/card stats cleanly
        aligned_played = pd.DataFrame(index=played_df.index)
        for col in hist_matches.columns:
            aligned_played[col] = played_df[col] if col in played_df.columns else np.nan
        hg_arr = np.nan_to_num(np.asarray(pd.to_numeric(aligned_played["home_goals"], errors="coerce"), dtype=np.float64), nan=1.0)
        ag_arr = np.nan_to_num(np.asarray(pd.to_numeric(aligned_played["away_goals"], errors="coerce"), dtype=np.float64), nan=1.0)
        stat_defaults: dict[str, npt.NDArray[np.float64]] = {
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
        for s_col, fallback_arr in stat_defaults.items():
            if s_col in aligned_played.columns:
                num_s = np.asarray(pd.to_numeric(aligned_played[s_col], errors="coerce"), dtype=np.float64)
                aligned_played[s_col] = np.where(np.isnan(num_s), fallback_arr, num_s)

        live_history = pd.concat([hist_matches, aligned_played], ignore_index=True).sort_values(
            by=["date", "season", "home_team"], kind="mergesort"
        ).reset_index(drop=True)
        probe_dt: Any = pd.to_datetime(played_df["date"]).max() + pd.Timedelta(days=4)
    else:
        live_history = hist_matches
        probe_dt = pd.Timestamp("2026-08-15")

    if not rem_df.empty:
        rem_feats = _build_club_snapshot_features(live_history, priors_df, rem_df, LIVE_SEASON, probe_dt, logger)
        rem_probs = predictor["predict_fn"](rem_feats)
        rem_grids, rem_summaries = calibrate_match_scoreline_distributions(rem_feats, rem_probs)
        live_elo = {
            str(r["home_team"]): float(r["home_elo_pre"])
            for r in rem_feats.drop_duplicates(subset=["home_team"]).to_dict(orient="records")
        }
    else:
        rem_probs = np.zeros((0, 3), dtype=np.float64)
        rem_grids = np.zeros((0, 8, 8), dtype=np.float64)
        rem_summaries = []
        live_elo = {c: 1500.0 for c in clubs_2627}

    live_table_df, rem_shg, rem_sag = simulate_season_with_locked_results(
        clubs_2627, played_df, rem_df, rem_grids, live_elo, promoted_2627, n_sims=n_sims
    )
    # Attach Delta vs. Frozen Pre-Season Projection
    pre_pts_map = dict(zip(pre_table_df["team"].astype(str), pre_table_df["exp_points"].astype(float)))
    live_table_df["preseason_exp_points"] = np.round([pre_pts_map.get(str(t), np.nan) for t in live_table_df["team"]], 2)
    live_table_df["delta_vs_preseason"] = (live_table_df["exp_points"] - live_table_df["preseason_exp_points"]).round(2)

    rem_ledger_df = (
        _build_fixture_predictions_df(rem_df, rem_probs, rem_summaries, rem_shg, rem_sag)
        if not rem_df.empty
        else pd.DataFrame()
    )

    live_table_csv = reports_dir / "live_2026_27_projected_table.csv"
    live_rem_csv = reports_dir / "live_2026_27_remaining_fixtures.csv"
    history_csv = reports_dir / "live_2026_27_history.csv"

    # Compare against previous run in history log before appending
    prev_snapshot: dict[str, Any] | None = None
    if history_csv.exists():
        hist_log = pd.read_csv(history_csv)
        if not hist_log.empty:
            prev_snapshot = hist_log.iloc[-1].to_dict()

    live_table_df.to_csv(live_table_csv, index=False)
    rem_ledger_df.to_csv(live_rem_csv, index=False)

    # Evaluate Frozen Pre-Season Predictions against actual 2026-27 matches played so far!
    preseason_audit: dict[str, Any] | None = None
    if not played_df.empty and not pre_ledger_df.empty:
        chk = played_df.merge(
            pre_ledger_df[["match_id", "prob_A", "prob_D", "prob_H", "pred_result", "pred_scoreline"]],
            on="match_id",
            how="inner",
        )
        if not chk.empty:
            y_act = chk["target"].to_numpy(dtype=int)
            p_pre = validate_probabilities(chk[["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64))
            m_pre = evaluate_predictions(y_act, p_pre)
            act_sc = [f"{int(h)}-{int(a)}" for h, a in zip(chk["home_goals"], chk["away_goals"])]
            exact_hits = int(sum(ps == ac for ps, ac in zip(chk["pred_scoreline"], act_sc)))
            preseason_audit = {
                "n_scored": len(chk),
                "log_loss": float(m_pre["log_loss"]),
                "accuracy": float(m_pre["accuracy"]),
                "exact_hits": exact_hits,
            }

    # Append live snapshot to week-by-week history log
    top_row = live_table_df.iloc[0]
    snap_row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "matches_played": int(len(played_df)),
        "matches_remaining": int(len(rem_df)),
        "model_phase": int(predictor["phase_id"]),
        "model_name": str(predictor["champ_name"]),
        "title_favorite": str(top_row["team"]),
        "title_favorite_pct": float(top_row["title_pct"]),
        "title_favorite_proj_pts": float(top_row["exp_points"]),
        "preseason_live_ll": round(preseason_audit["log_loss"], 4) if preseason_audit else np.nan,
        "preseason_live_acc": round(preseason_audit["accuracy"], 4) if preseason_audit else np.nan,
    }
    pd.DataFrame([snap_row]).to_csv(history_csv, mode="a", header=not history_csv.exists(), index=False)

    # Render Broadcast Prem Table + Title/Relegation Odds Graphics (+ refresh 2025-26 Broadcast Table)
    n_pld = int(len(played_df))
    chart_live_tbl = plot_mod.plot_broadcast_prem_table(
        live_table_df,
        f"2026-27 Live Projected Premier League Standings ({n_pld} / {len(all_380)} Played)",
        f"Model: Phase {predictor['phase_id']} {predictor['champ_name']} (Zero Retraining) | Locked real pts + {n_sims:,} rest-of-season sims",
        viz_dir / "live_2026_27_prem_table.png",
        mode="live",
        footer=f"Updated {datetime.now().strftime('%Y-%m-%d %H:%M')} | Δ Pre-Szn = Live Projected Points minus Frozen Day-0 Pre-Season Projection",
        logger=logger,
    )
    chart_live_odds = plot_mod.plot_title_and_relegation_odds(
        live_table_df,
        f"2026-27 Live Title Race, Top-4 & Relegation Odds ({n_pld} / {len(all_380)} Played)",
        f"Model: Phase {predictor['phase_id']} {predictor['champ_name']} | {n_sims:,} Gamma-Poisson + Dixon-Coles simulations",
        viz_dir / "live_2026_27_title_and_relegation.png",
        footer=f"Updated {datetime.now().strftime('%Y-%m-%d %H:%M')} | Gideon ML Lab — 01_EPL_Predictor",
        logger=logger,
    )

    chart_2526 = None
    csv_2526 = reports_dir / "simulated_league_table_2025_26.csv"
    if csv_2526.exists():
        chart_2526 = plot_mod.plot_broadcast_prem_table(
            pd.read_csv(csv_2526),
            "2025-26 Projected Premier League Final Standings (10,000 Monte Carlo Runs)",
            "Broadcast-style simulated table vs. actual 2025-26 final points | Green = Top-4 UCL | Blue = 5th Europa | Red = Relegation",
            viz_dir / "29_prem_table_broadcast_2025_26.png",
            mode="2025_26",
            logger=logger,
        )

    if show_ui:
        delta_msg = ""
        if prev_snapshot is not None:
            dm = n_pld - int(prev_snapshot["matches_played"])
            delta_msg = f" | Since last update: [bold green]+{dm} matches[/bold green]"
        print_banner(
            f"live_season_updater.py — Live {LIVE_SEASON} Premier League Forecaster",
            [
                f"[cyan]Champion Engine:[/cyan] Phase {predictor['phase_id']} — {predictor['champ_name']} (T={predictor['temperature']:.3f}, zero retraining)",
                f"[cyan]Season Progress:[/cyan] {n_pld} played / {len(rem_df)} remaining | Promoted clubs: {', '.join(sorted(promoted_2627)) or 'None'}{delta_msg}",
            ],
            border_style="bright_green",
        )

        # 1. Live Broadcast Standings Terminal Table
        t_live = make_table(
            f"2026-27 Live Projected Final Premier League Table ({n_pld} Played | {n_sims:,} Sims)",
            [
                ("Pos", "right", "bold"),
                ("Club", "left", "bold white"),
                ("Pld", "right", "dim"),
                ("Now Pts", "right", "white"),
                ("Proj Pts [90% CI]", "right", "bold cyan"),
                ("Δ Pre-Szn", "right", "magenta"),
                ("Proj GD", "right", "cyan"),
                ("Title %", "right", "bold yellow"),
                ("Top-4 %", "right", "green"),
                ("Releg %", "right", "red"),
            ],
        )
        for r in live_table_df.to_dict(orient="records"):
            rk = int(r["sim_rank"])
            pos_s = f"[bold green]{rk}[/bold green]" if rk <= 4 else (f"[bold red]{rk}[/bold red]" if rk >= 18 else str(rk))
            c_lbl = f"{r['team']} [P]" if int(r["is_promoted"]) == 1 else str(r["team"])
            dv = float(r["delta_vs_preseason"])
            dv_s = f"[green]{dv:+4.1f}[/green]" if dv >= 1.0 else (f"[red]{dv:+4.1f}[/red]" if dv <= -1.0 else f"{dv:+4.1f}")
            t_live.add_row(
                pos_s,
                c_lbl,
                str(int(r["played"])),
                str(int(r["current_points"])),
                f"{float(r['exp_points']):5.1f} [{int(r['pts_p05'])}–{int(r['pts_p95'])}]",
                dv_s,
                f"{float(r['exp_gd']):+5.1f}",
                f"{float(r['title_pct']):5.1f}%",
                f"{float(r['top4_pct']):5.1f}%",
                f"{float(r['relegation_pct']):5.1f}%",
            )
            if rk in (4, 17):
                t_live.add_section()
        console.print()
        console.print(t_live)

        # 2. Next Matchday Preview (first 10 upcoming unplayed fixtures)
        if not rem_ledger_df.empty:
            next_10 = rem_ledger_df.head(10)
            t_next = make_table(
                "Next Upcoming 2026-27 Fixtures (Live Form Projections)",
                [
                    ("MD", "right", "dim"),
                    ("Date", "center", "dim"),
                    ("Fixture", "left", "bold white"),
                    ("P(H/D/A)", "center", "cyan"),
                    ("O2.5 / BTTS", "center", "green"),
                    ("Modal Pick", "center", "magenta"),
                    ("Sampled Sim", "center", "yellow"),
                ],
            )
            for fr in next_10.to_dict(orient="records"):
                t_next.add_row(
                    str(fr["matchday"]),
                    str(fr["date"]),
                    f"{_short(str(fr['home_team']))} vs {_short(str(fr['away_team']))}",
                    f"{float(fr['prob_H'])*100:2.0f}/{float(fr['prob_D'])*100:2.0f}/{float(fr['prob_A'])*100:2.0f}%",
                    f"{float(fr['prob_over_2_5'])*100:2.0f}% / {float(fr['prob_btts'])*100:2.0f}%",
                    f"{fr['pred_scoreline']} ({fr['pred_result']})",
                    f"{fr['sampled_sim_scoreline']} ({fr['sampled_sim_result']})",
                )
            console.print()
            console.print(t_next)

        if preseason_audit is not None:
            console.print(
                f"\n[bold cyan]📊 Frozen Pre-Season Baseline Scorecard ({preseason_audit['n_scored']} played 2026-27 matches):[/bold cyan] "
                f"Log Loss = [bold]{preseason_audit['log_loss']:.4f}[/bold] | "
                f"Outcome Acc = [bold]{preseason_audit['accuracy']*100:.1f}%[/bold] | "
                f"Exact Score Hits = [bold]{preseason_audit['exact_hits']}[/bold]"
            )
        console.print(
            f"\n[bold green]🏆 Live 2026-27 Projected Champion:[/bold green] {top_row['team']} "
            f"([bold yellow]{float(top_row['title_pct']):.1f}% Title[/bold yellow] | {float(top_row['exp_points']):.1f} proj pts)"
        )
        status_pre = "Created new frozen Day-0 baseline" if preseason_created else "Kept existing frozen Day-0 baseline"
        console.print(f"[dim]Pre-Season 380-match ledger ({status_pre}) -> {pre_fixtures_csv}[/dim]")
        console.print(f"[bold green]✔ Live projected table & fixtures ->[/bold green] {live_table_csv.name}, {live_rem_csv.name}")
        console.print(f"[bold green]✔ Exported Prem table graphics    ->[/bold green] {chart_live_tbl.name}, {chart_live_odds.name}" + (f", {chart_2526.name}" if chart_2526 else ""))
        console.print(f"[dim]Completed in {time.monotonic() - started:.2f}s | History log -> {history_csv}[/dim]\n")

    return {
        "predictor": predictor,
        "live_table": live_table_df,
        "preseason_table": pre_table_df,
        "remaining_fixtures": rem_ledger_df,
        "charts": [chart_live_tbl, chart_live_odds],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 2026-27 Premier League Forecaster & Auto-Updater (Zero Retraining)")
    parser.add_argument("--phase", type=str, default="auto", choices=("auto", "1", "2", "3"),
                        help="Saved Champion phase to use (default: auto = best 2025-26 Test phase)")
    parser.add_argument("--sims", type=int, default=10_000, help="Monte Carlo rest-of-season simulations (default: 10,000)")
    parser.add_argument("--no-download", action="store_true", help="Skip web refresh and use local raw 2026-27 files")
    parser.add_argument("--rebuild-preseason", action="store_true",
                        help="Overwrite the frozen Day-0 Pre-Season 380-match baseline with the selected phase model")
    args = parser.parse_args()

    run_live_season_update(
        phase_choice=args.phase,
        n_sims=args.sims,
        download=not args.no_download,
        rebuild_preseason=args.rebuild_preseason,
        show_ui=True,
    )


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/data_processing/04_clean_matches.py
# PURPOSE: Standardize club names, dates, types, and Championship priors
# ==============================================================================

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    DATA_PROCESSED_DIR,
    STANDARDIZED_TARGET_ENCODING,
    TEAM_NAME_MAP,
)
from scripts.utils.logging_setup import (
    get_logger,
    log_dataframe_summary,
    log_row_count_diff,
)


def _import_sibling(module_filename: str):
    module_path = Path(__file__).resolve().parent / module_filename
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def standardize_team_names(
    df: pd.DataFrame,
    col_mapping: dict[str, str],
    logger,
    strict: bool = True,
) -> pd.DataFrame:
    """Map raw club columns to canonical names using config.TEAM_NAME_MAP."""
    out = df.copy()
    renames_seen = {}

    for raw_col, clean_col in col_mapping.items():
        if raw_col not in out.columns:
            continue
        stripped = out[raw_col].astype(str).str.strip()
        mapped = stripped.map(TEAM_NAME_MAP)

        unmapped_mask = mapped.isna() & out[raw_col].notna()
        unmapped = sorted(stripped[unmapped_mask].unique().tolist())
        if unmapped:
            if strict:
                raise ValueError(f"Unmapped team names in {raw_col}: {unmapped}")
            mapped = mapped.fillna(stripped)

        for raw_val, canon_val in zip(stripped, mapped):
            if raw_val != canon_val:
                renames_seen[raw_val] = canon_val

        out[clean_col] = mapped

    if renames_seen:
        logger.info("Standardized %d distinct team spellings", len(renames_seen))
        logger.debug("Team renames: %s", renames_seen)
    return out


def standardize_dates_and_keys(df: pd.DataFrame, logger, stage_name: str) -> pd.DataFrame:
    out = df.copy()
    before = len(out)

    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    out["match_id"] = (
        out["season"].astype(str)
        + "__"
        + out["home_team"].astype(str)
        + "__"
        + out["away_team"].astype(str)
    )
    out = out.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)
    out = out.drop_duplicates(subset=["match_id"], keep="first").reset_index(drop=True)
    log_row_count_diff(logger, before, len(out), f"{stage_name}_dedup_match_id")
    return out


def add_target_columns(
    df: pd.DataFrame,
    home_goal_col: str = "home_goals",
    away_goal_col: str = "away_goals",
) -> pd.DataFrame:
    out = df.copy()
    conditions = [
        out[home_goal_col] > out[away_goal_col],
        out[home_goal_col] == out[away_goal_col],
        out[home_goal_col] < out[away_goal_col],
    ]
    out["result"] = np.select(conditions, ["H", "D", "A"], default=None)
    out["target"] = out["result"].map(STANDARDIZED_TARGET_ENCODING).astype("Int64")
    return out


def clean_openfootball(df: pd.DataFrame, logger) -> pd.DataFrame:
    if df.empty:
        return df
    out = standardize_team_names(
        df, {"home_team_raw": "home_team", "away_team_raw": "away_team"}, logger, strict=True
    )
    out = standardize_dates_and_keys(out, logger, "clean_openfootball")
    out = add_target_columns(out, "home_goals", "away_goals")
    return out


def clean_football_data_e0(df: pd.DataFrame, logger) -> pd.DataFrame:
    if df.empty:
        return df
    out = standardize_team_names(
        df, {"home_team_raw": "home_team", "away_team_raw": "away_team"}, logger, strict=True
    )
    out = standardize_dates_and_keys(out, logger, "clean_football_data_e0")
    return out


def clean_understat(df: pd.DataFrame, logger) -> pd.DataFrame:
    if df.empty:
        return df
    out = standardize_team_names(
        df, {"home_team_raw": "home_team", "away_team_raw": "away_team"}, logger, strict=True
    )
    out = standardize_dates_and_keys(out, logger, "clean_understat")
    return out


def clean_clubelo(df: pd.DataFrame, logger) -> pd.DataFrame:
    if df.empty:
        return df
    out = standardize_team_names(df, {"club_raw": "team"}, logger, strict=False)
    out["from_date"] = pd.to_datetime(out["from_date"], errors="coerce").dt.normalize()
    out["to_date"] = pd.to_datetime(out["to_date"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["team", "elo", "from_date", "to_date"]).copy()
    return out


def clean_championship_priors(fd_e1: pd.DataFrame, logger) -> pd.DataFrame:
    """Aggregate prior-season Championship (E1) stats for newly promoted clubs."""
    if fd_e1.empty:
        logger.warning("No Championship E1 data available; skipping championship_priors.")
        return pd.DataFrame()

    work = fd_e1.copy()
    if "div" in work.columns:
        before = len(work)
        work = work[work["div"] == "E1"].copy()
        log_row_count_diff(logger, before, len(work), "filter_true_E1_rows")
        if work.empty:
            logger.warning(
                "All rows in E1 files had div != 'E1' — re-run 01_download_data.py to fetch real E1.csv files!"
            )
            return pd.DataFrame()

    work = standardize_team_names(
        work, {"home_team_raw": "home_team", "away_team_raw": "away_team"}, logger, strict=False
    )

    # Build team-perspective rows
    home = pd.DataFrame({
        "season": work["season"],
        "team": work["home_team"],
        "gf": work["fd_home_goals"].astype(float),
        "ga": work["fd_away_goals"].astype(float),
        "shots_for": work["home_shots"].astype(float) if "home_shots" in work.columns else np.nan,
        "sot_for": work["home_sot"].astype(float) if "home_sot" in work.columns else np.nan,
    })
    away = pd.DataFrame({
        "season": work["season"],
        "team": work["away_team"],
        "gf": work["fd_away_goals"].astype(float),
        "ga": work["fd_home_goals"].astype(float),
        "shots_for": work["away_shots"].astype(float) if "away_shots" in work.columns else np.nan,
        "sot_for": work["away_sot"].astype(float) if "away_sot" in work.columns else np.nan,
    })
    long_df = pd.concat([home, away], ignore_index=True)
    long_df["points"] = np.where(
        long_df["gf"] > long_df["ga"], 3.0, np.where(long_df["gf"] == long_df["ga"], 1.0, 0.0)
    )
    long_df["gd"] = long_df["gf"] - long_df["ga"]

    priors = (
        long_df.groupby(["season", "team"], as_index=False)
        .agg(
            championship_matches=("points", "count"),
            championship_points=("points", "sum"),
            championship_ppg=("points", "mean"),
            championship_gd_per_game=("gd", "mean"),
            championship_gf_per_game=("gf", "mean"),
            championship_ga_per_game=("ga", "mean"),
            championship_shots_for_pg=("shots_for", "mean"),
            championship_sot_for_pg=("sot_for", "mean"),
        )
    )
    priors["championship_rank"] = (
        priors.sort_values(
            ["season", "championship_points", "championship_gd_per_game", "championship_gf_per_game"],
            ascending=[True, False, False, False],
        )
        .groupby("season")
        .cumcount()
        + 1
    )
    priors = priors.sort_values(["season", "championship_rank"]).reset_index(drop=True)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
    priors.to_parquet(out_path, index=False)
    logger.info("Saved Championship priors -> %s", out_path)
    log_dataframe_summary(logger, priors, "championship_priors")
    return priors


def main():
    logger = get_logger("04_clean_matches", "04_clean_matches")
    loader = _import_sibling("02_load_data.py")

    of_clean = clean_openfootball(loader.load_openfootball_matches(logger), logger)
    fd_e0_clean = clean_football_data_e0(loader.load_football_data_matches("E0", logger=logger), logger)
    clean_championship_priors(loader.load_football_data_matches("E1", logger=logger), logger)
    elo_clean = clean_clubelo(loader.load_clubelo_ratings(logger), logger)
    us_clean = clean_understat(loader.load_understat_matches(logger), logger)

    logger.info(
        "Cleaning smoke test complete | openfootball=%d | fd_e0=%d | clubelo=%d | understat=%d",
        len(of_clean), len(fd_e0_clean), len(elo_clean), len(us_clean),
    )


if __name__ == "__main__":
    main()

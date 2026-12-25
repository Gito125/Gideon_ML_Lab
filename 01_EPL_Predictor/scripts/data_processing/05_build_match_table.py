# ==============================================================================
# FILE: scripts/data_processing/05_build_match_table.py
# PURPOSE: Merge all 4 cleaned sources into one unified matches_clean.parquet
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

from scripts.config import DATA_PROCESSED_DIR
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


def _lookup_prematch_clubelo(
    matches: pd.DataFrame, elo_df: pd.DataFrame, logger
) -> pd.DataFrame:
    """Attach strictly pre-match ClubElo ratings (evaluated at match_date - 1 day)."""
    out = matches.copy()
    if elo_df.empty:
        logger.warning("ClubElo DataFrame is empty — setting home/away_clubelo_pre to NaN.")
        out["home_clubelo_pre"] = np.nan
        out["away_clubelo_pre"] = np.nan
        out["clubelo_diff_pre"] = np.nan
        return out

    elo_by_team = {
        team: grp.sort_values("from_date").reset_index(drop=True)
        for team, grp in elo_df.groupby("team")
    }

    def _get_elo(team: str, match_date: pd.Timestamp) -> float:
        grp = elo_by_team.get(team)
        if grp is None or pd.isna(match_date):
            return np.nan
        # Use match_date - 1 day to strictly guarantee pre-match Elo (zero leakage).
        pre_date = match_date - pd.Timedelta(days=1)
        hit = grp[(grp["from_date"] <= pre_date) & (grp["to_date"] >= pre_date)]
        if not hit.empty:
            return float(hit.iloc[-1]["elo"])
        # Fallback: latest rating strictly before match_date
        prior = grp[grp["from_date"] < match_date]
        if not prior.empty:
            return float(prior.iloc[-1]["elo"])
        return np.nan

    out["home_clubelo_pre"] = [
        _get_elo(team, dt) for team, dt in zip(out["home_team"], out["date"])
    ]
    out["away_clubelo_pre"] = [
        _get_elo(team, dt) for team, dt in zip(out["away_team"], out["date"])
    ]
    out["clubelo_diff_pre"] = out["home_clubelo_pre"] - out["away_clubelo_pre"]

    matched_pct = out[["home_clubelo_pre", "away_clubelo_pre"]].notna().all(axis=1).mean() * 100
    logger.info("Pre-match ClubElo coverage: %.2f%% of matches", matched_pct)
    return out


def build_match_table(logger=None) -> pd.DataFrame:
    logger = logger or get_logger("05_build_match_table", "05_build_match_table")
    loader = _import_sibling("02_load_data.py")
    cleaner = _import_sibling("04_clean_matches.py")

    # 1. Load & clean all sources
    of_clean = cleaner.clean_openfootball(loader.load_openfootball_matches(logger), logger)
    fd_e0_clean = cleaner.clean_football_data_e0(
        loader.load_football_data_matches("E0", logger=logger), logger
    )
    cleaner.clean_championship_priors(
        loader.load_football_data_matches("E1", logger=logger), logger
    )
    elo_clean = cleaner.clean_clubelo(loader.load_clubelo_ratings(logger), logger)
    us_clean = cleaner.clean_understat(loader.load_understat_matches(logger), logger)

    if of_clean.empty:
        raise RuntimeError("OpenFootball backbone is empty — run 01_download_data.py first.")

    # Start from OpenFootball canonical backbone
    df = of_clean[[
        "match_id", "season", "matchday", "date",
        "home_team", "away_team",
        "home_goals", "away_goals", "ht_home_goals", "ht_away_goals",
        "result", "target",
    ]].copy()
    assert df["match_id"].is_unique, "Backbone match_id is not unique!"
    logger.info("Backbone initialized from OpenFootball | rows=%d", len(df))

    # 2. Merge Football-Data E0 match stats (1-to-1)
    if not fd_e0_clean.empty:
        fd_cols = [
            c for c in (
                "match_id", "date", "referee",
                "fd_home_goals", "fd_away_goals",
                "home_shots", "away_shots", "home_sot", "away_sot",
                "home_corners", "away_corners", "home_fouls", "away_fouls",
                "home_yellow", "away_yellow", "home_red", "away_red",
                "odds_avg_h", "odds_avg_d", "odds_avg_a",
            )
            if c in fd_e0_clean.columns
        ]
        before = len(df)
        df = df.merge(
            fd_e0_clean[fd_cols].rename(columns={"date": "fd_date"}),
            on="match_id",
            how="left",
            validate="one_to_one",
        )
        log_row_count_diff(logger, before, len(df), "merge_football_data_e0")

        matched = df["fd_home_goals"].notna().sum()
        logger.info("Football-Data E0 matched: %d / %d matches", matched, len(df))

        # Check score agreement where both exist
        both = df["fd_home_goals"].notna() & df["home_goals"].notna()
        disagree = int(
            (
                (df.loc[both, "home_goals"] != df.loc[both, "fd_home_goals"])
                | (df.loc[both, "away_goals"] != df.loc[both, "fd_away_goals"])
            ).sum()
        )
        if disagree > 0:
            logger.error("Score disagreements between OpenFootball and Football-Data: %d", disagree)
        else:
            logger.info("Score agreement OpenFootball <-> Football-Data: 100%% (%d matches)", int(both.sum()))

        # Prefer Football-Data kickoff date when available (handles rescheduled dates accurately)
        date_diffs = int((df["fd_date"].notna() & (df["date"] != df["fd_date"])).sum())
        if date_diffs > 0:
            logger.info("Updated %d match dates using Football-Data official kickoff dates", date_diffs)
        df["date"] = df["fd_date"].fillna(df["date"])
        df = df.drop(columns=["fd_date", "fd_home_goals", "fd_away_goals"])
    else:
        logger.warning("Football-Data E0 is empty — match stats & odds will be missing.")

    # 3. Merge Understat xG stats (1-to-1)
    xg_cols = ["home_xg", "away_xg", "home_npxg", "away_npxg", "home_ppda", "away_ppda", "home_deep", "away_deep"]
    if not us_clean.empty:
        keep_us = ["match_id"] + [c for c in xg_cols if c in us_clean.columns]
        before = len(df)
        df = df.merge(us_clean[keep_us], on="match_id", how="left", validate="one_to_one")
        log_row_count_diff(logger, before, len(df), "merge_understat")
        if "home_xg" in df.columns:
            logger.info("Understat xG matched: %d / %d matches", int(df["home_xg"].notna().sum()), len(df))
    else:
        logger.warning("Understat DataFrame is empty — setting xG columns to NaN.")
        for col in xg_cols:
            df[col] = np.nan

    # 4. Attach pre-match ClubElo ratings
    df = _lookup_prematch_clubelo(df, elo_clean, logger)

    # 5. Final chronological sort & export
    df = df.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = DATA_PROCESSED_DIR / "matches_clean.parquet"
    csv_path = DATA_PROCESSED_DIR / "matches_clean.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    logger.info("Saved unified match table -> %s (and %s)", parquet_path, csv_path)
    log_dataframe_summary(logger, df, "matches_clean")
    return df


if __name__ == "__main__":
    build_match_table()

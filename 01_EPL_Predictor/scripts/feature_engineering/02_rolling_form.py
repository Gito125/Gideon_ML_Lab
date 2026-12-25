# ==============================================================================
# FILE: scripts/feature_engineering/02_rolling_form.py
# PURPOSE: Leakage-free pre-match rolling form, shot quality, venue form & rest
# ==============================================================================

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import DATA_PROCESSED_DIR, LOGS_DIR
from scripts.utils.logging_setup import get_logger, log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

ROLLING_WINDOWS = (3, 5, 10)
EWMA_SPAN = 6
MAX_REST_DAYS = 21.0


def _to_team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Reshape match table into 2 chronological team-match rows per fixture."""
    df = matches.copy()
    # Clip the single known Football-Data typo where SOT > Shots
    h_sot = np.minimum(df["home_sot"].astype(float), df["home_shots"].astype(float))
    a_sot = np.minimum(df["away_sot"].astype(float), df["away_shots"].astype(float))

    home_pts = np.where(df["home_goals"] > df["away_goals"], 3.0, np.where(df["home_goals"] == df["away_goals"], 1.0, 0.0))
    away_pts = np.where(df["away_goals"] > df["home_goals"], 3.0, np.where(df["home_goals"] == df["away_goals"], 1.0, 0.0))

    home = pd.DataFrame({
        "match_id": df["match_id"],
        "season": df["season"],
        "date": df["date"],
        "matchday": df["matchday"].astype(float),
        "team": df["home_team"],
        "is_home": 1,
        "points": home_pts,
        "gf": df["home_goals"].astype(float),
        "ga": df["away_goals"].astype(float),
        "gd": (df["home_goals"] - df["away_goals"]).astype(float),
        "shots_for": df["home_shots"].astype(float),
        "shots_against": df["away_shots"].astype(float),
        "sot_for": h_sot,
        "sot_against": a_sot,
        "corners_for": df["home_corners"].astype(float),
        "corners_against": df["away_corners"].astype(float),
        "fouls": df["home_fouls"].astype(float),
        "cards": df["home_yellow"].astype(float) + 2.0 * df["home_red"].astype(float),
        "xg_for": df["home_xg"].astype(float) if "home_xg" in df.columns else np.nan,
        "xg_against": df["away_xg"].astype(float) if "away_xg" in df.columns else np.nan,
    })

    away = pd.DataFrame({
        "match_id": df["match_id"],
        "season": df["season"],
        "date": df["date"],
        "matchday": df["matchday"].astype(float),
        "team": df["away_team"],
        "is_home": 0,
        "points": away_pts,
        "gf": df["away_goals"].astype(float),
        "ga": df["home_goals"].astype(float),
        "gd": (df["away_goals"] - df["home_goals"]).astype(float),
        "shots_for": df["away_shots"].astype(float),
        "shots_against": df["home_shots"].astype(float),
        "sot_for": a_sot,
        "sot_against": h_sot,
        "corners_for": df["away_corners"].astype(float),
        "corners_against": df["home_corners"].astype(float),
        "fouls": df["away_fouls"].astype(float),
        "cards": df["away_yellow"].astype(float) + 2.0 * df["away_red"].astype(float),
        "xg_for": df["away_xg"].astype(float) if "away_xg" in df.columns else np.nan,
        "xg_against": df["home_xg"].astype(float) if "home_xg" in df.columns else np.nan,
    })

    long_df = pd.concat([home, away], ignore_index=True)
    long_df["sot_diff"] = long_df["sot_for"] - long_df["sot_against"]
    long_df["shots_diff"] = long_df["shots_for"] - long_df["shots_against"]
    long_df["xg_diff"] = long_df["xg_for"] - long_df["xg_against"]
    long_df = long_df.sort_values(["team", "date", "match_id"], kind="mergesort").reset_index(drop=True)
    return long_df


def _count_matches_last_14d(dates: pd.Series) -> pd.Series:
    """Count strictly prior matches played by a team within the preceding 14 days."""
    ns = dates.astype("int64").to_numpy()
    window_ns = int(pd.Timedelta(days=14).value)
    counts = np.zeros(len(ns), dtype=float)
    left = 0
    for right in range(len(ns)):
        while ns[right] - ns[left] > window_ns:
            left += 1
        counts[right] = float(right - left)
    return pd.Series(counts, index=dates.index)


def compute_rolling_form_features(matches: pd.DataFrame, logger=None) -> pd.DataFrame:
    """Compute strictly pre-match (.shift(1)) rolling form, venue form, and rest features."""
    logger = logger or get_logger("02_rolling_form", "02_rolling_form")
    long_df = _to_team_long(matches)
    has_xg = long_df["xg_for"].notna().any()

    roll_metrics = [
        "points", "gf", "ga", "gd",
        "shots_for", "shots_against", "shots_diff",
        "sot_for", "sot_against", "sot_diff",
        "corners_for", "cards",
    ]
    if has_xg:
        roll_metrics += ["xg_for", "xg_against", "xg_diff"]

    grp = long_df.groupby("team", sort=False)

    # 1. Overall rolling windows (strictly shifted by 1!)
    feat_cols = []
    for w in ROLLING_WINDOWS:
        for col in roll_metrics:
            out_col = f"roll{w}_{col}"
            long_df[out_col] = grp[col].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
            feat_cols.append(out_col)

    # 2. Exponentially weighted form (recent matches carry more weight)
    for col in ("points", "gd", "sot_diff", "shots_diff"):
        out_col = f"ewm_{col}"
        long_df[out_col] = grp[col].transform(lambda s: s.shift(1).ewm(span=EWMA_SPAN, min_periods=1).mean())
        feat_cols.append(out_col)

    # 3. Venue-specific rolling form (Home-only for home games, Away-only for away games)
    vgrp = long_df.groupby(["team", "is_home"], sort=False)
    for col in ("points", "gd", "gf", "ga", "sot_diff"):
        out_col = f"venue_roll5_{col}"
        long_df[out_col] = vgrp[col].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        feat_cols.append(out_col)

    # 4. Rest days & 14-day fixture congestion
    long_df["rest_days"] = grp["date"].diff().dt.days.clip(lower=1, upper=MAX_REST_DAYS).fillna(MAX_REST_DAYS)
    long_df["matches_last_14d"] = grp["date"].transform(_count_matches_last_14d)
    feat_cols += ["rest_days", "matches_last_14d"]

    # Leakage spot-check log on 1 team's first 4 matches
    sample_team = long_df["team"].iloc[0]
    sample = long_df[long_df["team"] == sample_team].head(4)[["date", "gf", "roll3_gf", "points", "roll3_points"]]
    logger.info("Leakage spot-check (%s first 4 matches):\n%s", sample_team, sample.to_string(index=False))

    # 5. Pivot back to match level (Home perspective & Away perspective)
    home_feats = (
        long_df[long_df["is_home"] == 1][["match_id", "matchday"] + feat_cols]
        .rename(columns={c: f"home_{c}" for c in feat_cols})
    )
    away_feats = (
        long_df[long_df["is_home"] == 0][["match_id"] + feat_cols]
        .rename(columns={c: f"away_{c}" for c in feat_cols})
    )

    out = home_feats.merge(away_feats, on="match_id", how="inner", validate="one_to_one")
    out["season_progress"] = out["matchday"] / 38.0

    # 6. High-signal Home-minus-Away difference features
    diff_pairs = [
        ("roll3_points", "diff_roll3_points"),
        ("roll5_points", "diff_roll5_points"),
        ("roll10_points", "diff_roll10_points"),
        ("roll5_gd", "diff_roll5_gd"),
        ("roll10_gd", "diff_roll10_gd"),
        ("roll5_sot_diff", "diff_roll5_sot_diff"),
        ("roll10_sot_diff", "diff_roll10_sot_diff"),
        ("roll5_shots_diff", "diff_roll5_shots_diff"),
        ("ewm_points", "diff_ewm_points"),
        ("ewm_gd", "diff_ewm_gd"),
        ("ewm_sot_diff", "diff_ewm_sot_diff"),
        ("venue_roll5_points", "diff_venue_roll5_points"),
        ("venue_roll5_gd", "diff_venue_roll5_gd"),
        ("rest_days", "diff_rest_days"),
        ("matches_last_14d", "diff_matches_last_14d"),
    ]
    if has_xg:
        diff_pairs += [("roll5_xg_diff", "diff_roll5_xg_diff"), ("roll10_xg_diff", "diff_roll10_xg_diff")]

    diff_data = {
        diff_col: out[f"home_{base_col}"] - out[f"away_{base_col}"]
        for base_col, diff_col in diff_pairs
    }
    out = pd.concat([out, pd.DataFrame(diff_data, index=out.index)], axis=1)

    log_dataframe_summary(logger, out, "rolling_form_features")
    return out


def main():
    started = time.monotonic()
    logger = get_file_logger("02_rolling_form", "02_rolling_form")
    print_banner(
        "02_rolling_form — Strictly Pre-Match Rolling & Venue Features",
        [f"[cyan]Windows={ROLLING_WINDOWS} | EWMA span={EWMA_SPAN} | Max rest={int(MAX_REST_DAYS)}d[/cyan]"],
        border_style="cyan",
    )

    matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    rolling_df = compute_rolling_form_features(matches, logger=logger)

    table = make_table(
        f"Rolling Form Summary ({time.monotonic() - started:.2f}s)",
        [("Metric", "left", "bold"), ("Value", "right", "cyan")],
    )
    table.add_row("Matches", f"{len(rolling_df):,}")
    table.add_row("Rolling & Diff Features", str(rolling_df.shape[1] - 1))
    table.add_row("Early-Season Null Cells", f"{int(rolling_df.isna().sum().sum()):,}")
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '02_rolling_form.log'}[/dim]\n")


if __name__ == "__main__":
    main()

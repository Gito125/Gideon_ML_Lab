# ==============================================================================
# FILE: scripts/feature_engineering/01_elo.py
# PURPOSE: Custom pre-match EPL Elo rating system (with Championship priors)
#          + optional ClubElo alignment
# ==============================================================================

import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import DATA_PROCESSED_DIR, LOGS_DIR, PHASE_1_SEASONS
from scripts.utils.logging_setup import get_logger
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

# Tunable Elo defaults (can be tuned on Validation 2024-25!)
BASE_ELO = 1500.0
K_FACTOR = 24.0
HOME_ADV = 60.0
REVERSION_ALPHA = 0.25
PROMOTED_BASE_ELO = 1380.0


def _prev_season_str(season: str) -> str:
    start_year = int(season.split("-")[0]) - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def _goal_diff_multiplier(gd: int) -> float:
    abs_gd = abs(int(gd))
    if abs_gd <= 1:
        return 1.0
    if abs_gd == 2:
        return 1.5
    return (11.0 + abs_gd) / 8.0


def _promoted_prior_elo(
    team: str,
    season: str,
    priors_lookup: dict[tuple[str, str], dict],
    fallback_elo: float = PROMOTED_BASE_ELO,
) -> float:
    """Estimate initial EPL Elo for a newly promoted club using prior-season Championship PPG."""
    prev_s = _prev_season_str(season)
    rec = priors_lookup.get((prev_s, team))
    if not rec:
        return fallback_elo
    # Typical promoted Championship clubs earn ~1.70 to 2.20 PPG.
    # Map 1.70 -> ~1365, 2.00 -> ~1405, 2.20 -> ~1430 (clipped to [1330, 1450]).
    ppg = float(rec.get("championship_ppg", 1.85))
    est = PROMOTED_BASE_ELO + (ppg - 1.85) * 130.0
    return float(np.clip(est, 1330.0, 1450.0))


def compute_elo_features(
    matches: pd.DataFrame,
    priors_df: pd.DataFrame | None = None,
    k_factor: float = K_FACTOR,
    home_adv: float = HOME_ADV,
    reversion_alpha: float = REVERSION_ALPHA,
    logger=None,
) -> pd.DataFrame:
    """Compute strictly pre-match custom Elo ratings & momentum in chronological order."""
    logger = logger or get_logger("01_elo", "01_elo")
    logger.info(
        "Computing Elo | BASE=%.1f K=%.1f HOME_ADV=%.1f ALPHA=%.2f PROMOTED_BASE=%.1f",
        BASE_ELO, k_factor, home_adv, reversion_alpha, PROMOTED_BASE_ELO,
    )

    priors_lookup: dict[tuple[str, str], dict] = {}
    if priors_df is not None and not priors_df.empty:
        for row in priors_df.to_dict(orient="records"):
            priors_lookup[(str(row["season"]), str(row["team"]))] = row

    work = matches.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)

    current_elo: dict[str, float] = {}
    elo_history: dict[str, deque] = {}
    prev_season_teams: set[str] = set()
    active_season: str | None = None

    records = []
    season_end_snapshots: dict[str, dict[str, float]] = {}

    for row in work.itertuples(index=False):
        season = row.season
        home = row.home_team
        away = row.away_team

        # Handle season transition: mean reversion for returning clubs & priors for promoted clubs
        if season != active_season:
            if active_season is not None:
                season_end_snapshots[active_season] = {
                    t: current_elo[t] for t in prev_season_teams if t in current_elo
                }
                # Regress existing Elo ratings toward league mean 1500
                for t in list(current_elo.keys()):
                    current_elo[t] = (1.0 - reversion_alpha) * current_elo[t] + reversion_alpha * BASE_ELO

            season_teams = set(work.loc[work["season"] == season, "home_team"].unique())
            for t in season_teams:
                if active_season is None:
                    # First season in Phase 1 (2021-22): seed promoted clubs from 2020-21 E1, others at BASE_ELO
                    if (_prev_season_str(season), t) in priors_lookup:
                        current_elo[t] = _promoted_prior_elo(t, season, priors_lookup)
                    else:
                        current_elo[t] = BASE_ELO
                elif t not in prev_season_teams:
                    # Newly promoted into this season
                    prior_elo = _promoted_prior_elo(t, season, priors_lookup)
                    if t in current_elo:
                        # Blend returning Yo-Yo club's decayed EPL Elo with Championship prior
                        current_elo[t] = 0.5 * current_elo[t] + 0.5 * prior_elo
                    else:
                        current_elo[t] = prior_elo
                elo_history.setdefault(t, deque(maxlen=6))

            prev_season_teams = season_teams
            active_season = season

        # 1. RECORD STRICTLY PRE-MATCH RATINGS BEFORE UPDATING
        h_elo = float(current_elo.get(home, BASE_ELO))
        a_elo = float(current_elo.get(away, BASE_ELO))
        elo_diff = h_elo - a_elo
        elo_diff_adj = elo_diff + home_adv
        expected_home = 1.0 / (1.0 + 10.0 ** (-elo_diff_adj / 400.0))

        # 5-match Elo momentum (current pre-match Elo minus Elo 5 matches ago)
        h_hist = elo_history.setdefault(home, deque(maxlen=6))
        a_hist = elo_history.setdefault(away, deque(maxlen=6))
        h_mom5 = (h_elo - h_hist[0]) if len(h_hist) >= 5 else (h_elo - h_hist[0] if len(h_hist) >= 1 else 0.0)
        a_mom5 = (a_elo - a_hist[0]) if len(a_hist) >= 5 else (a_elo - a_hist[0] if len(a_hist) >= 1 else 0.0)

        records.append({
            "match_id": row.match_id,
            "home_elo_pre": h_elo,
            "away_elo_pre": a_elo,
            "elo_diff_pre": elo_diff,
            "elo_expected_home": expected_home,
            "home_elo_change_last5": h_mom5,
            "away_elo_change_last5": a_mom5,
            "diff_elo_change_last5": h_mom5 - a_mom5,
        })

        # Store pre-match Elo into rolling history BEFORE post-match update
        h_hist.append(h_elo)
        a_hist.append(a_elo)

        # 2. UPDATE POST-MATCH ELO RATINGS
        hg = int(row.home_goals)
        ag = int(row.away_goals)
        actual_home = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        mult = _goal_diff_multiplier(hg - ag)
        delta = k_factor * mult * (actual_home - expected_home)
        current_elo[home] = h_elo + delta
        current_elo[away] = a_elo - delta

    if active_season is not None:
        season_end_snapshots[active_season] = {
            t: current_elo[t] for t in prev_season_teams if t in current_elo
        }

    for s, snap in season_end_snapshots.items():
        ranked = sorted(snap.items(), key=lambda kv: kv[1], reverse=True)
        top3 = ", ".join(f"{t} ({v:.0f})" for t, v in ranked[:3])
        bot3 = ", ".join(f"{t} ({v:.0f})" for t, v in ranked[-3:])
        logger.info("Season %s end Elo | Top 3: %s | Bottom 3: %s", s, top3, bot3)

    elo_df = pd.DataFrame(records)

    # Optional ClubElo features if present in matches_clean
    if "home_clubelo_pre" in work.columns and work["home_clubelo_pre"].notna().any():
        elo_df["home_clubelo_pre"] = work["home_clubelo_pre"].values
        elo_df["away_clubelo_pre"] = work["away_clubelo_pre"].values
        elo_df["clubelo_diff_pre"] = work["clubelo_diff_pre"].values
        corr = elo_df[["home_elo_pre", "home_clubelo_pre"]].corr().iloc[0, 1]
        logger.info("Custom Elo vs ClubElo Pearson correlation: r=%.4f", corr)

    return elo_df


def main():
    started = time.monotonic()
    logger = get_file_logger("01_elo", "01_elo")
    print_banner(
        "01_elo — Custom EPL Elo Ratings (Championship-Seeded)",
        [f"[cyan]K={K_FACTOR} | HomeAdv=+{HOME_ADV} | Reversion={REVERSION_ALPHA} | Seasons={', '.join(PHASE_1_SEASONS)}[/cyan]"],
        border_style="magenta",
    )

    matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    priors_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
    priors = pd.read_parquet(priors_path) if priors_path.exists() else None

    elo_df = compute_elo_features(matches, priors_df=priors, logger=logger)
    merged = matches[["match_id", "season", "home_team", "away_team"]].merge(elo_df, on="match_id")

    latest_season = PHASE_1_SEASONS[-1]
    latest = merged[merged["season"] == latest_season]
    final_home = latest.groupby("home_team")["home_elo_pre"].last()
    final_away = latest.groupby("away_team")["away_elo_pre"].last()
    summary = ((final_home + final_away) / 2.0).sort_values(ascending=False)

    table = make_table(
        f"Custom Elo Sanity Check — {latest_season} Top 6 & Bottom 4 ({time.monotonic() - started:.2f}s)",
        [("Rank", "right", "dim"), ("Club", "left", "bold white"), ("Pre-Match Avg End Elo", "right", "magenta")],
    )
    clubs_list = list(summary.items())
    for idx, (club, val) in enumerate(clubs_list[:6], start=1):
        table.add_row(str(idx), club, f"{val:.1f}")
    table.add_section()
    for idx, (club, val) in enumerate(clubs_list[-4:], start=len(clubs_list) - 3):
        table.add_row(str(idx), club, f"{val:.1f}")

    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '01_elo.log'}[/dim]\n")


if __name__ == "__main__":
    main()

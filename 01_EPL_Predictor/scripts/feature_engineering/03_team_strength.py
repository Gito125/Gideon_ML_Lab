# ==============================================================================
# FILE: scripts/feature_engineering/03_team_strength.py
# PURPOSE: Advanced pre-match team-strength signals (Attack/Defense, Shot
#          Efficiency, H2H history, Newly Promoted Priors & Cold-Start Flags)
# ==============================================================================

import sys
import time
from collections import defaultdict, deque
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

EPS = 1e-6
SHRINKAGE_GAMES = 5.0  # Smooths early-season relative strength toward league average 1.0


def _prev_season_str(season: str) -> str:
    start_year = int(season.split("-")[0]) - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def compute_team_strength_features(
    matches: pd.DataFrame,
    priors_df: pd.DataFrame | None = None,
    logger=None,
) -> pd.DataFrame:
    """Compute strictly pre-match relative attack/defense strength, H2H, and promoted indicators."""
    logger = logger or get_logger("03_team_strength", "03_team_strength")
    work = matches.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)

    # Map prior-season Championship clubs -> stats
    priors_lookup: dict[tuple[str, str], dict] = {}
    if priors_df is not None and not priors_df.empty:
        for row in priors_df.to_dict(orient="records"):
            priors_lookup[(str(row["season"]), str(row["team"]))] = row

    # Build strictly chronological per-team season-to-date accumulators
    # (No look-ahead: read stats BEFORE updating with current match!)
    league_goals_sum = 0.0
    league_sot_sum = 0.0
    league_team_games = 0

    # Per-season team accumulators: season -> team -> dict
    team_std = defaultdict(lambda: {"games": 0, "gf": 0.0, "ga": 0.0, "shots": 0.0, "sot_for": 0.0, "sot_against": 0.0})
    # Cross-season recent 10-match queues for shot accuracy & conversion
    recent_shots = defaultdict(lambda: deque(maxlen=10))
    recent_sot = defaultdict(lambda: deque(maxlen=10))
    recent_gf = defaultdict(lambda: deque(maxlen=10))
    # H2H history keyed by sorted pair (teamA, teamB) -> deque of (winner_team_or_None)
    h2h_history = defaultdict(lambda: deque(maxlen=4))

    active_season = None
    prev_season_teams: set[str] = set()
    promoted_this_season: set[str] = set()
    promoted_matched_count = 0

    rows = []

    for row in work.itertuples(index=False):
        season = row.season
        home = row.home_team
        away = row.away_team

        if season != active_season:
            season_teams = set(work.loc[work["season"] == season, "home_team"].unique())
            if active_season is None:
                # 2021-22: promoted clubs are those present in 2020-21 Championship E1
                prev_s = _prev_season_str(season)
                promoted_this_season = {t for t in season_teams if (prev_s, t) in priors_lookup}
            else:
                promoted_this_season = season_teams - prev_season_teams
            promoted_matched_count += sum(
                1 for t in promoted_this_season if (_prev_season_str(season), t) in priors_lookup
            )
            team_std.clear()
            prev_season_teams = season_teams
            active_season = season

        # Prior league averages (fallback to historical EPL priors on Matchday 1 of 2021-22)
        lg_gpg = (league_goals_sum / league_team_games) if league_team_games >= 20 else 1.40
        lg_sotpg = (league_sot_sum / league_team_games) if league_team_games >= 20 else 4.50

        hs = team_std[home]
        as_ = team_std[away]

        def _shrunk_ratio(total: float, games: int, lg_avg: float) -> float:
            # Bayesian-style shrinkage toward 1.0 when games played is small
            return (total + SHRINKAGE_GAMES * lg_avg) / ((games + SHRINKAGE_GAMES) * max(lg_avg, EPS))

        h_att_g = _shrunk_ratio(hs["gf"], hs["games"], lg_gpg)
        h_def_g = _shrunk_ratio(hs["ga"], hs["games"], lg_gpg)
        a_att_g = _shrunk_ratio(as_["gf"], as_["games"], lg_gpg)
        a_def_g = _shrunk_ratio(as_["ga"], as_["games"], lg_gpg)

        h_att_sot = _shrunk_ratio(hs["sot_for"], hs["games"], lg_sotpg)
        h_def_sot = _shrunk_ratio(hs["sot_against"], hs["games"], lg_sotpg)
        a_att_sot = _shrunk_ratio(as_["sot_for"], as_["games"], lg_sotpg)
        a_def_sot = _shrunk_ratio(as_["sot_against"], as_["games"], lg_sotpg)

        exp_h_g_threat = h_att_g * a_def_g
        exp_a_g_threat = a_att_g * h_def_g
        exp_h_sot_threat = h_att_sot * a_def_sot
        exp_a_sot_threat = a_att_sot * h_def_sot

        # Shot accuracy & conversion over strictly prior <=10 matches
        def _ratio_sum(num_q: deque, den_q: deque) -> float:
            den = sum(den_q)
            return float(sum(num_q) / den) if den > 0 else np.nan

        h_sot_acc = _ratio_sum(recent_sot[home], recent_shots[home])
        a_sot_acc = _ratio_sum(recent_sot[away], recent_shots[away])
        h_conv = _ratio_sum(recent_gf[home], recent_sot[home])
        a_conv = _ratio_sum(recent_gf[away], recent_sot[away])

        # Strictly prior H2H history
        pair_key = tuple(sorted((home, away)))
        prior_h2h = h2h_history[pair_key]
        h2h_n = len(prior_h2h)
        if h2h_n > 0:
            h2h_pts = sum(3.0 if w == home else (1.0 if w is None else 0.0) for w in prior_h2h)
            h2h_ppg = h2h_pts / h2h_n
        else:
            h2h_ppg = np.nan

        # Promoted club flags & Championship prior PPG
        prev_s = _prev_season_str(season)
        h_is_prom = int(home in promoted_this_season)
        a_is_prom = int(away in promoted_this_season)
        h_prior = priors_lookup.get((prev_s, home), {}) if h_is_prom else {}
        a_prior = priors_lookup.get((prev_s, away), {}) if a_is_prom else {}

        rows.append({
            "match_id": row.match_id,
            "home_attack_strength_g": h_att_g,
            "home_defense_strength_g": h_def_g,
            "away_attack_strength_g": a_att_g,
            "away_defense_strength_g": a_def_g,
            "expected_home_goal_threat": exp_h_g_threat,
            "expected_away_goal_threat": exp_a_g_threat,
            "expected_goal_threat_diff": exp_h_g_threat - exp_a_g_threat,
            "home_attack_strength_sot": h_att_sot,
            "home_defense_strength_sot": h_def_sot,
            "away_attack_strength_sot": a_att_sot,
            "away_defense_strength_sot": a_def_sot,
            "expected_home_sot_threat": exp_h_sot_threat,
            "expected_away_sot_threat": exp_a_sot_threat,
            "expected_sot_threat_diff": exp_h_sot_threat - exp_a_sot_threat,
            "home_sot_accuracy_10": h_sot_acc,
            "away_sot_accuracy_10": a_sot_acc,
            "diff_sot_accuracy_10": (h_sot_acc - a_sot_acc) if (pd.notna(h_sot_acc) and pd.notna(a_sot_acc)) else np.nan,
            "home_goal_conversion_10": h_conv,
            "away_goal_conversion_10": a_conv,
            "diff_goal_conversion_10": (h_conv - a_conv) if (pd.notna(h_conv) and pd.notna(a_conv)) else np.nan,
            "h2h_home_ppg_last4": h2h_ppg,
            "h2h_matches_count": float(h2h_n),
            "has_h2h_history": int(h2h_n > 0),
            "home_is_promoted": h_is_prom,
            "away_is_promoted": a_is_prom,
            "home_champ_prior_ppg": float(h_prior["championship_ppg"]) if "championship_ppg" in h_prior else np.nan,
            "away_champ_prior_ppg": float(a_prior["championship_ppg"]) if "championship_ppg" in a_prior else np.nan,
            "home_games_played_season": float(hs["games"]),
            "away_games_played_season": float(as_["games"]),
            "has_full_roll5_history": int(len(recent_gf[home]) >= 5 and len(recent_gf[away]) >= 5),
        })

        # UPDATE ACCUMULATORS STRICTLY AFTER RECORDING PRE-MATCH FEATURES
        hg = float(row.home_goals)
        ag = float(row.away_goals)
        h_sh = float(row.home_shots)
        a_sh = float(row.away_shots)
        h_sot_val = min(float(row.home_sot), h_sh)
        a_sot_val = min(float(row.away_sot), a_sh)

        hs["games"] += 1
        hs["gf"] += hg
        hs["ga"] += ag
        hs["shots"] += h_sh
        hs["sot_for"] += h_sot_val
        hs["sot_against"] += a_sot_val

        as_["games"] += 1
        as_["gf"] += ag
        as_["ga"] += hg
        as_["shots"] += a_sh
        as_["sot_for"] += a_sot_val
        as_["sot_against"] += h_sot_val

        league_goals_sum += hg + ag
        league_sot_sum += h_sot_val + a_sot_val
        league_team_games += 2

        recent_shots[home].append(h_sh)
        recent_shots[away].append(a_sh)
        recent_sot[home].append(h_sot_val)
        recent_sot[away].append(a_sot_val)
        recent_gf[home].append(hg)
        recent_gf[away].append(ag)

        winner = home if hg > ag else (away if ag > hg else None)
        h2h_history[pair_key].append(winner)

    logger.info("Matched %d newly promoted team-seasons to Championship priors", promoted_matched_count)
    out = pd.DataFrame(rows)
    log_dataframe_summary(logger, out, "team_strength_features")
    return out


def main():
    started = time.monotonic()
    logger = get_file_logger("03_team_strength", "03_team_strength")
    print_banner(
        "03_team_strength — Attack/Defense Strength, Efficiency & H2H",
        [f"[cyan]Shrinkage prior={int(SHRINKAGE_GAMES)} games | Strictly pre-match accumulators[/cyan]"],
        border_style="blue",
    )

    matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    priors_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
    priors = pd.read_parquet(priors_path) if priors_path.exists() else None

    ts_df = compute_team_strength_features(matches, priors_df=priors, logger=logger)

    table = make_table(
        f"Team Strength Summary ({time.monotonic() - started:.2f}s)",
        [("Metric", "left", "bold"), ("Value", "right", "cyan")],
    )
    table.add_row("Matches", f"{len(ts_df):,}")
    table.add_row("Strength & H2H Features", str(ts_df.shape[1] - 1))
    table.add_row("Matches with H2H History", f"{int(ts_df['has_h2h_history'].sum()):,} / {len(ts_df):,}")
    table.add_row("Promoted Home Appearances", f"{int(ts_df['home_is_promoted'].sum()):,}")
    console.print()
    console.print(table)
    console.print(f"[dim]Full log -> {LOGS_DIR / '03_team_strength.log'}[/dim]\n")


if __name__ == "__main__":
    main()

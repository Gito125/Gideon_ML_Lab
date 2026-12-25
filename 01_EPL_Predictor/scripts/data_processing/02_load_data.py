# ==============================================================================
# FILE: scripts/data_processing/02_load_data.py
# PURPOSE: Load untouched raw files from all 4 sources into structured DataFrames
# ==============================================================================

import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    LOGS_DIR,
    MAPPING_FOOTBALL_DATA_SEASON_CODES,
    PHASE_1_SEASONS,
    RAW_CLUBELO_DIR,
    RAW_FOOTBALL_DATA_DIR,
    RAW_OPENFOOTBALL_DIR,
    RAW_UNDERSTAT_DIR,
    TEAM_NAME_MAP,
)
from scripts.utils.logging_setup import get_logger, log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _parse_matchday(round_str) -> int | None:
    if not isinstance(round_str, str):
        return None
    match = re.search(r"(\d+)", round_str)
    return int(match.group(1)) if match else None


def _unpack_openfootball_score(score_obj):
    """Handle both dict {'ft': [h, a], 'ht': [hh, ha]} and list [h, a] formats."""
    ft_home = ft_away = ht_home = ht_away = None
    if isinstance(score_obj, dict):
        ft = score_obj.get("ft")
        ht = score_obj.get("ht")
        if isinstance(ft, list) and len(ft) == 2:
            ft_home, ft_away = ft[0], ft[1]
        if isinstance(ht, list) and len(ht) == 2:
            ht_home, ht_away = ht[0], ht[1]
    elif isinstance(score_obj, list) and len(score_obj) == 2:
        ft_home, ft_away = score_obj[0], score_obj[1]
    return ft_home, ft_away, ht_home, ht_away


def load_openfootball_matches(logger=None) -> pd.DataFrame:
    logger = logger or get_logger("02_load_data", "02_load_data")
    rows = []
    files_read = 0

    for season in PHASE_1_SEASONS:
        path = RAW_OPENFOOTBALL_DIR / f"{season}_en.1.json"
        if not path.exists():
            logger.warning("Missing OpenFootball file: %s", path)
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        matches = data.get("matches", [])
        files_read += 1

        for match in matches:
            ft_h, ft_a, ht_h, ht_a = _unpack_openfootball_score(match.get("score"))
            rows.append({
                "season": season,
                "round": match.get("round"),
                "matchday": _parse_matchday(match.get("round")),
                "date": match.get("date"),
                "time": match.get("time"),
                "home_team_raw": match.get("team1"),
                "away_team_raw": match.get("team2"),
                "home_goals": ft_h,
                "away_goals": ft_a,
                "ht_home_goals": ht_h,
                "ht_away_goals": ht_a,
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ("matchday", "home_goals", "away_goals", "ht_home_goals", "ht_away_goals"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    logger.info("OpenFootball loaded | files=%d | rows=%d", files_read, len(df))
    if not df.empty:
        log_dataframe_summary(logger, df, "raw_openfootball")
    return df


def _read_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def expected_div_mismatch(actual_divs: list, expected_div: str) -> bool:
    return any(str(div).strip() != expected_div for div in actual_divs)


def load_football_data_matches(division: str = "E0", seasons=None, logger=None) -> pd.DataFrame:
    logger = logger or get_logger("02_load_data", "02_load_data")
    if seasons is None:
        seasons = list(PHASE_1_SEASONS) if division == "E0" else list(MAPPING_FOOTBALL_DATA_SEASON_CODES.keys())

    frames = []
    files_read = 0

    for season in seasons:
        code = MAPPING_FOOTBALL_DATA_SEASON_CODES.get(season)
        if not code:
            continue
        path = RAW_FOOTBALL_DATA_DIR / f"{code}_{division}.csv"
        if not path.exists():
            logger.warning("Missing Football-Data (%s) file for %s: %s", division, season, path)
            continue

        raw_df = _read_csv_safe(path)
        before = len(raw_df)
        raw_df = raw_df.dropna(how="all")
        if "HomeTeam" in raw_df.columns and "AwayTeam" in raw_df.columns:
            raw_df = raw_df.dropna(subset=["HomeTeam", "AwayTeam"])
        dropped = before - len(raw_df)
        if dropped > 0:
            logger.info("Football-Data %s (%s): dropped %d blank trailing rows", path.name, season, dropped)

        if "Div" in raw_df.columns:
            actual_divs = raw_df["Div"].dropna().unique().tolist()
            if actual_divs and expected_div_mismatch(actual_divs, division):
                logger.warning("Division mismatch in %s: expected=%s, found=%s", path.name, division, actual_divs)

        raw_df = raw_df.copy()
        raw_df["season"] = season
        frames.append(raw_df)
        files_read += 1

    if not frames:
        logger.warning("No Football-Data (%s) files loaded.", division)
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    rename_map = {
        "Div": "div",
        "Date": "date",
        "Time": "time",
        "HomeTeam": "home_team_raw",
        "AwayTeam": "away_team_raw",
        "Referee": "referee",
        "FTHG": "fd_home_goals",
        "FTAG": "fd_away_goals",
        "FTR": "fd_result",
        "HTHG": "fd_ht_home_goals",
        "HTAG": "fd_ht_away_goals",
        "HTR": "fd_ht_result",
        "HS": "home_shots",
        "AS": "away_shots",
        "HST": "home_sot",
        "AST": "away_sot",
        "HC": "home_corners",
        "AC": "away_corners",
        "HF": "home_fouls",
        "AF": "away_fouls",
        "HY": "home_yellow",
        "AY": "away_yellow",
        "HR": "home_red",
        "AR": "away_red",
        "AvgH": "odds_avg_h",
        "AvgD": "odds_avg_d",
        "AvgA": "odds_avg_a",
        "B365H": "odds_b365_h",
        "B365D": "odds_b365_d",
        "B365A": "odds_b365_a",
    }

    keep_cols = ["season"] + [col for col in rename_map if col in combined.columns]
    df = combined[keep_cols].rename(columns=rename_map).copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, format="mixed", errors="coerce")

    int_cols = [
        "fd_home_goals", "fd_away_goals", "fd_ht_home_goals", "fd_ht_away_goals",
        "home_shots", "away_shots", "home_sot", "away_sot",
        "home_corners", "away_corners", "home_fouls", "away_fouls",
        "home_yellow", "away_yellow", "home_red", "away_red",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    float_cols = [
        "odds_avg_h", "odds_avg_d", "odds_avg_a",
        "odds_b365_h", "odds_b365_d", "odds_b365_a",
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    for suffix in ("h", "d", "a"):
        avg_col, b365_col = f"odds_avg_{suffix}", f"odds_b365_{suffix}"
        if avg_col in df.columns and b365_col in df.columns:
            df[avg_col] = df[avg_col].fillna(df[b365_col])

    logger.info("Football-Data (%s) loaded | files=%d | rows=%d", division, files_read, len(df))
    log_dataframe_summary(logger, df, f"raw_football_data_{division}")
    return df


def load_clubelo_ratings(logger=None) -> pd.DataFrame:
    logger = logger or get_logger("02_load_data", "02_load_data")
    csv_files = sorted(RAW_CLUBELO_DIR.glob("*.csv"))
    if not csv_files:
        logger.warning("No ClubElo CSV files found in %s (returning empty DataFrame).", RAW_CLUBELO_DIR)
        return pd.DataFrame(columns=["club_raw", "country", "level", "elo", "from_date", "to_date"])

    frames = []
    for path in csv_files:
        try:
            raw = pd.read_csv(path, sep=None, engine="python")
            if not raw.empty:
                frames.append(raw)
        except Exception as exc:
            logger.warning("Failed reading ClubElo file %s: %s", path.name, exc)

    if not frames:
        return pd.DataFrame(columns=["club_raw", "country", "level", "elo", "from_date", "to_date"])

    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "Rank": "rank",
        "Club": "club_raw",
        "Country": "country",
        "Level": "level",
        "Elo": "elo",
        "From": "from_date",
        "To": "to_date",
    })
    df["from_date"] = pd.to_datetime(df["from_date"], errors="coerce")
    df["to_date"] = pd.to_datetime(df["to_date"], errors="coerce")
    df["elo"] = pd.to_numeric(df["elo"], errors="coerce").astype("float64")

    logger.info("ClubElo loaded | files=%d | rows=%d", len(csv_files), len(df))
    log_dataframe_summary(logger, df, "raw_clubelo")
    return df


def load_understat_matches(logger=None) -> pd.DataFrame:
    logger = logger or get_logger("02_load_data", "02_load_data")
    frames = []
    files_read = 0

    for season in PHASE_1_SEASONS:
        path = RAW_UNDERSTAT_DIR / f"matches_{season}.csv"
        if not path.exists():
            continue
        try:
            raw = pd.read_csv(path)
            if not raw.empty:
                raw["season"] = season
                frames.append(raw)
                files_read += 1
        except Exception as exc:
            logger.warning("Failed reading Understat file %s: %s", path.name, exc)

    if not frames:
        logger.warning("No Understat CSV files found in %s (returning empty DataFrame).", RAW_UNDERSTAT_DIR)
        return pd.DataFrame(
            columns=[
                "season", "date", "home_team_raw", "away_team_raw",
                "home_xg", "away_xg", "home_npxg", "away_npxg",
                "home_ppda", "away_ppda", "home_deep", "away_deep",
            ]
        )

    combined = pd.concat(frames, ignore_index=True)
    rename_candidates = {
        "date": "date",
        "home_team": "home_team_raw",
        "away_team": "away_team_raw",
        "home_xg": "home_xg",
        "away_xg": "away_xg",
        "home_np_xg": "home_npxg",
        "away_np_xg": "away_npxg",
        "home_npxg": "home_npxg",
        "away_npxg": "away_npxg",
        "home_ppda": "home_ppda",
        "away_ppda": "away_ppda",
        "home_deep_completions": "home_deep",
        "away_deep_completions": "away_deep",
        "home_deep": "home_deep",
        "away_deep": "away_deep",
        "home_goals": "us_home_goals",
        "away_goals": "us_away_goals",
    }
    rename_map = {k: v for k, v in rename_candidates.items() if k in combined.columns}
    df = combined.rename(columns=rename_map).copy()

    keep_cols = [
        c for c in (
            "season", "date", "home_team_raw", "away_team_raw",
            "us_home_goals", "us_away_goals",
            "home_xg", "away_xg", "home_npxg", "away_npxg",
            "home_ppda", "away_ppda", "home_deep", "away_deep",
        )
        if c in df.columns
    ]
    df = df[keep_cols].copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
    for col in ("home_xg", "away_xg", "home_npxg", "away_npxg", "home_ppda", "away_ppda", "home_deep", "away_deep"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    logger.info("Understat loaded | files=%d | rows=%d", files_read, len(df))
    log_dataframe_summary(logger, df, "raw_understat")
    return df


def find_unmapped_teams(df: pd.DataFrame, team_cols=("home_team_raw", "away_team_raw")) -> list[str]:
    names = set()
    for col in team_cols:
        if col in df.columns:
            names.update(df[col].dropna().astype(str).str.strip().unique())
    return sorted(name for name in names if name not in TEAM_NAME_MAP)


def main():
    started = time.monotonic()
    logger = get_file_logger("02_load_data", "02_load_data")
    print_banner(
        "02_load_data — Raw Data Audit & Schema Loader",
        [f"[cyan]Seasons:[/cyan] {', '.join(PHASE_1_SEASONS)}"],
        border_style="cyan",
    )

    sources = [
        ("OpenFootball", "cyan", lambda: load_openfootball_matches(logger), ("home_team_raw", "away_team_raw")),
        ("Football-Data E0", "blue", lambda: load_football_data_matches("E0", logger=logger), ("home_team_raw", "away_team_raw")),
        ("Football-Data E1", "bright_blue", lambda: load_football_data_matches("E1", logger=logger), None),
        ("ClubElo", "magenta", lambda: load_clubelo_ratings(logger), ("club_raw",)),
        ("Understat", "yellow", lambda: load_understat_matches(logger), ("home_team_raw", "away_team_raw")),
    ]

    loaded = []
    with make_progress() as progress:
        task = progress.add_task("[bold white]Loading Raw Sources[/bold white]", total=len(sources))
        for name, color, fn, team_cols in sources:
            df = fn()
            loaded.append((name, color, df, team_cols))
            progress.advance(task)

    table = make_table(
        f"Raw Data Load Summary ({time.monotonic() - started:.2f}s)",
        [
            ("Source", "left", "bold"),
            ("Status", "center", "bold"),
            ("Rows", "right", "white"),
            ("Cols", "right", "white"),
            ("Date Range", "center", "dim"),
            ("Null Cells", "right", "yellow"),
            ("Unmapped Teams", "right", "white"),
        ],
    )

    for name, color, df, team_cols in loaded:
        if df.empty:
            table.add_row(f"[{color}]{name}[/{color}]", "[yellow]EMPTY[/yellow]", "0", "0", "-", "0", "-")
            continue
        date_col = "date" if "date" in df.columns else ("from_date" if "from_date" in df.columns else None)
        date_range = (
            f"{df[date_col].min().date()} → {df[date_col].max().date()}"
            if date_col and df[date_col].notna().any()
            else "-"
        )
        nulls = int(df.isna().sum().sum())
        if team_cols is None:
            unmapped_str = "[dim]n/a (E1)[/dim]"
        else:
            unmapped = find_unmapped_teams(df, team_cols)
            unmapped_str = "[green]0[/green]" if not unmapped else f"[bold red]{len(unmapped)}[/bold red]"
            if unmapped:
                logger.warning("%s unmapped teams: %s", name, unmapped)
        table.add_row(
            f"[{color}]{name}[/{color}]",
            "[bold green]OK[/bold green]",
            f"{len(df):,}",
            str(df.shape[1]),
            date_range,
            str(nulls),
            unmapped_str,
        )

    console.print()
    console.print(table)
    console.print(f"[dim]Full detailed log -> {LOGS_DIR / '02_load_data.log'}[/dim]\n")


if __name__ == "__main__":
    main()

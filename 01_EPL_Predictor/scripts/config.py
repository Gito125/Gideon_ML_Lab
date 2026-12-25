# ==============================================================================
# FILE: scripts/config.py
# PURPOSE: Multi-Phase Central Configuration (Phase 1: 5s | Phase 2: 10s | Phase 3: 20s)
# ==============================================================================

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR = PROJECT_ROOT / "reports" / "generated"

RAW_OPENFOOTBALL_DIR = DATA_RAW_DIR / "openfootball"
RAW_FOOTBALL_DATA_DIR = DATA_RAW_DIR / "football_data"
RAW_CLUBELO_DIR = DATA_RAW_DIR / "clubelo"
RAW_UNDERSTAT_DIR = DATA_RAW_DIR / "understat"


def _make_season_range(start_year: int, end_year: int) -> list[str]:
    """Generate consecutive season strings e.g. 2021..2025 -> ['2021-22', ..., '2025-26']."""
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(start_year, end_year + 1)]


def _season_to_fd_code(season: str) -> str:
    """Convert '2021-22' -> '2122', '2006-07' -> '0607'."""
    parts = season.split("-")
    return f"{parts[0][-2:]}{parts[1][-2:]}"


# ==============================================================================
# MULTI-PHASE DEFINITIONS (Switch anytime via `EPL_PHASE=1`, `2`, or `3`)
# ==============================================================================
PHASE_DEFINITIONS: dict[int, dict[str, object]] = {
    1: {
        "name": "Phase 1 (5 Completed Seasons: 2021-22 to 2025-26)",
        "tag": "phase1_v1",
        "seasons": _make_season_range(2021, 2025),  # 5 seasons  (1,900 matches)
        "prior_season": "2020-21",
    },
    2: {
        "name": "Phase 2 (10 Completed Seasons: 2016-17 to 2025-26)",
        "tag": "phase2_v1",
        "seasons": _make_season_range(2016, 2025),  # 10 seasons (3,800 matches)
        "prior_season": "2015-16",
    },
    3: {
        "name": "Phase 3 (20 Completed Seasons: 2006-07 to 2025-26)",
        "tag": "phase3_v1",
        "seasons": _make_season_range(2006, 2025),  # 20 seasons (7,600 matches)
        "prior_season": "2005-06",
    },
}

ACTIVE_PHASE: int = int(os.environ.get("EPL_PHASE", "3"))
if ACTIVE_PHASE not in PHASE_DEFINITIONS:
    raise ValueError(f"Unsupported EPL_PHASE={ACTIVE_PHASE}. Choose 1 (5s), 2 (10s), or 3 (20s).")

_ACTIVE_SPEC = PHASE_DEFINITIONS[ACTIVE_PHASE]
PHASE: str = str(_ACTIVE_SPEC["name"])
FEATURE_SET_VERSION: str = str(_ACTIVE_SPEC["tag"])
ACTIVE_SEASONS: list[str] = list(_ACTIVE_SPEC["seasons"])  # type: ignore[arg-type]
PRIOR_CHAMPIONSHIP_SEASON: str = str(_ACTIVE_SPEC["prior_season"])

# Keep PHASE_1_SEASONS pointed at ACTIVE_SEASONS so all existing scripts work seamlessly across phases!
PHASE_1_SEASONS: list[str] = ACTIVE_SEASONS

# Full 20-year Football-Data season code lookup (2005-06 prior through 2025-26)
ALL_SUPPORTED_SEASONS: list[str] = _make_season_range(2005, 2025)
MAPPING_FOOTBALL_DATA_SEASON_CODES: dict[str, str] = {
    s: _season_to_fd_code(s)
    for s in [PRIOR_CHAMPIONSHIP_SEASON] + ACTIVE_SEASONS
}
ALL_FOOTBALL_DATA_SEASON_CODES: dict[str, str] = {
    s: _season_to_fd_code(s) for s in ALL_SUPPORTED_SEASONS
}

# Locked chronological holdouts across ALL 3 phases (strictly apples-to-apples!)
VAL_SEASONS: list[str] = ["2024-25"]                         # Always 380 matches
TEST_SEASONS: list[str] = ["2025-26"]                        # Always 380 matches (locked Test)
TRAIN_SEASONS: list[str] = [
    s for s in ACTIVE_SEASONS if s not in VAL_SEASONS and s not in TEST_SEASONS
]
RANDOM_SEED: int = 42

# Live ongoing season configuration (for scripts/simulation/live_season_updater.py)
LIVE_SEASON: str = "2026-27"
LIVE_SEASON_FD_CODE: str = _season_to_fd_code(LIVE_SEASON)

# ==============================================================================
# DATA SOURCE URL TEMPLATES
# ==============================================================================
OPENFOOTBALL_URL_TEMPLATE = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
FOOTBALL_DATA_URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{code}/{division}.csv"
CLUBELO_TEAM_URL_TEMPLATE = "http://api.clubelo.com/{team_name}"
CLUBELO_DATE_URL_TEMPLATE = "http://api.clubelo.com/{YYYY-MM-DD}"
UNDERSTAT_LEAGUE_IDENTIFIER = "ENG-Premier League"

# ==============================================================================
# CANONICAL CLUB NAMES & 20-YEAR MAPPING (2005-06 THROUGH 2025-26: ALL 45 EPL CLUBS)
# ==============================================================================
CANONICAL_TEAM_NAMES = [
    "Arsenal",
    "Aston Villa",
    "Birmingham City",
    "Blackburn Rovers",
    "Blackpool",
    "Bolton Wanderers",
    "Bournemouth",
    "Brentford",
    "Brighton & Hove Albion",
    "Bristol City",
    "Burnley",
    "Cardiff City",
    "Charlton Athletic",
    "Chelsea",
    "Coventry City",
    "Crystal Palace",
    "Derby County",
    "Everton",
    "Fulham",
    "Huddersfield Town",
    "Hull City",
    "Ipswich Town",
    "Leeds United",
    "Leicester City",
    "Liverpool",
    "Luton Town",
    "Manchester City",
    "Manchester United",
    "Middlesbrough",
    "Millwall",
    "Newcastle United",
    "Norwich City",
    "Nottingham Forest",
    "Oxford United",
    "Portsmouth",
    "Preston North End",
    "Queens Park Rangers",
    "Reading",
    "Sheffield United",
    "Sheffield Wednesday",
    "Southampton",
    "Stoke City",
    "Sunderland",
    "Swansea City",
    "Tottenham Hotspur",
    "Watford",
    "West Bromwich Albion",
    "West Ham United",
    "Wigan Athletic",
    "Wolverhampton Wanderers",
    "Wrexham",
]

TEAM_NAME_MAP: dict[str, str] = {
    # Arsenal
    "Arsenal": "Arsenal",
    "Arsenal FC": "Arsenal",
    # Aston Villa
    "Aston Villa": "Aston Villa",
    "Aston Villa FC": "Aston Villa",
    "AstonVilla": "Aston Villa",
    # Birmingham City (Phase 2/3)
    "Birmingham": "Birmingham City",
    "Birmingham City": "Birmingham City",
    "Birmingham City FC": "Birmingham City",
    # Blackburn Rovers (Phase 3)
    "Blackburn": "Blackburn Rovers",
    "Blackburn Rovers": "Blackburn Rovers",
    "Blackburn Rovers FC": "Blackburn Rovers",
    # Blackpool (Phase 3)
    "Blackpool": "Blackpool",
    "Blackpool FC": "Blackpool",
    # Bolton Wanderers (Phase 3)
    "Bolton": "Bolton Wanderers",
    "Bolton Wanderers": "Bolton Wanderers",
    "Bolton Wanderers FC": "Bolton Wanderers",
    # Bournemouth
    "Bournemouth": "Bournemouth",
    "AFC Bournemouth": "Bournemouth",
    "Bournemouth FC": "Bournemouth",
    # Brentford
    "Brentford": "Brentford",
    "Brentford FC": "Brentford",
    # Brighton
    "Brighton": "Brighton & Hove Albion",
    "Brighton and Hove Albion": "Brighton & Hove Albion",
    "Brighton & Hove Albion": "Brighton & Hove Albion",
    "Brighton & Hove Albion FC": "Brighton & Hove Albion",
    # Bristol City (2025-26 Championship / 2026-27 candidate)
    "Bristol City": "Bristol City",
    "Bristol City FC": "Bristol City",
    # Burnley
    "Burnley": "Burnley",
    "Burnley FC": "Burnley",
    # Cardiff City (Phase 2/3)
    "Cardiff": "Cardiff City",
    "Cardiff City": "Cardiff City",
    "Cardiff City FC": "Cardiff City",
    # Charlton Athletic (Phase 3)
    "Charlton": "Charlton Athletic",
    "Charlton Athletic": "Charlton Athletic",
    "Charlton Athletic FC": "Charlton Athletic",
    # Chelsea
    "Chelsea": "Chelsea",
    "Chelsea FC": "Chelsea",
    # Coventry City (2025-26 Championship / 2026-27 candidate)
    "Coventry": "Coventry City",
    "Coventry City": "Coventry City",
    "Coventry City FC": "Coventry City",
    # Crystal Palace
    "Crystal Palace": "Crystal Palace",
    "Crystal Palace FC": "Crystal Palace",
    "CrystalPalace": "Crystal Palace",
    # Derby County (Phase 3)
    "Derby": "Derby County",
    "Derby County": "Derby County",
    "Derby County FC": "Derby County",
    # Everton
    "Everton": "Everton",
    "Everton FC": "Everton",
    # Fulham
    "Fulham": "Fulham",
    "Fulham FC": "Fulham",
    # Huddersfield Town (Phase 2/3)
    "Huddersfield": "Huddersfield Town",
    "Huddersfield Town": "Huddersfield Town",
    "Huddersfield Town AFC": "Huddersfield Town",
    "Huddersfield Town FC": "Huddersfield Town",
    # Hull City (Phase 2/3)
    "Hull": "Hull City",
    "Hull City": "Hull City",
    "Hull City AFC": "Hull City",
    "Hull City FC": "Hull City",
    # Ipswich Town
    "Ipswich": "Ipswich Town",
    "Ipswich Town": "Ipswich Town",
    "Ipswich Town FC": "Ipswich Town",
    # Leeds United
    "Leeds": "Leeds United",
    "Leeds United": "Leeds United",
    "Leeds United FC": "Leeds United",
    # Leicester City
    "Leicester": "Leicester City",
    "Leicester City": "Leicester City",
    "Leicester City FC": "Leicester City",
    # Liverpool
    "Liverpool": "Liverpool",
    "Liverpool FC": "Liverpool",
    # Luton Town
    "Luton": "Luton Town",
    "Luton Town": "Luton Town",
    "Luton Town FC": "Luton Town",
    # Manchester City
    "Man City": "Manchester City",
    "ManCity": "Manchester City",
    "Manchester City": "Manchester City",
    "Manchester City FC": "Manchester City",
    # Manchester United
    "Man United": "Manchester United",
    "ManUnited": "Manchester United",
    "Manchester United": "Manchester United",
    "Manchester United FC": "Manchester United",
    "Manchester Utd": "Manchester United",
    "Man Utd": "Manchester United",
    # Middlesbrough (Phase 2/3)
    "Middlesbrough": "Middlesbrough",
    "Middlesbrough FC": "Middlesbrough",
    # Millwall (2025-26 Championship / 2026-27 candidate)
    "Millwall": "Millwall",
    "Millwall FC": "Millwall",
    # Newcastle United
    "Newcastle": "Newcastle United",
    "Newcastle United": "Newcastle United",
    "Newcastle United FC": "Newcastle United",
    # Norwich City
    "Norwich": "Norwich City",
    "Norwich City": "Norwich City",
    "Norwich City FC": "Norwich City",
    # Nottingham Forest
    "Forest": "Nottingham Forest",
    "Nott'm Forest": "Nottingham Forest",
    "Nottingham Forest": "Nottingham Forest",
    "Nottingham Forest FC": "Nottingham Forest",
    "NottinghamForest": "Nottingham Forest",
    # Oxford United (2025-26 Championship / 2026-27 candidate)
    "Oxford": "Oxford United",
    "Oxford United": "Oxford United",
    "Oxford United FC": "Oxford United",
    # Portsmouth (Phase 3)
    "Portsmouth": "Portsmouth",
    "Portsmouth FC": "Portsmouth",
    # Preston North End (2025-26 Championship / 2026-27 candidate)
    "Preston": "Preston North End",
    "Preston North End": "Preston North End",
    "Preston North End FC": "Preston North End",
    # Queens Park Rangers (Phase 3)
    "QPR": "Queens Park Rangers",
    "Queens Park Rangers": "Queens Park Rangers",
    "Queens Park Rangers FC": "Queens Park Rangers",
    # Reading (Phase 3)
    "Reading": "Reading",
    "Reading FC": "Reading",
    # Sheffield United
    "Sheffield United": "Sheffield United",
    "SheffieldUnited": "Sheffield United",
    "Sheffield Utd": "Sheffield United",
    "Sheffield United FC": "Sheffield United",
    # Sheffield Wednesday (2025-26 Championship / 2026-27 candidate)
    "Sheffield Weds": "Sheffield Wednesday",
    "Sheffield Wed": "Sheffield Wednesday",
    "Sheffield Wednesday": "Sheffield Wednesday",
    "Sheffield Wednesday FC": "Sheffield Wednesday",
    # Southampton
    "Southampton": "Southampton",
    "Southampton FC": "Southampton",
    # Stoke City (Phase 2/3)
    "Stoke": "Stoke City",
    "Stoke City": "Stoke City",
    "Stoke City FC": "Stoke City",
    # Sunderland
    "Sunderland": "Sunderland",
    "Sunderland AFC": "Sunderland",
    "Sunderland FC": "Sunderland",
    # Swansea City (Phase 2/3)
    "Swansea": "Swansea City",
    "Swansea City": "Swansea City",
    "Swansea City AFC": "Swansea City",
    "Swansea City FC": "Swansea City",
    # Tottenham Hotspur
    "Tottenham": "Tottenham Hotspur",
    "Spurs": "Tottenham Hotspur",
    "Tottenham Hotspur": "Tottenham Hotspur",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
    # Watford
    "Watford": "Watford",
    "Watford FC": "Watford",
    # West Bromwich Albion (Phase 2/3)
    "West Brom": "West Bromwich Albion",
    "WestBrom": "West Bromwich Albion",
    "West Bromwich Albion": "West Bromwich Albion",
    "West Bromwich Albion FC": "West Bromwich Albion",
    # West Ham United
    "West Ham": "West Ham United",
    "WestHam": "West Ham United",
    "West Ham United": "West Ham United",
    "West Ham United FC": "West Ham United",
    # Wigan Athletic (Phase 3)
    "Wigan": "Wigan Athletic",
    "Wigan Athletic": "Wigan Athletic",
    "Wigan Athletic FC": "Wigan Athletic",
    # Wolverhampton Wanderers
    "Wolves": "Wolverhampton Wanderers",
    "Wolverhampton": "Wolverhampton Wanderers",
    "Wolverhampton Wanderers": "Wolverhampton Wanderers",
    "Wolverhampton Wanderers FC": "Wolverhampton Wanderers",
    # Wrexham (2025-26 Championship / 2026-27 candidate)
    "Wrexham": "Wrexham",
    "Wrexham AFC": "Wrexham",
    "Wrexham FC": "Wrexham",
}

STANDARDIZED_TARGET_ENCODING: dict[str, int] = {
    "H": 2,  # Home Win
    "D": 1,  # Draw
    "A": 0,  # Away Win
}
CLASS_NAMES = ["Away Win", "Draw", "Home Win"]

TEST_CONFIG = {
    "active_phase": ACTIVE_PHASE,
    "phase_name": PHASE,
    "feature_set_version": FEATURE_SET_VERSION,
    "active_seasons": ACTIVE_SEASONS,
    "train_seasons": TRAIN_SEASONS,
    "val_seasons": VAL_SEASONS,
    "test_seasons": TEST_SEASONS,
    "random_seed": RANDOM_SEED,
    "standardized_target_encoding": STANDARDIZED_TARGET_ENCODING,
    "class_names": CLASS_NAMES,
    "canonical_team_names": CANONICAL_TEAM_NAMES,
    "team_name_map": TEAM_NAME_MAP,
    "phase_1_seasons": PHASE_1_SEASONS,
    "mapping_football_data_season_codes": MAPPING_FOOTBALL_DATA_SEASON_CODES,
}

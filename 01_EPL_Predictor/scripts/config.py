# ==============================================================================
# PURPOSE: Central configuration for 01_EPL_Predictor (Phase 1: 5 Seasons)
# ==============================================================================

# PROJECT PATHS (Use pathlib.Path, not raw strings)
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

# PHASE 1 SEASONS & CHRONOLOGICAL SPLIT DEFINITION
PHASE = "Phase 1 (5 Completed Seasons)"
PHASE_1_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
MAPPING_FOOTBALL_DATA_SEASON_CODES = {
    "2020-21": "2021",  # Championship E1.csv priors
    "2021-22": "2122",
    "2022-23": "2223",
    "2023-24": "2324",
    "2024-25": "2425",
    "2025-26": "2526",
}
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]  # 3 seasons (1,140 matches)
VAL_SEASONS = ["2024-25"]  # 1 season (380 matches)
TEST_SEASONS = ["2025-26"]  # 1 season (380 matches)
RANDOM_SEED = 42  # For reproducibility of models and simulations

# DATA SOURCE URL TEMPLATES
OPENFOOTBALL_URL_TEMPLATE = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
FOOTBALL_DATA_URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{code}/{division}.csv"
CLUBELO_TEAM_URL_TEMPLATE = "http://api.clubelo.com/{team_name}"
CLUBELO_DATE_URL_TEMPLATE = "http://api.clubelo.com/{YYYY-MM-DD}"
UNDERSTAT_LEAGUE_IDENTIFIER = "ENG-Premier League"

# CANONICAL CLUB NAME MAPPING (CRITICAL FOR CLEAN JOINS)
CANONICAL_TEAM_NAMES = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton & Hove Albion", "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich Town", "Leeds United", "Leicester City", "Liverpool", "Luton Town", "Manchester City", "Manchester United", "Newcastle United", "Nottingham Forest", "Norwich City", "Southampton", "Sheffield United", "Sunderland", "Tottenham Hotspur", "Watford", "West Ham United", "Wolverhampton Wanderers"
]

# Maps source-specific team names to canonical names.
TEAM_NAME_MAP = {

    # Arsenal
    "Arsenal": "Arsenal",
    "Arsenal FC": "Arsenal",

    # Aston Villa
    "Aston Villa": "Aston Villa",
    "Aston Villa FC": "Aston Villa",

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

    # Burnley
    "Burnley": "Burnley",
    "Burnley FC": "Burnley",

    # Chelsea
    "Chelsea": "Chelsea",
    "Chelsea FC": "Chelsea",

    # Crystal Palace
    "Crystal Palace": "Crystal Palace",
    "Crystal Palace FC": "Crystal Palace",

    # Everton
    "Everton": "Everton",
    "Everton FC": "Everton",

    # Fulham
    "Fulham": "Fulham",
    "Fulham FC": "Fulham",

    # Ipswich
    "Ipswich": "Ipswich Town",
    "Ipswich Town": "Ipswich Town",
    "Ipswich Town FC": "Ipswich Town",

    # Leeds
    "Leeds": "Leeds United",
    "Leeds United": "Leeds United",
    "Leeds United FC": "Leeds United",

    # Leicester
    "Leicester": "Leicester City",
    "Leicester City": "Leicester City",
    "Leicester City FC": "Leicester City",

    # Liverpool
    "Liverpool": "Liverpool",
    "Liverpool FC": "Liverpool",

    # Luton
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

    # Newcastle
    "Newcastle": "Newcastle United",
    "Newcastle United": "Newcastle United",
    "Newcastle United FC": "Newcastle United",

    # Nottingham Forest
    "Forest": "Nottingham Forest",
    "Nott'm Forest": "Nottingham Forest",
    "Nottingham Forest": "Nottingham Forest",
    "Nottingham Forest FC": "Nottingham Forest",

    # Norwich
    "Norwich": "Norwich City",
    "Norwich City": "Norwich City",
    "Norwich City FC": "Norwich City",

    # Southampton
    "Southampton": "Southampton",
    "Southampton FC": "Southampton",

    # Sheffield United
    "Sheffield United": "Sheffield United",
    "SheffieldUnited": "Sheffield United",
    "Sheffield Utd": "Sheffield United",
    "Sheffield United FC": "Sheffield United",

    # Sunderland
    "Sunderland": "Sunderland",
    "Sunderland AFC": "Sunderland",
    "Sunderland FC": "Sunderland",

    # Tottenham
    "Tottenham": "Tottenham Hotspur",
    "Spurs": "Tottenham Hotspur",
    "Tottenham Hotspur": "Tottenham Hotspur",
    "Tottenham Hotspur FC": "Tottenham Hotspur",

    # Watford
    "Watford": "Watford",
    "Watford FC": "Watford",

    # West Ham
    "West Ham": "West Ham United",
    "West Ham United": "West Ham United",
    "West Ham United FC": "West Ham United",

    # Wolves
    "Wolves": "Wolverhampton Wanderers",
    "Wolverhampton": "Wolverhampton Wanderers",
    "Wolverhampton Wanderers": "Wolverhampton Wanderers",
    "Wolverhampton Wanderers FC": "Wolverhampton Wanderers",
}


# STANDARDIZE TARGET LABEL ENCODING
STANDARDIZED_TARGET_ENCODING = {
    "H": 2,  # Home Win
    "D": 1,  # Draw
    "A": 0,  # Away Win
}
CLASS_NAMES = ["Away Win", "Draw", "Home Win"]  # Matches integer order of STANDARDIZED_TARGET_ENCODING

# TEST CONFIGURATION
TEST_CONFIG = {
    "test_seasons": TEST_SEASONS,
    "random_seed": RANDOM_SEED,
    "standardized_target_encoding": STANDARDIZED_TARGET_ENCODING,
    "class_names": CLASS_NAMES,
    "canonical_team_names": CANONICAL_TEAM_NAMES,
    "team_name_map": TEAM_NAME_MAP,
    "phase_1_seasons": PHASE_1_SEASONS,
    "mapping_football_data_season_codes": MAPPING_FOOTBALL_DATA_SEASON_CODES,
}
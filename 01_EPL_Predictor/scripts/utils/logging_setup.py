# ==============================================================================
# PURPOSE: Reusable structured logging guidelines for the entire ML pipeline
# ==============================================================================
#
# WHY LOGGING MATTERS IN ML PROJECTS:
#   Never rely on print() statements for data pipelines or model training.
#   Good logging gives you a permanent audit trail in logs/ showing:
#   - Exactly when each script ran and how long it took
#   - How many rows entered vs. exited each cleaning/join step
#   - Which club names failed to match or which columns had missing values
#   - Exact Validation metrics and hyperparameters for every training run
#
# STEP 1 — DESIGN YOUR LOGGER FACTORY (e.g., get_logger(name, log_filename))
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

try:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from scripts.config import LOGS_DIR
except (ImportError, AttributeError):
    LOGS_DIR = PROJECT_ROOT / "logs"

def get_logger(name: str, log_filename: str, debug_mode: bool = False) -> logging.Logger:
    """
    Create and configure a logger with both console and file handlers.

    Args:
        name (str): Name of the logger.
        log_filename (str): Name of the log file (without extension).
        debug_mode (bool): If True, set log level to DEBUG; otherwise, INFO.

    Returns:
        logging.Logger: Configured logger instance.
    """
    # Ensure LOGS_DIR exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Create or retrieve a named logger.
    logger = logging.getLogger(name)
    log_level = logging.DEBUG if debug_mode else logging.INFO
    logger.setLevel(log_level)

    # Replace handlers owned by this module so repeated calls can safely change
    # the level or destination without creating duplicate log entries.
    for handler in list(logger.handlers):
        if getattr(handler, "_logging_setup_managed", False):
            logger.removeHandler(handler)
            handler.close()

    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    setattr(console_handler, "_logging_setup_managed", True)

    # Create file handler
    file_handler = logging.FileHandler(LOGS_DIR / f"{log_filename}.log", encoding="utf-8")
    file_handler.setLevel(log_level)
    setattr(file_handler, "_logging_setup_managed", True)

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Add formatter to handlers
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Add handlers to logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False

    return logger

# HELPER LOGGING PATTERNS
def log_dataframe_summary(logger: logging.Logger, df, stage_name: str) -> None:
    """Log a concise dataframe summary for a pipeline stage."""
    row_count, column_count = df.shape
    memory_bytes = int(df.memory_usage(deep=True).sum())

    logger.info(
        "stage=%s | shape=%d rows x %d cols | memory=%.2f MB | missing_cells=%d",
        stage_name,
        row_count,
        column_count,
        memory_bytes / (1024 ** 2),
        int(df.isna().sum().sum()),
    )

    date_ranges = []
    for column in df.columns:
        series = df[column]
        dtype = str(series.dtype)
        is_date_column = (
            "datetime" in dtype
            or "date" in dtype
            or "date" in str(column).lower()
        )
        if not is_date_column:
            continue

        try:
            non_null = series.dropna()
            if not non_null.empty:
                date_ranges.append(
                    f"{column}={non_null.min()}..{non_null.max()}"
                )
        except (TypeError, ValueError):
            continue

    if date_ranges:
        logger.info("stage=%s | date_ranges=%s", stage_name, "; ".join(date_ranges))

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        missing_summary = ", ".join(
            f"{column}={int(count)}" for column, count in missing.head(10).items()
        )
        logger.warning("stage=%s | missing_values=%s", stage_name, missing_summary)


def log_row_count_diff(
    logger: logging.Logger,
    before_rows: int,
    after_rows: int,
    step_name: str,
) -> None:
    """Log the exact row-count change and its percentage."""
    difference = after_rows - before_rows

    if before_rows:
        percentage = abs(difference) / before_rows * 100
    else:
        percentage = 0.0 if difference == 0 else 100.0

    if difference < 0:
        change = f"dropped={abs(difference)} ({percentage:.2f}% of before)"
    elif difference > 0:
        change = f"added={difference} ({percentage:.2f}% of before)"
    else:
        change = "added=0 dropped=0 (0.00%)"

    logger.info(
        "step=%s | before_rows=%d | after_rows=%d | %s",
        step_name,
        before_rows,
        after_rows,
        change,
    )

    if difference > 0:
        logger.warning(
            "step=%s | unexpected row increase: before=%d after=%d diff=+%d "
            "(possible join duplication/many-to-many issue)",
            step_name,
            before_rows,
            after_rows,
            difference,
        )


def log_experiment_metrics(
    logger: logging.Logger,
    model_name: str,
    split_name: str,
    metrics_dict: dict,
    params_dict: dict,
) -> None:
    """Log experiment metrics and hyperparameters in a grep-friendly format."""
    def format_values(values: dict) -> str:
        return " ".join(
            f"{key}={value}" for key, value in sorted(values.items())
        )

    logger.info(
        "model=%s | split=%s | params=%s | metrics=%s",
        model_name,
        split_name,
        format_values(params_dict),
        format_values(metrics_dict),
    )


# LOG LEVEL CONVENTIONS TO FOLLOW ACROSS ALL SCRIPTS
DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
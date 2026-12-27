# ==============================================================================
# FILE: scripts/utils/logging_setup.py
# PURPOSE: Structured file & console logging helpers for 03_ShopML
# ==============================================================================

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import LOGS_DIR


def get_logger(name: str, log_filename: str, debug_mode: bool = False) -> logging.Logger:
    """Create and configure a logger writing to logs/<log_filename>.log and stdout."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    log_level = logging.DEBUG if debug_mode else logging.INFO
    logger.setLevel(log_level)

    for handler in list(logger.handlers):
        if getattr(handler, "_logging_setup_managed", False):
            logger.removeHandler(handler)
            handler.close()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    cast(Any, console_handler)._logging_setup_managed = True

    file_handler = logging.FileHandler(LOGS_DIR / f"{log_filename}.log", encoding="utf-8")
    file_handler.setLevel(log_level)
    cast(Any, file_handler)._logging_setup_managed = True

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def log_dataframe_summary(logger: logging.Logger, df: Any, stage_name: str) -> None:
    """Log concise DataFrame shape, memory footprint, and top missing columns."""
    row_count, column_count = df.shape
    memory_bytes = int(df.memory_usage(deep=True).sum())
    missing_cells = int(df.isna().sum().sum())

    logger.info(
        "stage=%s | shape=%d rows x %d cols | memory=%.2f MB | missing_cells=%d",
        stage_name,
        row_count,
        column_count,
        memory_bytes / (1024 ** 2),
        missing_cells,
    )

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        summary = ", ".join(f"{col}={int(cnt)}" for col, cnt in missing.head(10).items())
        logger.warning("stage=%s | missing_values=%s", stage_name, summary)


def log_row_count_diff(
    logger: logging.Logger,
    before_rows: int,
    after_rows: int,
    step_name: str,
) -> None:
    """Log exact row-count changes across cleaning or filtering steps."""
    diff = after_rows - before_rows
    pct = (abs(diff) / before_rows * 100.0) if before_rows else (0.0 if diff == 0 else 100.0)
    if diff < 0:
        change = f"dropped={abs(diff)} ({pct:.2f}% of before)"
    elif diff > 0:
        change = f"added={diff} ({pct:.2f}% of before)"
    else:
        change = "added=0 dropped=0 (0.00%)"

    logger.info(
        "step=%s | before_rows=%d | after_rows=%d | %s",
        step_name,
        before_rows,
        after_rows,
        change,
    )


def log_experiment_metrics(
    logger: logging.Logger,
    model_name: str,
    split_name: str,
    metrics_dict: dict[str, Any],
    params_dict: dict[str, Any],
) -> None:
    """Log experiment metrics and hyperparameters in a grep-friendly format."""
    def _fmt(values: dict[str, Any]) -> str:
        return " ".join(f"{k}={v}" for k, v in sorted(values.items()))

    logger.info(
        "model=%s | split=%s | params=%s | metrics=%s",
        model_name,
        split_name,
        _fmt(params_dict),
        _fmt(metrics_dict),
    )

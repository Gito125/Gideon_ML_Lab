# ==============================================================================
# FILE: scripts/data_processing/02_load_data.py
# PURPOSE: Read-only raw clinical dataset audit & schema loader for Phase 1 / 2
# ==============================================================================

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG, RAW_FILE_PATH
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def load_raw_dataset(logger: Any | None = None) -> pd.DataFrame:
    """Load the active phase's raw CSV file with clean numeric coercion."""
    if not RAW_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Missing raw file for Phase {ACTIVE_PHASE}: {RAW_FILE_PATH}. "
            "Run scripts/data_processing/01_download_data.py first."
        )

    df = pd.read_csv(RAW_FILE_PATH, na_values=["?", "", "NA", "nan", "None"])
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if logger is not None:
        log_dataframe_summary(logger, df, f"raw_phase{ACTIVE_PHASE}")
    return df


def main() -> None:
    logger = get_file_logger("02_load_data", f"02_load_data_phase{ACTIVE_PHASE}")
    t_start = time.perf_counter()

    print_banner(
        f"02_load_data — Raw Clinical Audit ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Source File:[/cyan] {RAW_FILE_PATH.relative_to(PROJECT_ROOT)}",
            f"[cyan]Target Column:[/cyan] {PHASE_CONFIG['raw_target_col']}",
        ],
        border_style="bright_cyan",
    )

    with make_progress() as progress:
        task_id = progress.add_task(f"[cyan]Loading Phase {ACTIVE_PHASE} Raw CSV", total=2)
        df = load_raw_dataset(logger=logger)
        progress.advance(task_id)

        raw_target = str(PHASE_CONFIG["raw_target_col"])
        target_arr = df[raw_target].to_numpy(dtype=float)
        pos_count = int(np.sum(target_arr == 1))
        pos_rate = (pos_count / len(df) * 100.0) if len(df) else 0.0
        null_cells = int(np.sum(df.isna().to_numpy()))

        dedup_cols = [c for c in df.columns if c.lower() != "id"]
        dup_rows = int(np.sum(df.duplicated(subset=dedup_cols, keep="first").to_numpy()))
        progress.advance(task_id)

    elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Raw Data Audit ({elapsed:.2f}s)",
        [
            ("Dataset", "left", "bold cyan"),
            ("Rows", "right", "white"),
            ("Expected", "right", "dim"),
            ("Cols", "right", "white"),
            ("Null Cells", "right", "yellow"),
            ("Exact Dups", "right", "magenta"),
            ("Positive Rate", "right", "bold green"),
        ],
    )
    table.add_row(
        str(PHASE_CONFIG["short_label"]),
        f"{len(df):,}",
        f"{int(PHASE_CONFIG['expected_rows']):,}",
        str(df.shape[1]),
        f"{null_cells:,}",
        f"{dup_rows:,}",
        f"{pos_rate:.2f}% ({pos_count:,}/{len(df):,})",
    )

    console.print()
    console.print(table)
    console.print(f"[dim]Columns ({df.shape[1]}): {', '.join(df.columns)}[/dim]")
    console.print(
        f"[dim]Full detailed log -> {PROJECT_ROOT / 'logs' / f'02_load_data_phase{ACTIVE_PHASE}.log'}[/dim]"
    )


if __name__ == "__main__":
    main()

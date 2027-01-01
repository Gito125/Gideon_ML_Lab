# ==============================================================================
# FILE: scripts/data_processing/05_validate_splits.py
# PURPOSE: Audit split balance, zero phash overlap proof, image quality ranges,
#          and write reports/generated/data_validation_report_phase{1,2}.md.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PROJECT_NAME,
    VALIDATION_REPORT_MD,
    phase_log_stem,
    splits_manifest_path,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def write_split_validation_report(df: pd.DataFrame, out_path: Path = VALIDATION_REPORT_MD) -> Path:
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tr_h = set(df[df["split"] == "train"]["phash_group"])
    va_h = set(df[df["split"] == "val"]["phash_group"])
    te_h = set(df[df["split"] == "test"]["phash_group"])
    overlap = len(tr_h & va_h) + len(tr_h & te_h) + len(va_h & te_h)
    assert overlap == 0, f"Detected {overlap} phash overlaps across splits!"

    counts = df["label"].value_counts()
    imbalance_ratio = float(counts.max() / max(counts.min(), 1))

    lines = [
        f"# Data & Split Validation Report - {PHASE_CONFIG['name']}",
        "",
        f"- **Total verified images:** {len(df):,}",
        f"- **Unique perceptual hashes (`phash`):** {df['phash_group'].nunique():,}",
        f"- **Cross-split `phash` leakage count:** `{overlap}` (verified zero)",
        f"- **Max/Min class imbalance ratio:** `{imbalance_ratio:.2f} : 1`",
        f"- **Licence:** {PHASE_CONFIG['license']}",
        "",
        "## Class x Split Matrix",
        "",
        "| Label | Class Name | Train | Val | Test | Total | Share (%) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for lbl, grp in df.groupby("label", sort=True):
        n_tr = int((grp["split"] == "train").sum())
        n_va = int((grp["split"] == "val").sum())
        n_te = int((grp["split"] == "test").sum())
        tot = len(grp)
        lines.append(
            f"| {lbl} | {grp['class_name'].iloc[0]} | {n_tr:,} | {n_va:,} | {n_te:,} | {tot:,} | {tot / len(df) * 100:.2f}% |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("05_validate_splits"))
    print_banner(
        f"{PROJECT_NAME} - Step 05: Validate Splits & Emit Audit Report",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    df = pd.read_parquet(splits_manifest_path())
    out = write_split_validation_report(df)

    table = make_table(
        f"Class x Split Verification (Phase {ACTIVE_PHASE})",
        [
            ("Class", "left", "bold cyan"),
            ("Train", "right", "white"),
            ("Val", "right", "yellow"),
            ("Test", "right", "green"),
            ("Total", "right", "bold white"),
        ],
    )
    for _, grp in df.groupby("label", sort=True):
        table.add_row(
            str(grp["class_name"].iloc[0]),
            f"{int((grp['split'] == 'train').sum()):,}",
            f"{int((grp['split'] == 'val').sum()):,}",
            f"{int((grp['split'] == 'test').sum()):,}",
            f"{len(grp):,}",
        )
    console.print(table)
    logger.info("validation_report=%s | total=%d", out, len(df))
    console.print(f"[green]Validation report saved:[/green] {out}")


if __name__ == "__main__":
    main()

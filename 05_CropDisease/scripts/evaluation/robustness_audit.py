# ==============================================================================
# FILE: scripts/evaluation/robustness_audit.py
# PURPOSE: Audit champion test Macro-F1, Accuracy, Log Loss & ECE across
#          real-world smartphone field conditions: lighting quartiles
#          (Dark / Medium / Bright / Glare) and focus sharpness quartiles.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLASS_NAMES,
    GENERATED_REPORTS_DIR,
    NUM_CLASSES,
    PHASE_CONFIG,
    PROJECT_NAME,
    ROBUSTNESS_AUDIT_CSV,
    ROBUSTNESS_AUDIT_MD,
    oof_predictions_path,
    phase_log_stem,
    splits_manifest_path,
)
from scripts.evaluation.metrics import compute_classification_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def build_robustness_audit(pred_df: pd.DataFrame, split_df: pd.DataFrame) -> pd.DataFrame:
    prob_cols = [f"prob_{k}" for k in range(NUM_CLASSES)]
    test_preds = pred_df[pred_df["split"] == "test"].copy()
    merged = test_preds.merge(
        split_df[["image_id", "brightness", "contrast", "sharpness", "necrosis_pct"]],
        on="image_id",
        how="left",
    )

    slices: list[tuple[str, str, pd.DataFrame]] = [("Overall", "All Test Images", merged)]

    for col, group_label, names in [
        ("brightness", "Lighting", ["Q1 Dark/Shadow", "Q2 Moderate-Low", "Q3 Moderate-High", "Q4 Bright/Glare"]),
        ("sharpness", "Focus/Blur", ["Q1 Blurry/Soft", "Q2 Moderate-Soft", "Q3 Crisp", "Q4 Ultra-Sharp"]),
    ]:
        if merged[col].nunique() >= 4:
            bins = pd.qcut(merged[col], q=4, labels=names, duplicates="drop")
            for b_label in bins.cat.categories:
                sub = merged[bins == b_label]
                if len(sub) >= 10:
                    slices.append((group_label, str(b_label), sub))

    rows = []
    for group_name, slice_label, sub in slices:
        m = compute_classification_metrics(
            sub["label"].to_numpy(dtype=int),
            sub[prob_cols].to_numpy(dtype=float),
            CLASS_NAMES,
        )
        rows.append(
            {
                "group": group_name,
                "slice": slice_label,
                "n_images": int(len(sub)),
                "macro_f1": m["macro_f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "accuracy": m["accuracy"],
                "log_loss": m["log_loss"],
                "ece": m["ece"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("robustness_audit"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    champ_path = oof_predictions_path("champion")
    if not champ_path.exists():
        raise FileNotFoundError(f"Champion predictions missing: {champ_path}. Run ensemble/train.py first.")

    print_banner(
        f"{PROJECT_NAME} - Field Lighting & Blur Robustness Audit",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    pred_df = pd.read_parquet(champ_path)
    split_df = pd.read_parquet(splits_manifest_path())
    audit_df = build_robustness_audit(pred_df, split_df)
    audit_df.to_csv(ROBUSTNESS_AUDIT_CSV, index=False)

    md_lines = [
        f"# Field Condition Robustness Audit - {PHASE_CONFIG['name']}",
        "",
        "| Group | Field Condition Slice | Images | Macro-F1 | Balanced Acc | Top-1 Acc | Log Loss | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    table = make_table(
        f"Field Robustness Breakdown (Phase {ACTIVE_PHASE})",
        [
            ("Group", "left", "dim"),
            ("Condition Slice", "left", "bold cyan"),
            ("Images", "right", "white"),
            ("Macro-F1", "right", "bold green"),
            ("Bal Acc", "right", "yellow"),
            ("Top-1 Acc", "right", "white"),
            ("ECE", "right", "magenta"),
        ],
    )
    for _, r in audit_df.iterrows():
        md_lines.append(
            f"| {r['group']} | {r['slice']} | {int(r['n_images']):,} | {r['macro_f1']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['accuracy']:.4f} | {r['log_loss']:.4f} | {r['ece']:.4f} |"
        )
        table.add_row(
            str(r["group"]),
            str(r["slice"]),
            f"{int(r['n_images']):,}",
            f"{r['macro_f1']:.4f}",
            f"{r['balanced_accuracy']:.4f}",
            f"{r['accuracy']:.4f}",
            f"{r['ece']:.4f}",
        )
    ROBUSTNESS_AUDIT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("robustness_rows=%d | saved=%s", len(audit_df), ROBUSTNESS_AUDIT_CSV)
    console.print(table)
    console.print(f"[green]Robustness audit saved:[/green] {ROBUSTNESS_AUDIT_CSV}")


if __name__ == "__main__":
    main()

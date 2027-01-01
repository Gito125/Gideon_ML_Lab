# ==============================================================================
# FILE: scripts/diagnostics/cross_organ_transfer.py
# PURPOSE: Headline Cross-Organ Transfer Experiment (Phase 2 Root Necrosis):
#          Train identical MobileNetV3-Large & EfficientNet-B0 backbones on
#          Phase 2 Cassava Root cross-sections initialized from:
#            (A) Random Scratch weights
#            (B) Generic ImageNet-1K weights
#            (C) Phase 1 Ugandan Cassava-Leaf fine-tuned weights
#          Directly answers the second half of 05_CropDisease's Research Question
#          and writes cross_phase_comparison.{csv,md}.
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    GENERATED_REPORTS_DIR,
    PROJECT_NAME,
    RESEARCH_QUESTION,
    phase_log_stem,
    phase_report_path,
)
from scripts.models.common import finetune_timm_backbone
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way Cross-Organ Transfer Experiment on Phase 2 Root Necrosis.")
    parser.add_argument("--backbone", choices=list(BACKBONE_REGISTRY.keys()), default="mobilenet")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    args = parser.parse_args()

    if ACTIVE_PHASE != "2":
        console.print("[yellow]cross_organ_transfer.py must be run with CROP_PHASE=2.[/yellow]")
        return

    logger = get_file_logger(__name__, phase_log_stem("cross_organ_transfer", "2"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    spec = BACKBONE_REGISTRY[args.backbone]

    print_banner(
        f"{PROJECT_NAME} - Cross-Organ Transfer Experiment (Leaf -> Root Necrosis)",
        [
            f"Backbone          : [bold cyan]{spec['display_name']} ({spec['timm_name']})[/bold cyan]",
            f"Research Question : {RESEARCH_QUESTION}",
        ],
    )

    modes = [
        ("scratch", f"Transfer Ablation: {spec['timm_name']} (Random Scratch)"),
        ("imagenet", f"Transfer Ablation: {spec['timm_name']} (ImageNet-1K Init)"),
        ("phase1_leaf", f"Transfer Ablation: {spec['timm_name']} (Phase 1 Cassava-Leaf Init)"),
    ]

    rows = []
    for init_mode, disp in modes:
        slug = f"transfer_{args.backbone}_{init_mode}"
        res = finetune_timm_backbone(
            args.backbone,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            init_mode=init_mode,
            slug_override=slug,
            display_override=disp,
            resume=True,
            logger=logger,
        )
        hist = res["history"]
        ep2_f1 = hist[min(1, len(hist) - 1)]["val_macro_f1"] if hist else 0.0
        rows.append(
            {
                "backbone": spec["timm_name"],
                "init_mode": init_mode,
                "display_name": disp,
                "epoch2_val_macro_f1": ep2_f1,
                "best_val_macro_f1": res["val_metrics"]["macro_f1"],
                "test_macro_f1": res["test_metrics"]["macro_f1"],
                "test_balanced_accuracy": res["test_metrics"]["balanced_accuracy"],
                "test_accuracy": res["test_metrics"]["accuracy"],
                "test_log_loss": res["test_metrics"]["log_loss"],
                "test_ece": res["test_metrics"]["ece"],
            }
        )

    comp_df = pd.DataFrame(rows)
    csv_out = GENERATED_REPORTS_DIR / "cross_phase_comparison.csv"
    md_out = GENERATED_REPORTS_DIR / "cross_phase_comparison_report.md"
    comp_df.to_csv(csv_out, index=False)

    # Also include Phase 1 vs Phase 2 champion overview if Phase 1 summary exists
    p1_sum_path = phase_report_path("test_finalists_summary", ext="json", phase="1")
    p2_sum_path = phase_report_path("test_finalists_summary", ext="json", phase="2")
    md_lines = [
        f"# Cross-Phase & Cross-Organ Transfer Report - {PROJECT_NAME}",
        "",
        f"**Research Question:** {RESEARCH_QUESTION}",
        "",
    ]
    if p1_sum_path.exists() and p2_sum_path.exists():
        p1_s = json.loads(p1_sum_path.read_text(encoding="utf-8"))
        p2_s = json.loads(p2_sum_path.read_text(encoding="utf-8"))
        md_lines.extend(
            [
                "## Phase 1 (Leaf) vs Phase 2 (Root) Champions",
                "",
                f"- **Phase 1 Champion (21.4k Leaves, 5 classes):** `{p1_s['champion_display_name']}`",
                f"- **Phase 2 Champion (1,036 Roots, 4 severity classes):** `{p2_s['champion_display_name']}`",
                "",
            ]
        )

    md_lines.extend(
        [
            f"## Cross-Organ Weight Transfer Ablation on Phase 2 Roots (`{spec['timm_name']}`, {args.epochs} epochs)",
            "",
            "| Initialization | Warmup Ep-2 Val Macro-F1 | Best Val Macro-F1 | Test Macro-F1 | Test Bal Acc | Test ECE |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    table = make_table(
        f"Leaf -> Root Transfer Results ({spec['timm_name']})",
        [
            ("Initialization", "left", "bold cyan"),
            ("Ep-2 Val F1", "right", "yellow"),
            ("Best Val F1", "right", "green"),
            ("Test Macro-F1", "right", "bold green"),
            ("Test BalAcc", "right", "white"),
            ("Test ECE", "right", "magenta"),
        ],
    )
    for _, r in comp_df.iterrows():
        md_lines.append(
            f"| {r['init_mode']} | {r['epoch2_val_macro_f1']:.4f} | {r['best_val_macro_f1']:.4f} | "
            f"{r['test_macro_f1']:.4f} | {r['test_balanced_accuracy']:.4f} | {r['test_ece']:.4f} |"
        )
        table.add_row(
            str(r["init_mode"]),
            f"{r['epoch2_val_macro_f1']:.4f}",
            f"{r['best_val_macro_f1']:.4f}",
            f"{r['test_macro_f1']:.4f}",
            f"{r['test_balanced_accuracy']:.4f}",
            f"{r['test_ece']:.4f}",
        )

    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    console.print(table)
    console.print(f"[green]Saved cross-organ transfer report:[/green] {md_out}")


if __name__ == "__main__":
    main()

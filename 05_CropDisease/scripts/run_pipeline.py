# ==============================================================================
# FILE: scripts/run_pipeline.py
# PURPOSE: Standardized one-command end-to-end runner for 05_CropDisease
#          (supports CROP_PHASE=1|2, --epochs, --batch-size, --backbones,
#          --dry-run, --skip-download, --skip-viz, and crash-safe --resume).
# ==============================================================================

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, BACKBONE_REGISTRY, DEFAULT_BATCH_SIZE, PHASE_CONFIG, PROJECT_NAME
from scripts.utils.terminal_ui import console, make_table, print_banner


def build_steps(
    phase: str,
    backbones: list[str],
    epochs: int | None,
    batch_size: int,
    skip_download: bool,
    skip_viz: bool,
) -> list[tuple[str, list[str]]]:
    steps: list[tuple[str, list[str]]] = []
    if not skip_download:
        steps.append(("scripts/data_processing/01_download_data.py", []))

    steps.extend(
        [
            ("scripts/data_processing/02_verify_and_profile.py", []),
            ("scripts/data_processing/03_deduplicate_and_split.py", []),
            ("scripts/data_processing/04_build_image_cache.py", []),
            ("scripts/data_processing/05_validate_splits.py", []),
            ("scripts/feature_engineering/01_handcrafted_cv_features.py", []),
            ("scripts/feature_engineering/03_extract_embeddings.py", ["--families", *backbones]),
            ("scripts/models/baselines/train.py", []),
            ("scripts/models/linear_probes/train.py", ["--families", *backbones]),
        ]
    )

    ft_args = ["--batch-size", str(batch_size)]
    if epochs is not None:
        ft_args.extend(["--epochs", str(epochs)])

    for fam in backbones:
        bs_fam = max(8, batch_size // 2) if fam == "convnext" else batch_size
        fam_args = ["--batch-size", str(bs_fam)] + (["--epochs", str(epochs)] if epochs is not None else [])
        steps.append((f"scripts/models/{fam}/train.py", fam_args))

    steps.extend(
        [
            ("scripts/models/ensemble/train.py", []),
            ("scripts/evaluation/robustness_audit.py", []),
            ("scripts/diagnostics/export_and_benchmark_onnx.py", []),
            ("scripts/diagnostics/predict_crop_disease.py", []),
            ("scripts/diagnostics/gradcam_explainability.py", []),
            ("scripts/diagnostics/field_stress_what_if.py", []),
        ]
    )

    if not skip_viz:
        steps.extend(
            [
                ("scripts/visualization/01_plot_eda.py", []),
                ("scripts/visualization/02_plot_features_and_umap.py", []),
                ("scripts/visualization/03_plot_model_comparison.py", []),
                ("scripts/visualization/04_plot_test_and_calibration.py", []),
                ("scripts/visualization/05_plot_robustness_audit.py", []),
                ("scripts/visualization/06_plot_gradcam_report_card.py", []),
            ]
        )

    if str(phase) == "2":
        tr_args = ["--backbone", "mobilenet", "--batch-size", str(batch_size)]
        if epochs is not None:
            tr_args.extend(["--epochs", str(epochs)])
        steps.append(("scripts/diagnostics/cross_organ_transfer.py", tr_args))
        if not skip_viz:
            steps.append(("scripts/visualization/07_plot_phase_comparison.py", []))

    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full 05_CropDisease pipeline for the active CROP_PHASE.")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=list(BACKBONE_REGISTRY.keys()),
        choices=list(BACKBONE_REGISTRY.keys()),
        help="Deep vision families to extract & fine-tune (defaults to all 6!).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override default fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--skip-download", action="store_true", help="Skip 01_download_data.py if shards exist.")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization plotting scripts.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ordered pipeline steps and exit.")
    args = parser.parse_args()

    phase = str(ACTIVE_PHASE)
    steps = build_steps(phase, args.backbones, args.epochs, args.batch_size, args.skip_download, args.skip_viz)
    for rel, _ in steps:
        if not (PROJECT_ROOT / rel).exists():
            raise FileNotFoundError(f"Expected pipeline script missing: {PROJECT_ROOT / rel}")

    print_banner(
        f"{PROJECT_NAME} - Full Vision Pipeline Runner",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Backbones    : {', '.join(args.backbones)} ({len(args.backbones)} deep families + Classical CV + Probes + Ensembles)",
            f"Steps Queued : {len(steps)} (all fine-tuning steps support automatic per-epoch --resume)",
            f"Mode         : {'DRY RUN (no files modified)' if args.dry_run else 'LIVE EXECUTION'}",
        ],
    )

    table = make_table(
        f"Pipeline Execution Plan (CROP_PHASE={phase})",
        [("#", "right", "dim"), ("Script", "left", "bold cyan"), ("Args", "left", "dim")],
    )
    for idx, (rel, extra) in enumerate(steps, start=1):
        table.add_row(str(idx), rel, " ".join(extra) or "-")
    console.print(table)

    if args.dry_run:
        console.print("[green]Dry run verified: all scripts exist on disk.[/green]")
        return

    env = dict(os.environ)
    env["CROP_PHASE"] = phase
    for idx, (rel, extra) in enumerate(steps, start=1):
        console.rule(f"[bold cyan][{idx}/{len(steps)}] Running {rel}[/bold cyan]")
        subprocess.run([sys.executable, str(PROJECT_ROOT / rel)] + extra, check=True, env=env)

    console.print(f"[bold green]{PROJECT_NAME} Phase {phase} pipeline finished cleanly![/bold green]")


if __name__ == "__main__":
    main()

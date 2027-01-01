# ==============================================================================
# FILE: scripts/run_pipeline.py
# PURPOSE: One-command end-to-end pipeline runner for 03_ShopML
#          (supports SHOP_PHASE=1|2|3, --dry-run, --skip-download, --skip-viz).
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

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME
from scripts.utils.terminal_ui import console, make_table, print_banner


def build_steps(phase: str, skip_download: bool, skip_viz: bool) -> list[str]:
    steps: list[str] = []
    if not skip_download:
        steps.append("scripts/data_processing/01_download_data.py")
    steps.extend(
        [
            "scripts/data_processing/05_build_interaction_tables.py",
            "scripts/feature_engineering/03_build_features.py",
            "scripts/models/popularity/train.py",
            "scripts/models/content_based/train.py",
            "scripts/models/collaborative_filtering/train.py",
            "scripts/models/hybrid/train.py",
            "scripts/recommender/cold_start_and_bias_audit.py",
            "scripts/recommender/cart_what_if_simulator.py",
            "scripts/recommender/recommend_products.py",
        ]
    )
    if not skip_viz:
        steps.extend(
            [
                "scripts/visualization/01_plot_eda.py",
                "scripts/visualization/02_plot_catalog_and_features.py",
                "scripts/visualization/03_plot_model_comparison.py",
                "scripts/visualization/04_plot_test_and_learning_curve.py",
                "scripts/visualization/05_plot_cold_start_and_bias.py",
                "scripts/visualization/06_plot_shopper_report_card.py",
            ]
        )
        if str(phase) == "3":
            steps.append("scripts/visualization/07_plot_phase_comparison.py")
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full 03_ShopML pipeline for the active SHOP_PHASE.")
    parser.add_argument("--skip-download", action="store_true", help="Skip 01_download_data.py if raw files are cached.")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization plotting scripts.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ordered pipeline steps and exit without running.")
    args = parser.parse_args()

    phase = str(ACTIVE_PHASE)
    steps = build_steps(phase, args.skip_download, args.skip_viz)
    for rel in steps:
        if not (PROJECT_ROOT / rel).exists():
            raise FileNotFoundError(f"Expected pipeline script missing: {PROJECT_ROOT / rel}")

    print_banner(
        f"{PROJECT_NAME} - Full Pipeline Runner",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Steps Queued : {len(steps)}",
            f"Mode         : {'DRY RUN (no files modified)' if args.dry_run else 'LIVE EXECUTION'}",
        ],
    )

    table = make_table(
        f"Pipeline Execution Plan (SHOP_PHASE={phase})",
        [("#", "right", "dim"), ("Script", "left", "bold cyan")],
    )
    for idx, rel in enumerate(steps, start=1):
        table.add_row(str(idx), rel)
    console.print(table)

    if args.dry_run:
        console.print("[green]Dry run verified: all scripts exist on disk.[/green]")
        return

    env = dict(os.environ)
    env["SHOP_PHASE"] = phase
    for idx, rel in enumerate(steps, start=1):
        console.rule(f"[bold cyan][{idx}/{len(steps)}] Running {rel}[/bold cyan]")
        subprocess.run([sys.executable, str(PROJECT_ROOT / rel)], check=True, env=env)

    console.print(f"[bold green]{PROJECT_NAME} Phase {phase} pipeline finished cleanly![/bold green]")


if __name__ == "__main__":
    main()

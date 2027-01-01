# ==============================================================================
# FILE: scripts/run_pipeline.py
# PURPOSE: One-command end-to-end pipeline runner for 01_EPL_Predictor
#          (supports EPL_PHASE=1|2|3, --dry-run, --skip-download, --skip-viz).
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

from scripts.config import ACTIVE_PHASE, PHASE_DEFINITIONS
from scripts.utils.terminal_ui import console, make_table, print_banner

PROJECT_NAME = "01_EPL_Predictor"
PHASE_CONFIG = PHASE_DEFINITIONS[ACTIVE_PHASE]


def build_steps(phase: str, skip_download: bool, skip_viz: bool, include_live_2026_27: bool) -> list[str]:
    steps: list[str] = []
    if not skip_download:
        steps.append("scripts/data_processing/01_download_data.py")
    steps.extend(
        [
            "scripts/data_processing/05_build_match_table.py",
            "scripts/feature_engineering/04_build_features.py",
            "scripts/models/baselines/train.py",
            "scripts/models/logistic_regression/train.py",
            "scripts/models/knn/train.py",
            "scripts/models/decision_tree/train.py",
            "scripts/models/random_forest/train.py",
            "scripts/models/svm/train.py",
            "scripts/models/gradient_boosting/train.py",
            "scripts/models/xgboost/train.py",
            "scripts/models/ensemble/train.py",
            "scripts/simulation/predict_fixtures.py",
            "scripts/simulation/monte_carlo.py",
        ]
    )
    if include_live_2026_27:
        steps.append("scripts/simulation/live_season_updater.py")
    if not skip_viz:
        steps.extend(
            [
                "scripts/visualization/01_plot_eda.py",
                "scripts/visualization/02_plot_team_strength.py",
                "scripts/visualization/03_plot_features.py",
                "scripts/visualization/04_plot_model_comparison.py",
                "scripts/visualization/05_plot_test_and_champion.py",
                "scripts/visualization/07_plot_prem_table_graphics.py",
            ]
        )
        if str(phase) == "3":
            steps.append("scripts/visualization/06_plot_phase_comparison.py")
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full 01_EPL_Predictor pipeline for the active EPL_PHASE.")
    parser.add_argument("--skip-download", action="store_true", help="Skip 01_download_data.py if raw files are cached.")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization plotting scripts.")
    parser.add_argument("--include-live-updater", action="store_true", help="Also run live_season_updater.py.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ordered pipeline steps and exit without running.")
    args = parser.parse_args()

    phase = str(ACTIVE_PHASE)
    steps = build_steps(phase, args.skip_download, args.skip_viz, args.include_live_updater)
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
        f"Pipeline Execution Plan (EPL_PHASE={phase})",
        [("#", "right", "dim"), ("Script", "left", "bold cyan")],
    )
    for idx, rel in enumerate(steps, start=1):
        table.add_row(str(idx), rel)
    console.print(table)

    if args.dry_run:
        console.print("[green]Dry run verified: all scripts exist on disk.[/green]")
        return

    env = dict(os.environ)
    env["EPL_PHASE"] = phase
    for idx, rel in enumerate(steps, start=1):
        console.rule(f"[bold cyan][{idx}/{len(steps)}] Running {rel}[/bold cyan]")
        subprocess.run([sys.executable, str(PROJECT_ROOT / rel)], check=True, env=env)

    console.print(f"[bold green]{PROJECT_NAME} Phase {phase} pipeline finished cleanly![/bold green]")


if __name__ == "__main__":
    main()

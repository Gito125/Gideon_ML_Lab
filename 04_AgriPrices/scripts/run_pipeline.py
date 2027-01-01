# ==============================================================================
# FILE: scripts/run_pipeline.py
# PURPOSE: One-command end-to-end pipeline runner for 04_AgriPrices
#          (supports AGRI_PHASE=1|2, --horizon, --dry-run, --skip-download, --skip-viz).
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

from scripts.config import ACTIVE_HORIZON, ACTIVE_PHASE, PHASE_CONFIG, PROJECT_NAME
from scripts.utils.terminal_ui import console, make_table, print_banner


def build_steps(phase: str, horizon: int, skip_download: bool, skip_stat_ts: bool, skip_viz: bool) -> list[tuple[str, list[str]]]:
    h_args = ["--horizon", str(horizon)]
    steps: list[tuple[str, list[str]]] = []
    if not skip_download:
        steps.append(("scripts/data_processing/01_download_data.py", []))
    steps.extend(
        [
            ("scripts/data_processing/05_build_panel_table.py", []),
            ("scripts/feature_engineering/03_build_features.py", []),
            ("scripts/models/baselines/train.py", h_args),
        ]
    )
    if not skip_stat_ts:
        steps.append(("scripts/models/statistical_ts/train.py", h_args))
    steps.extend(
        [
            ("scripts/models/linear_models/train.py", h_args),
            ("scripts/models/kernel_and_knn/train.py", h_args),
            ("scripts/models/bagging_trees/train.py", h_args),
            ("scripts/models/hist_gbdt/train.py", h_args),
            ("scripts/models/xgboost/train.py", h_args),
            ("scripts/models/lightgbm/train.py", h_args),
            ("scripts/models/catboost/train.py", h_args),
            ("scripts/models/neural_forecasters/train.py", h_args),
            ("scripts/models/ensemble/train.py", h_args),
            ("scripts/evaluation/regime_and_shock_audit.py", []),
            ("scripts/forecasting/shock_what_if_simulator.py", []),
            ("scripts/forecasting/predict_market_prices.py", h_args),
        ]
    )
    if not skip_viz:
        steps.extend(
            [
                ("scripts/visualization/01_plot_eda.py", []),
                ("scripts/visualization/02_plot_shocks_and_spatial.py", []),
                ("scripts/visualization/03_plot_model_comparison.py", []),
                ("scripts/visualization/04_plot_test_and_learning_curve.py", []),
                ("scripts/visualization/05_plot_regime_and_error_audit.py", []),
                ("scripts/visualization/06_plot_market_report_card.py", []),
            ]
        )
    if str(phase) == "2":
        steps.append(("scripts/forecasting/cross_phase_comparison.py", []))
        if not skip_viz:
            steps.append(("scripts/visualization/07_plot_phase_comparison.py", []))
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full 04_AgriPrices pipeline for the active AGRI_PHASE.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON, choices=[1, 3, 6])
    parser.add_argument("--skip-download", action="store_true", help="Skip 01_download_data.py if raw CSVs are cached.")
    parser.add_argument("--skip-stat-ts", action="store_true", help="Skip slower per-series statsmodels ETS/Theta/AR.")
    parser.add_argument("--skip-viz", action="store_true", help="Skip visualization plotting scripts.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ordered pipeline steps and exit without running.")
    args = parser.parse_args()

    phase = str(ACTIVE_PHASE)
    steps = build_steps(phase, args.horizon, args.skip_download, args.skip_stat_ts, args.skip_viz)
    for rel, _ in steps:
        if not (PROJECT_ROOT / rel).exists():
            raise FileNotFoundError(f"Expected pipeline script missing: {PROJECT_ROOT / rel}")

    print_banner(
        f"{PROJECT_NAME} - Full Pipeline Runner",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Horizon      : h={args.horizon} months",
            f"Steps Queued : {len(steps)}",
            f"Mode         : {'DRY RUN (no files modified)' if args.dry_run else 'LIVE EXECUTION'}",
        ],
    )

    table = make_table(
        f"Pipeline Execution Plan (AGRI_PHASE={phase}, h={args.horizon}m)",
        [("#", "right", "dim"), ("Script", "left", "bold cyan"), ("Args", "left", "dim")],
    )
    for idx, (rel, extra) in enumerate(steps, start=1):
        table.add_row(str(idx), rel, " ".join(extra) or "-")
    console.print(table)

    if args.dry_run:
        console.print("[green]Dry run verified: all scripts exist on disk.[/green]")
        return

    env = dict(os.environ)
    env["AGRI_PHASE"] = phase
    env["AGRI_HORIZON"] = str(args.horizon)
    for idx, (rel, extra) in enumerate(steps, start=1):
        console.rule(f"[bold cyan][{idx}/{len(steps)}] Running {rel}[/bold cyan]")
        subprocess.run([sys.executable, str(PROJECT_ROOT / rel)] + extra, check=True, env=env)

    console.print(f"[bold green]{PROJECT_NAME} Phase {phase} (h={args.horizon}m) pipeline finished cleanly![/bold green]")


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/run_pipeline.py
# PURPOSE: Convenience end-to-end runner for 04_AgriPrices (runs every stage
#          in exact order for the active AGRI_PHASE and horizon). You can also
#          run any individual script directly!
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
from scripts.utils.terminal_ui import console, print_banner


def _run(rel_script: str, extra_args: list[str] | None = None, env: dict[str, str] | None = None) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / rel_script)] + (extra_args or [])
    console.rule(f"[bold cyan]Running {rel_script}[/bold cyan]")
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full 04_AgriPrices pipeline for the active phase.")
    parser.add_argument("--horizon", type=int, default=ACTIVE_HORIZON, choices=[1, 3, 6])
    parser.add_argument("--skip-download", action="store_true", help="Skip step 01 if raw CSVs are already cached.")
    parser.add_argument("--skip-stat-ts", action="store_true", help="Skip slower per-series statsmodels ETS/Theta/AR.")
    args = parser.parse_args()

    env = dict(os.environ)
    env["AGRI_PHASE"] = ACTIVE_PHASE
    env["AGRI_HORIZON"] = str(args.horizon)

    print_banner(
        f"{PROJECT_NAME} — Full Pipeline Runner",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Horizon      : h={args.horizon} months",
            "Order        : Data -> Features -> 11 Model Families -> Audits -> Simulator -> 7 Charts",
        ],
    )

    if not args.skip_download:
        _run("scripts/data_processing/01_download_data.py", env=env)
    _run("scripts/data_processing/05_build_panel_table.py", env=env)
    _run("scripts/feature_engineering/03_build_features.py", env=env)

    h_args = ["--horizon", str(args.horizon)]
    _run("scripts/models/baselines/train.py", h_args, env=env)
    if not args.skip_stat_ts:
        _run("scripts/models/statistical_ts/train.py", h_args, env=env)
    _run("scripts/models/linear_models/train.py", h_args, env=env)
    _run("scripts/models/kernel_and_knn/train.py", h_args, env=env)
    _run("scripts/models/bagging_trees/train.py", h_args, env=env)
    _run("scripts/models/hist_gbdt/train.py", h_args, env=env)
    _run("scripts/models/xgboost/train.py", h_args, env=env)
    _run("scripts/models/lightgbm/train.py", h_args, env=env)
    _run("scripts/models/catboost/train.py", h_args, env=env)
    _run("scripts/models/neural_forecasters/train.py", h_args, env=env)
    _run("scripts/models/ensemble/train.py", h_args, env=env)

    _run("scripts/evaluation/regime_and_shock_audit.py", env=env)
    _run("scripts/forecasting/shock_what_if_simulator.py", env=env)
    _run("scripts/forecasting/predict_market_prices.py", h_args, env=env)

    for plot_script in [
        "scripts/visualization/01_plot_eda.py",
        "scripts/visualization/02_plot_shocks_and_spatial.py",
        "scripts/visualization/03_plot_model_comparison.py",
        "scripts/visualization/04_plot_test_and_learning_curve.py",
        "scripts/visualization/05_plot_regime_and_error_audit.py",
        "scripts/visualization/06_plot_market_report_card.py",
    ]:
        _run(plot_script, env=env)

    if ACTIVE_PHASE == "2":
        _run("scripts/forecasting/cross_phase_comparison.py", env=env)
        _run("scripts/visualization/07_plot_phase_comparison.py", env=env)

    console.print(f"[bold green]Phase {ACTIVE_PHASE} (h={args.horizon}m) pipeline finished cleanly![/bold green]")


if __name__ == "__main__":
    main()

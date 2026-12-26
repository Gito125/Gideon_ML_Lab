# ==============================================================================
# FILE: scripts/models/baselines/train.py
# PURPOSE: Clinical & Statistical Baselines for 02_HealthML:
#          1. Prevalence Prior Baseline (DummyClassifier constant prevalence)
#          2. Demographic Prior Baseline (Age + Sex only Logistic Regression)
#          3. Single-Rule Clinical Score Baseline (Stacked metabolic/BP risk score)
# ==============================================================================

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    RANDOM_SEED,
    TARGET_SCREENING_SENSITIVITY,
    ensure_project_dirs,
    model_artifact_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import ProbabilityCalibrator
from scripts.evaluation.metrics import clip_probs, compute_binary_metrics, tune_screening_threshold
from scripts.models.common import (
    load_active_split,
    make_scaled_pipeline,
    reset_phase_leaderboard_and_models,
    upsert_leaderboard_row,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def _subset_cols(available: list[str], preferred: list[str]) -> list[str]:
    found = [c for c in preferred if c in available]
    return found if found else available[:2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train clinical & statistical baselines for 02_HealthML.")
    parser.add_argument(
        "--reset-leaderboard",
        action="store_true",
        help="Clear saved models & leaderboard rows for ACTIVE_PHASE only (preserves other phases).",
    )
    parser.add_argument(
        "--reset-all-phases",
        action="store_true",
        help="Clear saved models & leaderboard rows across ALL phases.",
    )
    args = parser.parse_args()

    ensure_project_dirs()
    log_name = phase_log_stem("train_baselines")
    logger = get_file_logger("train_baselines", log_name)
    t_start = time.perf_counter()

    if args.reset_all_phases:
        reset_phase_leaderboard_and_models(all_phases=True)
    elif args.reset_leaderboard:
        reset_phase_leaderboard_and_models(all_phases=False)

    split = load_active_split()

    print_banner(
        f"baselines/train.py — Clinical & Statistical Baselines ({PHASE_CONFIG['short_label']})",
        [
            f"[cyan]Split Sizes:[/cyan] Train={len(split.train_df):,} | Val={len(split.val_df):,} | Locked Test={len(split.test_df):,}",
            f"[cyan]Prevalence:[/cyan] {np.mean(split.y_train) * 100:.2f}% positive (`heart_disease` == 1)",
            f"[cyan]Reset Active Phase:[/cyan] {'YES (preserved other phases)' if args.reset_leaderboard else 'NO'}",
        ],
        border_style="bright_cyan",
    )

    demo_cols = _subset_cols(split.feature_cols, ["age_years", "age_bracket", "sex"])
    rule_cols = _subset_cols(
        split.feature_cols,
        ["bp_stage", "metabolic_risk_count", "cardiometabolic_count", "gen_hlth", "lifestyle_risk_score"],
    )

    specs: list[tuple[str, str, list[str], Any]] = [
        (
            "baseline_prevalence",
            "Baseline: Prevalence Prior",
            split.feature_cols,
            DummyClassifier(strategy="prior", random_state=RANDOM_SEED),
        ),
        (
            "baseline_demographics",
            "Baseline: Age + Sex Only",
            demo_cols,
            make_scaled_pipeline(LogisticRegression(alpha=1.0, max_iter=500, random_state=RANDOM_SEED)),
        ),
        (
            "baseline_clinical_rule",
            "Baseline: Clinical Risk Tier Score",
            rule_cols,
            make_scaled_pipeline(LogisticRegression(alpha=1.0, max_iter=500, random_state=RANDOM_SEED)),
        ),
    ]

    summary_rows: list[tuple[str, dict[str, float], dict[str, float]]] = []
    with make_progress() as progress:
        task = progress.add_task(f"[cyan]Fitting {len(specs)} Clinical Baselines", total=len(specs))
        for slug, display_name, cols, est in specs:
            t0 = time.perf_counter()
            est.fit(split.X_train.loc[:, cols], split.y_train)
            oof_p = clip_probs(est.predict_proba(split.X_train.loc[:, cols])[:, 1])
            val_p = clip_probs(est.predict_proba(split.X_val.loc[:, cols])[:, 1])

            thr = tune_screening_threshold(
                split.y_val,
                val_p,
                target_sensitivity=TARGET_SCREENING_SENSITIVITY,
            )
            m_050 = compute_binary_metrics(split.y_val, val_p, threshold=0.50)
            m_scr = compute_binary_metrics(split.y_val, val_p, threshold=thr["screening_threshold"])
            m_oof = compute_binary_metrics(split.y_train, oof_p, threshold=0.50)
            elapsed = time.perf_counter() - t0

            artifact = {
                "slug": slug,
                "display_name": display_name,
                "family": "baseline",
                "phase": ACTIVE_PHASE,
                "phase_name": PHASE_CONFIG["name"],
                "feature_cols": cols,
                "estimator": est,
                "calibrator": ProbabilityCalibrator(method="raw", calibrator=None),
                "thresholds": thr,
                "best_params": {"features": cols},
                "oof_probs": oof_p,
                "val_probs": val_p,
                "oof_metrics": m_oof,
                "val_metrics_050": m_050,
                "val_metrics_screen": m_scr,
                "elapsed_seconds": round(elapsed, 2),
            }
            joblib.dump(artifact, model_artifact_path(slug))

            upsert_leaderboard_row(
                {
                    "phase": ACTIVE_PHASE,
                    "phase_label": PHASE_CONFIG["short_label"],
                    "slug": slug,
                    "display_name": display_name,
                    "family": "baseline",
                    "calibration": "raw",
                    "oof_pr_auc": m_oof["pr_auc"],
                    "oof_brier": m_oof["brier_score"],
                    "val_pr_auc": m_050["pr_auc"],
                    "val_roc_auc": m_050["roc_auc"],
                    "val_brier": m_050["brier_score"],
                    "val_log_loss": m_050["log_loss"],
                    "val_ece": m_050["ece"],
                    "screen_threshold": thr["screening_threshold"],
                    "val_screen_sensitivity": m_scr["sensitivity"],
                    "val_screen_specificity": m_scr["specificity"],
                    "val_screen_ppv": m_scr["ppv"],
                    "val_screen_f2": m_scr["f2"],
                    "elapsed_s": round(elapsed, 2),
                    "best_params": f"cols={cols}",
                }
            )
            logger.info("Baseline=%s | val_pr_auc=%.4f | val_brier=%.4f", display_name, m_050["pr_auc"], m_050["brier_score"])
            summary_rows.append((display_name, m_050, m_scr))
            progress.advance(task)

    total_elapsed = time.perf_counter() - t_start
    table = make_table(
        f"Phase {ACTIVE_PHASE} Baseline Validation Benchmark ({total_elapsed:.2f}s)",
        [
            ("Baseline Model", "left", "bold cyan"),
            ("Val PR-AUC", "right", "bold green"),
            ("Val ROC-AUC", "right", "green"),
            ("Val Brier", "right", "yellow"),
            ("Screen Thr", "right", "white"),
            ("Screen Sens", "right", "bold white"),
            ("Screen Spec", "right", "white"),
        ],
    )
    for name, m_050, m_scr in summary_rows:
        table.add_row(
            name,
            f"{m_050['pr_auc']:.4f}",
            f"{m_050['roc_auc']:.4f}",
            f"{m_050['brier_score']:.4f}",
            f"{m_scr['threshold']:.3f}",
            f"{m_scr['sensitivity'] * 100:.1f}%",
            f"{m_scr['specificity'] * 100:.1f}%",
        )

    console.print()
    console.print(table)
    console.print(f"[dim]Master leaderboard -> {LEADERBOARD_CSV.relative_to(PROJECT_ROOT)}[/dim]")


if __name__ == "__main__":
    main()

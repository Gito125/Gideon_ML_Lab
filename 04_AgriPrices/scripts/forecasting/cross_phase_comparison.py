# ==============================================================================
# FILE: scripts/forecasting/cross_phase_comparison.py
# PURPOSE: Apples-to-apples cross-phase proof: compare Phase 1 (Uganda solo)
#          vs Phase 2 (East Africa pooled) on the EXACT overlapping Ugandan
#          test rows, directly answering the project's Research Question.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    GENERATED_REPORTS_DIR,
    PRICE_COL,
    PROJECT_NAME,
    RESEARCH_QUESTION,
    SEASONAL_SCALE_COL,
    SERIES_ID_COL,
    TARGET_DATE_COL,
    TARGET_PRICE_COL,
    oof_predictions_path,
)
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.utils.terminal_ui import console, make_table, print_banner


def main() -> None:
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    p1_path = oof_predictions_path("champion", horizon=ACTIVE_HORIZON, phase="1")
    p2_path = oof_predictions_path("champion", horizon=ACTIVE_HORIZON, phase="2")
    if not (p1_path.exists() and p2_path.exists()):
        console.print(
            "[yellow]Both Phase 1 and Phase 2 champion predictions are required for cross-phase comparison.[/yellow]\n"
            f"  Missing: {[str(p) for p in (p1_path, p2_path) if not p.exists()]}"
        )
        return

    p1 = pd.read_parquet(p1_path)
    p2 = pd.read_parquet(p2_path)
    p1_te = p1[(p1["split"] == "test") & (p1["country_iso"] == "UGA")].copy()
    p2_te = p2[(p2["split"] == "test") & (p2["country_iso"] == "UGA")].copy()

    keys = [SERIES_ID_COL, TARGET_DATE_COL]
    overlap = p1_te.merge(
        p2_te[keys + ["pred_price", "lower_80", "upper_80", "lower_90", "upper_90"]],
        on=keys,
        how="inner",
        suffixes=("_p1", "_p2"),
    )

    m_snaive = compute_forecast_metrics(
        overlap[TARGET_PRICE_COL].to_numpy(), overlap["seasonal_naive_price"].to_numpy(),
        overlap[PRICE_COL].to_numpy(), overlap[SEASONAL_SCALE_COL].to_numpy(),
    )
    m_p1 = compute_forecast_metrics(
        overlap[TARGET_PRICE_COL].to_numpy(), overlap["pred_price_p1"].to_numpy(),
        overlap[PRICE_COL].to_numpy(), overlap[SEASONAL_SCALE_COL].to_numpy(),
        overlap["lower_80_p1"].to_numpy(), overlap["upper_80_p1"].to_numpy(),
        overlap["lower_90_p1"].to_numpy(), overlap["upper_90_p1"].to_numpy(),
    )
    m_p2 = compute_forecast_metrics(
        overlap[TARGET_PRICE_COL].to_numpy(), overlap["pred_price_p2"].to_numpy(),
        overlap[PRICE_COL].to_numpy(), overlap[SEASONAL_SCALE_COL].to_numpy(),
        overlap["lower_80_p2"].to_numpy(), overlap["upper_80_p2"].to_numpy(),
        overlap["lower_90_p2"].to_numpy(), overlap["upper_90_p2"].to_numpy(),
    )

    comp_df = pd.DataFrame([
        {"model": "Baseline: Seasonal Naive (Uganda Test)", **m_snaive},
        {"model": "Phase 1 Champion (Uganda Solo)", **m_p1},
        {"model": "Phase 2 Champion (East Africa Pooled -> Uganda Test)", **m_p2},
    ])
    csv_out = GENERATED_REPORTS_DIR / "cross_phase_comparison.csv"
    md_out = GENERATED_REPORTS_DIR / "cross_phase_comparison_report.md"
    comp_df.to_csv(csv_out, index=False)

    md_lines = [
        f"# Cross-Phase Comparison Report - {PROJECT_NAME} (h={ACTIVE_HORIZON}m)",
        "",
        f"**Research Question:** {RESEARCH_QUESTION}",
        "",
        f"Evaluated on **{len(overlap):,} exact overlapping Ugandan test observations** (2025–2026):",
        "",
        "| Model | MASE | RMSSE | sMAPE (%) | Dir Acc (%) | Cov 80% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in comp_df.iterrows():
        c80 = f"{r['coverage_80_pct']:.1f}%" if pd.notna(r.get("coverage_80_pct")) else "-"
        md_lines.append(
            f"| {r['model']} | {r['mase']:.5f} | {r['rmsse']:.5f} | {r['smape']:.2f} | {r['directional_acc_pct']:.1f} | {c80} |"
        )
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print_banner(
        f"{PROJECT_NAME} - Cross-Phase Comparison (Uganda Exact Overlap: {len(overlap):,} rows)",
        [f"Research Question: {RESEARCH_QUESTION}"],
    )
    table = make_table(
        "Uganda Solo (Phase 1) vs East Africa Pooled (Phase 2)",
        [("Model", "left", "bold cyan"), ("MASE", "right", "bold green"), ("sMAPE%", "right", "white"), ("Dir%", "right", "yellow")],
    )
    for _, r in comp_df.iterrows():
        table.add_row(str(r["model"]), f"{r['mase']:.4f}", f"{r['smape']:.2f}%", f"{r['directional_acc_pct']:.1f}%")
    console.print(table)
    console.print(f"[green]Saved cross-phase report:[/green] {md_out}")


if __name__ == "__main__":
    main()

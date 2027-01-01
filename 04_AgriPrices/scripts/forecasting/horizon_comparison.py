# ==============================================================================
# FILE: scripts/forecasting/horizon_comparison.py
# PURPOSE: Compare forecast accuracy decay across horizons (h=1m, 3m, 6m) for
#          the active phase using reports/generated/model_leaderboard_all_phases.csv.
#          Prints a Rich summary table, writes CSV + Markdown report, and saves
#          a multi-horizon decay chart.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    PROJECT_NAME,
    phase_report_path,
)
from scripts.utils.terminal_ui import console, make_table, print_banner
from scripts.visualization.viz_style import PALETTE, apply_style, save_figure


def main() -> None:
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not LEADERBOARD_CSV.exists():
        console.print(f"[red]Leaderboard not found: {LEADERBOARD_CSV}. Run at least one horizon first.[/red]")
        return

    lb = pd.read_csv(LEADERBOARD_CSV)
    sub = lb[lb["phase"].astype(str) == str(ACTIVE_PHASE)].copy()
    horizons = sorted(sub["horizon"].astype(int).unique().tolist())
    if not horizons:
        console.print(f"[yellow]No rows found for AGRI_PHASE={ACTIVE_PHASE} in {LEADERBOARD_CSV}.[/yellow]")
        return

    rows = []
    for h in horizons:
        h_df = sub[sub["horizon"].astype(int) == h]
        snaive = h_df[h_df["slug"] == "baseline_seasonal_naive"]
        stat = h_df[h_df["family"] == "Statistical TS"].sort_values("val_mase")
        linear = h_df[h_df["family"] == "Linear"].sort_values("val_mase")
        best_all = h_df[~h_df["family"].isin(["Baselines"])].sort_values("val_mase")
        if best_all.empty:
            continue
        champ = best_all.iloc[0]
        snaive_mase = float(snaive.iloc[0]["test_mase"]) if not snaive.empty else float("nan")
        stat_mase = float(stat.iloc[0]["test_mase"]) if not stat.empty else float("nan")
        lin_mase = float(linear.iloc[0]["test_mase"]) if not linear.empty else float("nan")
        champ_mase = float(champ["test_mase"])
        gain_pct = (
            round((1.0 - champ_mase / snaive_mase) * 100.0, 2)
            if np.isfinite(snaive_mase) and snaive_mase > 1e-6
            else float("nan")
        )
        rows.append(
            {
                "phase": ACTIVE_PHASE,
                "horizon_months": h,
                "champion_model": str(champ["display_name"]),
                "champion_val_mase": float(champ["val_mase"]),
                "champion_test_mase": champ_mase,
                "champion_test_smape": float(champ["test_smape"]),
                "champion_dir_acc_pct": float(champ["test_dir_acc_pct"]),
                "snaive_test_mase": snaive_mase,
                "best_stat_test_mase": stat_mase,
                "best_linear_test_mase": lin_mase,
                "gain_vs_snaive_pct": gain_pct,
            }
        )

    out_df = pd.DataFrame(rows)
    csv_path = phase_report_path("horizon_comparison", ext="csv")
    md_path = phase_report_path("horizon_comparison", ext="md")
    out_df.to_csv(csv_path, index=False)

    print_banner(
        f"{PROJECT_NAME} — Multi-Horizon Forecast Decay Comparison",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Horizons     : {', '.join(f'h={h}m' for h in horizons)}",
        ],
    )

    table = make_table(
        f"Horizon Decay Summary (Phase {ACTIVE_PHASE})",
        [
            ("Horizon", "center", "bold cyan"),
            ("Best Model (by Val)", "left", "white"),
            ("Champ Test MASE", "right", "bold green"),
            ("SNaive MASE", "right", "yellow"),
            ("Gain vs SNaive", "right", "bold magenta"),
            ("sMAPE%", "right", "white"),
            ("Dir%", "right", "white"),
        ],
    )

    md_lines = [
        f"# Multi-Horizon Comparison — {PHASE_CONFIG['name']}",
        "",
        "| Horizon | Champion (by Val) | Champ Test MASE | SNaive MASE | Gain vs SNaive | sMAPE (%) | Dir Acc (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in out_df.iterrows():
        sn = f"{r['snaive_test_mase']:.4f}" if pd.notna(r["snaive_test_mase"]) else "—"
        gn = f"{r['gain_vs_snaive_pct']:+.1f}%" if pd.notna(r["gain_vs_snaive_pct"]) else "—"
        table.add_row(
            f"h={int(r['horizon_months'])}m",
            str(r["champion_model"]),
            f"{r['champion_test_mase']:.4f}",
            sn,
            gn,
            f"{r['champion_test_smape']:.2f}%",
            f"{r['champion_dir_acc_pct']:.1f}%",
        )
        md_lines.append(
            f"| h={int(r['horizon_months'])}m | {r['champion_model']} | {r['champion_test_mase']:.4f} | "
            f"{sn} | {gn} | {r['champion_test_smape']:.2f} | {r['champion_dir_acc_pct']:.1f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    console.print(table)

    # Plot multi-horizon decay chart
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    hs = out_df["horizon_months"].to_numpy()
    axes[0].plot(hs, out_df["champion_test_mase"], marker="o", linewidth=2.2, color=PALETTE["accent"], label="Champion (Best by Val)")
    if out_df["best_linear_test_mase"].notna().any():
        axes[0].plot(hs, out_df["best_linear_test_mase"], marker="s", linewidth=1.6, color=PALETTE["teal"], label="Best Linear")
    if out_df["best_stat_test_mase"].notna().any():
        axes[0].plot(hs, out_df["best_stat_test_mase"], marker="^", linewidth=1.6, color=PALETTE["blue"], label="Best Statistical TS")
    if out_df["snaive_test_mase"].notna().any():
        axes[0].plot(hs, out_df["snaive_test_mase"], marker="x", linewidth=1.4, linestyle="--", color=PALETTE["muted"], label="Seasonal Naive")
    axes[0].set_xticks(hs)
    axes[0].set_xticklabels([f"h={int(h)}m" for h in hs])
    axes[0].set_ylabel("Test MASE (Lower is Better)")
    axes[0].set_title(f"Forecast Error Across Horizons — {PHASE_CONFIG['short_label']}")
    axes[0].legend(frameon=False, fontsize=8.5)

    axes[1].bar([f"h={int(h)}m" for h in hs], out_df["champion_test_smape"], color=PALETTE["teal"], width=0.5)
    axes[1].set_ylabel("Champion Test sMAPE (%)")
    axes[1].set_title("Percentage Error (sMAPE) by Horizon")

    fig.tight_layout()
    fig_path = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"08_horizon_decay_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved horizon comparison:[/green] {csv_path}, {md_path}, {fig_path}")


if __name__ == "__main__":
    main()

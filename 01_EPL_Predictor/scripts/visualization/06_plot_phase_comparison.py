# ==============================================================================
# FILE: scripts/visualization/06_plot_phase_comparison.py
# PURPOSE: Cross-Phase Historical Horizon Benchmark (Chart 26)
#          Compares Phase 1 (5s) vs. Phase 2 (10s) vs. Phase 3 (20s) on the
#          IDENTICAL locked Validation (2024-25) & Test (2025-26) seasons!
# ==============================================================================

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import DATA_PROCESSED_DIR, LOGS_DIR, PHASE_DEFINITIONS, REPORTS_DIR, VISUALIZATIONS_DIR
from scripts.evaluation.metrics import evaluate_predictions, odds_to_implied_probs
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    AWAY_COLOR,
    CHARCOAL,
    HOME_COLOR,
    MUTED_GRAY,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

LEADERBOARD_CSV = REPORTS_DIR / "experiment_leaderboard.csv"


def collect_cross_phase_records(reports_dir: Path = REPORTS_DIR) -> list[dict[str, Any]]:
    """Aggregate Validation & locked Test (2025-26) metrics across Phase 1 (5s), Phase 2 (10s), Phase 3 (20s)."""
    lb_path = reports_dir / "experiment_leaderboard.csv"
    lb_df = pd.read_csv(lb_path) if lb_path.exists() else pd.DataFrame()

    records: list[dict[str, Any]] = []
    for phase_id in (1, 2, 3):
        spec = PHASE_DEFINITIONS[phase_id]
        tag = str(spec["tag"])
        seasons = list(spec["seasons"])  # type: ignore[arg-type]
        n_seasons = len(seasons)
        n_train_seasons = n_seasons - 2

        rec: dict[str, Any] = {
            "phase_id": phase_id,
            "tag": tag,
            "label": f"Phase {phase_id}\n({n_seasons} Seasons: {seasons[0][:4]}–{seasons[-1][-2:]})",
            "short_label": f"Phase {phase_id} ({n_seasons}s)",
            "train_matches": n_train_seasons * 380,
            "total_matches": n_seasons * 380,
            "completed_val": False,
            "completed_test": False,
            "best_single_name": "-",
            "best_single_val_ll": np.nan,
            "best_ens_name": "-",
            "best_ens_val_ll": np.nan,
            "val_market_ll": np.nan,
            "test_champ_name": "-",
            "test_champ_ll": np.nan,
            "test_champ_ece": np.nan,
            "test_market_ll": np.nan,
        }

        if not lb_df.empty and "feature_set_version" in lb_df.columns:
            sub = lb_df.loc[lb_df["feature_set_version"] == tag].copy()
            val_sub = sub.loc[sub["split"] == "val"].copy()
            if not val_sub.empty:
                val_sub = (
                    val_sub.sort_values("timestamp_utc")
                    .groupby("model_name", as_index=False)
                    .last()
                )
                is_base = val_sub["model_name"].str.startswith("Baseline:")
                is_ens = val_sub["model_name"].str.startswith("Ensemble:")
                singles = val_sub.loc[~is_base & ~is_ens]
                ensembles = val_sub.loc[is_ens]
                mkt = val_sub.loc[val_sub["model_name"].str.contains("Bookmaker", na=False)]

                if not singles.empty:
                    bs = singles.sort_values("log_loss").iloc[0]
                    rec["best_single_name"] = str(bs["model_name"])
                    rec["best_single_val_ll"] = float(bs["log_loss"])
                    rec["completed_val"] = True
                if not ensembles.empty:
                    be = ensembles.sort_values("log_loss").iloc[0]
                    rec["best_ens_name"] = str(be["model_name"])
                    rec["best_ens_val_ll"] = float(be["log_loss"])
                if not mkt.empty:
                    rec["val_market_ll"] = float(mkt.iloc[0]["log_loss"])

            test_sub = sub.loc[sub["split"] == "test"].copy()
            if not test_sub.empty:
                test_sub = (
                    test_sub.sort_values("timestamp_utc")
                    .groupby("model_name", as_index=False)
                    .last()
                    .sort_values("log_loss")
                )
                best_t = test_sub.iloc[0]
                raw_name = str(best_t["model_name"])
                rec["test_champ_name"] = raw_name.split(": ", 1)[-1] if ": " in raw_name else raw_name
                rec["test_champ_ll"] = float(best_t["log_loss"])
                rec["test_champ_ece"] = float(best_t["ece"]) if pd.notna(best_t.get("ece", np.nan)) else np.nan
                rec["completed_test"] = True

        # Check phase-specific Test summary JSON (or main summary JSON if matching tag/phase 1)
        phase_json = reports_dir / f"test_finalists_summary_{tag}.json"
        fallback_json = reports_dir / "test_finalists_summary.json"
        chosen_json: Path | None = None
        if phase_json.exists():
            chosen_json = phase_json
        elif fallback_json.exists():
            payload_chk = json.loads(fallback_json.read_text(encoding="utf-8"))
            if payload_chk.get("feature_set_version", "phase1_v1") == tag:
                chosen_json = fallback_json

        if chosen_json is not None:
            payload = json.loads(chosen_json.read_text(encoding="utf-8"))
            finalists = sorted(payload.get("finalists", []), key=lambda r: float(r["test_log_loss"]))
            if finalists:
                champ_f = finalists[0]
                rec["test_champ_name"] = str(champ_f["name"])
                rec["test_champ_ll"] = float(champ_f["test_log_loss"])
                rec["test_champ_ece"] = float(champ_f["test_ece"])
                rec["completed_test"] = True
            refs = payload.get("references", {})
            if "bookmaker_odds" in refs:
                rec["test_market_ll"] = float(refs["bookmaker_odds"].get("test_log_loss", np.nan))
                if np.isnan(rec["val_market_ll"]):
                    rec["val_market_ll"] = float(refs["bookmaker_odds"].get("val_log_loss", np.nan))

        records.append(rec)

    # Fallback Test Market Ceiling directly from 2025-26 odds if summary JSON not yet generated
    feat_path = DATA_PROCESSED_DIR / "matches_features.parquet"
    default_test_mkt_ll = np.nan
    if feat_path.exists():
        f_df = pd.read_parquet(feat_path)
        t_rows = pd.DataFrame(f_df.loc[f_df["season"] == "2025-26"])
        if not t_rows.empty and {"odds_avg_h", "odds_avg_d", "odds_avg_a", "target"}.issubset(t_rows.columns):
            default_test_mkt_ll = float(
                evaluate_predictions(t_rows["target"].to_numpy(dtype=int), odds_to_implied_probs(t_rows))["log_loss"]
            )
    for r in records:
        if np.isnan(r["test_market_ll"]) and not np.isnan(default_test_mkt_ll):
            r["test_market_ll"] = default_test_mkt_ll

    return records


def plot_cross_phase_benchmark(
    records: list[dict[str, Any]],
    out_dir: Path,
    logger,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2))
    x = np.arange(len(records))
    labels = [str(r["label"]) for r in records]
    w = 0.34

    # Panel A: Validation (2024-25) Best Single Model vs Best Ensemble across Phases 1, 2, 3
    single_vals = [float(r["best_single_val_ll"]) if r["completed_val"] else 0.0 for r in records]
    ens_vals = [float(r["best_ens_val_ll"]) if not np.isnan(r["best_ens_val_ll"]) else 0.0 for r in records]

    for i, r in enumerate(records):
        if r["completed_val"]:
            b1 = ax1.bar(i - w / 2, single_vals[i], w, color=HOME_COLOR, edgecolor="white",
                         label="Best Single Model" if i == 0 else "")
            ax1.text(b1[0].get_x() + w / 2, single_vals[i] + 0.004, f"{single_vals[i]:.4f}",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HOME_COLOR)
            if ens_vals[i] > 0:
                b2 = ax1.bar(i + w / 2, ens_vals[i], w, color=ACCENT_GREEN, edgecolor="white",
                             label="Best OOF Ensemble" if i == 0 else "")
                ax1.text(b2[0].get_x() + w / 2, ens_vals[i] + 0.004, f"{ens_vals[i]:.4f}",
                         ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=ACCENT_GREEN)
        else:
            ax1.bar(i, 1.055, w * 1.6, color="#F1F5F9", edgecolor="#CBD5E1", linestyle="--")
            ax1.text(i, 0.99, f"Pending Run\n(EPL_PHASE={r['phase_id']})",
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color=MUTED_GRAY)

    mkt_vals = [r["val_market_ll"] for r in records if not np.isnan(r["val_market_ll"])]
    if mkt_vals:
        ax1.axhline(mkt_vals[0], color=ACCENT_AMBER, linestyle="--", linewidth=1.6,
                    label=f"2024-25 Market Ceiling ({mkt_vals[0]:.4f})")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0.93, 1.09)
    ax1.set_ylabel("Validation (2024-25) Multiclass Log Loss (↓ Better)")
    ax1.set_title("Validation (2024-25): Single vs. Ensemble by Window Size", pad=10, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.6)
    ax1.grid(axis="x", visible=False)

    # Panel B: Locked Test (2025-26) Final Champion Log Loss & ECE across Phases 1, 2, 3
    for i, r in enumerate(records):
        if r["completed_test"]:
            ll_v = float(r["test_champ_ll"])
            ece_v = float(r["test_champ_ece"])
            bar = ax2.bar(i, ll_v, 0.46, color=AWAY_COLOR, edgecolor="white",
                          label="Crowned 2025-26 Test Champion" if i == 0 else "")
            ece_tag = f"\n(ECE={ece_v:.3f})" if not np.isnan(ece_v) else ""
            ax2.text(bar[0].get_x() + 0.23, ll_v + 0.004, f"{ll_v:.4f}{ece_tag}",
                     ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=CHARCOAL)
        else:
            ax2.bar(i, 1.075, 0.46, color="#F1F5F9", edgecolor="#CBD5E1", linestyle="--")
            ax2.text(i, 1.015, f"Pending Run\n(EPL_PHASE={r['phase_id']})",
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color=MUTED_GRAY)

    t_mkt = [r["test_market_ll"] for r in records if not np.isnan(r["test_market_ll"])]
    if t_mkt:
        ax2.axhline(t_mkt[0], color=ACCENT_AMBER, linestyle="--", linewidth=1.6,
                    label=f"2025-26 Market Ceiling ({t_mkt[0]:.4f})")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylim(0.96, 1.11)
    ax2.set_ylabel("Locked Test (2025-26) Multiclass Log Loss (↓ Better)")
    ax2.set_title("Locked Test (2025-26): Out-of-Sample Horizon Scaling", pad=10, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.6)
    ax2.grid(axis="x", visible=False)

    n_done = sum(1 for r in records if r["completed_val"])
    add_header_and_footer(
        fig,
        "Cross-Phase Historical Window Benchmark: 5 vs. 10 vs. 20 Premier League Seasons",
        f"Apples-to-apples evaluation on locked 2024-25 Validation & 2025-26 Test ({n_done}/3 phases populated so far)",
    )
    fig.subplots_adjust(top=0.81, bottom=0.15, left=0.06, right=0.98, wspace=0.20)
    return save_fig(fig, out_dir / "26_cross_phase_benchmark.png", logger)


def generate_phase_comparison(
    reports_dir: Path = REPORTS_DIR,
    out_dir: Path = VISUALIZATIONS_DIR,
    show_ui: bool = True,
) -> Path:
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("06_plot_phase_comparison", "06_plot_phase_comparison")

    records = collect_cross_phase_records(reports_dir)
    chart_path = plot_cross_phase_benchmark(records, out_dir, logger)

    if show_ui:
        print_banner(
            "06_plot_phase_comparison — 5s vs. 10s vs. 20s Historical Horizon Benchmark",
            [f"[cyan]Comparing Phase 1, Phase 2 & Phase 3 on locked 2024-25 Val & 2025-26 Test -> {chart_path.name}[/cyan]"],
            border_style="bright_yellow",
        )
        tbl = make_table(
            f"Cross-Phase Premier League Horizon Scoreboard ({time.monotonic() - started:.2f}s)",
            [
                ("Phase", "left", "bold"),
                ("Train Matches", "right", "dim"),
                ("Best Val Single", "left", "cyan"),
                ("Best Val Ensemble", "left", "green"),
                ("2025-26 Test Champion", "left", "bold magenta"),
                ("Test LL ↓", "right", "bold green"),
                ("Test ECE ↓", "right", "yellow"),
            ],
        )
        for r in records:
            s_str = f"{r['best_single_name']} ({r['best_single_val_ll']:.4f})" if r["completed_val"] else "Pending (EPL_PHASE=" + str(r["phase_id"]) + ")"
            e_str = f"{r['best_ens_name'].replace('Ensemble: ', '')} ({r['best_ens_val_ll']:.4f})" if not np.isnan(r["best_ens_val_ll"]) else "-"
            tc_str = str(r["test_champ_name"]) if r["completed_test"] else "-"
            tl_str = f"{r['test_champ_ll']:.4f}" if r["completed_test"] else "-"
            te_str = f"{r['test_champ_ece']:.4f}" if (r["completed_test"] and not np.isnan(r["test_champ_ece"])) else "-"
            tbl.add_row(
                str(r["short_label"]),
                f"{int(r['train_matches']):,}",
                s_str,
                e_str,
                tc_str,
                tl_str,
                te_str,
            )
        console.print()
        console.print(tbl)
        console.print(f"[bold green]✔ Exported cross-phase benchmark chart ->[/bold green] {chart_path}")
        console.print(f"[dim]Full log -> {LOGS_DIR / '06_plot_phase_comparison.log'}[/dim]\n")

    return chart_path


def main() -> None:
    generate_phase_comparison(show_ui=True)


if __name__ == "__main__":
    main()

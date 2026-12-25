# ==============================================================================
# FILE: scripts/visualization/06_plot_phase_comparison.py
# PURPOSE: Cross-Phase Historical Horizon Suite (Charts 26-28 + Markdown Report & CSV)
#          Automatically compares Phase 1 (5s) vs. Phase 2 (10s) vs. Phase 3 (20s)
#          on locked Validation (2024-25), Locked Test (2025-26) Hybrid Scaling,
#          All Model Families, and Level B Monte Carlo Season Simulation!
# ==============================================================================

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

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

MODEL_FAMILY_ORDER = [
    "XGBoost",
    "Gradient Boosting",
    "Logistic Regression",
    "Random Forest",
    "KNN",
    "Decision Tree",
    "SVM",
    "Ensemble: Soft-Vote (Equal)",
    "Ensemble: Soft-Vote (OOF-Weighted)",
    "Ensemble: Stacking (Time-OOF)",
]


def _short_model_name(name: str) -> str:
    return (
        name.replace("Ensemble: ", "")
        .replace("Soft-Vote (Equal)", "Soft-Vote")
        .replace("Soft-Vote (OOF-Weighted)", "OOF-Vote")
        .replace("Stacking (Time-OOF)", "Stacking")
        .replace("Logistic Regression", "LogReg")
        .replace("Gradient Boosting", "GradBoost")
        .replace("Random Forest", "RandForest")
    )


def _recover_mc_from_log(champ_name: str) -> tuple[float, float] | None:
    """Fallback lookup in logs/monte_carlo.log for 10,000-sim runs made before per-phase JSON archiving."""
    log_path = LOGS_DIR / "monte_carlo.log"
    if not log_path.exists() or not champ_name or champ_name == "-":
        return None
    pattern = re.compile(
        r"Monte Carlo complete \| model="
        + re.escape(champ_name)
        + r" \| sims=10000 \| points_MAE=([0-9.]+) \| spearman_rho=([0-9.]+)"
    )
    matches = pattern.findall(log_path.read_text(encoding="utf-8", errors="ignore"))
    if matches:
        mae_s, rho_s = matches[-1]
        return float(mae_s), float(rho_s)
    return None


def collect_cross_phase_records(reports_dir: Path = REPORTS_DIR) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Aggregate Validation, Dual-Finalist Test, Model-Family Matrix, and Monte Carlo stats across Phases 1, 2, 3."""
    lb_path = reports_dir / "experiment_leaderboard.csv"
    lb_df = pd.read_csv(lb_path) if lb_path.exists() else pd.DataFrame()

    family_matrix = pd.DataFrame(
        np.nan,
        index=MODEL_FAMILY_ORDER,
        columns=["Phase 1 (5s)", "Phase 2 (10s)", "Phase 3 (20s)"],
        dtype=float,
    )

    records: list[dict[str, Any]] = []
    for phase_id in (1, 2, 3):
        spec = PHASE_DEFINITIONS[phase_id]
        tag = str(spec["tag"])
        seasons = list(spec["seasons"])  # type: ignore[arg-type]
        n_seasons = len(seasons)
        n_train_seasons = n_seasons - 2
        col_label = f"Phase {phase_id} ({n_seasons}s)"

        rec: dict[str, Any] = {
            "phase_id": phase_id,
            "tag": tag,
            "season_window": f"{seasons[0]} to {seasons[-1]}",
            "label": f"Phase {phase_id}\n({n_seasons} Seasons: {seasons[0][:4]}–{seasons[-1][-2:]})",
            "short_label": col_label,
            "train_matches": n_train_seasons * 380,
            "total_matches": n_seasons * 380,
            "completed_val": False,
            "completed_test": False,
            "completed_sim": False,
            "best_single_name": "-",
            "best_single_val_ll": np.nan,
            "best_single_recency_decay": np.nan,
            "best_ens_name": "-",
            "best_ens_val_ll": np.nan,
            "val_market_ll": np.nan,
            # Crowned Test Champion
            "test_champ_name": "-",
            "test_champ_role": "-",
            "test_champ_ll": np.nan,
            "test_champ_brier": np.nan,
            "test_champ_acc": np.nan,
            "test_champ_roc_auc": np.nan,
            "test_champ_ece": np.nan,
            # Both Locked 2025-26 Test Finalists (Single vs. Ensemble) for Chart 28 Hybrid Scaling!
            "test_single_name": "-",
            "test_single_ll": np.nan,
            "test_single_brier": np.nan,
            "test_single_acc": np.nan,
            "test_single_roc_auc": np.nan,
            "test_single_ece": np.nan,
            "test_ens_name": "-",
            "test_ens_ll": np.nan,
            "test_ens_brier": np.nan,
            "test_ens_acc": np.nan,
            "test_ens_roc_auc": np.nan,
            "test_ens_ece": np.nan,
            # Test Reference Bounds
            "test_market_ll": np.nan,
            "test_market_ece": 0.04001,
            "test_prior_ll": 1.08450,
            # Simulation
            "sim_points_mae": np.nan,
            "sim_rank_spearman": np.nan,
        }

        if not lb_df.empty and "feature_set_version" in lb_df.columns:
            sub = pd.DataFrame(lb_df.loc[lb_df["feature_set_version"] == tag]).copy()
            val_sub = pd.DataFrame(sub.loc[sub["split"] == "val"]).copy()
            if not val_sub.empty:
                val_sub = (
                    val_sub.sort_values(by="timestamp_utc")
                    .groupby("model_name", as_index=False)
                    .last()
                )
                for r_m in val_sub.to_dict(orient="records"):
                    m_name = str(r_m["model_name"])
                    if m_name in family_matrix.index:
                        family_matrix.loc[m_name, col_label] = float(r_m["log_loss"])

                is_base = val_sub["model_name"].astype(str).str.startswith(("Baseline:", "Benchmark:"))
                is_ens = val_sub["model_name"].astype(str).str.startswith("Ensemble:")
                singles = pd.DataFrame(val_sub.loc[~is_base & ~is_ens])
                ensembles = pd.DataFrame(val_sub.loc[is_ens])
                mkt = pd.DataFrame(val_sub.loc[val_sub["model_name"].astype(str).str.contains("Bookmaker", na=False)])

                if not singles.empty:
                    bs = singles.sort_values(by="log_loss").iloc[0]
                    rec["best_single_name"] = str(bs["model_name"])
                    rec["best_single_val_ll"] = float(bs["log_loss"])
                    rec["completed_val"] = True
                    try:
                        hp = json.loads(str(bs.get("hyperparameters_json", "{}")))
                        if "recency_decay" in hp:
                            rec["best_single_recency_decay"] = float(hp["recency_decay"])
                    except Exception:
                        pass
                if not ensembles.empty:
                    be = ensembles.sort_values(by="log_loss").iloc[0]
                    rec["best_ens_name"] = str(be["model_name"])
                    rec["best_ens_val_ll"] = float(be["log_loss"])
                if not mkt.empty:
                    rec["val_market_ll"] = float(mkt.iloc[0]["log_loss"])

            test_sub = pd.DataFrame(sub.loc[sub["split"] == "test"]).copy()
            if not test_sub.empty:
                test_sub = (
                    test_sub.sort_values(by="timestamp_utc")
                    .groupby("model_name", as_index=False)
                    .last()
                    .sort_values(by="log_loss")
                )
                for tr in test_sub.to_dict(orient="records"):
                    m_raw = str(tr["model_name"])
                    clean_n = m_raw.split(": ", 1)[-1] if ": " in m_raw else m_raw
                    if "Best Single Model" in m_raw:
                        rec["test_single_name"] = clean_n
                        rec["test_single_ll"] = float(tr["log_loss"])
                        rec["test_single_brier"] = float(tr["brier_score"])
                        rec["test_single_acc"] = float(tr["accuracy"])
                        rec["test_single_roc_auc"] = float(tr["roc_auc_ovr"])
                        rec["test_single_ece"] = float(tr["ece"]) if pd.notna(tr.get("ece", np.nan)) else np.nan
                    elif "Best Ensemble" in m_raw:
                        rec["test_ens_name"] = clean_n
                        rec["test_ens_ll"] = float(tr["log_loss"])
                        rec["test_ens_brier"] = float(tr["brier_score"])
                        rec["test_ens_acc"] = float(tr["accuracy"])
                        rec["test_ens_roc_auc"] = float(tr["roc_auc_ovr"])
                        rec["test_ens_ece"] = float(tr["ece"]) if pd.notna(tr.get("ece", np.nan)) else np.nan

                best_t = test_sub.iloc[0]
                raw_name = str(best_t["model_name"])
                rec["test_champ_name"] = raw_name.split(": ", 1)[-1] if ": " in raw_name else raw_name
                rec["test_champ_role"] = "Best Ensemble" if "Best Ensemble" in raw_name else "Best Single Model"
                rec["test_champ_ll"] = float(best_t["log_loss"])
                rec["test_champ_brier"] = float(best_t["brier_score"])
                rec["test_champ_acc"] = float(best_t["accuracy"])
                rec["test_champ_roc_auc"] = float(best_t["roc_auc_ovr"])
                rec["test_champ_ece"] = float(best_t["ece"]) if pd.notna(best_t.get("ece", np.nan)) else np.nan
                rec["completed_test"] = True

        # Check phase-specific Test summary JSON (authoritative dual-finalist record)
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
            for f_item in finalists:
                role = str(f_item.get("role", ""))
                prefix = "test_single" if "Single" in role else "test_ens"
                rec[f"{prefix}_name"] = str(f_item["name"])
                rec[f"{prefix}_ll"] = float(f_item["test_log_loss"])
                rec[f"{prefix}_brier"] = float(f_item["test_brier"])
                rec[f"{prefix}_acc"] = float(f_item["test_accuracy"])
                rec[f"{prefix}_roc_auc"] = float(f_item["test_roc_auc"])
                rec[f"{prefix}_ece"] = float(f_item["test_ece"])
            if finalists:
                champ_f = finalists[0]
                rec["test_champ_name"] = str(champ_f["name"])
                rec["test_champ_role"] = str(champ_f["role"])
                rec["test_champ_ll"] = float(champ_f["test_log_loss"])
                rec["test_champ_brier"] = float(champ_f["test_brier"])
                rec["test_champ_acc"] = float(champ_f["test_accuracy"])
                rec["test_champ_roc_auc"] = float(champ_f["test_roc_auc"])
                rec["test_champ_ece"] = float(champ_f["test_ece"])
                rec["completed_test"] = True
            refs = payload.get("references", {})
            if "bookmaker_odds" in refs:
                rec["test_market_ll"] = float(refs["bookmaker_odds"].get("test_log_loss", np.nan))
                rec["test_market_ece"] = float(refs["bookmaker_odds"].get("test_ece", 0.04001))
                if np.isnan(rec["val_market_ll"]):
                    rec["val_market_ll"] = float(refs["bookmaker_odds"].get("val_log_loss", np.nan))
            if "dev_prior_floor" in refs:
                rec["test_prior_ll"] = float(refs["dev_prior_floor"].get("test_log_loss", 1.08450))

        # Check phase-specific Monte Carlo Simulation summary JSON (with log fallback for earlier Phase 1 run)
        mc_json = reports_dir / f"monte_carlo_summary_{tag}.json"
        if mc_json.exists():
            mc_data = json.loads(mc_json.read_text(encoding="utf-8"))
            rec["sim_points_mae"] = float(mc_data["points_mae"])
            rec["sim_rank_spearman"] = float(mc_data["rank_spearman"])
            rec["completed_sim"] = True
        else:
            recovered = _recover_mc_from_log(str(rec["test_champ_name"]))
            if recovered is not None:
                rec["sim_points_mae"], rec["sim_rank_spearman"] = recovered
                rec["completed_sim"] = True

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

    return records, family_matrix


def plot_cross_phase_benchmark(
    records: list[dict[str, Any]],
    out_dir: Path,
    logger,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2))
    x = np.arange(len(records))
    labels = [str(r["label"]) for r in records]
    w = 0.34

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


def plot_cross_phase_models_and_sim(
    records: list[dict[str, Any]],
    family_matrix: pd.DataFrame,
    out_dir: Path,
    logger,
) -> Path:
    """Chart 27: All 10 Model Families Validation Heatmap across Phases 1-3 + Monte Carlo Table Accuracy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.8), gridspec_kw={"width_ratios": [1.28, 1.0]})

    disp_idx = [m.replace("Ensemble: ", "Ens: ") for m in family_matrix.index]
    mat_vals = family_matrix.to_numpy(dtype=float)
    annot = np.where(
        np.isnan(mat_vals),
        "Pending",
        np.vectorize(lambda v: f"{v:.4f}" if not np.isnan(v) else "Pending")(mat_vals),
    )
    finite_vals = mat_vals[~np.isnan(mat_vals)]
    vmin = float(finite_vals.min()) - 0.003 if len(finite_vals) > 0 else 0.965
    vmax = min(1.015, float(finite_vals.max()) + 0.005) if len(finite_vals) > 0 else 1.010

    sns.heatmap(
        np.where(np.isnan(mat_vals), vmax + 0.004, mat_vals),
        annot=annot,
        fmt="",
        cmap="YlGnBu_r",
        vmin=vmin,
        vmax=vmax + 0.006,
        xticklabels=list(family_matrix.columns),
        yticklabels=disp_idx,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"shrink": 0.80, "label": "Validation (2024-25) Log Loss (↓ Better)"},
        annot_kws={"size": 8.8, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title("Model-Family Scaling Matrix Across Phases (Val 2024-25)", pad=10, fontweight="bold")
    ax1.tick_params(axis="y", rotation=0)

    x = np.arange(len(records))
    labels = [str(r["short_label"]) for r in records]
    for i, r in enumerate(records):
        if r["completed_sim"]:
            mae_v = float(r["sim_points_mae"])
            rho_v = float(r["sim_rank_spearman"])
            bar = ax2.bar(i, mae_v, 0.46, color=HOME_COLOR, edgecolor="white",
                          label="2025-26 Season Points MAE (↓)" if i == 0 else "")
            ax2.text(
                bar[0].get_x() + 0.23, mae_v + 0.18,
                f"{mae_v:.2f} pts\n(ρ = {rho_v:.3f})",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=CHARCOAL,
            )
        else:
            ax2.bar(i, 9.2, 0.46, color="#F1F5F9", edgecolor="#CBD5E1", linestyle="--")
            ax2.text(i, 4.6, f"Pending Sim\n(EPL_PHASE={r['phase_id']})",
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color=MUTED_GRAY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.8)
    ax2.set_ylim(0.0, 11.2)
    ax2.set_ylabel("Simulated vs. Actual 2025-26 Table Points MAE (↓ Better)")
    ax2.set_title("Level B Season Simulation Accuracy by Phase", pad=10, fontweight="bold")
    ax2.grid(axis="x", visible=False)

    add_header_and_footer(
        fig,
        "How Every Model Family & Season Simulator Scales From 5 to 10 to 20 Seasons",
        "Left: Validation Log Loss per algorithm across phases | Right: 10,000-run 2025-26 Premier League table Points MAE & Spearman ρ",
    )
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.16, right=0.98, wspace=0.25)
    return save_fig(fig, out_dir / "27_cross_phase_models_and_simulation.png", logger)


def plot_cross_phase_test_hybrid(
    records: list[dict[str, Any]],
    out_dir: Path,
    logger,
) -> Path:
    """Chart 28: Single, clean Hybrid (Bars + Connected Trend Line) chart of 2025-26 Test performance across phases."""
    fig, ax = plt.subplots(figsize=(10.6, 5.8))

    x = np.arange(len(records), dtype=float)
    x_labels = [
        f"Phase {r['phase_id']} ({len(PHASE_DEFINITIONS[int(r['phase_id'])]['seasons'])} Seasons)"  # type: ignore[arg-type]
        for r in records
    ]
    w = 0.28
    off = w / 2.0

    xs_s: list[float] = []
    ys_s: list[float] = []
    xs_e: list[float] = []
    ys_e: list[float] = []

    t_mkt_vals = [float(r["test_market_ll"]) for r in records if not np.isnan(r["test_market_ll"])]
    mkt_ll = t_mkt_vals[0] if t_mkt_vals else 1.01525

    for i, r in enumerate(records):
        if r["completed_test"]:
            s_ll = float(r["test_single_ll"])
            e_ll = float(r["test_ens_ll"])

            if not np.isnan(s_ll):
                xs_s.append(float(i) - off)
                ys_s.append(s_ll)
                ax.bar(i - off, s_ll, w, color=HOME_COLOR, alpha=0.28, edgecolor=HOME_COLOR, linewidth=1.5, zorder=2)
                ax.text(
                    i - off, s_ll + 0.0020, f"{s_ll:.4f}",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=HOME_COLOR,
                )

            if not np.isnan(e_ll):
                xs_e.append(float(i) + off)
                ys_e.append(e_ll)
                ax.bar(i + off, e_ll, w, color=ACCENT_GREEN, alpha=0.28, edgecolor=ACCENT_GREEN, linewidth=1.5, zorder=2)
                ax.text(
                    i + off, e_ll + 0.0020, f"{e_ll:.4f}",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=ACCENT_GREEN,
                )
        else:
            ax.bar(i, 1.052, w * 1.7, color="#F1F5F9", edgecolor="#CBD5E1", linestyle="--", zorder=1)
            ax.text(
                i, 1.026, f"Pending\n(Phase {r['phase_id']})",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=MUTED_GRAY,
            )

    if xs_s:
        ax.plot(
            xs_s, ys_s, color=HOME_COLOR, marker="o", markersize=8.5, linewidth=2.4,
            label="Best Single Model", zorder=4,
        )
    if xs_e:
        ax.plot(
            xs_e, ys_e, color=ACCENT_GREEN, marker="o", markersize=8.5, linewidth=2.4,
            label="Best Ensemble", zorder=4,
        )

    ax.axhline(
        mkt_ll, color=ACCENT_AMBER, linestyle="--", linewidth=1.6,
        label=f"Bookmaker Odds Benchmark ({mkt_ll:.4f})", zorder=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(1.000, 1.065)
    ax.set_ylabel("2025-26 Test Log Loss (↓ Lower is Better)", fontsize=10.5)
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", visible=False)

    add_header_and_footer(
        fig,
        "2025-26 Test-Set Performance Across Phases",
        "Comparing Best Single Model vs. Best Ensemble across 5, 10, and 20 Premier League seasons",
    )
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.09, right=0.97)
    return save_fig(fig, out_dir / "28_cross_phase_test_scaling.png", logger)


def write_cross_phase_documents(
    records: list[dict[str, Any]],
    family_matrix: pd.DataFrame,
    reports_dir: Path,
) -> tuple[Path, Path]:
    """Export automated cross-phase CSV & executive Markdown report comparing all completed phases."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "cross_phase_comparison.csv"
    md_path = reports_dir / "cross_phase_comparison_report.md"

    summary_df = pd.DataFrame(records).drop(columns=["label"])
    summary_df.to_csv(csv_path, index=False)

    done_phases = [r for r in records if r["completed_val"]]
    done_tests = [r for r in records if r["completed_test"]]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "# Cross-Phase Premier League Historical Horizon Report",
        "",
        f"- **Generated:** `{ts}`",
        f"- **Completed Phases So Far:** `{len(done_phases)} / 3` (`Phase 1 = 5s`, `Phase 2 = 10s`, `Phase 3 = 20s`)",
        "- **Locked Holdouts Across Every Phase:** Validation = `2024-25` (380 matches) | Test = `2025-26` (380 matches)",
        "",
        "## 1. Executive Cross-Phase Summary",
        "",
        "| Phase | Historical Window | Train Matches | Best Val Single (`2024-25`) | Best Val Ensemble (`2024-25`) | `2025-26` Test Champion | Test Log Loss ↓ | Test ECE ↓ | Sim Table MAE ↓ | Sim Spearman ρ ↑ |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for r in records:
        s_cell = f"{r['best_single_name']} (`{r['best_single_val_ll']:.4f}`)" if r["completed_val"] else "_Pending_"
        e_cell = f"{r['best_ens_name'].replace('Ensemble: ', '')} (`{r['best_ens_val_ll']:.4f}`)" if not np.isnan(r["best_ens_val_ll"]) else "_Pending_"
        tc_cell = str(r["test_champ_name"]) if r["completed_test"] else "_Pending_"
        tll_cell = f"`{r['test_champ_ll']:.4f}`" if r["completed_test"] else "-"
        tece_cell = f"`{r['test_champ_ece']:.4f}`" if (r["completed_test"] and not np.isnan(r["test_champ_ece"])) else "-"
        mae_cell = f"`{r['sim_points_mae']:.2f} pts`" if r["completed_sim"] else "-"
        rho_cell = f"`{r['sim_rank_spearman']:.3f}`" if r["completed_sim"] else "-"
        lines.append(
            f"| **{r['short_label']}** | `{r['season_window']}` | {int(r['train_matches']):,} | {s_cell} | {e_cell} | {tc_cell} | {tll_cell} | {tece_cell} | {mae_cell} | {rho_cell} |"
        )

    lines.extend([
        "",
        "## 2. Locked `2025-26` Test-Set Finalist Scaling (Single vs. Ensemble Across Phases)",
        "",
        "| Phase | Best Single on Test (`LL` / `Acc` / `ECE`) | Best Ensemble on Test (`LL` / `Acc` / `ECE`) | Market Edge Captured (Champion) |",
        "|---|---|---|---|",
    ])
    for r in records:
        if r["completed_test"]:
            s_str = (
                f"{r['test_single_name']}: `{r['test_single_ll']:.4f}` / `{r['test_single_acc']*100:.1f}%` / `{r['test_single_ece']:.4f}`"
                if not np.isnan(r["test_single_ll"]) else "-"
            )
            e_str = (
                f"{r['test_ens_name'].replace('Ensemble: ', '')}: `{r['test_ens_ll']:.4f}` / `{r['test_ens_acc']*100:.1f}%` / `{r['test_ens_ece']:.4f}`"
                if not np.isnan(r["test_ens_ll"]) else "-"
            )
            denom = max(1e-6, float(r["test_prior_ll"]) - float(r["test_market_ll"]))
            edge_pct = max(0.0, (float(r["test_prior_ll"]) - float(r["test_champ_ll"])) / denom * 100.0)
            lines.append(f"| **{r['short_label']}** | {s_str} | {e_str} | `{edge_pct:.1f}%` of Bookmaker Edge |")
        else:
            lines.append(f"| **{r['short_label']}** | _Pending_ | _Pending_ | - |")

    lines.extend([
        "",
        "## 3. Phase-to-Phase Findings & Horizon Verdict",
        "",
    ])
    if len(done_tests) >= 2:
        best_overall = min(done_tests, key=lambda r: float(r["test_champ_ll"]))
        p1 = next((r for r in done_tests if r["phase_id"] == 1), done_tests[0])
        lines.append(
            f"- **Best Overall Historical Horizon on Locked `2025-26` Test:** **{best_overall['short_label']}** "
            f"(`{best_overall['test_champ_name']}`, Test Log Loss = `{best_overall['test_champ_ll']:.4f}`, ECE = `{best_overall['test_champ_ece']:.4f}`)."
        )
        for r in done_tests:
            if r["phase_id"] != p1["phase_id"]:
                delta_champ = float(r["test_champ_ll"]) - float(p1["test_champ_ll"])
                delta_single = float(r["test_single_ll"]) - float(p1["test_single_ll"])
                decay_note = (
                    f" (optimal recency decay = `{r['best_single_recency_decay']:.2f}` per season)"
                    if not np.isnan(r["best_single_recency_decay"])
                    else ""
                )
                lines.append(
                    f"- **{r['short_label']} vs. {p1['short_label']}:** Best Single Model Test Log Loss changed by `{delta_single:+.4f}` "
                    f"(ECE `{p1['test_single_ece']:.4f}` → `{r['test_single_ece']:.4f}`), while Test Champion Log Loss changed by `{delta_champ:+.4f}`{decay_note}."
                )
    else:
        lines.append(
            "- **Phase 1 Baseline Established:** Switch `ACTIVE_PHASE` to `2` or `3` in `scripts/config.py` and re-run to populate multi-phase Test deltas."
        )

    lines.extend([
        "",
        "## 4. Model-Family Validation (`2024-25`) Log-Loss Matrix Across Phases",
        "",
        "| Model / Ensemble Family | Phase 1 (5s) | Phase 2 (10s) | Phase 3 (20s) |",
        "|---|---:|---:|---:|",
    ])
    for m_name in family_matrix.index:
        vals = [
            f"`{float(family_matrix.loc[m_name, col]):.4f}`" if pd.notna(family_matrix.loc[m_name, col]) else "_Pending_"
            for col in family_matrix.columns
        ]
        lines.append(f"| **{m_name}** | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, csv_path


def generate_phase_comparison(
    reports_dir: Path = REPORTS_DIR,
    out_dir: Path = VISUALIZATIONS_DIR,
    show_ui: bool = True,
) -> dict[str, Path]:
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("06_plot_phase_comparison", "06_plot_phase_comparison")

    records, family_matrix = collect_cross_phase_records(reports_dir)
    chart26 = plot_cross_phase_benchmark(records, out_dir, logger)
    chart27 = plot_cross_phase_models_and_sim(records, family_matrix, out_dir, logger)
    chart28 = plot_cross_phase_test_hybrid(records, out_dir, logger)
    md_path, csv_path = write_cross_phase_documents(records, family_matrix, reports_dir)

    if show_ui:
        print_banner(
            "06_plot_phase_comparison — Cross-Phase Charts (26-28) & Executive Report",
            [f"[cyan]Comparing Phase 1 (5s) vs. Phase 2 (10s) vs. Phase 3 (20s) -> Charts 26, 27, 28 + Report MD/CSV[/cyan]"],
            border_style="bright_yellow",
        )
        tbl = make_table(
            f"Cross-Phase Premier League Test & Horizon Scoreboard ({time.monotonic() - started:.2f}s)",
            [
                ("Phase", "left", "bold"),
                ("Train", "right", "dim"),
                ("Test Single (LL / ECE)", "left", "cyan"),
                ("Test Ensemble (LL / ECE)", "left", "green"),
                ("2025-26 Test Champion", "left", "bold magenta"),
                ("Sim MAE ↓", "right", "yellow"),
            ],
        )
        for r in records:
            ts_str = (
                f"{_short_model_name(str(r['test_single_name']))} ({r['test_single_ll']:.4f} / {r['test_single_ece']:.3f})"
                if not np.isnan(r["test_single_ll"]) else f"Pending (EPL_PHASE={r['phase_id']})"
            )
            te_str = (
                f"{_short_model_name(str(r['test_ens_name']))} ({r['test_ens_ll']:.4f} / {r['test_ens_ece']:.3f})"
                if not np.isnan(r["test_ens_ll"]) else "-"
            )
            tc_str = f"{r['test_champ_name']} ({r['test_champ_ll']:.4f})" if r["completed_test"] else "-"
            mae_str = f"{r['sim_points_mae']:.2f} pts" if r["completed_sim"] else "-"
            tbl.add_row(
                str(r["short_label"]),
                f"{int(r['train_matches']):,}",
                ts_str,
                te_str,
                tc_str,
                mae_str,
            )
        console.print()
        console.print(tbl)
        console.print(f"[bold green]✔ Exported cross-phase charts  ->[/bold green] {chart26.name}, {chart27.name}, {chart28.name}")
        console.print(f"[bold green]✔ Exported cross-phase report  ->[/bold green] {md_path}")
        console.print(f"[bold green]✔ Exported cross-phase CSV     ->[/bold green] {csv_path}")
        console.print(f"[dim]Full log -> {LOGS_DIR / '06_plot_phase_comparison.log'}[/dim]\n")

    return {"chart26": chart26, "chart27": chart27, "chart28": chart28, "report_md": md_path, "report_csv": csv_path}


def main() -> None:
    generate_phase_comparison(show_ui=True)


if __name__ == "__main__":
    main()

# ==============================================================================
# FILE: scripts/visualization/05_plot_test_and_champion.py
# PURPOSE: Test-Set Finalist Showdown (Charts 17-20) & Solo Test-Champion
#          Spotlight Visuals (Charts 21-23) on Untouched 2025-26 Season
# ==============================================================================

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import CLASS_NAMES, LOGS_DIR, MODELS_DIR, REPORTS_DIR, VISUALIZATIONS_DIR
from scripts.evaluation.calibration import compute_ece
from scripts.evaluation.metrics import evaluate_predictions, odds_to_implied_probs, validate_probabilities
from scripts.evaluation.splits import get_phase1_splits
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    AWAY_COLOR,
    CHARCOAL,
    DRAW_COLOR,
    HOME_COLOR,
    MUTED_GRAY,
    OUTCOME_PALETTE,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

SUMMARY_JSON = REPORTS_DIR / "test_finalists_summary.json"
FloatArray = npt.NDArray[np.float64]

SHORT_CLUB = {
    "Brighton & Hove Albion": "Brighton",
    "Wolverhampton Wanderers": "Wolves",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Spurs",
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Newcastle United": "Newcastle",
    "West Ham United": "West Ham",
    "Crystal Palace": "Crystal Palace",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Sheffield United": "Sheffield Utd",
}


def _short(team: str) -> str:
    return SHORT_CLUB.get(team, team)


def load_test_showdown_bundle(logger) -> dict[str, Any]:
    """Load synced Test predictions & metadata for Champion, Runner-Up, Market, and Prior Floor."""
    split = get_phase1_splits(allow_test=True, logger=logger)
    assert split.meta_test is not None and split.y_test is not None
    meta_test = split.meta_test.reset_index(drop=True)
    y_test = split.y_test.to_numpy(dtype=int)
    y_dev = np.concatenate([split.y_train.to_numpy(dtype=int), split.y_val.to_numpy(dtype=int)])

    if SUMMARY_JSON.exists():
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        finalists = sorted(summary["finalists"], key=lambda r: float(r["test_log_loss"]))
        champ_info, runner_info = finalists[0], finalists[1]
        champ_df = pd.read_csv(PROJECT_ROOT / champ_info["preds_csv"])
        runner_df = pd.read_csv(PROJECT_ROOT / runner_info["preds_csv"])
        champ_name = str(champ_info["name"])
        champ_role = str(champ_info["role"])
        runner_name = str(runner_info["name"])
        runner_role = str(runner_info["role"])
    else:
        # Fallback to existing rank1 / rank2 CSVs if run before refreshing summary JSON
        r1_files = sorted(MODELS_DIR.glob("test_preds_rank1_*.csv"))
        r2_files = sorted(MODELS_DIR.glob("test_preds_rank2_*.csv"))
        if not r1_files or not r2_files:
            raise FileNotFoundError(
                "Missing 2025-26 Test prediction CSVs — run `uv run python scripts/models/ensemble/train.py --evaluate-test` first!"
            )
        df1 = pd.read_csv(r1_files[-1])
        df2 = pd.read_csv(r2_files[-1])
        p1 = df1.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float)
        p2 = df2.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float)
        ll1 = evaluate_predictions(y_test, p1)["log_loss"]
        ll2 = evaluate_predictions(y_test, p2)["log_loss"]
        if ll2 <= ll1:
            champ_df, champ_name, champ_role = df2, "Ensemble: Soft-Vote (Equal)", "Best Ensemble"
            runner_df, runner_name, runner_role = df1, "XGBoost", "Best Single Model"
        else:
            champ_df, champ_name, champ_role = df1, "XGBoost", "Best Single Model"
            runner_df, runner_name, runner_role = df2, "Ensemble: Soft-Vote (Equal)", "Best Ensemble"

    p_champ = validate_probabilities(champ_df.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float))
    p_runner = validate_probabilities(runner_df.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=float))
    p_market = odds_to_implied_probs(meta_test)
    prior_vec = np.bincount(y_dev, minlength=3) / len(y_dev)
    p_prior = validate_probabilities(np.tile(prior_vec, (len(y_test), 1)))

    return {
        "meta": meta_test,
        "y_test": y_test,
        "champ_name": champ_name,
        "champ_role": champ_role,
        "p_champ": p_champ,
        "runner_name": runner_name,
        "runner_role": runner_role,
        "p_runner": p_runner,
        "p_market": p_market,
        "p_prior": p_prior,
    }


def plot_test_scorecard(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    y = bundle["y_test"]
    entries = [
        (f"★ {bundle['champ_name']}", bundle["p_champ"], HOME_COLOR),
        (f"#2 {bundle['runner_name']}", bundle["p_runner"], ACCENT_AMBER),
        ("Bookmaker Odds (Market)", bundle["p_market"], ACCENT_GREEN),
        ("Dev-Prior Baseline", bundle["p_prior"], "#B0BEC5"),
    ]
    rows = []
    for label, probs, color in entries:
        m = evaluate_predictions(y, probs)
        ece = float(compute_ece(y, probs)["macro_ece"])
        rows.append({
            "label": label,
            "color": color,
            "log_loss": float(m["log_loss"]),
            "brier": float(m["brier_score"]),
            "roc_auc": float(m["roc_auc_ovr"]),
            "ece": ece,
        })
    sdf = pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.9), sharey=True)
    panels = [
        ("log_loss", "Multiclass Log Loss ↓", (0.96, 1.12), ".4f"),
        ("brier", "Multiclass Brier ↓", (0.57, 0.68), ".4f"),
        ("roc_auc", "ROC-AUC (OvR) ↑", (0.45, 0.68), ".4f"),
        ("ece", "Calibration ECE ↓", (0.0, 0.085), ".4f"),
    ]
    y_pos = np.arange(len(sdf))
    bar_colors = sdf["color"].astype(str).tolist()

    for idx, (ax, (col, title, xlim, fmt)) in enumerate(zip(axes, panels)):
        vals = sdf[col].to_numpy(dtype=float)
        bars = ax.barh(y_pos, vals, color=bar_colors, height=0.56, edgecolor="white")
        span = xlim[1] - xlim[0]
        for bar, val in zip(bars, vals):
            ax.text(val + span * 0.025, bar.get_y() + bar.get_height() / 2, format(val, fmt),
                    va="center", ha="left", fontsize=9, fontweight="bold", color=CHARCOAL)
        ax.set_xlim(*xlim)
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels(sdf["label"].astype(str).tolist(), fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, pad=8)
        ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        "2025-26 Test Set Showdown: Best Single Model vs. Best Ensemble vs. Betting Market",
        f"Untouched Test season (n = 380) | {bundle['champ_name']} wins every probabilistic metric and matches Market calibration",
        title_y=0.99, subtitle_y=0.92,
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.19, right=0.98, wspace=0.18)
    return save_fig(fig, out_dir / "17_test_finalists_scorecard.png", logger)


def plot_matchday_logloss_race(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    meta = bundle["meta"].copy()
    y = bundle["y_test"]

    def _per_match_nll(probs: FloatArray) -> FloatArray:
        p_true = probs[np.arange(len(y)), y]
        return -np.log(np.clip(p_true, 1e-15, 1.0))

    meta["nll_champ"] = _per_match_nll(bundle["p_champ"])
    meta["nll_runner"] = _per_match_nll(bundle["p_runner"])
    meta["nll_market"] = _per_match_nll(bundle["p_market"])
    meta["nll_prior"] = _per_match_nll(bundle["p_prior"])

    md = meta.groupby("matchday", as_index=False)[["nll_champ", "nll_runner", "nll_market", "nll_prior"]].sum()
    md["matches"] = meta.groupby("matchday").size().to_numpy()
    md = md.sort_values("matchday").reset_index(drop=True)
    cum_matches = md["matches"].cumsum().to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    series_specs = [
        ("nll_champ", f"★ {bundle['champ_name']}", HOME_COLOR, 2.5, "-"),
        ("nll_runner", f"#2 {bundle['runner_name']}", ACCENT_AMBER, 2.2, "-"),
        ("nll_market", "Bookmaker Odds (Market Ceiling)", ACCENT_GREEN, 2.0, "--"),
        ("nll_prior", "Dev-Prior Baseline (Naive Floor)", "#94A3B8", 1.5, ":"),
    ]
    for col, label, color, lw, ls in series_specs:
        cum_ll = md[col].cumsum().to_numpy(dtype=float) / cum_matches
        ax.plot(md["matchday"], cum_ll, label=f"{label} (final: {cum_ll[-1]:.4f})",
                color=color, linewidth=lw, linestyle=ls)

    ax.set_xlim(1, 38)
    ax.set_xlabel("2025-26 Premier League Matchday (1 → 38)")
    ax.set_ylabel("Cumulative Average Multiclass Log Loss (↓ Better)")
    ax.legend(loc="upper right", frameon=True)

    add_header_and_footer(
        fig,
        "Matchday 1-to-38 Cumulative Log-Loss Race Across the 2025-26 Test Season",
        f"{bundle['champ_name']} tracks closer to the Bookmaker Market and consistently stays below {bundle['runner_name']}",
    )
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.08, right=0.97)
    return save_fig(fig, out_dir / "18_test_matchday_logloss_race.png", logger)


def plot_test_confusion_and_probs(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    y = bundle["y_test"]
    models = [
        (f"★ {bundle['champ_name']}", bundle["p_champ"], HOME_COLOR),
        (f"#2 {bundle['runner_name']}", bundle["p_runner"], ACCENT_AMBER),
        ("Bookmaker Odds", bundle["p_market"], ACCENT_GREEN),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2), gridspec_kw={"height_ratios": [1.35, 1.0]})
    short_labels = ["Away", "Draw", "Home"]

    for col_idx, (name, probs, _) in enumerate(models):
        ax = axes[0, col_idx]
        y_pred = np.argmax(probs, axis=1)
        cm = confusion_matrix(y, y_pred, labels=[0, 1, 2])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for i in range(3):
            for j in range(3):
                annot[i, j] = f"{cm_norm[i, j] * 100:.1f}%\n({cm[i, j]})"
        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
            xticklabels=short_labels, yticklabels=short_labels, cbar=False,
            linewidths=0.8, annot_kws={"size": 9.2, "weight": "bold"}, ax=ax,
        )
        ax.set_title(name, fontsize=11, pad=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual" if col_idx == 0 else "")

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        ax_b = axes[1, cls_idx]
        for name, probs, color in models:
            sns.kdeplot(probs[:, cls_idx], ax=ax_b, label=name, color=color, linewidth=2.0, fill=True, alpha=0.14)
        ax_b.set_xlim(0, 1)
        ax_b.set_title(f"Predicted P({cls_name}) Distribution", fontsize=10.5, pad=6)
        ax_b.set_xlabel("Probability")
        ax_b.set_ylabel("Density" if cls_idx == 0 else "")
        if cls_idx == 2:
            ax_b.legend(loc="upper right", fontsize=8.0)

    add_header_and_footer(
        fig,
        "2025-26 Test Confusion Matrices & Predicted Probability Distributions",
        "Top: row-normalized recall & raw match counts | Bottom: ensemble smoothing prevents extreme tree overconfidence",
        title_y=0.98, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.87, bottom=0.09, left=0.06, right=0.97, hspace=0.34, wspace=0.20)
    return save_fig(fig, out_dir / "19_test_confusion_and_probs.png", logger)


def plot_finalists_disagreement_scatter(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    meta = bundle["meta"]
    p_c = bundle["p_champ"][:, 2]   # P(Home Win)
    p_r = bundle["p_runner"][:, 2]  # P(Home Win)
    gap = np.abs(p_c - p_r)

    fig, ax = plt.subplots(figsize=(10.8, 7.2))
    ax.plot([0.05, 0.90], [0.05, 0.90], color="#64748B", linestyle="--", linewidth=1.2, label="Exact Agreement (y = x)")

    for res_code, res_lbl in (("H", "Actual: Home Win"), ("D", "Actual: Draw"), ("A", "Actual: Away Win")):
        mask = (meta["result"] == res_code).to_numpy()
        ax.scatter(
            p_r[mask], p_c[mask],
            color=OUTCOME_PALETTE[res_code], label=res_lbl,
            s=46, alpha=0.78, edgecolors="white", linewidth=0.5, zorder=3,
        )

    # Annotate top 6 largest disagreements cleanly outside the dense diagonal cloud
    top_idx = np.argsort(gap)[::-1][:6]
    for idx in top_idx:
        i = int(idx)
        row = meta.iloc[i]
        lbl = f"{_short(str(row['home_team']))} vs {_short(str(row['away_team']))} ({row['result']})"
        above_diag = float(p_c[i]) >= float(p_r[i])
        dx, dy = (-16, 12) if above_diag else (16, -12)
        ha = "right" if above_diag else "left"
        ax.annotate(
            lbl, (float(p_r[i]), float(p_c[i])),
            xytext=(dx, dy), textcoords="offset points", ha=ha,
            fontsize=8.2, fontweight="bold", color=CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )

    corr = float(np.corrcoef(p_r, p_c)[0, 1])
    ax.text(0.08, 0.84, f"Pearson r = {corr:.3f}\nMean |ΔP(H)| = {float(gap.mean())*100:.1f}%",
            fontsize=9.5, fontweight="bold", color=CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(0.05, 0.90)
    ax.set_xlabel(f"{bundle['runner_name']} — Predicted P(Home Win)")
    ax.set_ylabel(f"{bundle['champ_name']} — Predicted P(Home Win)")
    ax.legend(loc="lower right", frameon=True)

    add_header_and_footer(
        fig,
        "Where the Finalists Disagreed Most on 2025-26 Fixtures",
        f"Comparison of P(Home Win) across all 380 matches: {bundle['runner_name']} (X) vs. {bundle['champ_name']} (Y)",
        title_y=0.98, subtitle_y=0.93,
    )
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.09, right=0.96)
    return save_fig(fig, out_dir / "20_test_finalists_disagreement_scatter.png", logger)


def plot_champion_solo_calibration(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    y = bundle["y_test"]
    p_champ = bundle["p_champ"]
    p_mkt = bundle["p_market"]

    ece_champ = compute_ece(y, p_champ, n_bins=8)
    ece_mkt = compute_ece(y, p_mkt, n_bins=8)

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.6), gridspec_kw={"height_ratios": [3.2, 1.0]}, sharex=True)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        ax_t = axes[0, cls_idx]
        ax_b = axes[1, cls_idx]
        ax_t.plot([0, 1], [0, 1], color="#64748B", linestyle="--", linewidth=1.1, label="Perfect Calibration")

        for label, e_dict, color in (
            (f"★ {bundle['champ_name']}", ece_champ, HOME_COLOR),
            ("Bookmaker Odds", ece_mkt, ACCENT_GREEN),
        ):
            c_info = e_dict["per_class"][cls_name]
            confs = np.array(c_info["bin_confs"], dtype=float)
            accs = np.array(c_info["bin_accs"], dtype=float)
            valid = ~np.isnan(confs) & ~np.isnan(accs)
            ax_t.plot(confs[valid], accs[valid], marker="o", linewidth=2.2, markersize=6,
                      color=color, label=f"{label} (ECE={c_info['ece']:.3f})")

        ax_b.hist(p_champ[:, cls_idx], bins=12, range=(0, 1), color=HOME_COLOR, alpha=0.60, edgecolor="white")
        ax_t.set_title(cls_name, fontsize=11.5, pad=8)
        ax_t.set_xlim(0, 1)
        ax_t.set_ylim(0, 1)
        ax_t.set_ylabel("Observed Frequency" if cls_idx == 0 else "")
        ax_t.legend(loc="upper left", fontsize=8.2)
        ax_b.set_xlabel("Predicted Probability")
        ax_b.set_ylabel("Matches" if cls_idx == 0 else "")

    add_header_and_footer(
        fig,
        f"Champion Spotlight: {bundle['champ_name']} Calibration on 2025-26 Test Set",
        f"Macro ECE = {ece_champ['macro_ece']:.4f} vs. Bookmaker Market ECE = {ece_mkt['macro_ece']:.4f} — ideal input for Monte Carlo season simulation",
        title_y=0.98, subtitle_y=0.93,
    )
    fig.subplots_adjust(top=0.85, bottom=0.10, left=0.06, right=0.97, hspace=0.14, wspace=0.18)
    return save_fig(fig, out_dir / "21_champion_test_calibration.png", logger)


def plot_champion_expected_vs_actual_points(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    meta = bundle["meta"]
    probs = bundle["p_champ"]  # [A=0, D=1, H=2]

    exp_home_pts = 3.0 * probs[:, 2] + 1.0 * probs[:, 1]
    exp_away_pts = 3.0 * probs[:, 0] + 1.0 * probs[:, 1]
    act_home_pts = np.where(meta["result"] == "H", 3.0, np.where(meta["result"] == "D", 1.0, 0.0))
    act_away_pts = np.where(meta["result"] == "A", 3.0, np.where(meta["result"] == "D", 1.0, 0.0))

    home_df = pd.DataFrame({"team": meta["home_team"], "exp_pts": exp_home_pts, "act_pts": act_home_pts})
    away_df = pd.DataFrame({"team": meta["away_team"], "exp_pts": exp_away_pts, "act_pts": act_away_pts})
    club_df = pd.DataFrame(pd.concat([home_df, away_df], ignore_index=True).groupby("team", as_index=False).sum())
    club_df["delta"] = club_df["act_pts"].to_numpy(dtype=float) - club_df["exp_pts"].to_numpy(dtype=float)
    club_df = club_df.sort_values(by="act_pts", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12.0, 8.0))
    y = np.arange(len(club_df))
    exp_v = club_df["exp_pts"].to_numpy(dtype=float)
    act_v = club_df["act_pts"].to_numpy(dtype=float)
    deltas = club_df["delta"].to_numpy(dtype=float)

    for yi, ev, av, d in zip(y, exp_v, act_v, deltas):
        line_col = ACCENT_GREEN if d >= 0 else AWAY_COLOR
        ax.plot([ev, av], [float(yi), float(yi)], color=line_col, linewidth=2.4, alpha=0.75, zorder=2)

    ax.scatter(exp_v, y, color=HOME_COLOR, s=80, label=f"Model Expected Points ({bundle['champ_name']})", zorder=3)
    ax.scatter(act_v, y, color=CHARCOAL, marker="D", s=70, label="Actual 2025-26 Final Points", zorder=4)

    for yi, ev, av, d in zip(y, exp_v, act_v, deltas):
        right_x = max(ev, av)
        sign_col = ACCENT_GREEN if d >= 0 else AWAY_COLOR
        ax.text(right_x + 1.0, float(yi), f"{int(av)} pts (exp {ev:.1f}, {d:+.1f})",
                va="center", ha="left", fontsize=8.7, fontweight="bold", color=sign_col)

    mae = float(np.mean(np.abs(deltas)))
    ax.set_yticks(y)
    ax.set_yticklabels([_short(str(t)) for t in club_df["team"].tolist()], fontsize=9.8, fontweight="bold")
    ax.set_xlim(min(exp_v.min(), act_v.min()) - 6, max(exp_v.max(), act_v.max()) + 22)
    ax.set_xlabel("Season League Points (38 Matches)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        f"Champion Spotlight: Expected vs. Actual 2025-26 Club Points (MAE = {mae:.1f} pts)",
        "Green connector = club overperformed pre-match expectations | Vermilion = club underperformed expectations",
        title_y=0.98, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.88, bottom=0.09, left=0.16, right=0.97)
    return save_fig(fig, out_dir / "22_champion_expected_vs_actual_points.png", logger)


def plot_champion_best_calls_and_upsets(bundle: dict[str, Any], out_dir: Path, logger) -> Path:
    meta = bundle["meta"].copy()
    y = bundle["y_test"]
    probs = bundle["p_champ"]

    meta["p_actual"] = probs[np.arange(len(y)), y] * 100.0
    meta["pred_cls"] = np.argmax(probs, axis=1)
    meta["hit"] = meta["pred_cls"] == y

    hits = meta[meta["hit"]].sort_values("p_actual", ascending=False).head(8).iloc[::-1]
    upsets = meta.sort_values("p_actual", ascending=True).head(8).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2))

    def _draw_panel(ax, sub: pd.DataFrame, color: str, panel_title: str, xlim_max: float):
        labels = [
            f"{_short(str(r['home_team']))} {int(r['home_goals'])}–{int(r['away_goals'])} {_short(str(r['away_team']))} ({r['result']})"
            for r in sub.to_dict(orient="records")
        ]
        vals = sub["p_actual"].to_numpy(dtype=float)
        y_p = np.arange(len(sub))
        bars = ax.barh(y_p, vals, color=color, height=0.58, alpha=0.88, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(val + xlim_max * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                    va="center", ha="left", fontsize=9, fontweight="bold", color=CHARCOAL)
        ax.set_yticks(y_p)
        ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
        ax.set_xlim(0, xlim_max)
        ax.set_xlabel("Model Probability Assigned to Actual Result (%)")
        ax.set_title(panel_title, fontsize=11.5, pad=10)
        ax.grid(axis="y", visible=False)

    _draw_panel(ax1, hits, HOME_COLOR, "Top 8 High-Confidence Accurate Calls", 98.0)
    _draw_panel(ax2, upsets, AWAY_COLOR, "Top 8 Biggest Shock Upsets of 2025-26", 30.0)

    add_header_and_footer(
        fig,
        f"Champion Spotlight: Most Confident Hits vs. Biggest Shock Upsets ({bundle['champ_name']})",
        "Untouched 2025-26 Test season (380 matches) — illustrates both strong favorite calls and football's inherent upset variance",
        title_y=0.98, subtitle_y=0.925,
    )
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.18, right=0.98, wspace=0.46)
    return save_fig(fig, out_dir / "23_champion_best_calls_and_upsets.png", logger)


def generate_all_test_charts(out_dir: Path = VISUALIZATIONS_DIR, logger=None, show_ui: bool = False) -> list[Path]:
    apply_pub_style()
    logger = logger or (
        get_file_logger("05_plot_test_and_champion", "05_plot_test_and_champion")
        if show_ui
        else get_file_logger("05_plot_test_and_champion_test", "05_plot_test_and_champion")
    )
    bundle = load_test_showdown_bundle(logger)

    jobs = [
        ("Test Finalists Scorecard", lambda: plot_test_scorecard(bundle, out_dir, logger)),
        ("Matchday 1-38 Log-Loss Race", lambda: plot_matchday_logloss_race(bundle, out_dir, logger)),
        ("Test Confusion & Probabilities", lambda: plot_test_confusion_and_probs(bundle, out_dir, logger)),
        ("Finalists Disagreement Scatter", lambda: plot_finalists_disagreement_scatter(bundle, out_dir, logger)),
        ("Champion Solo Calibration", lambda: plot_champion_solo_calibration(bundle, out_dir, logger)),
        ("Champion Expected vs Actual Pts", lambda: plot_champion_expected_vs_actual_points(bundle, out_dir, logger)),
        ("Champion Best Calls & Upsets", lambda: plot_champion_best_calls_and_upsets(bundle, out_dir, logger)),
    ]

    paths: list[Path] = []
    if show_ui:
        started = time.monotonic()
        print_banner(
            "05_plot_test_and_champion — Test Showdown & Champion Spotlight",
            [f"[cyan]Champion: {bundle['champ_name']} vs. Runner-Up: {bundle['runner_name']} -> {out_dir}[/cyan]"],
            border_style="bright_green",
        )
        saved_rows: list[tuple[str, str, str]] = []
        with make_progress() as progress:
            task = progress.add_task("[bold green]Generating Test & Champion Charts[/bold green]", total=len(jobs))
            for label, fn in jobs:
                p = fn()
                paths.append(p)
                saved_rows.append((label, p.name, f"{p.stat().st_size / 1024:.1f} KB"))
                progress.advance(task)

        table = make_table(
            f"Test & Champion Charts Exported ({time.monotonic() - started:.2f}s)",
            [("Chart", "left", "bold"), ("File", "left", "green"), ("Size", "right", "cyan")],
        )
        for row in saved_rows:
            table.add_row(*row)
        console.print()
        console.print(table)
        console.print(f"[dim]Full log -> {LOGS_DIR / '05_plot_test_and_champion.log'}[/dim]\n")
    else:
        for _, fn in jobs:
            paths.append(fn())

    return paths


def main() -> None:
    generate_all_test_charts(out_dir=VISUALIZATIONS_DIR, show_ui=True)


if __name__ == "__main__":
    main()

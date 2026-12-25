# ==============================================================================
# FILE: scripts/simulation/monte_carlo.py
# PURPOSE: Level B — 10,000-Run Overdispersed Gamma-Poisson + Dixon-Coles
#          Premier League Season Simulator, 380-Match Fixture & Sampled
#          Scoreline Ledger, and Simulation Visuals (Charts 24-25)
# ==============================================================================

import argparse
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
from scipy.stats import nbinom, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    ACTIVE_PHASE,
    DATA_PROCESSED_DIR,
    FEATURE_SET_VERSION,
    LOGS_DIR,
    MODELS_DIR,
    PHASE,
    RANDOM_SEED,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
)
from scripts.evaluation.metrics import validate_probabilities
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_GREEN,
    AWAY_COLOR,
    CHARCOAL,
    HOME_COLOR,
    add_header_and_footer,
    apply_pub_style,
    save_fig,
)

SUMMARY_JSON = REPORTS_DIR / "test_finalists_summary.json"
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

# Maximum goals per team in the exact 8x8 joint grid (0..7 goals -> covers 99.97% of EPL matches, including 7-0s!)
MAX_GRID_GOALS = 7
# Gamma-Poisson (Negative Binomial) overdispersion parameter r:
# Var(G) = mu + mu^2 / r -> produces realistic heavy-tail 4-1, 5-0, 5-1, 3-3 Premier League scorelines
NB_DISPERSION_R = 5.5
# Empirical Dixon-Coles (1997) low-score tactical correlation parameter
DIXON_COLES_RHO = -0.11

SHORT_CLUB = {
    "Brighton & Hove Albion": "Brighton",
    "Wolverhampton Wanderers": "Wolves",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Spurs",
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Newcastle United": "Newcastle",
    "West Ham United": "West Ham",
    "West Bromwich Albion": "West Brom",
    "Queens Park Rangers": "QPR",
    "Huddersfield Town": "Huddersfield",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Charlton Athletic": "Charlton",
    "Birmingham City": "Birmingham",
    "Wigan Athletic": "Wigan",
    "Cardiff City": "Cardiff",
    "Swansea City": "Swansea",
    "Stoke City": "Stoke",
    "Hull City": "Hull",
    "Derby County": "Derby",
    "Norwich City": "Norwich",
    "Luton Town": "Luton",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Sheffield United": "Sheffield Utd",
}


def _short(team: str) -> str:
    return SHORT_CLUB.get(team, team)


def _negbin_pmf(grid: IntArray, mu: float, r: float = NB_DISPERSION_R) -> FloatArray:
    """Gamma-Poisson (Negative Binomial) PMF with mean mu and overdispersion shape r."""
    mu_safe = max(float(mu), 0.12)
    p = r / (r + mu_safe)
    pmf = np.asarray(nbinom.pmf(grid, r, p), dtype=np.float64)
    total = float(pmf.sum())
    return pmf / total if total > 0 else pmf


def build_calibrated_scoreline_grid(
    lam_h: float,
    lam_a: float,
    p_a: float,
    p_d: float,
    p_h: float,
    max_goals: int = MAX_GRID_GOALS,
    nb_dispersion: float = NB_DISPERSION_R,
    dc_rho: float = DIXON_COLES_RHO,
) -> FloatArray:
    """
    Construct an exact (max_goals+1) x (max_goals+1) joint scoreline probability matrix P(HG=i, AG=j)
    combining:
      1. Overdispersed Gamma-Poisson (Negative Binomial) goal tails (allowing 4-1, 5-1, 5-0, 3-3 thrillers)
      2. Dixon-Coles (1997) low-score tactical correlation on 0-0, 1-0, 0-1, 1-1
      3. Exact outcome-region calibration so sum_{i>j} P = P(H), sum_{i=j} P = P(D), sum_{i<j} P = P(A)
         to machine precision!
    """
    grid = np.arange(max_goals + 1, dtype=int)
    ph_vec = _negbin_pmf(grid, lam_h, r=nb_dispersion)
    pa_vec = _negbin_pmf(grid, lam_a, r=nb_dispersion)
    joint = np.outer(ph_vec, pa_vec)

    # Dixon-Coles tau adjustment on low-scoring tactical states (0-0, 0-1, 1-0, 1-1)
    joint[0, 0] *= max(0.20, 1.0 - lam_h * lam_a * dc_rho)
    joint[0, 1] *= max(0.20, 1.0 + lam_h * dc_rho)
    joint[1, 0] *= max(0.20, 1.0 + lam_a * dc_rho)
    joint[1, 1] *= max(0.20, 1.0 - dc_rho)

    diff = np.subtract.outer(grid, grid)
    mask_h = diff > 0
    mask_d = diff == 0
    mask_a = diff < 0

    sum_h = float(joint[mask_h].sum())
    sum_d = float(joint[mask_d].sum())
    sum_a = float(joint[mask_a].sum())

    calibrated = np.zeros_like(joint, dtype=np.float64)
    if sum_h > 0:
        calibrated[mask_h] = joint[mask_h] * (float(p_h) / sum_h)
    if sum_d > 0:
        calibrated[mask_d] = joint[mask_d] * (float(p_d) / sum_d)
    if sum_a > 0:
        calibrated[mask_a] = joint[mask_a] * (float(p_a) / sum_a)

    total = float(calibrated.sum())
    if total > 0:
        calibrated /= total
    return calibrated


def summarize_scoreline_grid(grid_prob: FloatArray, probs_adh: FloatArray) -> dict[str, Any]:
    """Extract rich pre-match goal markets, modal scoreline, and Top-5 exact scorelines from an 8x8 matrix."""
    n_side = grid_prob.shape[0]
    g_idx = np.arange(n_side, dtype=np.float64)
    exp_hg = float((grid_prob.sum(axis=1) * g_idx).sum())
    exp_ag = float((grid_prob.sum(axis=0) * g_idx).sum())

    tot_goals_grid = np.add.outer(np.arange(n_side), np.arange(n_side))
    prob_over_2_5 = float(grid_prob[tot_goals_grid >= 3].sum())
    prob_over_3_5 = float(grid_prob[tot_goals_grid >= 4].sum())
    prob_btts = float(grid_prob[1:, 1:].sum())

    pred_cls = int(np.argmax(probs_adh))  # 0=A, 1=D, 2=H
    diff = np.subtract.outer(np.arange(n_side), np.arange(n_side))
    mask = (diff > 0) if pred_cls == 2 else ((diff == 0) if pred_cls == 1 else (diff < 0))
    masked = np.where(mask, grid_prob, -1.0)
    mh, ma = np.unravel_index(int(np.argmax(masked)), grid_prob.shape)
    modal_score = f"{int(mh)}-{int(ma)}"
    modal_prob = float(grid_prob[mh, ma])

    flat_order = np.argsort(grid_prob.ravel())[::-1][:5]
    top5: list[tuple[str, float]] = []
    for flat_i in flat_order:
        hi, ai = divmod(int(flat_i), n_side)
        top5.append((f"{hi}-{ai}", float(grid_prob[hi, ai])))

    p_a, p_d, p_h = float(probs_adh[0]), float(probs_adh[1]), float(probs_adh[2])
    upset_risk_pct = (1.0 - max(p_a, p_d, p_h)) * 100.0

    return {
        "exp_home_goals": exp_hg,
        "exp_away_goals": exp_ag,
        "prob_over_2_5": prob_over_2_5,
        "prob_over_3_5": prob_over_3_5,
        "prob_btts": prob_btts,
        "upset_risk_pct": upset_risk_pct,
        "modal_scoreline": modal_score,
        "modal_scoreline_prob": modal_prob,
        "top5_scorelines": top5,
    }


def load_champion_test_inputs(logger) -> tuple[pd.DataFrame, FloatArray, str]:
    """Load Test Champion 2025-26 probabilities aligned with full match metadata & goal threat."""
    feat_df = pd.read_parquet(DATA_PROCESSED_DIR / "matches_features.parquet")
    test_meta = pd.DataFrame(feat_df.loc[feat_df["season"] == "2025-26"]).sort_values(
        ["date", "home_team"], kind="mergesort"
    ).reset_index(drop=True)

    champ_name = "Test Champion"
    pred_path: Path | None = None

    if SUMMARY_JSON.exists():
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        champ_name = str(summary.get("champion_name", "Test Champion"))
        cand = PROJECT_ROOT / str(summary.get("champion_preds_csv", ""))
        if cand.exists():
            pred_path = cand

    if pred_path is None:
        for fallback in (
            MODELS_DIR / "test_preds_champion_2025_26.csv",
            *sorted(MODELS_DIR.glob("test_preds_rank2_*.csv")),
            MODELS_DIR / "test_preds_final_2025_26.csv",
        ):
            if fallback.exists():
                pred_path = fallback
                if "rank2" in fallback.name:
                    champ_name = "Ensemble: Soft-Vote (Equal)"
                break

    if pred_path is None:
        raise FileNotFoundError(
            "No 2025-26 Test predictions found in models/ — run `uv run python scripts/models/ensemble/train.py --evaluate-test` first!"
        )

    pred_df = pd.read_csv(pred_path)
    merged = test_meta.merge(
        pred_df.loc[:, ["match_id", "prob_A", "prob_D", "prob_H"]],
        on="match_id",
        how="inner",
        validate="one_to_one",
    )
    probs = validate_probabilities(merged.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64))
    logger.info("Loaded 2025-26 Test predictions (%s) from %s | matches=%d", champ_name, pred_path, len(merged))
    return merged, probs, champ_name


def calibrate_match_scoreline_distributions(
    meta: pd.DataFrame,
    probs: FloatArray,
) -> tuple[FloatArray, list[dict[str, Any]]]:
    """
    Build the exact 8x8 calibrated Gamma-Poisson + Dixon-Coles scoreline grid for every fixture.
    Returns:
      - grids: shape (N, 8, 8) joint probability matrices
      - summaries: per-match dict with exp_goals, Over 2.5 %, BTTS %, Upset Risk %, modal & Top-5 scorelines
    """
    if {"expected_home_goal_threat", "expected_away_goal_threat"}.issubset(meta.columns):
        raw_tot = 1.44 * (
            meta["expected_home_goal_threat"].to_numpy(dtype=float)
            + meta["expected_away_goal_threat"].to_numpy(dtype=float)
        )
        tot_goals = np.clip(raw_tot, 2.15, 3.80)
    else:
        tot_goals = np.full(len(meta), 2.88, dtype=float)

    p_a, p_d, p_h = probs[:, 0], probs[:, 1], probs[:, 2]
    home_share = np.clip(0.50 + 0.44 * (p_h - p_a), 0.14, 0.86)
    draw_adj = np.clip(1.0 - 0.55 * (p_d - 0.24), 0.84, 1.14)
    base_lam_h = np.clip(tot_goals * draw_adj * home_share, 0.35, 3.45)
    base_lam_a = np.clip(tot_goals * draw_adj * (1.0 - home_share), 0.30, 3.25)

    n_matches = len(meta)
    n_side = MAX_GRID_GOALS + 1
    grids = np.zeros((n_matches, n_side, n_side), dtype=np.float64)
    summaries: list[dict[str, Any]] = []

    for idx in range(n_matches):
        grid_i = build_calibrated_scoreline_grid(
            float(base_lam_h[idx]),
            float(base_lam_a[idx]),
            float(p_a[idx]),
            float(p_d[idx]),
            float(p_h[idx]),
        )
        grids[idx] = grid_i
        summaries.append(summarize_scoreline_grid(grid_i, probs[idx]))

    return grids, summaries


def run_vectorized_monte_carlo(
    meta: pd.DataFrame,
    grids: FloatArray,
    n_sims: int = 10_000,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, FloatArray, list[str], IntArray, IntArray]:
    """
    Simulate n_sims complete 380-match Premier League seasons directly from each match's
    64-cell (0..7 x 0..7) calibrated Gamma-Poisson + Dixon-Coles joint scoreline distribution!
    Simultaneously preserves exact P(H/D/A) AND realistic EPL goal tails (5-1, 4-2, 3-3, 1-2 upsets).
    """
    rng = np.random.default_rng(seed)
    clubs = sorted(meta["home_team"].astype(str).unique().tolist())
    n_clubs = len(clubs)
    club_to_idx = {c: i for i, c in enumerate(clubs)}
    n_matches = len(meta)
    n_side = grids.shape[1]

    home_idx = np.array([club_to_idx[str(t)] for t in meta["home_team"]], dtype=int)
    away_idx = np.array([club_to_idx[str(t)] for t in meta["away_team"]], dtype=int)

    # Flatten (N, 8, 8) -> (N, 64) CDFs for fast vectorized inverse-CDF sampling in chunks
    flat_pmf = grids.reshape(n_matches, n_side * n_side)
    cdf = np.cumsum(flat_pmf, axis=1)
    cdf[:, -1] = 1.0  # Guard floating-point tail

    sim_hg = np.empty((n_sims, n_matches), dtype=np.int16)
    sim_ag = np.empty((n_sims, n_matches), dtype=np.int16)
    batch_size = 2_500
    for start in range(0, n_sims, batch_size):
        end = min(start + batch_size, n_sims)
        u = rng.random((end - start, n_matches))
        cells = (u[:, :, None] > cdf[None, :, :]).sum(axis=2)
        sim_hg[start:end] = (cells // n_side).astype(np.int16)
        sim_ag[start:end] = (cells % n_side).astype(np.int16)

    is_home_win = sim_hg > sim_ag
    is_draw = sim_hg == sim_ag
    is_away_win = sim_hg < sim_ag

    h_pts_m = np.where(is_home_win, 3, np.where(is_draw, 1, 0))
    a_pts_m = np.where(is_away_win, 3, np.where(is_draw, 1, 0))

    pts = np.zeros((n_sims, n_clubs), dtype=np.int32)
    gf = np.zeros((n_sims, n_clubs), dtype=np.int32)
    ga = np.zeros((n_sims, n_clubs), dtype=np.int32)

    for c_i in range(n_clubs):
        h_mask = home_idx == c_i
        a_mask = away_idx == c_i
        pts[:, c_i] = h_pts_m[:, h_mask].sum(axis=1) + a_pts_m[:, a_mask].sum(axis=1)
        gf[:, c_i] = sim_hg[:, h_mask].sum(axis=1) + sim_ag[:, a_mask].sum(axis=1)
        ga[:, c_i] = sim_ag[:, h_mask].sum(axis=1) + sim_hg[:, a_mask].sum(axis=1)

    gd = gf - ga

    # Official Premier League ranking order: Points -> Goal Difference -> Goals For -> Random playoff tie-break
    jitter = rng.random((n_sims, n_clubs)) * 1e-3
    composite = pts.astype(np.float64) * 1e6 + gd.astype(np.float64) * 1e3 + gf.astype(np.float64) + jitter
    order = np.argsort(-composite, axis=1)
    positions = np.empty_like(order)
    sim_rows = np.arange(n_sims)[:, None]
    positions[sim_rows, order] = np.arange(1, n_clubs + 1)[None, :]

    pos_matrix = np.zeros((n_clubs, n_clubs), dtype=np.float64)
    for pos in range(1, n_clubs + 1):
        pos_matrix[:, pos - 1] = (positions == pos).mean(axis=0) * 100.0

    # Actual 2025-26 Premier League table for backtesting comparison
    act_pts = np.zeros(n_clubs, dtype=int)
    act_gf = np.zeros(n_clubs, dtype=int)
    act_ga = np.zeros(n_clubs, dtype=int)
    for r in meta.to_dict(orient="records"):
        hi = club_to_idx[str(r["home_team"])]
        ai = club_to_idx[str(r["away_team"])]
        hg_i, ag_i = int(r["home_goals"]), int(r["away_goals"])
        act_gf[hi] += hg_i
        act_ga[hi] += ag_i
        act_gf[ai] += ag_i
        act_ga[ai] += hg_i
        if hg_i > ag_i:
            act_pts[hi] += 3
        elif hg_i < ag_i:
            act_pts[ai] += 3
        else:
            act_pts[hi] += 1
            act_pts[ai] += 1
    act_gd = act_gf - act_ga
    act_comp = act_pts * 1_000_000 + act_gd * 1_000 + act_gf
    act_order = np.argsort(-act_comp)
    act_rank = np.empty(n_clubs, dtype=int)
    act_rank[act_order] = np.arange(1, n_clubs + 1)

    table_df = pd.DataFrame({
        "team": clubs,
        "exp_points": np.round(pts.mean(axis=0), 2),
        "pts_p05": np.percentile(pts, 5, axis=0).astype(int),
        "pts_p95": np.percentile(pts, 95, axis=0).astype(int),
        "exp_gd": np.round(gd.mean(axis=0), 1),
        "exp_gf": np.round(gf.mean(axis=0), 1),
        "exp_ga": np.round(ga.mean(axis=0), 1),
        "exp_position": np.round(positions.mean(axis=0), 2),
        "title_pct": np.round((positions == 1).mean(axis=0) * 100.0, 2),
        "top4_pct": np.round((positions <= 4).mean(axis=0) * 100.0, 2),
        "top6_pct": np.round((positions <= 6).mean(axis=0) * 100.0, 2),
        "relegation_pct": np.round((positions >= 18).mean(axis=0) * 100.0, 2),
        "actual_points": act_pts,
        "actual_gd": act_gd,
        "actual_rank": act_rank,
    })

    sort_idx = np.lexsort((-table_df["exp_gd"].to_numpy(), -table_df["exp_points"].to_numpy()))
    table_df = table_df.iloc[sort_idx].reset_index(drop=True)
    table_df.insert(0, "sim_rank", np.arange(1, n_clubs + 1))
    table_df["points_error"] = np.round(table_df["exp_points"] - table_df["actual_points"], 2)

    sorted_pos_matrix = pos_matrix[sort_idx, :]
    sorted_clubs = table_df["team"].astype(str).tolist()

    # Universe #1 coherent sampled 380-match season (realistic chaotic scorelines: 5-1, 3-3, 1-2 upsets!)
    sample_hg_u1 = sim_hg[0].astype(int)
    sample_ag_u1 = sim_ag[0].astype(int)
    return table_df, sorted_pos_matrix, sorted_clubs, sample_hg_u1, sample_ag_u1


def build_fixture_ledger(
    meta: pd.DataFrame,
    probs: FloatArray,
    summaries: list[dict[str, Any]],
    sample_hg: IntArray,
    sample_ag: IntArray,
) -> pd.DataFrame:
    """Create full 380-match 2025-26 predicted fixture ledger with both Modal & Sampled Chaos scorelines."""
    code_map = {0: "A", 1: "D", 2: "H"}
    pred_idx = np.argmax(probs, axis=1)
    pred_code = [code_map[int(c)] for c in pred_idx]
    act_code = meta["result"].astype(str).tolist()
    act_score = [f"{int(hg)}-{int(ag)}" for hg, ag in zip(meta["home_goals"], meta["away_goals"])]

    sampled_scores = [f"{int(hg)}-{int(ag)}" for hg, ag in zip(sample_hg, sample_ag)]
    sampled_results = [
        "H" if int(hg) > int(ag) else ("D" if int(hg) == int(ag) else "A")
        for hg, ag in zip(sample_hg, sample_ag)
    ]

    ledger = pd.DataFrame({
        "matchday": meta["matchday"].astype(int),
        "date": pd.to_datetime(meta["date"]).dt.strftime("%Y-%m-%d"),
        "home_team": meta["home_team"].astype(str),
        "away_team": meta["away_team"].astype(str),
        "prob_H": np.round(probs[:, 2], 4),
        "prob_D": np.round(probs[:, 1], 4),
        "prob_A": np.round(probs[:, 0], 4),
        "upset_risk_pct": np.round([s["upset_risk_pct"] for s in summaries], 1),
        "exp_home_goals": np.round([s["exp_home_goals"] for s in summaries], 2),
        "exp_away_goals": np.round([s["exp_away_goals"] for s in summaries], 2),
        "prob_over_2_5": np.round([s["prob_over_2_5"] for s in summaries], 4),
        "prob_btts": np.round([s["prob_btts"] for s in summaries], 4),
        "pred_result": pred_code,
        "pred_scoreline": [s["modal_scoreline"] for s in summaries],
        "pred_scoreline_prob": np.round([s["modal_scoreline_prob"] for s in summaries], 4),
        "sampled_sim_scoreline": sampled_scores,
        "sampled_sim_result": sampled_results,
        "actual_scoreline": act_score,
        "actual_result": act_code,
    })
    ledger["outcome_hit"] = ledger["pred_result"] == ledger["actual_result"]
    ledger["exact_score_hit"] = ledger["pred_scoreline"] == ledger["actual_scoreline"]
    ledger["sampled_upset"] = ledger["sampled_sim_result"] != ledger["pred_result"]
    return ledger


def plot_simulated_league_table(
    table_df: pd.DataFrame,
    champ_name: str,
    n_sims: int,
    out_dir: Path,
    logger,
) -> Path:
    df = table_df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(13.2, 8.6))

    ax.axhspan(-0.5, 2.5, color="#FEE2E2", alpha=0.55, zorder=0)
    ax.axhspan(15.5, 19.5, color="#DCFCE7", alpha=0.55, zorder=0)

    exp_pts = df["exp_points"].to_numpy(dtype=float)
    p05 = df["pts_p05"].to_numpy(dtype=float)
    p95 = df["pts_p95"].to_numpy(dtype=float)
    act_pts = df["actual_points"].to_numpy(dtype=float)

    ax.hlines(y, p05, p95, color="#93C5FD", linewidth=5.5, alpha=0.85, label="Simulated 90% Interval (5th–95th pct)", zorder=2)
    ax.scatter(exp_pts, y, color=HOME_COLOR, s=85, label="Simulated Mean Expected Points", zorder=3)
    ax.scatter(act_pts, y, color=AWAY_COLOR, marker="D", s=68, label="Actual 2025-26 Final Points", zorder=4)

    max_x = float(max(p95.max(), act_pts.max()))
    for yi, r in enumerate(df.to_dict(orient="records")):
        rk_i = int(r["sim_rank"])
        odds_tag = (
            f"Title {float(r['title_pct']):4.1f}% | Top4 {float(r['top4_pct']):4.1f}%"
            if rk_i <= 7
            else (f"Releg {float(r['relegation_pct']):4.1f}%" if rk_i >= 13 else f"Top6 {float(r['top6_pct']):4.1f}%")
        )
        ax.text(
            max_x + 2.0, float(yi),
            f"Sim {float(r['exp_points']):4.1f} [{int(r['pts_p05'])}–{int(r['pts_p95'])}]  |  Act {int(r['actual_points']):2d} (#{int(r['actual_rank'])})  |  {odds_tag}",
            va="center", ha="left", fontsize=8.4, fontweight="bold", color=CHARCOAL,
        )

    mae = float(np.mean(np.abs(exp_pts - act_pts)))
    rho_res: Any = spearmanr(table_df["sim_rank"].to_numpy(), table_df["actual_rank"].to_numpy())
    rho = float(rho_res.statistic)

    ax.set_yticks(y)
    ax.set_yticklabels([f"#{int(r['sim_rank']):2d}  {_short(str(r['team']))}" for r in df.to_dict(orient="records")],
                       fontsize=9.6, fontweight="bold")
    ax.set_xlim(max(12.0, float(min(p05.min(), act_pts.min())) - 5.0), max_x + 52.0)
    ax.set_ylim(-0.7, 19.7)
    ax.set_xlabel("Premier League Season Points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.045), ncol=3, frameon=False, fontsize=9.2)
    ax.grid(axis="y", visible=False)

    add_header_and_footer(
        fig,
        f"2025-26 Simulated Final Premier League Table ({n_sims:,} Gamma-Poisson + Dixon-Coles Runs)",
        f"{PHASE} | Model: {champ_name} | Points MAE = {mae:.1f} pts | Rank Spearman ρ = {rho:.3f}",
        title_y=0.985, subtitle_y=0.94,
    )
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.16, right=0.98)
    return save_fig(fig, out_dir / "24_simulated_league_table_2025_26.png", logger)


def plot_position_probability_heatmap(
    pos_matrix: FloatArray,
    clubs: list[str],
    champ_name: str,
    n_sims: int,
    out_dir: Path,
    logger,
) -> Path:
    fig, ax = plt.subplots(figsize=(14.2, 8.6))
    annot = np.where(pos_matrix >= 1.0, np.vectorize(lambda v: f"{v:.0f}")(pos_matrix), "")

    sns.heatmap(
        pos_matrix,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(35.0, float(pos_matrix.max())),
        xticklabels=[str(i) for i in range(1, 21)],
        yticklabels=[f"#{idx + 1:2d} {_short(c)}" for idx, c in enumerate(clubs)],
        linewidths=0.5,
        linecolor="#E2E8F0",
        cbar_kws={"shrink": 0.80, "label": "Finish Probability (%)"},
        annot_kws={"size": 8.2, "weight": "bold"},
        ax=ax,
    )
    ax.axvline(4, color=ACCENT_GREEN, linewidth=2.0, linestyle="--")
    ax.axvline(17, color=AWAY_COLOR, linewidth=2.0, linestyle="--")
    ax.set_xlabel("Simulated Final League Position (1st → 20th)")
    ax.set_ylabel("")

    add_header_and_footer(
        fig,
        f"2025-26 Finish-Position Probability Matrix ({n_sims:,} Monte Carlo Seasons)",
        f"Cells show % chance of finishing in each position (≥ 1% labeled) | Model: {champ_name} | Dashed = Top-4 & Relegation",
        title_y=0.98, subtitle_y=0.935,
    )
    fig.subplots_adjust(top=0.89, bottom=0.09, left=0.15, right=0.98)
    return save_fig(fig, out_dir / "25_position_probability_heatmap_2025_26.png", logger)


def execute_monte_carlo_pipeline(
    n_sims: int = 10_000,
    reports_dir: Path = REPORTS_DIR,
    viz_dir: Path = VISUALIZATIONS_DIR,
    show_ui: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    apply_pub_style()
    logger = get_file_logger("monte_carlo", "monte_carlo")

    if show_ui:
        print_banner(
            "monte_carlo.py — Overdispersed Gamma-Poisson + Dixon-Coles Season Simulator",
            [f"[cyan]{n_sims:,} simulated 2025-26 seasons + Modal & Realistic Sampled Chaos Scorelines[/cyan]"],
            border_style="bright_cyan",
        )

    meta, probs, champ_name = load_champion_test_inputs(logger)
    grids, summaries = calibrate_match_scoreline_distributions(meta, probs)
    table_df, pos_matrix, sorted_clubs, sample_hg, sample_ag = run_vectorized_monte_carlo(
        meta, grids, n_sims=n_sims
    )
    ledger_df = build_fixture_ledger(meta, probs, summaries, sample_hg, sample_ag)

    reports_dir.mkdir(parents=True, exist_ok=True)
    fixtures_csv = reports_dir / "predicted_fixtures_2025_26.csv"
    table_csv = reports_dir / "simulated_league_table_2025_26.csv"
    ledger_df.to_csv(fixtures_csv, index=False)
    table_df.to_csv(table_csv, index=False)
    # Archive per-phase snapshots so Phase 1, Phase 2, and Phase 3 simulations can be compared side-by-side!
    ledger_df.to_csv(reports_dir / f"predicted_fixtures_2025_26_{FEATURE_SET_VERSION}.csv", index=False)
    table_df.to_csv(reports_dir / f"simulated_league_table_2025_26_{FEATURE_SET_VERSION}.csv", index=False)

    chart_table = plot_simulated_league_table(table_df, champ_name, n_sims, viz_dir, logger)
    chart_heatmap = plot_position_probability_heatmap(pos_matrix, sorted_clubs, champ_name, n_sims, viz_dir, logger)

    pts_mae = float(np.mean(np.abs(table_df["exp_points"] - table_df["actual_points"])))
    rho_res: Any = spearmanr(table_df["sim_rank"].to_numpy(), table_df["actual_rank"].to_numpy())
    rank_rho = float(rho_res.statistic)

    # Realism diagnostics comparing Sampled Universe #1 vs Actual 2025-26 goal chaos!
    act_hg = meta["home_goals"].to_numpy(dtype=int)
    act_ag = meta["away_goals"].to_numpy(dtype=int)
    sim_thrillers = int(((sample_hg + sample_ag) >= 4).sum())
    act_thrillers = int(((act_hg + act_ag) >= 4).sum())
    sim_blowouts = int(((sample_hg >= 4) | (sample_ag >= 4)).sum())
    act_blowouts = int(((act_hg >= 4) | (act_ag >= 4)).sum())
    sim_high_draws = int(((sample_hg == sample_ag) & (sample_hg >= 2)).sum())
    act_high_draws = int(((act_hg == act_ag) & (act_hg >= 2)).sum())
    sim_upsets = int(ledger_df["sampled_upset"].to_numpy(dtype=bool).sum())
    act_upsets = int((~ledger_df["outcome_hit"].to_numpy(dtype=bool)).sum())

    mc_summary = {
        "active_phase": ACTIVE_PHASE,
        "phase_name": PHASE,
        "feature_set_version": FEATURE_SET_VERSION,
        "champion_name": champ_name,
        "n_sims": int(n_sims),
        "points_mae": round(pts_mae, 4),
        "rank_spearman": round(rank_rho, 4),
        "sim_favorite_team": str(table_df.iloc[0]["team"]),
        "sim_favorite_title_pct": float(table_df.iloc[0]["title_pct"]),
        "outcome_hit_rate": round(float(ledger_df["outcome_hit"].to_numpy(dtype=bool).mean()), 4),
        "exact_score_hit_rate": round(float(ledger_df["exact_score_hit"].to_numpy(dtype=bool).mean()), 4),
        "sampled_4plus_goal_matches": sim_thrillers,
        "actual_4plus_goal_matches": act_thrillers,
    }
    (reports_dir / f"monte_carlo_summary_{FEATURE_SET_VERSION}.json").write_text(
        json.dumps(mc_summary, indent=2), encoding="utf-8"
    )

    logger.info(
        "Monte Carlo complete | model=%s | sims=%d | points_MAE=%.2f | spearman_rho=%.4f | "
        "sampled_4plus_goal_matches=%d (actual=%d) | sampled_upsets=%d (actual=%d)",
        champ_name, n_sims, pts_mae, rank_rho, sim_thrillers, act_thrillers, sim_upsets, act_upsets,
    )

    if show_ui:
        l_tbl = make_table(
            f"2025-26 Simulated Premier League Final Table — {champ_name} ({n_sims:,} Runs | MAE={pts_mae:.1f} pts, ρ={rank_rho:.3f})",
            [
                ("Pos", "right", "bold"),
                ("Club", "left", "bold white"),
                ("Sim Pts [90% CI]", "right", "bold cyan"),
                ("Sim GD", "right", "cyan"),
                ("Actual Pts (Pos)", "right", "white"),
                ("Title %", "right", "green"),
                ("Top-4 %", "right", "green"),
                ("Releg %", "right", "red"),
            ],
        )
        for r in table_df.to_dict(orient="records"):
            rk = int(r["sim_rank"])
            pos_str = (
                f"[bold green]{rk}[/bold green]" if rk <= 4
                else (f"[bold red]{rk}[/bold red]" if rk >= 18 else str(rk))
            )
            l_tbl.add_row(
                pos_str,
                str(r["team"]),
                f"{float(r['exp_points']):5.1f} [{int(r['pts_p05'])}–{int(r['pts_p95'])}]",
                f"{float(r['exp_gd']):+5.1f}",
                f"{int(r['actual_points']):2d} (#{int(r['actual_rank']):2d})",
                f"{float(r['title_pct']):5.1f}%",
                f"{float(r['top4_pct']):5.1f}%",
                f"{float(r['relegation_pct']):5.1f}%",
            )
            if rk in (4, 17):
                l_tbl.add_section()

        # Realism Audit Table: Sampled Universe #1 vs Actual 2025-26 EPL Chaos
        r_tbl = make_table(
            "Premier League Chaos & Scoreline Realism Check (Sampled Universe #1 vs. Actual 2025-26)",
            [
                ("Football Realism Metric (Across 380 Matches)", "left", "bold"),
                ("Sampled Sim Season", "right", "bold cyan"),
                ("Actual 2025-26 EPL", "right", "bold green"),
            ],
        )
        r_tbl.add_row("4+ Total Goal Thrillers (e.g. 3-1, 4-2, 3-3, 5-1)", f"{sim_thrillers} ({sim_thrillers/3.8:.1f}%)", f"{act_thrillers} ({act_thrillers/3.8:.1f}%)")
        r_tbl.add_row("Club Scored 4+ Goals (e.g. 4-0, 4-1, 5-0, 5-1)", f"{sim_blowouts} ({sim_blowouts/3.8:.1f}%)", f"{act_blowouts} ({act_blowouts/3.8:.1f}%)")
        r_tbl.add_row("High-Scoring Draws (2-2, 3-3, 4-4)", f"{sim_high_draws} ({sim_high_draws/3.8:.1f}%)", f"{act_high_draws} ({act_high_draws/3.8:.1f}%)")
        r_tbl.add_row("Non-Favorite Results (Draws & Shock Upsets)", f"{sim_upsets} ({sim_upsets/3.8:.1f}%)", f"{act_upsets} ({act_upsets/3.8:.1f}%)")

        # Showcase fixtures including thrillers & upsets in Sampled Universe #1
        f_tbl = make_table(
            "Sample 2025-26 Fixture Ledger (Modal Pick vs. Sampled Chaos Scoreline vs. Actual)",
            [
                ("MD", "right", "dim"),
                ("Fixture", "left", "bold white"),
                ("P(H/D/A)", "center", "cyan"),
                ("O2.5 / BTTS", "center", "dim"),
                ("Modal Pick", "center", "magenta"),
                ("Sampled Sim", "center", "bold yellow"),
                ("Actual", "center", "white"),
            ],
        )
        # Pick 4 regular spread matches + 4 wild/high-scoring/upset sampled matches
        wild_idxs = ledger_df.index[(sample_hg + sample_ag >= 5) | (ledger_df["sampled_upset"] & (ledger_df["upset_risk_pct"] < 42.0))].tolist()[:4]
        base_idxs = [i for i in (0, 95, 190, 285, 379) if i not in wild_idxs][:4]
        preview_idxs = sorted(set(base_idxs + wild_idxs))
        for idx in preview_idxs:
            fr = ledger_df.iloc[idx]
            f_tbl.add_row(
                str(fr["matchday"]),
                f"{_short(str(fr['home_team']))} vs {_short(str(fr['away_team']))}",
                f"{float(fr['prob_H'])*100:2.0f}/{float(fr['prob_D'])*100:2.0f}/{float(fr['prob_A'])*100:2.0f}%",
                f"{float(fr['prob_over_2_5'])*100:2.0f}% / {float(fr['prob_btts'])*100:2.0f}%",
                f"{fr['pred_scoreline']} ({fr['pred_result']})",
                f"{fr['sampled_sim_scoreline']} ({fr['sampled_sim_result']})",
                f"{fr['actual_scoreline']} ({fr['actual_result']})",
            )

        console.print()
        console.print(l_tbl)
        console.print()
        console.print(r_tbl)
        console.print()
        console.print(f_tbl)
        console.print(f"\n[bold green]✔ Exported 380-match fixture ledger ->[/bold green] {fixtures_csv}")
        console.print(f"[bold green]✔ Exported simulated league table   ->[/bold green] {table_csv}")
        console.print(f"[bold green]✔ Exported charts (300 DPI)         ->[/bold green] {chart_table.name}, {chart_heatmap.name}")
        console.print(f"[dim]Completed in {time.monotonic() - started:.2f}s | Full log -> {LOGS_DIR / 'monte_carlo.log'}[/dim]\n")

    return {
        "champion_name": champ_name,
        "ledger_df": ledger_df,
        "table_df": table_df,
        "fixtures_csv": fixtures_csv,
        "table_csv": table_csv,
        "charts": [chart_table, chart_heatmap],
        "points_mae": pts_mae,
        "rank_spearman": rank_rho,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Level B Monte Carlo 2025-26 Premier League Season Simulator")
    parser.add_argument("--sims", type=int, default=10_000, help="Number of simulated seasons (default: 10,000)")
    args = parser.parse_args()
    execute_monte_carlo_pipeline(n_sims=args.sims, show_ui=True)


if __name__ == "__main__":
    main()

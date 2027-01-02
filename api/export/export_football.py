"""Export Football (01_EPL_Predictor) static JSON files for the web interface.

Reads from 01_EPL_Predictor/ (read-only), verifies headline metrics against the
generated reports, and writes web/public/data/football/*.json with full provenance.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EPL_ROOT = REPO_ROOT / "01_EPL_Predictor"
OUT_DIR = REPO_ROOT / "web/public/data/football"
CHARTS_DIR = OUT_DIR / "charts"

sys.path.insert(0, str(REPO_ROOT))
os.environ["EPL_PHASE"] = "3"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
for p in (str(EPL_ROOT), str(EPL_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.serve.football_engine import FootballEngine  # noqa: E402
from scripts.evaluation.calibration import compute_ece  # noqa: E402
from scripts.evaluation.metrics import evaluate_predictions  # noqa: E402


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _meta(source_files: list[str], seed: int | None = None) -> dict[str, Any]:
    m: dict[str, Any] = {
        "project": "01_EPL_Predictor",
        "model_name": "Ensemble: Stacking (Time-OOF)",
        "phase": 3,
        "dataset_label": "20 Seasons (2006-07 to 2025-26)",
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": source_files,
    }
    if seed is not None:
        m["seed"] = seed
    return m


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def export_cases(test_summary: dict[str, Any]) -> list[dict[str, Any]]:
    preds_path = EPL_ROOT / "models/test_preds_champion_2025_26.csv"
    feat_path = EPL_ROOT / "data/processed/matches_features.parquet"

    preds = pd.read_csv(preds_path)
    feats = pd.read_parquet(feat_path)
    test_feats = feats[feats["season"] == "2025-26"].copy()

    merged = preds.merge(
        test_feats[
            [
                "match_id",
                "matchday",
                "home_elo_pre",
                "away_elo_pre",
                "home_elo_change_last5",
                "away_elo_change_last5",
                "home_roll5_points",
                "away_roll5_points",
                "home_roll5_gf",
                "home_roll5_ga",
                "away_roll5_gf",
                "away_roll5_ga",
                "home_attack_strength_g",
                "away_attack_strength_g",
            ]
        ],
        on="match_id",
        how="left",
        validate="one_to_one",
    )
    assert len(merged) == 380, f"Expected 380 test matches, got {len(merged)}"

    # Recompute headline metrics from exported predictions and verify exact match
    y_true = merged["target"].to_numpy(dtype=int)
    probs_adh = merged[["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64)
    metrics = evaluate_predictions(y_true, probs_adh)
    ece = compute_ece(y_true, probs_adh)["macro_ece"]

    expected = test_summary["finalists"][0]
    assert abs(metrics["log_loss"] - expected["test_log_loss"]) < 1e-4, (
        f"Log loss mismatch: {metrics['log_loss']} vs {expected['test_log_loss']}"
    )
    assert abs(metrics["brier_score"] - expected["test_brier"]) < 1e-4, (
        f"Brier mismatch: {metrics['brier_score']} vs {expected['test_brier']}"
    )
    assert abs(ece - expected["test_ece"]) < 1e-4, (
        f"ECE mismatch: {ece} vs {expected['test_ece']}"
    )

    code_map = {0: "A", 1: "D", 2: "H"}
    cases: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        cases.append(
            {
                "id": str(r["match_id"]),
                "season": str(r["season"]),
                "date": str(r["date"])[:10],
                "matchday": int(r["matchday"]),
                "home_team": str(r["home_team"]),
                "away_team": str(r["away_team"]),
                "pre_match": {
                    "home_elo": round(float(r["home_elo_pre"]), 1),
                    "away_elo": round(float(r["away_elo_pre"]), 1),
                    "home_elo_change_5": round(float(r["home_elo_change_last5"]), 1)
                    if pd.notna(r["home_elo_change_last5"])
                    else 0.0,
                    "away_elo_change_5": round(float(r["away_elo_change_last5"]), 1)
                    if pd.notna(r["away_elo_change_last5"])
                    else 0.0,
                    "home_pts_last5": round(float(r["home_roll5_points"]) * 5.0, 1)
                    if pd.notna(r["home_roll5_points"])
                    else None,
                    "away_pts_last5": round(float(r["away_roll5_points"]) * 5.0, 1)
                    if pd.notna(r["away_roll5_points"])
                    else None,
                    "home_gf_last5": round(float(r["home_roll5_gf"]) * 5.0, 1)
                    if pd.notna(r["home_roll5_gf"])
                    else None,
                    "home_ga_last5": round(float(r["home_roll5_ga"]) * 5.0, 1)
                    if pd.notna(r["home_roll5_ga"])
                    else None,
                    "away_gf_last5": round(float(r["away_roll5_gf"]) * 5.0, 1)
                    if pd.notna(r["away_roll5_gf"])
                    else None,
                    "away_ga_last5": round(float(r["away_roll5_ga"]) * 5.0, 1)
                    if pd.notna(r["away_roll5_ga"])
                    else None,
                },
                "model_probs": {
                    "home": float(r["prob_H"]),
                    "draw": float(r["prob_D"]),
                    "away": float(r["prob_A"]),
                },
                "actual": code_map[int(r["target"])],
            }
        )

    _write_json(
        OUT_DIR / "cases.json",
        {
            "meta": _meta(
                [
                    "01_EPL_Predictor/models/test_preds_champion_2025_26.csv",
                    "01_EPL_Predictor/data/processed/matches_features.parquet",
                ]
            ),
            "verified_metrics": {
                "n_matches": 380,
                "log_loss": round(float(metrics["log_loss"]), 5),
                "brier": round(float(metrics["brier_score"]), 5),
                "ece": round(float(ece), 5),
                "accuracy": round(float(metrics["accuracy"]), 5),
            },
            "cases": cases,
        },
    )
    print(
        f"[OK] cases.json (380 matches) | LL={metrics['log_loss']:.5f}, "
        f"Brier={metrics['brier_score']:.5f}, ECE={ece:.5f}"
    )
    return cases


def export_summary(test_summary: dict[str, Any], engine: FootballEngine) -> None:
    cross_df = pd.read_csv(EPL_ROOT / "reports/generated/cross_phase_comparison.csv")
    mc_summary = json.loads(
        (EPL_ROOT / "reports/generated/monte_carlo_summary_phase3_v1.json").read_text()
    )
    schema = json.loads(
        (EPL_ROOT / "reports/generated/feature_schema_summary.json").read_text()
    )

    champ = test_summary["finalists"][0]
    runner_up = test_summary["finalists"][1]
    bookmaker = test_summary["references"]["bookmaker_odds"]
    prior = test_summary["references"]["dev_prior_floor"]

    # Latest club snapshot (Elo + roll5 pts) for UI defaults
    club_snapshots: list[dict[str, Any]] = []
    for club in engine.clubs:
        h_rows = engine.test_df[engine.test_df["home_team"] == club]
        a_rows = engine.test_df[engine.test_df["away_team"] == club]
        last_h = h_rows.iloc[-1] if len(h_rows) else None
        last_a = a_rows.iloc[-1] if len(a_rows) else None
        if last_h is not None and (last_a is None or str(last_h["date"]) >= str(last_a["date"])):
            elo = float(last_h["home_elo_pre"])
            pts5 = float(last_h["home_roll5_points"]) if pd.notna(last_h["home_roll5_points"]) else 1.2
        else:
            elo = float(last_a["away_elo_pre"])
            pts5 = float(last_a["away_roll5_points"]) if pd.notna(last_a["away_roll5_points"]) else 1.2
        club_snapshots.append({"team": club, "elo": round(elo, 1), "form_pts5": round(pts5, 2)})

    payload = {
        "meta": _meta(
            [
                "01_EPL_Predictor/reports/generated/test_finalists_summary.json",
                "01_EPL_Predictor/reports/generated/cross_phase_comparison.csv",
                "01_EPL_Predictor/reports/generated/monte_carlo_summary_phase3_v1.json",
                "01_EPL_Predictor/reports/generated/feature_schema_summary.json",
            ]
        ),
        "headline": {
            "champion_name": champ["name"],
            "test_season": "2025-26",
            "n_test_matches": 380,
            "n_total_matches": int(schema["rows"]),
            "n_features": int(schema["num_features"]),
            "test_log_loss": champ["test_log_loss"],
            "test_brier": champ["test_brier"],
            "test_ece": champ["test_ece"],
            "test_accuracy": champ["test_accuracy"],
            "val_log_loss": champ["val_log_loss"],
            "temperature": champ["temperature"],
            "runner_up": {
                "name": runner_up["name"],
                "test_log_loss": runner_up["test_log_loss"],
                "test_brier": runner_up["test_brier"],
            },
            "bookmaker": {
                "test_log_loss": bookmaker["test_log_loss"],
                "test_brier": bookmaker["test_brier"],
                "test_ece": bookmaker["test_ece"],
            },
            "prior_floor": {
                "test_log_loss": prior["test_log_loss"],
                "test_brier": prior["test_brier"],
                "test_ece": prior["test_ece"],
            },
            "equal_thirds_brier": 0.66667,
            "monte_carlo": {
                "n_sims": mc_summary.get("n_sims", 10000),
                "points_mae": round(float(cross_df.loc[cross_df["phase_id"] == 3, "sim_points_mae"].iloc[0]), 2),
                "rank_spearman": round(float(cross_df.loc[cross_df["phase_id"] == 3, "sim_rank_spearman"].iloc[0]), 3),
            },
        },
        "clubs": club_snapshots,
        "cutoff_date": engine.cutoff_date,
        "research": {
            "problem": "Predicting Premier League match outcomes and full-season league standings before kick-off is difficult because football is low-scoring, noisy, and non-stationary, while raw accuracy rewards ignoring draws.",
            "research_question": "Can a strictly pre-match calibrated ensemble trained on 20 seasons of match history (7,600 matches, 147 leakage-checked features, excluding bookmaker odds as inputs) approach bookmaker market calibration and accurately simulate the full 380-match league table?",
            "test_finding": "Partially confirmed on the locked 2025-26 test season (380 matches). Time-OOF Stacking achieves Log Loss 1.0256, 3-class Brier 0.6171, Macro ECE 0.0394, and 10,000-run Monte Carlo table MAE 6.33 pts (Spearman 0.803) vs the prior floor (Log Loss 1.0820), coming close to bookmaker closing odds (Log Loss 1.0153, Brier 0.6100) without using odds as features.",
            "limitations": [
                "Close to the bookmaker market, does not beat it: bookmakers achieve 2025-26 test Log Loss 1.0153 and Brier 0.6100 vs 1.0256 / 0.6171 for the champion ensemble.",
                "Do not claim best calibration alone: the constant development-prior floor has lower Macro ECE (0.0199) than the champion (0.0394) despite poor discrimination (Log Loss 1.0820).",
                "No live injury lists, starting XI lineups, transfer-window signings, managerial changes, or weather feeds; newly promoted clubs rely on Championship priors early in the season.",
                "Locked test scores refit finalists on train + validation, while local live simulation loads saved train-only base artifacts (max probability difference 0.0543 on 2025-26). Not for real-money wagering.",
            ],
        },
        "pipeline_steps": [
            {"id": "01", "label": "Raw data", "detail": "OpenFootball + Football-Data (20 seasons, 7,600 matches)"},
            {"id": "02", "label": "Clean & validate", "detail": "Canonical club names, date order, missing-value checks"},
            {"id": "03", "label": "Features (147)", "detail": "Pre-match Elo, Championship priors, rolling form (3/5/10), attack/defense"},
            {"id": "04", "label": "Chronological split", "detail": "Train 2006-24 (6,840) | Val 2024-25 (380) | Locked Test 2025-26 (380)"},
            {"id": "05", "label": "Models (14)", "detail": "4 baselines, 7 classifiers, 3 time-OOF ensembles"},
            {"id": "06", "label": "Champion", "detail": "Time-OOF Stacking (LogReg, GBoost, KNN, RF) + temperature 1.0237"},
            {"id": "07", "label": "Outputs", "detail": "Calibrated H/D/A odds + 10,000-run Dixon-Coles Monte Carlo table"},
        ],
    }
    _write_json(OUT_DIR / "summary.json", payload)
    print("[OK] summary.json")


def export_examples(engine: FootballEngine) -> None:
    """Generate saved Simulate examples using the exact live prediction code.

    Selection rule (written before inspecting outputs):
    - Match examples: 4 deterministic pairings from 2025-26 clubs sorted by Elo:
      (1) #1 vs #2 (top-of-table clash), (2) #1 vs #20 (heavy favorite),
      (3) #10 vs #11 (mid-table even match), (4) longest-name pair
      (Wolverhampton Wanderers vs Brighton & Hove Albion) to stress-test 320px layout.
      Each has a baseline and an explicit +100 Elo / +0.5 form away shock.
    - Season examples: baseline 2025-26 (2,000 runs, seed 42) plus one deterministic
      shock (+100 Elo to the #4 club by Elo).
    - 2026-27 projection: dated snapshot from live_2026_27_projected_table.csv.
    """
    # Rank clubs by latest pre-match Elo
    elo_rank = sorted(
        engine.clubs,
        key=lambda c: float(engine.test_df[engine.test_df["home_team"] == c]["home_elo_pre"].iloc[-1]),
        reverse=True,
    )
    pairings = [
        ("top-clash", f"{elo_rank[0]} vs {elo_rank[1]} (Top-two Elo)", elo_rank[0], elo_rank[1], 0.0, 0.0, 0.0, 0.0),
        ("top-clash-shock", f"{elo_rank[0]} vs {elo_rank[1]} (Away +100 Elo, +0.5 form)", elo_rank[0], elo_rank[1], 0.0, 100.0, 0.0, 0.5),
        ("mismatch", f"{elo_rank[0]} vs {elo_rank[-1]} (Top vs bottom Elo)", elo_rank[0], elo_rank[-1], 0.0, 0.0, 0.0, 0.0),
        ("top-home-boost", f"{elo_rank[2]} vs {elo_rank[0]} (Home +100 Elo boost)", elo_rank[2], elo_rank[0], 100.0, 0.0, 0.3, 0.0),
        ("mid-table", f"{elo_rank[9]} vs {elo_rank[10]} (Mid-table pair)", elo_rank[9], elo_rank[10], 0.0, 0.0, 0.0, 0.0),
        ("away-form-surge", f"{elo_rank[6]} vs {elo_rank[12]} (Away +0.9 form surge)", elo_rank[6], elo_rank[12], 0.0, 0.0, 0.0, 0.9),
        ("underdog-home", f"{elo_rank[16]} vs {elo_rank[3]} (Lower-table host vs top 4)", elo_rank[16], elo_rank[3], 0.0, 0.0, 0.0, 0.0),
        ("relegation-six", f"{elo_rank[-2]} vs {elo_rank[-3]} (Relegation six-pointer)", elo_rank[-2], elo_rank[-3], 0.0, 0.0, 0.0, 0.0),
        ("long-names", "Wolverhampton Wanderers vs Brighton & Hove Albion", "Wolverhampton Wanderers", "Brighton & Hove Albion", 0.0, 0.0, 0.0, 0.0),
    ]

    match_examples = []
    for key, label, ht, at, dhe, dae, dhf, daf in pairings:
        res = engine.predict_match(ht, at, dhe, dae, dhf, daf)
        res["id"] = key
        res["label"] = label
        match_examples.append(res)

    season_defs = [
        ("baseline", "2025-26 baseline (no changes)", {}),
        ("elo-boost", f"{elo_rank[3]} +100 Elo, +0.4 form (Title push)", {elo_rank[3]: {"elo_delta": 100.0, "form_delta": 0.4}}),
        ("leader-slump", f"{elo_rank[0]} -100 Elo, -0.5 form (Leader slump)", {elo_rank[0]: {"elo_delta": -100.0, "form_delta": -0.5}}),
        ("europe-push", f"{elo_rank[7]} +80 Elo, +0.4 form (Top-4 push)", {elo_rank[7]: {"elo_delta": 80.0, "form_delta": 0.4}}),
        ("mid-surge", f"{elo_rank[12]} +100 Elo, +0.5 form (Mid-table surge)", {elo_rank[12]: {"elo_delta": 100.0, "form_delta": 0.5}}),
        ("survival-push", f"{elo_rank[-3]} +120 Elo, +0.6 form (Survival push)", {elo_rank[-3]: {"elo_delta": 120.0, "form_delta": 0.6}}),
    ]
    season_examples = []
    for sid, slabel, changes in season_defs:
        s_res = engine.simulate_season(club_changes=changes, seed=42, n_runs=2000)
        s_res["id"] = sid
        s_res["label"] = slabel
        season_examples.append(s_res)

    # 2026-27 dated projection snapshot
    live_table_path = EPL_ROOT / "reports/generated/live_2026_27_projected_table.csv"
    live_hist_path = EPL_ROOT / "reports/generated/live_2026_27_history.csv"
    live_df = pd.read_csv(live_table_path)
    hist_df = pd.read_csv(live_hist_path)
    last_hist = hist_df.iloc[-1]

    live_rows = []
    for _, r in live_df.iterrows():
        live_rows.append(
            {
                "rank": int(r["sim_rank"]),
                "team": str(r["team"]),
                "played": int(r["played"]),
                "current_points": int(r["current_points"]),
                "exp_points": round(float(r["exp_points"]), 2),
                "pts_p05": int(r["pts_p05"]),
                "pts_p95": int(r["pts_p95"]),
                "title_pct": round(float(r["title_pct"]), 2),
                "top4_pct": round(float(r["top4_pct"]), 2),
                "relegation_pct": round(float(r["relegation_pct"]), 2),
            }
        )

    payload = {
        "meta": _meta(
            [
                "01_EPL_Predictor/models/ensemble_stacking_phase3.joblib",
                "01_EPL_Predictor/data/processed/matches_features.parquet",
                "01_EPL_Predictor/reports/generated/live_2026_27_projected_table.csv",
                "01_EPL_Predictor/reports/generated/live_2026_27_history.csv",
            ],
            seed=42,
        ),
        "selection_rule": (
            "Match examples selected deterministically by Elo rank (#1 vs #2 baseline & shock, "
            "#1 vs #20, #10 vs #11) plus longest club names. Season examples use seed=42, "
            "n_runs=2000 for baseline and #4 Elo club +100 Elo / +0.4 form."
        ),
        "match_examples": match_examples,
        "season_examples": season_examples,
        "projection_2026_27": {
            "as_of_utc": str(last_hist["timestamp_utc"]),
            "as_of_date": str(last_hist["timestamp_utc"])[:10],
            "matches_played": int(last_hist["matches_played"]),
            "matches_remaining": int(last_hist["matches_remaining"]),
            "model_name": str(last_hist["model_name"]),
            "table": live_rows,
        },
    }
    _write_json(OUT_DIR / "examples.json", payload)
    print("[OK] examples.json")


def export_charts(test_summary: dict[str, Any]) -> None:
    # 1. Model comparison (locked 2025-26 test + 2024-25 validation leaderboard)
    lb = pd.read_csv(EPL_ROOT / "reports/generated/experiment_leaderboard.csv")
    val_p3 = lb[(lb["split"] == "val") & (lb["feature_set_version"] == "phase3_v1")].copy()
    val_p3 = val_p3.drop_duplicates(subset=["model_name"], keep="last").sort_values("log_loss")

    test_items = [
        {
            "name": "Bookmaker Odds (Market)",
            "group": "benchmark",
            "log_loss": test_summary["references"]["bookmaker_odds"]["test_log_loss"],
            "brier": test_summary["references"]["bookmaker_odds"]["test_brier"],
            "ece": test_summary["references"]["bookmaker_odds"]["test_ece"],
        },
        {
            "name": test_summary["finalists"][0]["name"],
            "group": "champion",
            "log_loss": test_summary["finalists"][0]["test_log_loss"],
            "brier": test_summary["finalists"][0]["test_brier"],
            "ece": test_summary["finalists"][0]["test_ece"],
        },
        {
            "name": test_summary["finalists"][1]["name"],
            "group": "finalist",
            "log_loss": test_summary["finalists"][1]["test_log_loss"],
            "brier": test_summary["finalists"][1]["test_brier"],
            "ece": test_summary["finalists"][1]["test_ece"],
        },
        {
            "name": "Dev Prior Floor",
            "group": "baseline",
            "log_loss": test_summary["references"]["dev_prior_floor"]["test_log_loss"],
            "brier": test_summary["references"]["dev_prior_floor"]["test_brier"],
            "ece": test_summary["references"]["dev_prior_floor"]["test_ece"],
        },
    ]
    val_items = [
        {
            "name": str(r["model_name"]),
            "log_loss": round(float(r["log_loss"]), 5),
            "brier": round(float(r["brier_score"]), 5),
            "ece": round(float(r["ece"]), 5),
        }
        for _, r in val_p3.iterrows()
        if float(r["log_loss"]) < 5.0  # exclude Most-Frequent inf-like 20.45 from bar scale, keep in note
    ]
    _write_json(
        CHARTS_DIR / "model_comparison.json",
        {
            "meta": _meta(
                [
                    "01_EPL_Predictor/reports/generated/test_finalists_summary.json",
                    "01_EPL_Predictor/reports/generated/experiment_leaderboard.csv",
                ]
            ),
            "test_showdown": test_items,
            "val_leaderboard": val_items,
            "omitted_note": "Baseline: Most-Frequent (val log loss 20.45) omitted from bar scale.",
        },
    )

    # 2. Reliability curve from locked 2025-26 champion predictions (10 equal-width bins, all 3 classes pooled + per class)
    preds = pd.read_csv(EPL_ROOT / "models/test_preds_champion_2025_26.csv")
    y_true = preds["target"].to_numpy(dtype=int)
    probs_adh = preds[["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64)
    ece_info = compute_ece(y_true, probs_adh)

    bins: list[dict[str, Any]] = []
    # Pool all 380*3 class probability predictions into 10 equal-width bins
    one_hot = np.eye(3, dtype=np.float64)[y_true]
    p_flat = probs_adh.ravel()
    y_flat = one_hot.ravel()
    edges = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_flat >= lo) & (p_flat <= hi if i == 9 else p_flat < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            bins.append(
                {
                    "bin": f"{int(lo * 100)}-{int(hi * 100)}%",
                    "mean_pred": round(float(p_flat[mask].mean()), 4),
                    "empirical_freq": round(float(y_flat[mask].mean()), 4),
                    "count": cnt,
                }
            )
    _write_json(
        CHARTS_DIR / "reliability.json",
        {
            "meta": _meta(["01_EPL_Predictor/models/test_preds_champion_2025_26.csv"]),
            "macro_ece": round(float(ece_info["macro_ece"]), 5),
            "bins": bins,
        },
    )

    # 3. Predicted vs real 2025-26 league table
    sim_df = pd.read_csv(EPL_ROOT / "reports/generated/simulated_league_table_2025_26_phase3_v1.csv")
    table_rows = [
        {
            "team": str(r["team"]),
            "sim_rank": int(r["sim_rank"]),
            "actual_rank": int(r["actual_rank"]),
            "exp_points": round(float(r["exp_points"]), 2),
            "actual_points": int(r["actual_points"]),
            "pts_p05": int(r["pts_p05"]),
            "pts_p95": int(r["pts_p95"]),
            "points_error": round(float(r["points_error"]), 2),
        }
        for _, r in sim_df.iterrows()
    ]
    _write_json(
        CHARTS_DIR / "league_table.json",
        {
            "meta": _meta(["01_EPL_Predictor/reports/generated/simulated_league_table_2025_26_phase3_v1.csv"]),
            "rows": table_rows,
        },
    )

    # 4. Feature importance (permutation importance on 2024-25 validation set using XGBoost finalist, seed=42)
    import joblib
    from sklearn.inspection import permutation_importance

    xgb_art = joblib.load(EPL_ROOT / "models/xgboost_phase3.joblib")
    xgb_cols = xgb_art["features"]
    xgb_pipe = xgb_art["pipeline"]
    feat_df = pd.read_parquet(EPL_ROOT / "data/processed/matches_features.parquet")
    val_df = feat_df[feat_df["season"] == "2024-25"].reset_index(drop=True)
    X_val = val_df[xgb_cols]
    y_val = val_df["target"].to_numpy(dtype=int)
    perm = permutation_importance(
        xgb_pipe, X_val, y_val, scoring="neg_log_loss", n_repeats=10, random_state=42, n_jobs=-1
    )
    order = np.argsort(perm.importances_mean)[::-1][:10]
    pretty = {
        "elo_diff_pre": "Pre-match Elo difference",
        "elo_expected_home": "Elo expected home score",
        "home_elo_pre": "Home pre-match Elo",
        "away_elo_pre": "Away pre-match Elo",
        "home_attack_strength_g": "Home goal attack strength",
        "away_attack_strength_g": "Away goal attack strength",
        "home_defense_strength_g": "Home goal defense strength",
        "away_defense_strength_g": "Away goal defense strength",
        "home_attack_strength_sot": "Home shots-on-target attack",
        "away_attack_strength_sot": "Away shots-on-target attack",
        "diff_roll10_gd": "10-match goal difference gap",
        "diff_roll10_points": "10-match points gap",
        "diff_roll5_points": "5-match points gap",
        "diff_roll5_gd": "5-match goal difference gap",
        "diff_roll10_sot_diff": "10-match shots-on-target gap",
    }
    fi_rows = []
    for idx in order:
        col = str(xgb_cols[idx])
        fi_rows.append(
            {
                "feature": col,
                "label": pretty.get(col, col.replace("_", " ").capitalize()),
                "importance": round(float(perm.importances_mean[idx]), 5),
                "std": round(float(perm.importances_std[idx]), 5),
            }
        )
    _write_json(
        CHARTS_DIR / "feature_importance.json",
        {
            "meta": _meta(
                [
                    "01_EPL_Predictor/models/xgboost_phase3.joblib",
                    "01_EPL_Predictor/data/processed/matches_features.parquet",
                ],
                seed=42,
            ),
            "model_note": "Permutation importance (log-loss drop, 10 repeats) on 2024-25 validation set for the XGBoost finalist.",
            "rows": fi_rows,
        },
    )

    # 5. Cross-phase comparison ("Does more history help?")
    cross_df = pd.read_csv(EPL_ROOT / "reports/generated/cross_phase_comparison.csv")
    phase_labels = {1: "5 seasons (1,140 train)", 2: "10 seasons (3,040 train)", 3: "20 seasons (6,840 train)"}
    cross_rows = [
        {
            "history": phase_labels[int(r["phase_id"])],
            "train_matches": int(r["train_matches"]),
            "champion": str(r["test_champ_name"]),
            "test_log_loss": round(float(r["test_champ_ll"]), 5),
            "test_brier": round(float(r["test_champ_brier"]), 5),
            "test_ece": round(float(r["test_champ_ece"]), 5),
            "sim_points_mae": round(float(r["sim_points_mae"]), 2),
        }
        for _, r in cross_df.iterrows()
    ]
    _write_json(
        CHARTS_DIR / "cross_phase.json",
        {
            "meta": _meta(["01_EPL_Predictor/reports/generated/cross_phase_comparison.csv"]),
            "rows": cross_rows,
        },
    )

    # 6. Matchweek 1-38 cumulative log-loss race (Champion vs Bookmakers vs Prior)
    bm_preds = pd.read_csv(EPL_ROOT / "models/test_preds_bookmaker_odds_2025_26.csv")
    feat_mw = feat_df[feat_df["season"] == "2025-26"][["match_id", "matchday"]]
    race = preds.merge(feat_mw, on="match_id", how="left").merge(
        bm_preds[["match_id", "prob_A", "prob_D", "prob_H"]],
        on="match_id",
        suffixes=("", "_bm"),
    )
    race = race.sort_values(["matchday", "date", "match_id"]).reset_index(drop=True)
    y_r = race["target"].to_numpy(dtype=int)
    p_ch = np.clip(race[["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64), 1e-9, 1.0)
    p_bm = np.clip(race[["prob_A_bm", "prob_D_bm", "prob_H_bm"]].to_numpy(dtype=np.float64), 1e-9, 1.0)
    # Dev prior class frequencies from train+val (2006-07 to 2024-25)
    dev_y = feat_df[feat_df["season"] != "2025-26"]["target"].to_numpy(dtype=int)
    prior_vec = np.bincount(dev_y, minlength=3) / len(dev_y)
    ll_ch = -np.log(p_ch[np.arange(len(y_r)), y_r])
    ll_bm = -np.log(p_bm[np.arange(len(y_r)), y_r])
    ll_pr = -np.log(np.clip(prior_vec[y_r], 1e-9, 1.0))

    race["ll_ch"] = ll_ch
    race["ll_bm"] = ll_bm
    race["ll_pr"] = ll_pr
    mw_points = []
    for mw in sorted(race["matchday"].unique()):
        sub = race[race["matchday"] <= mw]
        mw_points.append(
            {
                "matchday": int(mw),
                "n_matches": int(len(sub)),
                "champion_ll": round(float(sub["ll_ch"].mean()), 4),
                "bookmaker_ll": round(float(sub["ll_bm"].mean()), 4),
                "prior_ll": round(float(sub["ll_pr"].mean()), 4),
            }
        )
    _write_json(
        CHARTS_DIR / "matchweek_race.json",
        {
            "meta": _meta(
                [
                    "01_EPL_Predictor/models/test_preds_champion_2025_26.csv",
                    "01_EPL_Predictor/models/test_preds_bookmaker_odds_2025_26.csv",
                ]
            ),
            "points": mw_points,
        },
    )

    # 7. Predicted vs actual outcome mix (Home / Draw / Away)
    pred_argmax = np.argmax(probs_adh, axis=1)
    outcome_rows = []
    for idx_cls, label in ((2, "Home win"), (1, "Draw"), (0, "Away win")):
        outcome_rows.append(
            {
                "outcome": label,
                "actual_pct": round(float((y_true == idx_cls).mean() * 100), 1),
                "avg_prob_pct": round(float(probs_adh[:, idx_cls].mean() * 100), 1),
                "argmax_pct": round(float((pred_argmax == idx_cls).mean() * 100), 1),
            }
        )
    _write_json(
        CHARTS_DIR / "outcome_mix.json",
        {
            "meta": _meta(["01_EPL_Predictor/models/test_preds_champion_2025_26.csv"]),
            "rows": outcome_rows,
        },
    )
    print("[OK] charts/*.json (7 charts)")


def main() -> None:
    test_summary = json.loads(
        (EPL_ROOT / "reports/generated/test_finalists_summary.json").read_text()
    )
    engine = FootballEngine()
    export_cases(test_summary)
    export_summary(test_summary, engine)
    export_examples(engine)
    export_charts(test_summary)
    print("[DONE] All Football static JSON exports written to", OUT_DIR)


if __name__ == "__main__":
    main()

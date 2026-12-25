# ==============================================================================
# FILE: scripts/simulation/predict_fixtures.py
# PURPOSE: Standalone Pre-Match Premier League Fixture & Matchday Predictor CLI
#          (Supports --home/--away custom matchups, --matchday 1..38, or --fixtures-csv)
# ==============================================================================

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.config import (
    CANONICAL_TEAM_NAMES,
    DATA_PROCESSED_DIR,
    LOGS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEAM_NAME_MAP,
)
from scripts.evaluation.calibration import apply_temperature_scaling
from scripts.evaluation.metrics import validate_probabilities
from scripts.evaluation.splits import WarmExpandingSplit
from scripts.models.common import resolve_model_artifact_path
from scripts.simulation.monte_carlo import (
    _short,
    calibrate_match_scoreline_distributions,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

if "__main__" in sys.modules and not hasattr(sys.modules["__main__"], "WarmExpandingSplit"):
    setattr(sys.modules["__main__"], "WarmExpandingSplit", WarmExpandingSplit)

FloatArray = npt.NDArray[np.float64]
SUMMARY_JSON = REPORTS_DIR / "test_finalists_summary.json"
CANDIDATE_SLUGS = [
    "xgboost",
    "logistic_regression",
    "gradient_boosting",
    "random_forest",
    "knn",
    "svm",
]


def _import_fe_module(filename: str) -> Any:
    path = SCRIPTS_DIR / "feature_engineering" / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_club_name(raw_name: str, active_clubs: list[str]) -> str:
    """Resolve user-supplied club name (exact, alias, or case-insensitive substring) to canonical EPL club."""
    clean = raw_name.strip()
    if clean in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[clean]
    lower_map = {k.lower(): v for k, v in TEAM_NAME_MAP.items()}
    if clean.lower() in lower_map:
        return lower_map[clean.lower()]
    matches = [c for c in active_clubs if clean.lower() in c.lower()]
    if len(matches) == 1:
        return matches[0]
    all_matches = [c for c in CANONICAL_TEAM_NAMES if clean.lower() in c.lower()]
    if len(all_matches) == 1:
        return all_matches[0]
    raise ValueError(
        f"Unrecognized club '{raw_name}'. Active clubs include: {', '.join(sorted(active_clubs)[:10])}..."
    )


def _centered_log_probs(proba_list: list[FloatArray]) -> FloatArray:
    blocks: list[FloatArray] = []
    for p in proba_list:
        lp = np.log(np.clip(p, 1e-6, 1.0))
        lp = lp - lp.mean(axis=1, keepdims=True)
        blocks.append(lp)
    return np.hstack(blocks)


def load_live_predictor(logger) -> tuple[str, float, Any]:
    """
    Build a callable predictor(feat_df) -> FloatArray [prob_A, prob_D, prob_H]
    using the crowned Test Champion (if available) or best available trained ensemble/model.
    """
    base_artifacts: dict[str, dict[str, Any]] = {}
    for slug in CANDIDATE_SLUGS:
        p = resolve_model_artifact_path(slug)
        if p is not None and p.exists():
            base_artifacts[slug] = joblib.load(p)

    if not base_artifacts:
        raise FileNotFoundError(
            "No trained models found in models/ — run the model training scripts first!"
        )

    champ_name = "Ensemble: Soft-Vote (Equal)"
    temperature = 1.0
    if SUMMARY_JSON.exists():
        summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        champ_name = str(summary.get("champion_name", champ_name))
        for f_rec in summary.get("finalists", []):
            if f_rec.get("name") == champ_name:
                temperature = float(f_rec.get("temperature", 1.0))
                break

    def _predict_base(slug: str, df: pd.DataFrame) -> FloatArray:
        art = base_artifacts[slug]
        cols: list[str] = art["features"]
        raw = np.asarray(art["pipeline"].predict_proba(df.loc[:, cols]), dtype=np.float64)
        return validate_probabilities(raw)

    slug_by_display = {
        "XGBoost": "xgboost",
        "Logistic Regression": "logistic_regression",
        "Gradient Boosting": "gradient_boosting",
        "Random Forest": "random_forest",
        "KNN": "knn",
        "SVM": "svm",
    }

    weighted_path = resolve_model_artifact_path("ensemble_soft_vote_weighted")
    stack_path = resolve_model_artifact_path("ensemble_stacking")

    if champ_name in slug_by_display and slug_by_display[champ_name] in base_artifacts:
        chosen_slug = slug_by_display[champ_name]

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            return apply_temperature_scaling(_predict_base(chosen_slug, df), temperature)

    elif "OOF-Weighted" in champ_name and weighted_path is not None and weighted_path.exists():
        w_art = joblib.load(weighted_path)
        slugs = [s for s in w_art["base_slugs"] if s in base_artifacts]
        weights = np.asarray(w_art["weights"], dtype=np.float64)[: len(slugs)]
        weights = weights / weights.sum()

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            blend = validate_probabilities(np.sum([w * p for w, p in zip(weights, probas)], axis=0))
            return apply_temperature_scaling(blend, temperature)

    elif "Stacking" in champ_name and stack_path is not None and stack_path.exists():
        s_art = joblib.load(stack_path)
        slugs = [s for s in s_art["base_slugs"] if s in base_artifacts]
        meta_clf = s_art["meta_clf"]

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            raw = validate_probabilities(np.asarray(meta_clf.predict_proba(_centered_log_probs(probas)), dtype=np.float64))
            return apply_temperature_scaling(raw, temperature)

    else:
        # Equal soft-vote over kept base models (or top available base models)
        if weighted_path is not None and weighted_path.exists():
            w_art = joblib.load(weighted_path)
            slugs = [s for s in w_art["base_slugs"] if s in base_artifacts]
        else:
            slugs = list(base_artifacts.keys())
        champ_name = "Ensemble: Soft-Vote (Equal)" if len(slugs) >= 2 else slugs[0]

        def _predict_fn(df: pd.DataFrame) -> FloatArray:
            probas = [_predict_base(s, df) for s in slugs]
            blend = validate_probabilities(np.mean(probas, axis=0))
            return apply_temperature_scaling(blend, temperature)

    logger.info("Initialized live predictor | model=%s | temperature=%.4f", champ_name, temperature)
    return champ_name, temperature, _predict_fn


def synthesize_upcoming_feature_rows(
    fixtures: list[tuple[str, str]],
    logger,
) -> pd.DataFrame:
    """
    Build exact pre-match 147-feature vectors for custom upcoming fixtures by appending
    placeholder rows after the latest completed match and running the exact Elo,
    rolling-form, and team-strength engines (strictly shift(1) leak-free!).
    """
    matches = pd.read_parquet(DATA_PROCESSED_DIR / "matches_clean.parquet")
    matches = matches.sort_values(["date", "season", "home_team"], kind="mergesort").reset_index(drop=True)
    priors_path = DATA_PROCESSED_DIR / "championship_priors.parquet"
    priors = pd.read_parquet(priors_path) if priors_path.exists() else None

    last_date = pd.to_datetime(matches["date"]).max()
    last_season = str(matches["season"].iloc[-1])
    next_date = last_date + pd.Timedelta(days=7)

    new_rows: list[dict[str, Any]] = []
    for idx, (home_team, away_team) in enumerate(fixtures):
        template: dict[str, Any] = {str(col): np.nan for col in matches.columns}
        template.update({
            "match_id": f"UPCOMING_{idx + 1:03d}_{home_team[:3].upper()}_{away_team[:3].upper()}",
            "season": last_season,
            "matchday": 38,
            "date": next_date,
            "home_team": home_team,
            "away_team": away_team,
            "home_goals": 0,
            "away_goals": 0,
            "ht_home_goals": 0,
            "ht_away_goals": 0,
            "result": "D",
            "target": 1,
            "home_shots": 12.0,
            "away_shots": 10.0,
            "home_sot": 4.0,
            "away_sot": 3.5,
            "home_corners": 5.0,
            "away_corners": 4.5,
            "home_fouls": 10.0,
            "away_fouls": 10.5,
            "home_yellow": 1.5,
            "away_yellow": 1.7,
            "home_red": 0.0,
            "away_red": 0.0,
        })
        new_rows.append(template)

    aug_matches = pd.concat([matches, pd.DataFrame(new_rows)], ignore_index=True)

    elo_mod = _import_fe_module("01_elo.py")
    roll_mod = _import_fe_module("02_rolling_form.py")
    str_mod = _import_fe_module("03_team_strength.py")

    elo_df = elo_mod.compute_elo_features(aug_matches, priors_df=priors, logger=logger)
    roll_df = roll_mod.compute_rolling_form_features(aug_matches, logger=logger)
    str_df = str_mod.compute_team_strength_features(aug_matches, priors_df=priors, logger=logger)

    upcoming_ids = [r["match_id"] for r in new_rows]
    base_df = aug_matches.loc[
        aug_matches["match_id"].isin(upcoming_ids),
        ["match_id", "season", "matchday", "date", "home_team", "away_team"],
    ].copy()
    for block in (elo_df, roll_df.drop(columns=["matchday"], errors="ignore"), str_df):
        base_df = base_df.merge(block, on="match_id", how="inner", validate="one_to_one")

    return base_df.reset_index(drop=True)


def _sample_parallel_scorelines(grid: FloatArray, rng: np.random.Generator, k: int = 5) -> list[str]:
    n_side = grid.shape[0]
    flat = grid.ravel()
    flat = flat / flat.sum()
    picks = rng.choice(n_side * n_side, size=k, replace=True, p=flat)
    return [f"{int(c // n_side)}-{int(c % n_side)}" for c in picks]


def predict_and_render(
    home: str | None = None,
    away: str | None = None,
    matchday: int | None = None,
    season: str = "2025-26",
    fixtures_csv: Path | None = None,
    output_csv: Path | None = None,
    show_ui: bool = True,
) -> pd.DataFrame:
    started = time.monotonic()
    logger = get_file_logger("predict_fixtures", "predict_fixtures")
    feat_all = pd.read_parquet(DATA_PROCESSED_DIR / "matches_features.parquet")
    active_clubs = sorted(
        set(feat_all["home_team"].astype(str).unique()) | set(feat_all["away_team"].astype(str).unique())
    )

    champ_name, temp_val, predict_fn = load_live_predictor(logger)
    rng = np.random.default_rng(RANDOM_SEED)
    has_actuals = False

    if home is not None and away is not None:
        h_club = resolve_club_name(home, active_clubs)
        a_club = resolve_club_name(away, active_clubs)
        if h_club == a_club:
            raise ValueError(f"Home and Away club cannot be identical ('{h_club}').")
        mode_desc = f"Custom Head-to-Head Preview: {h_club} vs. {a_club}"
        target_df = synthesize_upcoming_feature_rows([(h_club, a_club)], logger)
        probs = predict_fn(target_df)
    elif fixtures_csv is not None:
        in_df = pd.read_csv(fixtures_csv)
        if not {"home_team", "away_team"}.issubset(in_df.columns):
            raise ValueError("Input --fixtures-csv must contain 'home_team' and 'away_team' columns.")
        pairs = [
            (resolve_club_name(str(r["home_team"]), active_clubs), resolve_club_name(str(r["away_team"]), active_clubs))
            for r in in_df.to_dict(orient="records")
        ]
        mode_desc = f"Batch Upcoming Fixtures CSV ({len(pairs)} matches from {fixtures_csv.name})"
        target_df = synthesize_upcoming_feature_rows(pairs, logger)
        probs = predict_fn(target_df)
    else:
        md = matchday if matchday is not None else 38
        sub = pd.DataFrame(
            feat_all.loc[(feat_all["season"] == season) & (feat_all["matchday"] == md)]
        ).sort_values(["date", "home_team"], kind="mergesort").reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"No fixtures found for season={season}, matchday={md}.")
        target_df = sub
        has_actuals = True
        mode_desc = f"Season {season} — Matchday {md} ({len(target_df)} Fixtures)"

        # Use saved Test Champion out-of-sample probabilities if inspecting 2025-26 and available
        champ_csv = MODELS_DIR / "test_preds_champion_2025_26.csv"
        if season == "2025-26" and champ_csv.exists():
            c_df = pd.read_csv(champ_csv).loc[:, ["match_id", "prob_A", "prob_D", "prob_H"]]
            merged = target_df.merge(c_df, on="match_id", how="left")
            if bool(merged["prob_H"].notna().all()):
                probs = validate_probabilities(merged.loc[:, ["prob_A", "prob_D", "prob_H"]].to_numpy(dtype=np.float64))
            else:
                probs = predict_fn(target_df)
        else:
            probs = predict_fn(target_df)

    grids, summaries = calibrate_match_scoreline_distributions(target_df, probs)
    code_map = {0: "A", 1: "D", 2: "H"}

    rows: list[dict[str, Any]] = []
    for idx, s in enumerate(summaries):
        r = target_df.iloc[idx]
        p_a, p_d, p_h = float(probs[idx, 0]), float(probs[idx, 1]), float(probs[idx, 2])
        pred_code = code_map[int(np.argmax(probs[idx]))]
        samples = _sample_parallel_scorelines(grids[idx], rng, k=5)
        top5_str = ", ".join(f"{sc} ({pr * 100:.1f}%)" for sc, pr in s["top5_scorelines"])

        rec: dict[str, Any] = {
            "date": pd.to_datetime(r["date"]).strftime("%Y-%m-%d"),
            "home_team": str(r["home_team"]),
            "away_team": str(r["away_team"]),
            "home_elo_pre": round(float(r.get("home_elo_pre", 1500.0)), 1),
            "away_elo_pre": round(float(r.get("away_elo_pre", 1500.0)), 1),
            "prob_H": round(p_h, 4),
            "prob_D": round(p_d, 4),
            "prob_A": round(p_a, 4),
            "upset_risk_pct": round(float(s["upset_risk_pct"]), 1),
            "exp_home_goals": round(float(s["exp_home_goals"]), 2),
            "exp_away_goals": round(float(s["exp_away_goals"]), 2),
            "prob_over_2_5": round(float(s["prob_over_2_5"]), 4),
            "prob_btts": round(float(s["prob_btts"]), 4),
            "pred_result": pred_code,
            "pred_scoreline": s["modal_scoreline"],
            "pred_scoreline_prob": round(float(s["modal_scoreline_prob"]), 4),
            "sampled_sim_scoreline": samples[0],
            "parallel_5_samples": " | ".join(samples),
            "top5_exact_scorelines": top5_str,
        }
        if has_actuals:
            rec["actual_scoreline"] = f"{int(r['home_goals'])}-{int(r['away_goals'])}"
            rec["actual_result"] = str(r["result"])
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_csv, index=False)

    if show_ui:
        print_banner(
            "predict_fixtures.py — Pre-Match EPL Probabilities & Realistic Scorelines",
            [
                f"[cyan]{mode_desc}[/cyan]",
                f"[dim]Active Model: {champ_name} (T={temp_val:.3f}) | Engine: Gamma-Poisson + Dixon-Coles[/dim]",
            ],
            border_style="bright_green",
        )

        if len(out_df) == 1:
            rec0 = out_df.iloc[0]
            s0 = summaries[0]
            card = make_table(
                f"Head-to-Head Matchup Card: {rec0['home_team']} vs. {rec0['away_team']}",
                [("Pre-Match Indicator", "left", "bold"), ("Projection", "right", "bold cyan")],
            )
            card.add_row("Pre-Match Custom Elo", f"{rec0['home_team']} {rec0['home_elo_pre']:.0f}  vs  {rec0['away_team']} {rec0['away_elo_pre']:.0f}")
            card.add_row("Outcome Probabilities P(H / D / A)", f"{rec0['prob_H']*100:.1f}%  /  {rec0['prob_D']*100:.1f}%  /  {rec0['prob_A']*100:.1f}%")
            card.add_row("Upset / Non-Favorite Risk", f"{rec0['upset_risk_pct']:.1f}%")
            card.add_row("Calibrated Expected Goals (xG Proxy)", f"{rec0['exp_home_goals']:.2f}  -  {rec0['exp_away_goals']:.2f}")
            card.add_row("Over 2.5 Goals  |  Both Teams To Score", f"{rec0['prob_over_2_5']*100:.1f}%  |  {rec0['prob_btts']*100:.1f}%")
            card.add_row("Rational Modal Pick", f"{rec0['pred_scoreline']} ({rec0['pred_result']}) [{rec0['pred_scoreline_prob']*100:.1f}%]")
            card.add_row("5 Parallel-Universe Sampled Scorelines", str(rec0["parallel_5_samples"]))

            sc_tbl = make_table(
                "Top-5 Most Probable Exact Scorelines",
                [("Rank", "right", "dim"), ("Exact Scoreline", "center", "bold magenta"), ("Probability", "right", "green")],
            )
            for rk_i, (sc_str, sc_p) in enumerate(s0["top5_scorelines"], start=1):
                sc_tbl.add_row(f"#{rk_i}", sc_str, f"{sc_p * 100:.2f}%")

            console.print()
            console.print(card)
            console.print()
            console.print(sc_tbl)
        else:
            cols_spec = [
                ("Fixture", "left", "bold white"),
                ("Elo (H-A)", "center", "dim"),
                ("P(H / D / A)", "center", "bold cyan"),
                ("Upset %", "right", "yellow"),
                ("O2.5 / BTTS", "center", "green"),
                ("Modal Pick", "center", "magenta"),
                ("Sampled Sim", "center", "bold yellow"),
            ]
            if has_actuals:
                cols_spec.append(("Actual", "center", "white"))

            m_tbl = make_table(f"Pre-Match Fixture Projections — {mode_desc}", cols_spec)
            for rec in rows:
                row_cells = [
                    f"{_short(rec['home_team'])} vs {_short(rec['away_team'])}",
                    f"{rec['home_elo_pre']:.0f}-{rec['away_elo_pre']:.0f}",
                    f"{rec['prob_H']*100:2.0f}/{rec['prob_D']*100:2.0f}/{rec['prob_A']*100:2.0f}%",
                    f"{rec['upset_risk_pct']:4.1f}%",
                    f"{rec['prob_over_2_5']*100:2.0f}% / {rec['prob_btts']*100:2.0f}%",
                    f"{rec['pred_scoreline']} ({rec['pred_result']})",
                    str(rec["sampled_sim_scoreline"]),
                ]
                if has_actuals:
                    row_cells.append(f"{rec['actual_scoreline']} ({rec['actual_result']})")
                m_tbl.add_row(*row_cells)
            console.print()
            console.print(m_tbl)

        if output_csv is not None:
            console.print(f"\n[bold green]✔ Saved fixture predictions ->[/bold green] {output_csv}")
        console.print(f"[dim]Completed in {time.monotonic() - started:.2f}s | Full log -> {LOGS_DIR / 'predict_fixtures.log'}[/dim]\n")

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict custom EPL head-to-head fixtures, matchdays, or CSV slates")
    parser.add_argument("--home", type=str, default=None, help="Home club name (e.g., 'Liverpool')")
    parser.add_argument("--away", type=str, default=None, help="Away club name (e.g., 'Arsenal')")
    parser.add_argument("--matchday", type=int, default=None, help="Matchday number 1..38 (default: 38 if no --home/--away)")
    parser.add_argument("--season", type=str, default="2025-26", help="Season for --matchday lookup (default: 2025-26)")
    parser.add_argument("--fixtures-csv", type=Path, default=None, help="CSV file with home_team,away_team columns")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional output CSV path")
    args = parser.parse_args()

    if (args.home is None) != (args.away is None):
        parser.error("Provide BOTH --home and --away for a custom head-to-head fixture.")

    predict_and_render(
        home=args.home,
        away=args.away,
        matchday=args.matchday,
        season=args.season,
        fixtures_csv=args.fixtures_csv,
        output_csv=args.output_csv,
        show_ui=True,
    )


if __name__ == "__main__":
    main()

"""Export HealthML (02_HealthML Phases 1 & 2) static JSON files for the web interface.

Reads from 02_HealthML/ (read-only), generates test predictions with each champion
and the project's own stratified split code, verifies ROC-AUC and Brier against the
saved test summaries, samples 500 anonymised test cases per dataset (seed=42), and
writes web/public/data/health/*.json with full provenance.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib import reload
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
HEALTH_ROOT = REPO_ROOT / "02_HealthML"
OUT_DIR = REPO_ROOT / "web/public/data/health"
CHARTS_DIR = OUT_DIR / "charts"

sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
for p in (str(HEALTH_ROOT), str(HEALTH_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.serve.health_engine import CLINIC_RANGES, SURVEY_RANGES, HealthEngine  # noqa: E402

SAMPLE_SIZE = 500
SAMPLE_SEED = 42


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _meta(
    source_files: list[str],
    model_name: str,
    phase: int | str,
    dataset_label: str,
    seed: int | None = None,
) -> dict[str, Any]:
    m: dict[str, Any] = {
        "project": "02_HealthML",
        "model_name": model_name,
        "phase": phase,
        "dataset_label": dataset_label,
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


def _evaluate_phase(phase: str, dataset_key: str) -> dict[str, Any]:
    os.environ["HEALTH_PHASE"] = phase
    import scripts.config as cfg
    import scripts.evaluation.metrics as met
    import scripts.evaluation.splits as spl
    import scripts.screening.common as scom

    reload(cfg)
    reload(met)
    reload(spl)
    reload(scom)

    art = joblib.load(HEALTH_ROOT / f"models/champion_phase{phase}.joblib")
    feat_df = pd.read_parquet(HEALTH_ROOT / f"data/processed/patients_features_phase{phase}.parquet")
    split = spl.get_stratified_splits(feat_df)
    X_test = split.X_test
    y_test = split.y_test.to_numpy(dtype=int) if hasattr(split.y_test, "to_numpy") else np.asarray(split.y_test, dtype=int)
    probs = scom.predict_calibrated_from_artifact(art, X_test)
    cutoff = float(art["thresholds"]["screening_threshold"])
    metrics = met.compute_binary_metrics(y_test, probs, threshold=cutoff)

    summary_path = HEALTH_ROOT / f"reports/generated/test_finalists_summary_phase{phase}.json"
    summary_json = json.loads(summary_path.read_text())
    expected = [f for f in summary_json["finalists"] if f["display_name"] == art["display_name"]][0]
    exp_m = expected["test_metrics_screen"]

    assert abs(metrics["roc_auc"] - exp_m["roc_auc"]) < 1e-4, (
        f"Phase {phase} ROC-AUC mismatch: {metrics['roc_auc']} vs {exp_m['roc_auc']}"
    )
    assert abs(metrics["brier_score"] - exp_m["brier_score"]) < 1e-4, (
        f"Phase {phase} Brier mismatch: {metrics['brier_score']} vs {exp_m['brier_score']}"
    )

    # Pull raw clean rows aligned to test indices (never exporting patient_id!)
    clean_df = pd.read_parquet(HEALTH_ROOT / f"data/processed/patients_clean_phase{phase}.parquet")
    raw_cols = list(CLINIC_RANGES.keys()) if dataset_key == "clinic" else list(SURVEY_RANGES.keys())
    test_clean = clean_df.loc[X_test.index, raw_cols].reset_index(drop=True)

    # Uniform random sample of 500 from test set with recorded seed (drop nothing)
    rng = np.random.default_rng(SAMPLE_SEED)
    n_test = len(y_test)
    chosen = np.sort(rng.choice(n_test, size=min(SAMPLE_SIZE, n_test), replace=False))

    cases: list[dict[str, Any]] = []
    for case_num, idx in enumerate(chosen, start=1):
        row_dict = {
            c: (round(float(test_clean.iloc[idx][c]), 2) if isinstance(test_clean.iloc[idx][c], (float, np.floating)) else int(test_clean.iloc[idx][c]))
            for c in raw_cols
        }
        cases.append(
            {
                "id": f"{dataset_key}-{case_num:03d}",
                "label": f"Record {case_num}",
                "fields": row_dict,
                "model_prob": round(float(probs[idx]), 5),
                "actual": int(y_test[idx]),
            }
        )

    dataset_label = "Clinic exam" if dataset_key == "clinic" else "Health survey"
    _write_json(
        OUT_DIR / f"cases_{dataset_key}.json",
        {
            "meta": _meta(
                [
                    f"02_HealthML/models/champion_phase{phase}.joblib",
                    f"02_HealthML/data/processed/patients_features_phase{phase}.parquet",
                    f"02_HealthML/data/processed/patients_clean_phase{phase}.parquet",
                ],
                model_name=str(art["display_name"]),
                phase=int(phase),
                dataset_label=dataset_label,
                seed=SAMPLE_SEED,
            ),
            "verified_full_test": {
                "n_test": int(n_test),
                "prevalence": round(float(y_test.mean()), 5),
                "roc_auc": round(float(metrics["roc_auc"]), 5),
                "brier": round(float(metrics["brier_score"]), 5),
                "pr_auc": round(float(metrics["pr_auc"]), 5),
                "ece": round(float(metrics["ece"]), 5),
                "cutoff": round(cutoff, 5),
                "sensitivity": round(float(metrics["sensitivity"]), 5),
                "specificity": round(float(metrics["specificity"]), 5),
            },
            "sample_size": len(cases),
            "cases": cases,
        },
    )
    print(
        f"[OK] cases_{dataset_key}.json ({len(cases)}/{n_test}) | "
        f"ROC-AUC={metrics['roc_auc']:.5f}, Brier={metrics['brier_score']:.5f}, ECE={metrics['ece']:.5f}"
    )

    # Reliability bins (10 equal-width bins on full test set)
    edges = np.linspace(0.0, 1.0, 11)
    rel_bins = []
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == 9 else probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            rel_bins.append(
                {
                    "bin": f"{int(lo * 100)}-{int(hi * 100)}%",
                    "mean_pred": round(float(probs[mask].mean()), 4),
                    "empirical_freq": round(float(y_test[mask].mean()), 4),
                    "count": cnt,
                }
            )

    # Sensitivity vs specificity curve across cutoffs
    grid = np.linspace(0.02, 0.90, 23)
    if not any(abs(g - cutoff) < 1e-4 for g in grid):
        grid = np.sort(np.append(grid, cutoff))
    thr_points = []
    pos = y_test == 1
    neg = y_test == 0
    for t in grid:
        pred_pos = probs >= t
        sens = float((pred_pos & pos).sum() / pos.sum())
        spec = float((~pred_pos & neg).sum() / neg.sum())
        thr_points.append(
            {
                "cutoff": round(float(t), 3),
                "sensitivity": round(sens, 4),
                "specificity": round(spec, 4),
                "is_chosen": bool(abs(t - cutoff) < 1e-4),
            }
        )

    # Demo profiles for saved examples
    demos = scom.get_demo_profiles()
    return {
        "dataset": dataset_key,
        "dataset_label": dataset_label,
        "phase": int(phase),
        "model_name": str(art["display_name"]),
        "summary_json": summary_json,
        "metrics": metrics,
        "cutoff": cutoff,
        "n_test": int(n_test),
        "prevalence": round(float(y_test.mean()), 5),
        "rel_bins": rel_bins,
        "thr_points": thr_points,
        "demos": demos,
    }


def main() -> None:
    p1 = _evaluate_phase("1", "clinic")
    p2 = _evaluate_phase("2", "survey")

    # Export summary.json
    lb_df = pd.read_csv(HEALTH_ROOT / "reports/generated/model_leaderboard_all_phases.csv")

    def _dataset_summary(info: dict[str, Any]) -> dict[str, Any]:
        sj = info["summary_json"]
        xgb = [f for f in sj["finalists"] if f["display_name"] == "XGBoost"][0]
        champ = [f for f in sj["finalists"] if f["display_name"] == info["model_name"]][0]
        ph_lb = lb_df[lb_df["phase"] == info["phase"]]
        prior_row = ph_lb[ph_lb["slug"] == "baseline_prevalence"].iloc[0]
        clin_row = ph_lb[ph_lb["slug"] == "baseline_clinical_rule"].iloc[0]
        return {
            "dataset": info["dataset"],
            "label": info["dataset_label"],
            "champion_name": info["model_name"],
            "n_test": info["n_test"],
            "prevalence": info["prevalence"],
            "test_roc_auc": champ["test_metrics_screen"]["roc_auc"],
            "test_brier": champ["test_metrics_screen"]["brier_score"],
            "test_pr_auc": round(float(info["metrics"]["pr_auc"]), 5),
            "test_ece": round(float(info["metrics"]["ece"]), 5),
            "cutoff": info["cutoff"],
            "sensitivity": champ["test_metrics_screen"]["sensitivity"],
            "specificity": round(float(info["metrics"]["specificity"]), 5),
            "xgboost_tie": {
                "roc_auc": xgb["test_metrics_screen"]["roc_auc"],
                "brier": xgb["test_metrics_screen"]["brier_score"],
            },
            "baselines": {
                "prevalence_prior_brier": round(float(prior_row["val_brier"]), 5),
                "clinical_rule_roc_auc": round(float(clin_row["val_roc_auc"]), 5),
            },
        }

    summary_payload = {
        "meta": _meta(
            [
                "02_HealthML/reports/generated/test_finalists_summary_phase1.json",
                "02_HealthML/reports/generated/test_finalists_summary_phase2.json",
                "02_HealthML/reports/generated/model_leaderboard_all_phases.csv",
            ],
            model_name="Stacking (Clinic) / Optimal Weighted (Survey)",
            phase="1 & 2",
            dataset_label="Clinic exam (70k) & Health survey (253k)",
        ),
        "datasets": {
            "clinic": _dataset_summary(p1),
            "survey": _dataset_summary(p2),
        },
        "ranges": {
            "clinic": CLINIC_RANGES,
            "survey": SURVEY_RANGES,
        },
        "research": {
            "problem": "Public cardiovascular risk cohorts differ sharply in measurement quality and disease prevalence (~49.5% clinical exams vs ~10.3% population surveys), causing standard accuracy metrics and single global cutoffs to fail silently across demographic groups.",
            "research_question": "Can calibrated tabular ensembles maintain strong discrimination (ROC-AUC, Brier, ECE) and ~90% screening sensitivity across both a balanced clinical cohort (70k) and an imbalanced population survey (253k), and how do error rates shift across sex and age subgroups?",
            "test_finding": "Confirmed with clear caveats on locked test splits. Clinic exam Stacking achieves ROC-AUC 0.8001, Brier 0.1808, and ECE 0.0108 (90.5% sensitivity at 26.5% cutoff vs 0.2500 prior Brier). Health survey Optimal Weighted achieves ROC-AUC 0.8383, Brier 0.0764, and ECE 0.0008 (89.9% sensitivity at 6.0% cutoff vs 0.0927 prior Brier).",
            "limitations": [
                "Ensembles tie single XGBoost on held-out test: Clinic Stacking (0.8001 ROC-AUC) ties XGBoost (0.8003), and Survey Optimal Weighted (0.8383) ties XGBoost (0.8388).",
                "Cohorts are not directly comparable: Clinic exam (49.5% positive, measured vitals) and CDC survey (10.3% positive, self-reported indicators) have different base rates and feature schemas.",
                "Under a single global ~90% sensitivity cutoff, younger patients (<45) experience much lower sensitivity (66.2% clinic, 41.1% survey) due to lower baseline disease prevalence.",
                "Counterfactual what-if changes are non-additive because of interaction terms (BMI x systolic BP, age x systolic BP) and reflect observational correlations only, never medical advice.",
            ],
        },
        "pipeline_steps": [
            {"id": "01", "label": "Raw cohorts", "detail": "70k clinical exam (OpenML 45547) & 253k CDC BRFSS (UCI 891)"},
            {"id": "02", "label": "Clean & deduplicate", "detail": "Implausible BP/BMI bounds removed; exact duplicates dropped"},
            {"id": "03", "label": "Clinical features", "detail": "BMI, pulse pressure, MAP, AHA BP stages, cardiometabolic counts & interactions"},
            {"id": "04", "label": "Stratified split", "detail": "70/10/20 stratified on heart_disease x sex x age_group"},
            {"id": "05", "label": "Models (13)", "detail": "3 baselines, 7 tuned classifiers, 3 calibrated OOF ensembles"},
            {"id": "06", "label": "Screening cutoff", "detail": "Validation-tuned for ~90% sensitivity (26.5% clinic, 6.0% survey)"},
            {"id": "07", "label": "Fairness & what-if", "detail": "Subgroup disparity audit across sex & age; observational counterfactuals"},
        ],
    }
    _write_json(OUT_DIR / "summary.json", summary_payload)
    print("[OK] summary.json")

    # Export examples.json using the EXACT HealthEngine used by live API
    engine = HealthEngine()
    examples_by_dataset: dict[str, list[dict[str, Any]]] = {"clinic": [], "survey": []}

    for ds_key, info in (("clinic", p1), ("survey", p2)):
        for demo in info["demos"]:
            raw_fields = {
                k: demo[k]
                for k in (CLINIC_RANGES if ds_key == "clinic" else SURVEY_RANGES)
            }
            res = engine.predict(ds_key, raw_fields)
            examples_by_dataset[ds_key].append(
                {
                    "id": str(demo["patient_id"]).lower(),
                    "label": str(demo["profile_label"]),
                    "result": res,
                }
            )
        # Add deterministic single-factor and combined counterfactuals on DEMO-HIGH
        high = [d for d in info["demos"] if d["patient_id"] == "DEMO-HIGH"][0]
        base_high = {k: high[k] for k in (CLINIC_RANGES if ds_key == "clinic" else SURVEY_RANGES)}
        if ds_key == "clinic":
            extra_scenarios = [
                ("demo-high-bp", "High-risk profile: normotensive BP only (118/76)", {"ap_hi": 118.0, "ap_lo": 76.0}),
                ("demo-high-lipids", "High-risk profile: normal cholesterol & glucose only", {"cholesterol": 1, "gluc": 1}),
                ("demo-high-bp-lipids", "High-risk profile: normotensive BP + normal lipids/glucose", {"ap_hi": 118.0, "ap_lo": 76.0, "cholesterol": 1, "gluc": 1}),
                ("demo-high-combined", "High-risk profile: all modifiable targets together", {"ap_hi": 118.0, "ap_lo": 76.0, "cholesterol": 1, "gluc": 1, "weight": 71.1, "smoke": 0, "alco": 0, "active": 1}),
            ]
        else:
            extra_scenarios = [
                ("demo-high-bp", "High-risk profile: normal BP & cholesterol only", {"high_bp": 0, "high_chol": 0}),
                ("demo-high-lifestyle", "High-risk profile: non-smoker & physically active only", {"smoker": 0, "phys_activity": 1}),
                ("demo-high-genhlth", "High-risk profile: BMI 24 & very good general health", {"bmi": 24.0, "gen_hlth": 2}),
                ("demo-high-combined", "High-risk profile: all modifiable targets together", {"high_bp": 0, "high_chol": 0, "bmi": 24.0, "smoker": 0, "phys_activity": 1, "gen_hlth": 2}),
            ]
        for ex_id, ex_label, overrides in extra_scenarios:
            cf_fields = dict(base_high)
            cf_fields.update(overrides)
            examples_by_dataset[ds_key].append(
                {
                    "id": ex_id,
                    "label": ex_label,
                    "result": engine.predict(ds_key, cf_fields),
                }
            )

    _write_json(
        OUT_DIR / "examples.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/models/champion_phase1.joblib",
                    "02_HealthML/models/champion_phase2.joblib",
                    "02_HealthML/scripts/screening/common.py",
                ],
                model_name="Stacking (Clinic) / Optimal Weighted (Survey)",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "selection_rule": "All 3 repository demo profiles (DEMO-LOW, DEMO-MOD, DEMO-HIGH) plus 1 combined-modifiable counterfactual per dataset, scored via HealthEngine.",
            "clinic": examples_by_dataset["clinic"],
            "survey": examples_by_dataset["survey"],
        },
    )
    print("[OK] examples.json")

    # Charts
    # 1. model_comparison.json
    def _build_comp(phase_num: int) -> list[dict[str, Any]]:
        sub = lb_df[lb_df["phase"] == phase_num].sort_values("val_roc_auc", ascending=False)
        return [
            {
                "name": str(r["display_name"]),
                "family": str(r["family"]),
                "roc_auc": round(float(r["val_roc_auc"]), 5),
                "brier": round(float(r["val_brier"]), 5),
                "ece": round(float(r["val_ece"]), 5),
            }
            for _, r in sub.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "model_comparison.json",
        {
            "meta": _meta(
                ["02_HealthML/reports/generated/model_leaderboard_all_phases.csv"],
                model_name="All 13 models",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": _build_comp(1),
            "survey": _build_comp(2),
        },
    )

    # 2. reliability.json
    _write_json(
        CHARTS_DIR / "reliability.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/models/champion_phase1.joblib",
                    "02_HealthML/models/champion_phase2.joblib",
                ],
                model_name="Champions",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": {"ece": round(float(p1["metrics"]["ece"]), 5), "bins": p1["rel_bins"]},
            "survey": {"ece": round(float(p2["metrics"]["ece"]), 5), "bins": p2["rel_bins"]},
        },
    )

    # 3. threshold_curve.json
    _write_json(
        CHARTS_DIR / "threshold_curve.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/models/champion_phase1.joblib",
                    "02_HealthML/models/champion_phase2.joblib",
                ],
                model_name="Champions",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": {"chosen_cutoff": p1["cutoff"], "points": p1["thr_points"]},
            "survey": {"chosen_cutoff": p2["cutoff"], "points": p2["thr_points"]},
        },
    )

    # 4. subgroup_fairness.json
    def _read_fairness(phase_num: int) -> list[dict[str, Any]]:
        df = pd.read_csv(HEALTH_ROOT / f"reports/generated/subgroup_fairness_phase{phase_num}.csv")
        return [
            {
                "axis": str(r["axis"]),
                "subgroup": str(r["subgroup"]),
                "n": int(r["n"]),
                "prevalence": round(float(r["prevalence"]), 4),
                "roc_auc": round(float(r["roc_auc"]), 4),
                "sensitivity": round(float(r["sensitivity"]), 4),
                "specificity": round(float(r["specificity"]), 4),
                "sensitivity_gap": round(float(r["sensitivity_gap"]), 4),
                "flag": str(r["fairness_flag"]),
            }
            for _, r in df.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "subgroup_fairness.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/reports/generated/subgroup_fairness_phase1.csv",
                    "02_HealthML/reports/generated/subgroup_fairness_phase2.csv",
                ],
                model_name="Champions",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": _read_fairness(1),
            "survey": _read_fairness(2),
        },
    )

    # 5. learning_curve.json
    def _read_lc(phase_num: int) -> list[dict[str, Any]]:
        df = pd.read_csv(HEALTH_ROOT / f"reports/generated/learning_curve_phase{phase_num}.csv")
        return [
            {
                "model": str(r["display_name"]),
                "train_fraction": round(float(r["train_fraction"]), 2),
                "n_train": int(r["n_train_patients"]),
                "roc_auc": round(float(r["test_roc_auc"]), 5),
                "pr_auc": round(float(r["test_pr_auc"]), 5),
                "brier": round(float(r["test_brier"]), 5),
            }
            for _, r in df.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "learning_curve.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/reports/generated/learning_curve_phase1.csv",
                    "02_HealthML/reports/generated/learning_curve_phase2.csv",
                ],
                model_name="Learning curve models",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": _read_lc(1),
            "survey": _read_lc(2),
        },
    )

    # 6. what_if_breakdown.json
    def _read_whatif(phase_num: int) -> list[dict[str, Any]]:
        df = pd.read_csv(HEALTH_ROOT / f"reports/generated/what_if_simulation_phase{phase_num}.csv")
        return [
            {
                "key": str(r["scenario_key"]),
                "label": str(r["scenario_label"]),
                "risk_pct": round(float(r["predicted_risk_pct"]), 2),
                "abs_change_pp": round(float(r["abs_change_pp"]), 2),
                "cutoff_pct": round(float(r["screening_threshold_pct"]), 1),
            }
            for _, r in df.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "what_if_breakdown.json",
        {
            "meta": _meta(
                [
                    "02_HealthML/reports/generated/what_if_simulation_phase1.csv",
                    "02_HealthML/reports/generated/what_if_simulation_phase2.csv",
                ],
                model_name="Champions",
                phase="1 & 2",
                dataset_label="Clinic exam & Health survey",
            ),
            "clinic": _read_whatif(1),
            "survey": _read_whatif(2),
        },
    )
    print("[OK] charts/*.json (6 charts)")
    print("[DONE] All HealthML static JSON exports written to", OUT_DIR)


if __name__ == "__main__":
    main()

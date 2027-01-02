"""Export AgriPrices (04_AgriPrices Phases 1 & 2) static JSON files for web/.

Reads from 04_AgriPrices/ (read-only), verifies out-of-sample 2025-2026 test
MASE and sMAPE against reports/generated/test_finalists_summary_phase{1,2}.json,
draws 120 seed-42 random test cases per dataset with strictly pre-cutoff 24-month
price histories, and writes web/public/data/prices/*.json.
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
PRICES_ROOT = REPO_ROOT / "04_AgriPrices"
OUT_DIR = REPO_ROOT / "web/public/data/prices"
CHARTS_DIR = OUT_DIR / "charts"

sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
for p in (str(PRICES_ROOT), str(PRICES_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.serve.prices_engine import PricesEngine  # noqa: E402
from scripts.evaluation.metrics import compute_forecast_metrics  # noqa: E402

SAMPLE_SIZE = 120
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
        "project": "04_AgriPrices",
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


def _export_cases_for_phase(phase: str, dataset_key: str, dataset_label: str) -> dict[str, Any]:
    summary_path = PRICES_ROOT / f"reports/generated/test_finalists_summary_phase{phase}.json"
    summary_json = json.loads(summary_path.read_text(encoding="utf-8"))

    preds_path = PRICES_ROOT / f"data/processed/preds_champion_phase{phase}_h1.parquet"
    panel_path = PRICES_ROOT / f"data/processed/prices_panel_phase{phase}.parquet"

    preds = pd.read_parquet(preds_path)
    test_preds = preds[preds["split"] == "test"].copy()
    test_preds["date"] = pd.to_datetime(test_preds["date"])
    test_preds["target_date"] = pd.to_datetime(test_preds["target_date"])
    test_preds = test_preds.sort_values(["series_id", "date"]).reset_index(drop=True)

    verified = compute_forecast_metrics(
        y_true_price=test_preds["target_price"].to_numpy(dtype=float),
        y_pred_price=test_preds["pred_price"].to_numpy(dtype=float),
        origin_price=test_preds["price_std"].to_numpy(dtype=float),
        seasonal_scale=test_preds["series_seasonal_scale"].to_numpy(dtype=float),
        lower_80=test_preds["lower_80"].to_numpy(dtype=float),
        upper_80=test_preds["upper_80"].to_numpy(dtype=float),
        lower_90=test_preds["lower_90"].to_numpy(dtype=float),
        upper_90=test_preds["upper_90"].to_numpy(dtype=float),
    )

    champ_entry = [
        f for f in summary_json["finalists"] if f["slug"] == summary_json["champion_slug"]
    ][0]
    exp_m = champ_entry["test_metrics"]
    assert abs(verified["mase"] - exp_m["mase"]) < 1e-3, (
        f"Phase {phase} MASE mismatch: {verified['mase']} vs {exp_m['mase']}"
    )
    assert abs(verified["smape"] - exp_m["smape"]) < 1e-2, (
        f"Phase {phase} sMAPE mismatch: {verified['smape']} vs {exp_m['smape']}"
    )

    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["series_id", "date"]).reset_index(drop=True)
    panel_by_series = {sid: g for sid, g in panel.groupby("series_id", sort=False)}

    # Draw uniform random test cases with recorded seed=42 (no cherry-picking)
    rng = np.random.default_rng(SAMPLE_SEED + int(phase))
    n_test = len(test_preds)
    chosen = np.sort(rng.choice(n_test, size=min(SAMPLE_SIZE, n_test), replace=False))

    country_map = {
        "UGA": "Uganda",
        "KEN": "Kenya",
        "TZA": "Tanzania",
        "RWA": "Rwanda",
        "ETH": "Ethiopia",
    }

    cases: list[dict[str, Any]] = []
    for case_num, idx in enumerate(chosen, start=1):
        row = test_preds.iloc[int(idx)]
        sid = str(row["series_id"])
        origin_ts = pd.Timestamp(row["date"])
        target_ts = pd.Timestamp(row["target_date"])
        hist_g = panel_by_series[sid]
        # Strictly <= origin_ts so zero future prices leak before visitor answers
        pre_hist = hist_g[hist_g["date"] <= origin_ts].tail(24)
        history = [
            {
                "date": pd.Timestamp(hr["date"]).strftime("%Y-%m"),
                "price": round(float(hr["price_std"]), 2),
            }
            for _, hr in pre_hist.iterrows()
        ]
        c_iso = str(row["country_iso"])
        cases.append(
            {
                "id": f"p{phase}-{case_num:03d}",
                "series_id": sid,
                "country_iso": c_iso,
                "country_name": country_map.get(c_iso, c_iso),
                "market": str(row["market"]),
                "commodity": str(row["commodity"]),
                "pricetype": str(row["pricetype"]),
                "unit": str(row["std_unit"]),
                "currency": str(row["currency"]),
                "origin_date": origin_ts.strftime("%Y-%m"),
                "target_date": target_ts.strftime("%Y-%m"),
                "horizon": 1,
                "origin_price": round(float(row["price_std"]), 2),
                "seasonal_naive_price": round(float(row["seasonal_naive_price"]), 2),
                "series_seasonal_scale": round(float(row["series_seasonal_scale"]), 4),
                "model_pred_price": round(float(row["pred_price"]), 2),
                "lower_80": round(float(row["lower_80"]), 2),
                "upper_80": round(float(row["upper_80"]), 2),
                "actual_price": round(float(row["target_price"]), 2),
                "is_shock": bool(int(row["is_shock_target"]) == 1),
                "history": history,
            }
        )

    cases_payload = {
        "meta": _meta(
            [
                f"04_AgriPrices/data/processed/preds_champion_phase{phase}_h1.parquet",
                f"04_AgriPrices/data/processed/prices_panel_phase{phase}.parquet",
                f"04_AgriPrices/reports/generated/test_finalists_summary_phase{phase}.json",
            ],
            model_name=summary_json["champion_display_name"],
            phase=int(phase),
            dataset_label=dataset_label,
            seed=SAMPLE_SEED + int(phase),
        ),
        "verified_full_test": {
            "n_test": int(len(test_preds)),
            "mase": verified["mase"],
            "smape": verified["smape"],
            "directional_acc_pct": verified["directional_acc_pct"],
            "coverage_80_pct": verified["coverage_80_pct"],
            "coverage_90_pct": verified["coverage_90_pct"],
            "snaive_mase": summary_json["finalists"][0]["test_metrics"]["mase"],
        },
        "sample_size": len(cases),
        "cases": cases,
    }
    _write_json(OUT_DIR / f"cases_{dataset_key}.json", cases_payload)
    print(f"[OK] cases_{dataset_key}.json ({len(cases)} cases, verified MASE={verified['mase']:.5f})")

    horiz_df = pd.read_csv(PRICES_ROOT / f"reports/generated/horizon_comparison_phase{phase}.csv")
    horizons = [
        {
            "horizon": int(hr["horizon_months"]),
            "champion_name": str(hr["champion_model"]),
            "val_mase": round(float(hr["champion_val_mase"]), 5),
            "test_mase": round(float(hr["champion_test_mase"]), 5),
            "test_smape": round(float(hr["champion_test_smape"]), 4),
            "directional_acc_pct": round(float(hr["champion_dir_acc_pct"]), 2),
            "snaive_mase": round(float(hr["snaive_test_mase"]), 5),
            "gain_vs_snaive_pct": round(float(hr["gain_vs_snaive_pct"]), 2),
        }
        for _, hr in horiz_df.iterrows()
    ]

    return {
        "phase": int(phase),
        "dataset": dataset_key,
        "label": dataset_label,
        "summary_json": summary_json,
        "verified": verified,
        "horizons": horizons,
        "n_markets": int(panel["market"].nunique()),
        "n_commodities": int(panel["commodity"].nunique()),
        "n_series": int(panel["series_id"].nunique()),
        "n_countries": int(panel["country_iso"].nunique()),
    }


def main() -> None:
    p1 = _export_cases_for_phase("1", "uganda", "Uganda markets (43 markets)")
    p2 = _export_cases_for_phase("2", "east_africa", "East Africa (5 countries, 574 markets)")

    engine = PricesEngine()
    series_ug = engine.list_series("uganda", limit=36)
    series_ea = engine.list_series("east_africa", limit=45)

    def _build_ds_summary(info: dict[str, Any]) -> dict[str, Any]:
        sj = info["summary_json"]
        snaive = sj["finalists"][0]["test_metrics"]
        stat = sj["finalists"][1]
        lin = sj["finalists"][2]
        single = sj["finalists"][3]
        champ = sj["finalists"][4]["test_metrics"]
        gain_pct = (1.0 - champ["mase"] / snaive["mase"]) * 100.0
        return {
            "dataset": info["dataset"],
            "label": info["label"],
            "champion_name": sj["champion_display_name"],
            "n_countries": info["n_countries"],
            "n_markets": info["n_markets"],
            "n_commodities": info["n_commodities"],
            "n_series": info["n_series"],
            "n_train": sj["split_summary"]["n_train"],
            "n_val": sj["split_summary"]["n_val"],
            "n_test": sj["split_summary"]["n_test"],
            "test_mase": champ["mase"],
            "test_smape": champ["smape"],
            "directional_acc_pct": champ["directional_acc_pct"],
            "coverage_80_pct": champ["coverage_80_pct"],
            "coverage_90_pct": champ["coverage_90_pct"],
            "snaive_mase": snaive["mase"],
            "snaive_smape": snaive["smape"],
            "gain_vs_snaive_pct": round(float(gain_pct), 2),
            "best_stat": {"name": stat["display_name"], "mase": stat["test_metrics"]["mase"]},
            "best_linear": {"name": lin["display_name"], "mase": lin["test_metrics"]["mase"]},
            "best_single_ml": {
                "name": single["display_name"],
                "mase": single["test_metrics"]["mase"],
            },
            "horizons": info["horizons"],
        }

    cross_df = pd.read_csv(PRICES_ROOT / "reports/generated/cross_phase_comparison.csv")
    uganda_overlap = [
        {
            "model": str(r["model"]),
            "mase": round(float(r["mase"]), 5),
            "smape": round(float(r["smape"]), 4),
            "directional_acc_pct": round(float(r["directional_acc_pct"]), 2),
            "coverage_80_pct": round(float(r["coverage_80_pct"]), 2)
            if pd.notna(r["coverage_80_pct"])
            else None,
        }
        for _, r in cross_df.iterrows()
    ]

    summary_payload = {
        "meta": _meta(
            [
                "04_AgriPrices/reports/generated/test_finalists_summary_phase1.json",
                "04_AgriPrices/reports/generated/test_finalists_summary_phase2.json",
                "04_AgriPrices/reports/generated/horizon_comparison_phase1.csv",
                "04_AgriPrices/reports/generated/horizon_comparison_phase2.csv",
                "04_AgriPrices/reports/generated/cross_phase_comparison.csv",
            ],
            model_name="Ensemble: Optimal Non-Negative Weighted",
            phase="1 & 2",
            dataset_label="Uganda (43 markets) & East Africa (574 markets)",
        ),
        "datasets": {
            "uganda": _build_ds_summary(p1),
            "east_africa": _build_ds_summary(p2),
        },
        "series_catalog": {
            "uganda": series_ug,
            "east_africa": series_ea,
        },
        "uganda_overlap": uganda_overlap,
        "research": {
            "problem": "Staple food prices across Ugandan and East African markets swing sharply with harvest cycles, transport bottlenecks, and supply or FX shocks, leaving farmers, traders, and food-security planners without calibrated multi-month forecasts.",
            "research_question": "Does a global multi-series regression ensemble trained across East African markets outperform per-market statistical and linear forecasters at 1- and 3-month horizons, and does pooling cross-border markets improve accuracy over single-country modeling?",
            "test_finding": "Confirmed at 1-month and 3-month horizons. Global ensembles beat Seasonal Naive by +47.2% in Uganda (0.6145 MASE, 12.21% sMAPE) and +52.1% across East Africa (1.6537 MASE, 7.99% sMAPE), outperforming per-series statistical and linear forecasters. On the exact 5,106-row Uganda test overlap at h=1m, the regional model ties the Uganda-only model (0.6178 vs 0.6145 MASE) while serving all 5 countries and unlocking +30.8% gains at h=6m where Uganda-only data plateaued (-2.6%).",
            "limitations": [
                "Uses historical market prices and spatial spreads only, without rainfall, NDVI satellite vegetation, fuel, or FX feeds to foresee unannounced droughts or border closures.",
                "Best single gradient-boosted trees (LightGBM L1 at 0.6134 in Uganda; Quantile HistGBDT at 1.6418 in East Africa) tie the validation-selected ensembles on Test MASE.",
                "Uganda 2025-2026 conformal intervals slightly under-cover (72.9% vs 80% target) under higher volatility, whereas the East Africa regional model hits 82.3% / 90.5%.",
                "Uganda-only 6-month forecasts plateau against Seasonal Naive (-2.6%), showing the practical horizon limit without exogenous climate signals or cross-border pooling.",
            ],
        },
        "pipeline_steps": [
            {"id": "01", "label": "WFP HDX raw", "detail": "359.5k food price observations across UGA, KEN, TZA, RWA, ETH (CC BY-IGO)"},
            {"id": "02", "label": "Monthly panel", "detail": "Unit & currency harmonization, actual-quote filtering, train seasonal scales"},
            {"id": "03", "label": "Features (50)", "detail": "Causal log-return lags, rolling volatility, Fourier seasonality & spatial spreads"},
            {"id": "04", "label": "Walk-forward CV", "detail": "Expanding chronological folds + untouched 2025-2026 out-of-sample test"},
            {"id": "05", "label": "11 model families", "detail": "Naive, ETS/Theta/AR3, Huber/Ridge, KNN/SVR, RF/ET, HistGBDT, XGB, LGBM, MLP"},
            {"id": "06", "label": "Conformal bands", "detail": "Optimal non-negative ensemble + Split-Conformal 80% and 90% price intervals"},
            {"id": "07", "label": "Regime audit", "detail": "1m/3m/6m horizon decay, normal vs >=10% shock months, Uganda cross-border overlap"},
        ],
    }
    _write_json(OUT_DIR / "summary.json", summary_payload)
    print("[OK] summary.json")

    # Export deterministic saved Simulate examples scored via PricesEngine
    examples_by_ds: dict[str, list[dict[str, Any]]] = {"uganda": [], "east_africa": []}
    for ds_key, catalog in (("uganda", series_ug), ("east_africa", series_ea)):
        maize = [s for s in catalog if "maize" in s["commodity"].lower()]
        beans = [s for s in catalog if "beans" in s["commodity"].lower()]
        anchor_a = (maize[0] if maize else catalog[0])["series_id"]
        anchor_b = (beans[0] if beans else catalog[min(1, len(catalog) - 1)])["series_id"]
        anchor_c = catalog[min(4, len(catalog) - 1)]["series_id"]

        presets = [
            ("base-h1", "1-month baseline forecast (observed market state)", anchor_a, 1, 0.0, 0.0, 0.0),
            ("spike-h1", "1-month +15% local supply spike", anchor_a, 1, 15.0, 0.0, 0.0),
            ("border-h3", "3-month +15% regional cross-border shock", anchor_a, 3, 0.0, 15.0, 0.0),
            ("harvest-h1", "1-month -15% bumper harvest drop (pulses)", anchor_b, 1, -15.0, 0.0, 0.0),
            ("fx-h3", "3-month +10% FX depreciation pressure", anchor_b, 3, 0.0, 8.0, 10.0),
            ("long-h6", "6-month long-horizon seasonal trajectory", anchor_c, 6, 0.0, 0.0, 0.0),
        ]
        for pid, plabel, sid, h, ls, rs, fs in presets:
            res = engine.forecast(
                dataset=ds_key,
                series_id=sid,
                horizon=h,
                local_shock_pct=ls,
                regional_shock_pct=rs,
                fx_shock_pct=fs,
            )
            examples_by_ds[ds_key].append({"id": pid, "label": plabel, "result": res})

    _write_json(
        OUT_DIR / "examples.json",
        {
            "meta": _meta(
                [
                    "04_AgriPrices/models/champion_phase1_h1.joblib",
                    "04_AgriPrices/models/champion_phase2_h1.joblib",
                ],
                model_name="PricesEngine live forecast snapshots",
                phase="1 & 2",
                dataset_label="Uganda & East Africa",
            ),
            "selection_rule": "6 deterministic market, horizon (1m/3m/6m), and supply/FX shock presets per dataset scored via PricesEngine.forecast().",
            "uganda": examples_by_ds["uganda"],
            "east_africa": examples_by_ds["east_africa"],
        },
    )
    print("[OK] examples.json")

    # Export 6 Documentation charts
    lb_df = pd.read_csv(PRICES_ROOT / "reports/generated/model_leaderboard_all_phases.csv")

    def _lb_rows(phase_int: int) -> list[dict[str, Any]]:
        sub = lb_df[(lb_df["phase"] == phase_int) & (lb_df["horizon"] == 1)].copy()
        sub = sub.sort_values("val_mase", ascending=True)
        rows = []
        for _, r in sub.iterrows():
            mase_val = float(r["test_mase"]) if pd.notna(r.get("test_mase")) else float(r["val_mase"])
            smape_val = float(r["test_smape"]) if pd.notna(r.get("test_smape")) else float(r["val_smape"])
            rows.append(
                {
                    "name": str(r["display_name"]),
                    "family": str(r["family"]),
                    "val_mase": round(float(r["val_mase"]), 4),
                    "test_mase": round(mase_val, 4),
                    "smape": round(smape_val, 2),
                    "has_test": bool(pd.notna(r.get("test_mase"))),
                }
            )
        return rows

    meta_charts = _meta(
        [
            "04_AgriPrices/reports/generated/model_leaderboard_all_phases.csv",
            "04_AgriPrices/reports/generated/horizon_comparison_phase1.csv",
            "04_AgriPrices/reports/generated/horizon_comparison_phase2.csv",
            "04_AgriPrices/reports/generated/regime_and_shock_audit_phase1.csv",
            "04_AgriPrices/reports/generated/regime_and_shock_audit_phase2.csv",
            "04_AgriPrices/reports/generated/learning_curve_phase1.csv",
            "04_AgriPrices/reports/generated/learning_curve_phase2.csv",
        ],
        model_name="All 11 forecasting families",
        phase="1 & 2",
        dataset_label="Uganda & East Africa",
    )

    _write_json(
        CHARTS_DIR / "model_comparison.json",
        {"meta": meta_charts, "uganda": _lb_rows(1), "east_africa": _lb_rows(2)},
    )
    _write_json(
        CHARTS_DIR / "horizon_decay.json",
        {"meta": meta_charts, "uganda": p1["horizons"], "east_africa": p2["horizons"]},
    )

    def _regime_rows(phase_num: int) -> list[dict[str, Any]]:
        df = pd.read_csv(
            PRICES_ROOT / f"reports/generated/regime_and_shock_audit_phase{phase_num}.csv"
        )
        return [
            {
                "group": str(r["group"]),
                "slice": str(r["slice"]),
                "n_obs": int(r["n_obs"]),
                "mase": round(float(r["mase"]), 4),
                "snaive_mase": round(float(r["snaive_mase"]), 4),
                "gain_pct": round(float(r["mase_gain_pct"]), 1),
                "smape": round(float(r["smape"]), 2),
                "coverage_80_pct": round(float(r["coverage_80_pct"]), 1),
            }
            for _, r in df.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "shock_regimes.json",
        {"meta": meta_charts, "uganda": _regime_rows(1), "east_africa": _regime_rows(2)},
    )

    _write_json(
        CHARTS_DIR / "cross_phase.json",
        {"meta": meta_charts, "rows": uganda_overlap},
    )

    def _lc_rows(phase_num: int) -> list[dict[str, Any]]:
        df = pd.read_csv(PRICES_ROOT / f"reports/generated/learning_curve_phase{phase_num}.csv")
        return [
            {
                "train_fraction": round(float(r["train_fraction"]), 2),
                "n_train_rows": int(r["n_train_rows"]),
                "val_mase": round(float(r["val_mase"]), 4),
                "test_mase": round(float(r["test_mase"]), 4),
                "test_smape": round(float(r["test_smape"]), 2),
            }
            for _, r in df.iterrows()
        ]

    _write_json(
        CHARTS_DIR / "learning_curve.json",
        {"meta": meta_charts, "uganda": _lc_rows(1), "east_africa": _lc_rows(2)},
    )

    def _whatif_rows(phase_num: int) -> list[dict[str, Any]]:
        obj = json.loads(
            (PRICES_ROOT / f"reports/generated/what_if_simulation_phase{phase_num}.json").read_text(
                encoding="utf-8"
            )
        )
        return obj["scenarios"]

    _write_json(
        CHARTS_DIR / "what_if_shocks.json",
        {"meta": meta_charts, "uganda": _whatif_rows(1), "east_africa": _whatif_rows(2)},
    )
    print("[OK] charts/*.json (6 charts)")
    print("[DONE] All AgriPrices static JSON exports written to", OUT_DIR)


if __name__ == "__main__":
    main()

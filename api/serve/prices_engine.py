"""Live inference engine for 04_AgriPrices (Phases 1 & 2, horizons h=1, 3, 6).

Loads saved champion artifacts and causal feature snapshots from 04_AgriPrices/
(read-only) and evaluates baseline + shocked multi-horizon forecasts with
Split-Conformal 80% and 90% price intervals.
"""

from __future__ import annotations

import os
import sys
from importlib import reload
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PRICES_ROOT = REPO_ROOT / "04_AgriPrices"

for p in (str(PRICES_ROOT), str(PRICES_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

DATASET_TO_PHASE = {
    "uganda": "1",
    "east_africa": "2",
}
VALID_HORIZONS = (1, 3, 6)


class PricesEngine:
    """Lazy-cached multi-horizon forecast engine for Uganda & East Africa."""

    def __init__(self) -> None:
        self._panels: dict[str, pd.DataFrame] = {}
        self._features_latest: dict[tuple[str, int], pd.DataFrame] = {}
        self._champions: dict[tuple[str, int], dict[str, Any]] = {}
        self._member_cache: dict[str, Any] = {}

    def loaded_keys(self) -> list[str]:
        return [f"{ds}:h{h}" for (ds, h) in sorted(self._champions.keys())]

    def _get_panel(self, dataset: str) -> pd.DataFrame:
        phase = DATASET_TO_PHASE[dataset]
        if dataset not in self._panels:
            p = PRICES_ROOT / f"data/processed/prices_panel_phase{phase}.parquet"
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
            self._panels[dataset] = df
        return self._panels[dataset]

    def _get_latest_features(self, dataset: str, horizon: int) -> pd.DataFrame:
        key = (dataset, horizon)
        if key not in self._features_latest:
            phase = DATASET_TO_PHASE[dataset]
            p = PRICES_ROOT / f"data/processed/prices_features_phase{phase}_h{horizon}.parquet"
            df = pd.read_parquet(p)
            df["date"] = pd.to_datetime(df["date"])
            df["target_date"] = pd.to_datetime(df["target_date"])
            latest = (
                df.sort_values(["series_id", "date"])
                .groupby("series_id", as_index=False)
                .tail(1)
                .reset_index(drop=True)
            )
            self._features_latest[key] = latest
        return self._features_latest[key]

    def _get_champion(self, dataset: str, horizon: int) -> dict[str, Any]:
        key = (dataset, horizon)
        if key not in self._champions:
            phase = DATASET_TO_PHASE[dataset]
            os.environ["AGRI_PHASE"] = phase
            os.environ["AGRI_HORIZON"] = str(horizon)
            import scripts.config as cfg
            import scripts.evaluation.conformal_intervals as ci

            reload(cfg)
            reload(ci)
            path = PRICES_ROOT / f"models/champion_phase{phase}_h{horizon}.joblib"
            self._champions[key] = dict(joblib.load(path))
        return self._champions[key]

    def _load_member_model(self, fname: str) -> Any:
        if fname not in self._member_cache:
            art = joblib.load(PRICES_ROOT / "models" / fname)
            self._member_cache[fname] = art["model"]
        return self._member_cache[fname]

    def _predict_row(self, champ: dict[str, Any], row_df: pd.DataFrame) -> dict[str, float]:
        fcols: list[str] = list(champ["feature_columns"])
        X = row_df[fcols].to_numpy(dtype=np.float32)
        p0 = float(row_df["price_std"].iloc[0])

        if champ.get("is_ensemble", False):
            member_files = champ.get("member_artifacts", [])
            preds = [
                np.asarray(self._load_member_model(fname).predict(X), dtype=float)
                for fname in member_files
            ]
            mat = np.column_stack(preds)
            if champ.get("meta_model") is not None and mat.shape[1] == len(
                champ.get("member_slugs", [])
            ):
                pred_ret = float(champ["meta_model"].predict(mat)[0])
            elif champ.get("weights") is not None:
                raw_w = np.asarray(champ["weights"], dtype=float)
                idxs = champ.get("live_member_indices")
                w = raw_w[idxs] if idxs is not None else raw_w[: mat.shape[1]]
                w = w / max(float(np.sum(w)), 1e-8)
                pred_ret = float((mat @ w)[0])
            else:
                pred_ret = float(np.mean(mat, axis=1)[0])
        elif "model" in champ and champ["model"] is not None:
            pred_ret = float(champ["model"].predict(X)[0])
        elif champ.get("fallback_ml_artifact"):
            mdl = self._load_member_model(str(champ["fallback_ml_artifact"]))
            pred_ret = float(mdl.predict(X)[0])
        else:
            pred_ret = 0.0

        clipped = float(np.clip(pred_ret, -2.5, 2.5))
        pred_price = max(p0 * float(np.exp(clipped)), 1e-4)
        bands = champ["calibrator"].predict_price_bands(
            np.asarray([p0], dtype=float), np.asarray([pred_ret], dtype=float)
        )
        return {
            "pred_log_return": round(pred_ret, 5),
            "pred_price": round(pred_price, 2),
            "lower_80": round(float(bands["lower_80"][0]), 2),
            "upper_80": round(float(bands["upper_80"][0]), 2),
            "lower_90": round(float(bands["lower_90"][0]), 2),
            "upper_90": round(float(bands["upper_90"][0]), 2),
        }

    def list_series(self, dataset: str, limit: int = 36) -> list[dict[str, Any]]:
        if dataset not in DATASET_TO_PHASE:
            raise ValueError(f"Unknown dataset '{dataset}'.")
        latest = self._get_latest_features(dataset, 1)
        panel = self._get_panel(dataset)
        counts = panel.groupby("series_id").size().rename("n_months")
        merged = latest.merge(counts, on="series_id", how="left")
        # Deterministic diversity: top series per country so all 5 East Africa countries appear
        merged = merged.sort_values(["n_months", "series_id"], ascending=[False, True])
        per_country = max(6, limit // max(1, merged["country_iso"].nunique()))
        picked = (
            merged.groupby("country_iso", group_keys=False)
            .head(per_country)
            .head(limit)
            .sort_values(["country_iso", "market", "commodity"])
        )
        out: list[dict[str, Any]] = []
        for _, r in picked.iterrows():
            out.append(
                {
                    "series_id": str(r["series_id"]),
                    "country_iso": str(r["country_iso"]),
                    "country_name": str(r["country_name"]),
                    "market": str(r["market"]),
                    "commodity": str(r["commodity"]),
                    "pricetype": str(r["pricetype"]),
                    "unit": str(r["std_unit"]),
                    "currency": str(r["currency"]),
                    "latest_date": pd.Timestamp(r["date"]).strftime("%Y-%m-%d"),
                    "latest_price": round(float(r["price_std"]), 2),
                    "n_months": int(r["n_months"]),
                }
            )
        return out

    def forecast(
        self,
        dataset: str,
        series_id: str,
        horizon: int = 1,
        local_shock_pct: float = 0.0,
        regional_shock_pct: float = 0.0,
        fx_shock_pct: float = 0.0,
    ) -> dict[str, Any]:
        if dataset not in DATASET_TO_PHASE:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected 'uganda' or 'east_africa'.")
        h = int(horizon)
        if h not in VALID_HORIZONS:
            raise ValueError(f"Horizon must be one of {VALID_HORIZONS}.")
        local_s = float(np.clip(local_shock_pct, -40.0, 60.0)) / 100.0
        reg_s = float(np.clip(regional_shock_pct, -40.0, 60.0)) / 100.0
        fx_s = float(np.clip(fx_shock_pct, -30.0, 50.0)) / 100.0

        latest_df = self._get_latest_features(dataset, h)
        sub = latest_df[latest_df["series_id"] == series_id]
        if sub.empty:
            raise ValueError(f"Series '{series_id}' not found in dataset '{dataset}' (h={h}m).")

        base_row = sub.iloc[[0]].copy().reset_index(drop=True)
        champ = self._get_champion(dataset, h)
        baseline = self._predict_row(champ, base_row)

        mod_row = base_row.copy()
        if abs(local_s) > 1e-9:
            mod_row["log_ret_1m"] = mod_row["log_ret_1m"].astype(float) + local_s
            mod_row["log_price_vs_ma_3m"] = (
                mod_row["log_price_vs_ma_3m"].astype(float) + 0.67 * local_s
            )
        if abs(reg_s) > 1e-9:
            mod_row["regional_med_usd_ret_1m"] = (
                mod_row["regional_med_usd_ret_1m"].astype(float) + reg_s
            )
            mod_row["national_med_ret_1m"] = (
                mod_row["national_med_ret_1m"].astype(float) + 0.67 * reg_s
            )
        if abs(fx_s) > 1e-9:
            mod_row["implied_fx_ret_1m"] = mod_row["implied_fx_ret_1m"].astype(float) + fx_s

        adjusted = self._predict_row(champ, mod_row)
        delta_pct = (
            (adjusted["pred_price"] / max(baseline["pred_price"], 1e-6) - 1.0) * 100.0
        )

        panel = self._get_panel(dataset)
        origin_ts = pd.Timestamp(base_row["date"].iloc[0])
        hist_df = (
            panel[(panel["series_id"] == series_id) & (panel["date"] <= origin_ts)]
            .sort_values("date")
            .tail(24)
        )
        history = [
            {
                "date": pd.Timestamp(hr["date"]).strftime("%Y-%m"),
                "price": round(float(hr["price_std"]), 2),
            }
            for _, hr in hist_df.iterrows()
        ]

        r0 = base_row.iloc[0]
        target_ts = origin_ts + pd.DateOffset(months=h)
        return {
            "dataset": dataset,
            "series_id": str(r0["series_id"]),
            "country_iso": str(r0["country_iso"]),
            "country_name": str(r0["country_name"]),
            "market": str(r0["market"]),
            "commodity": str(r0["commodity"]),
            "pricetype": str(r0["pricetype"]),
            "unit": str(r0["std_unit"]),
            "currency": str(r0["currency"]),
            "horizon": h,
            "model_name": str(champ.get("display_name", "Champion Ensemble")),
            "origin_date": origin_ts.strftime("%Y-%m"),
            "target_date": target_ts.strftime("%Y-%m"),
            "origin_price": round(float(r0["price_std"]), 2),
            "seasonal_naive_price": round(float(r0["seasonal_naive_price"]), 2),
            "series_seasonal_scale": round(float(r0["series_seasonal_scale"]), 2),
            "shocks": {
                "local_shock_pct": round(local_s * 100.0, 1),
                "regional_shock_pct": round(reg_s * 100.0, 1),
                "fx_shock_pct": round(fx_s * 100.0, 1),
            },
            "baseline": baseline,
            "adjusted": {
                **adjusted,
                "delta_vs_baseline_pct": round(delta_pct, 2),
            },
            "history": history,
        }

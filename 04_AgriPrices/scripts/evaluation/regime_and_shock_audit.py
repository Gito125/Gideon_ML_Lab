# ==============================================================================
# FILE: scripts/evaluation/regime_and_shock_audit.py
# PURPOSE: Subgroup & regime audit of champion test predictions:
#          Normal vs Shock months, Retail vs Wholesale, Actual vs Aggregate,
#          Per-Country, and Top-Commodity MASE/sMAPE breakdowns.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_HORIZON,
    ACTIVE_PHASE,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PRICE_COL,
    PROJECT_NAME,
    REGIME_AUDIT_CSV,
    REGIME_AUDIT_MD,
    SEASONAL_SCALE_COL,
    TARGET_PRICE_COL,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.metrics import compute_forecast_metrics
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def build_regime_audit(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute subgroup metrics across market regimes, countries, and staple commodities."""
    test_df = pred_df[pred_df["split"] == "test"].copy()
    if test_df.empty:
        raise ValueError("No test rows found in champion prediction table.")

    slices: list[tuple[str, str, pd.DataFrame]] = [("Overall", "All Test Rows", test_df)]

    # 1. Shock vs Normal months
    if "is_shock_target" in test_df.columns:
        for flag, label in [(0, "Normal Months"), (1, "Shock Months (>=10% jump)")]:
            sub = test_df[test_df["is_shock_target"] == flag]
            if len(sub) >= 10:
                slices.append(("Regime", label, sub))

    # 2. Retail vs Wholesale
    if "pricetype" in test_df.columns:
        for pt, sub in test_df.groupby("pricetype", sort=True):
            if len(sub) >= 10:
                slices.append(("Price Type", str(pt), sub))

    # 3. Actual vs Aggregate provenance
    if "target_is_actual" in test_df.columns:
        for flag, label in [(1, "Actual Direct Obs"), (0, "Aggregate / Other")]:
            sub = test_df[test_df["target_is_actual"] == flag]
            if len(sub) >= 10:
                slices.append(("Provenance", label, sub))

    # 4. Per Country
    if "country_iso" in test_df.columns:
        for iso, sub in test_df.groupby("country_iso", sort=True):
            if len(sub) >= 10:
                slices.append(("Country", str(iso), sub))

    # 5. Top 8 Commodities
    if "commodity" in test_df.columns:
        top_comms = test_df["commodity"].value_counts().head(8).index.tolist()
        for comm in top_comms:
            sub = test_df[test_df["commodity"] == comm]
            if len(sub) >= 10:
                slices.append(("Commodity", str(comm), sub))

    rows = []
    for group_name, slice_label, sub in slices:
        m = compute_forecast_metrics(
            y_true_price=sub[TARGET_PRICE_COL].to_numpy(),
            y_pred_price=sub["pred_price"].to_numpy(),
            origin_price=sub[PRICE_COL].to_numpy(),
            seasonal_scale=sub[SEASONAL_SCALE_COL].to_numpy(),
            lower_80=sub["lower_80"].to_numpy() if "lower_80" in sub.columns else None,
            upper_80=sub["upper_80"].to_numpy() if "upper_80" in sub.columns else None,
            lower_90=sub["lower_90"].to_numpy() if "lower_90" in sub.columns else None,
            upper_90=sub["upper_90"].to_numpy() if "upper_90" in sub.columns else None,
        )
        snaive_m = compute_forecast_metrics(
            y_true_price=sub[TARGET_PRICE_COL].to_numpy(),
            y_pred_price=sub["seasonal_naive_price"].to_numpy(),
            origin_price=sub[PRICE_COL].to_numpy(),
            seasonal_scale=sub[SEASONAL_SCALE_COL].to_numpy(),
        )
        rows.append(
            {
                "group": group_name,
                "slice": slice_label,
                "n_obs": int(len(sub)),
                "mase": m["mase"],
                "snaive_mase": snaive_m["mase"],
                "mase_gain_pct": round((1.0 - m["mase"] / max(snaive_m["mase"], 1e-6)) * 100.0, 2),
                "smape": m["smape"],
                "directional_acc_pct": m["directional_acc_pct"],
                "coverage_80_pct": m.get("coverage_80_pct"),
                "coverage_90_pct": m.get("coverage_90_pct"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("regime_and_shock_audit"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    champ_preds = oof_predictions_path("champion", horizon=ACTIVE_HORIZON)
    if not champ_preds.exists():
        raise FileNotFoundError(
            f"Champion predictions not found: {champ_preds}. Run scripts/models/ensemble/train.py first."
        )

    print_banner(
        f"{PROJECT_NAME} — Regime, Shock & Subgroup Audit (h={ACTIVE_HORIZON}m)",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    pred_df = pd.read_parquet(champ_preds)
    audit_df = build_regime_audit(pred_df)
    audit_df.to_csv(REGIME_AUDIT_CSV, index=False)

    md_lines = [
        f"# Regime & Shock Audit — {PHASE_CONFIG['name']} (h={ACTIVE_HORIZON}m)",
        "",
        "| Group | Slice | Obs | Champion MASE | Seasonal Naive MASE | Gain vs SNaive | sMAPE (%) | Dir Acc (%) | Cov 80% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    table = make_table(
        f"Regime & Shock Audit (Phase {ACTIVE_PHASE}, h={ACTIVE_HORIZON}m)",
        [
            ("Group", "left", "dim"),
            ("Slice", "left", "bold cyan"),
            ("Obs", "right", "white"),
            ("MASE", "right", "green"),
            ("SNaive MASE", "right", "yellow"),
            ("Gain", "right", "bold green"),
            ("sMAPE%", "right", "white"),
            ("Cov80%", "right", "magenta"),
        ],
    )
    for _, r in audit_df.iterrows():
        cov80 = f"{r['coverage_80_pct']:.1f}%" if pd.notna(r["coverage_80_pct"]) else "—"
        md_lines.append(
            f"| {r['group']} | {r['slice']} | {int(r['n_obs']):,} | {r['mase']:.4f} | "
            f"{r['snaive_mase']:.4f} | {r['mase_gain_pct']:+.1f}% | {r['smape']:.2f} | "
            f"{r['directional_acc_pct']:.1f} | {cov80} |"
        )
        table.add_row(
            str(r["group"]),
            str(r["slice"]),
            f"{int(r['n_obs']):,}",
            f"{r['mase']:.4f}",
            f"{r['snaive_mase']:.4f}",
            f"{r['mase_gain_pct']:+.1f}%",
            f"{r['smape']:.2f}",
            cov80,
        )

    REGIME_AUDIT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("regime_audit_rows=%d | csv=%s", len(audit_df), REGIME_AUDIT_CSV)
    console.print(table)
    console.print(f"[green]Audit saved:[/green] {REGIME_AUDIT_CSV} & {REGIME_AUDIT_MD}")


if __name__ == "__main__":
    main()

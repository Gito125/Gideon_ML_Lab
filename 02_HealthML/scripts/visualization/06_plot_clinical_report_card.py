# ==============================================================================
# FILE: scripts/visualization/06_plot_clinical_report_card.py
# PURPOSE: Lancet-Editorial Patient Risk & Counterfactual "What-If" Report Card
#          Graphic (Chart 13 in visualizations/phase{1|2}/)
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CLINICAL_DISCLAIMER,
    PATIENT_ID_COL,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.models.common import predict_calibrated_from_artifact
from scripts.screening.common import (
    classify_risk_tier,
    explain_patient_drivers,
    get_demo_profiles,
    load_champion_or_best,
    load_healthy_reference_raw,
    raw_records_to_features,
)
from scripts.screening.what_if_simulator import CAUSAL_CAVEAT, _build_scenarios
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner
from scripts.visualization.viz_style import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    CHARCOAL,
    DISEASE_COLOR,
    HEALTHY_COLOR,
    MUTED_GRAY,
    apply_pub_style,
    save_fig,
    style_bar_axes,
)


def _load_or_compute_payload() -> dict[str, Any]:
    json_path = phase_report_path("what_if_simulation", ext="json")
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))

    # Compute on the fly from default high-risk archetype if simulator has not been run yet
    champion = load_champion_or_best()
    healthy_ref = load_healthy_reference_raw()
    screen_thr = float(champion["thresholds"]["screening_threshold"])
    base = dict(get_demo_profiles()[-1])
    scenarios = _build_scenarios(base)
    feat_df = raw_records_to_features([rec for _, _, rec in scenarios])
    probs = predict_calibrated_from_artifact(champion, feat_df)
    base_prob = float(probs[0])

    rows: list[dict[str, Any]] = []
    for (key, label, _), p_val in zip(scenarios, probs):
        p = float(p_val)
        rows.append(
            {
                "scenario_key": key,
                "scenario_label": label,
                "predicted_risk_pct": round(p * 100.0, 2),
                "abs_change_pp": round((p - base_prob) * 100.0, 2),
                "below_screening_cutoff": bool(p < screen_thr),
                "risk_tier": classify_risk_tier(p, screen_thr),
            }
        )
    return {
        "phase": ACTIVE_PHASE,
        "phase_label": PHASE_CONFIG["short_label"],
        "model_name": champion["display_name"],
        "screening_threshold_pct": round(screen_thr * 100.0, 2),
        "disclaimer": CLINICAL_DISCLAIMER,
        "causal_caveat": CAUSAL_CAVEAT,
        "baseline_patient": base,
        "baseline_top_drivers": explain_patient_drivers(champion, base, healthy_ref, top_k=6),
        "scenarios": rows,
    }


def _short_scenario_label(lbl: str) -> str:
    replacements = {
        "Baseline Profile (Current Measurements)": "Baseline Profile (Current)",
        "Lifestyle: Non-Smoking, No Alcohol, Regular Activity": "Lifestyle Reset Only",
        "Metabolic Target: Normal Cholesterol and Glucose Tiers": "Normal Lipids & Glucose Only",
        "Hemodynamic Target: Normotensive BP (118/76 mm Hg)": "Normotensive BP (118/76) Only",
        "Combined Modifiable Profile (All Targets Together)": "Combined All Modifiable Targets",
        "Lifestyle: Non-Smoking, Active, Daily Fruit & Vegetables": "Lifestyle & Diet Reset Only",
        "Cardiometabolic Target: Controlled BP and Cholesterol": "Controlled BP & Cholesterol Only",
    }
    if lbl in replacements:
        return replacements[lbl]
    if lbl.startswith("Weight Target:"):
        return "Healthy BMI Weight Target Only"
    return lbl[:36]


def render_clinical_report_card(out_dir: Path | None = None, logger: Any | None = None) -> Path:
    target_dir = PHASE_VISUALIZATIONS_DIR if out_dir is None else out_dir
    payload = _load_or_compute_payload()

    base = payload["baseline_patient"]
    drivers: list[dict[str, Any]] = payload["baseline_top_drivers"]
    scenarios: list[dict[str, Any]] = payload["scenarios"]
    thr_pct = float(payload["screening_threshold_pct"])
    base_risk = float(scenarios[0]["predicted_risk_pct"])
    final_risk = float(scenarios[-1]["predicted_risk_pct"])

    fig = plt.figure(figsize=(14.4, 7.6), facecolor="white")

    # Top editorial summary banner
    banner_ax = fig.add_axes((0.035, 0.81, 0.93, 0.155))
    banner_ax.set_axis_off()
    banner_box = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=HEALTHY_COLOR,
        edgecolor="none",
        transform=banner_ax.transAxes,
    )
    banner_ax.add_patch(banner_box)

    pid = str(base.get(PATIENT_ID_COL, "CASE-01"))
    plabel = str(base.get("profile_label", "Clinical Case Profile"))
    banner_ax.text(
        0.022,
        0.74,
        f"Clinical Risk & Modifiable Counterfactual Summary Card | {payload['phase_label']}",
        fontsize=13.2,
        fontweight="bold",
        color="white",
        va="center",
    )
    banner_ax.text(
        0.022,
        0.44,
        f"Case: {pid}  |  {plabel}",
        fontsize=9.6,
        color="#E2E8F0",
        va="center",
    )
    banner_ax.text(
        0.022,
        0.19,
        f"Model: {payload['model_name']}  |  Validation 90%-Sensitivity Cutoff: {thr_pct:.1f}%",
        fontsize=9.2,
        color="#CBD5E1",
        va="center",
    )

    # Right-side KPI pill inside banner
    pill_color = DISEASE_COLOR if base_risk >= thr_pct else ACCENT_GREEN
    pill = FancyBboxPatch(
        (0.755, 0.16),
        0.225,
        0.68,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=pill_color,
        edgecolor="white",
        linewidth=1.1,
        transform=banner_ax.transAxes,
    )
    banner_ax.add_patch(pill)
    banner_ax.text(
        0.8675,
        0.60,
        f"Baseline Risk: {base_risk:.1f}%",
        fontsize=11.5,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
    )
    banner_ax.text(
        0.8675,
        0.31,
        f"Combined Target: {final_risk:.1f}% ({final_risk - base_risk:+.1f} pp)",
        fontsize=8.9,
        color="#F8FAFC",
        ha="center",
        va="center",
    )

    # Left Subplot: Patient-Specific Marginal Drivers
    ax1 = fig.add_axes((0.21, 0.16, 0.27, 0.56))
    style_bar_axes(ax1, "horizontal")
    if drivers:
        drv_rev = list(reversed(drivers[:6]))
        y1 = np.arange(len(drv_rev))
        deltas = np.array([float(d["delta_risk_pp"]) for d in drv_rev], dtype=float)
        c1 = [DISEASE_COLOR if v >= 0 else ACCENT_GREEN for v in deltas]
        b1 = ax1.barh(y1, deltas, color=c1, height=0.58, edgecolor="white")
        ax1.axvline(0.0, color=CHARCOAL, linewidth=0.95)
        ax1.set_yticks(y1)
        ax1.set_yticklabels(
            [f"{d['label']} ({d['patient_value']} vs {d['healthy_reference']})" for d in drv_rev],
            fontsize=8.9,
        )
        span1 = max(2.0, float(np.max(np.abs(deltas))))
        min_d = float(np.min(deltas))
        max_d = float(np.max(deltas))
        ax1.set_xlim(min(-span1 * 0.18, min_d - span1 * 0.28), max(span1 * 0.25, max_d + span1 * 0.28))
        for bar, v in zip(b1, deltas):
            ha = "left" if v >= 0 else "right"
            off = span1 * 0.035 if v >= 0 else -span1 * 0.035
            ax1.text(
                v + off,
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:+.1f} pp",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
                color=CHARCOAL,
            )
    ax1.set_title("Baseline Marginal Risk Drivers (vs. Healthy Median)", pad=10, fontsize=11.2)
    ax1.set_xlabel("Single-Factor Marginal Risk Contribution (percentage points)")

    # Right Subplot: Counterfactual What-If Trajectory
    ax2 = fig.add_axes((0.67, 0.16, 0.29, 0.56))
    style_bar_axes(ax2, "horizontal")
    scen_rev = list(reversed(scenarios))
    y2 = np.arange(len(scen_rev))
    risks = np.array([float(s["predicted_risk_pct"]) for s in scen_rev], dtype=float)

    bar_colors: list[str] = []
    for s in scen_rev:
        key = str(s["scenario_key"])
        r_v = float(s["predicted_risk_pct"])
        if key.startswith("0_"):
            bar_colors.append(DISEASE_COLOR)
        elif "combined" in key:
            bar_colors.append(ACCENT_GREEN)
        elif r_v < base_risk - 3.0:
            bar_colors.append(ACCENT_AMBER)
        else:
            bar_colors.append("#6482A6")

    b2 = ax2.barh(y2, risks, color=bar_colors, height=0.58, edgecolor="white")
    ax2.axvline(thr_pct, color=DISEASE_COLOR, linestyle="--", linewidth=1.35, label=f"Screening Cutoff ({thr_pct:.1f}%)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([_short_scenario_label(str(s["scenario_label"])) for s in scen_rev], fontsize=9.0)
    ax2.set_xlim(0, min(114.0, max(100.0, float(np.max(risks)) * 1.24)))
    ax2.set_xlabel("Estimated Cardiovascular Risk (%)")
    ax2.set_title("Counterfactual Modifiable Risk Trajectory", pad=10, fontsize=11.2)
    ax2.legend(loc="lower right", fontsize=8.5)

    for bar, s in zip(b2, scen_rev):
        rv = float(s["predicted_risk_pct"])
        chg = float(s["abs_change_pp"])
        tag = f"{rv:.1f}%" if str(s["scenario_key"]).startswith("0_") else f"{rv:.1f}% ({chg:+.1f} pp)"
        ax2.text(
            rv + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color=CHARCOAL,
        )

    # Bottom responsible-use & non-causal footer
    fig.text(
        0.035,
        0.048,
        f"Note: {CAUSAL_CAVEAT}",
        fontsize=8.2,
        color=MUTED_GRAY,
    )
    fig.text(
        0.035,
        0.018,
        f"Source: {PHASE_CONFIG['dataset_name']} | Gideon ML Lab: 02_HealthML (Phase {ACTIVE_PHASE}) | {CLINICAL_DISCLAIMER}",
        fontsize=8.0,
        color="#64748B",
    )

    return save_fig(fig, target_dir / "13_clinical_risk_report_card.png", logger=logger)


def main() -> None:
    ensure_project_dirs()
    apply_pub_style()
    log_name = phase_log_stem("06_plot_clinical_report_card")
    logger = get_file_logger("06_plot_clinical_report_card", log_name)
    t0 = time.perf_counter()

    print_banner(
        f"06_plot_clinical_report_card: Patient Risk & What-If Report Card | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Output:[/cyan] {PHASE_VISUALIZATIONS_DIR.relative_to(PROJECT_ROOT)}/13_clinical_risk_report_card.png",
        ],
        border_style="bright_cyan",
    )

    out_path = render_clinical_report_card(out_dir=PHASE_VISUALIZATIONS_DIR, logger=logger)
    elapsed = time.perf_counter() - t0

    table = make_table(
        f"Clinical Report Card Exported ({elapsed:.2f}s)",
        [
            ("Graphic", "left", "bold cyan"),
            ("Size", "right", "white"),
            ("Status", "center", "green"),
        ],
    )
    table.add_row(str(out_path.relative_to(PROJECT_ROOT)), f"{out_path.stat().st_size / 1024:.1f} KB", "[green]SAVED[/green]")
    console.print()
    console.print(table)


if __name__ == "__main__":
    main()

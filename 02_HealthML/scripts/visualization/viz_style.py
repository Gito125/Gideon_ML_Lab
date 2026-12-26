# ==============================================================================
# FILE: scripts/visualization/viz_style.py
# PURPOSE: Shared Lancet / NEJM clinical editorial styling, bespoke colormaps,
#          and human-readable clinical variable labels for 02_HealthML
# ==============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import seaborn as sns

from scripts.config import ACTIVE_PHASE, PHASE_CONFIG

# Lancet / NEJM Clinical Editorial Palette (restrained, high-contrast, colorblind-safe)
HEALTHY_COLOR = "#1E3A5F"    # Deep Clinical Navy (No CVD / Protective / Single Model)
DISEASE_COLOR = "#B83A2D"    # Muted Clinical Crimson (Cardiovascular Disease / High Risk)
ACCENT_GREEN = "#2A6F68"     # Slate Teal (Calibrated / Ensemble / Target Met)
ACCENT_AMBER = "#B7791F"     # Warm Ochre (Moderate Risk / Secondary Metric)
ACCENT_PURPLE = "#6D597A"    # Muted Plum (Demographic Subgroup Contrast)
CHARCOAL = "#1A202C"         # Deep Editorial Ink
MUTED_GRAY = "#64748B"       # Stone Gray
LIGHT_GRAY = "#E2E8F0"       # Hairline Grid Rule

TARGET_PALETTE: dict[int, str] = {0: HEALTHY_COLOR, 1: DISEASE_COLOR}
TARGET_LABELS: dict[int, str] = {0: "No CVD (0)", 1: "CVD Present (1)"}
SEX_PALETTE: dict[str, str] = {"Female": ACCENT_PURPLE, "Male": HEALTHY_COLOR}

# Bespoke restrained colormaps (replaces generic stock "Blues" and "RdBu_r")
CLINICAL_CMAP = LinearSegmentedColormap.from_list(
    "clinical_navy",
    ["#F8FAFC", "#CBD5E1", "#6482A6", "#1E3A5F"],
    N=256,
)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "clinical_diverging",
    ["#1E3A5F", "#7A9BB8", "#F8FAFC", "#D98A80", "#B83A2D"],
    N=256,
)

# Human-readable clinical labels for Phase 1 & Phase 2 features
FEATURE_LABELS: dict[str, str] = {
    # Canonical target & demographics
    "heart_disease": "CVD Outcome",
    "age_years": "Age (years)",
    "age_bracket": "Age Bracket (CDC 1-13)",
    "sex": "Male Sex",
    # Phase 1 raw & engineered clinical features
    "height": "Height (cm)",
    "weight": "Weight (kg)",
    "ap_hi": "Systolic BP (mm Hg)",
    "ap_lo": "Diastolic BP (mm Hg)",
    "cholesterol": "Cholesterol Tier (1-3)",
    "gluc": "Glucose Tier (1-3)",
    "smoke": "Current Smoker",
    "alco": "Alcohol Intake",
    "active": "Physically Active",
    "bmi": "Body Mass Index (kg/m²)",
    "bmi_category": "WHO BMI Category",
    "obese_flag": "Obesity (BMI >= 30)",
    "pulse_pressure": "Pulse Pressure (mm Hg)",
    "map_bp": "Mean Arterial Pressure",
    "bp_stage": "AHA Blood Pressure Stage",
    "hypertension_flag": "Hypertension (>=140/90)",
    "high_chol_flag": "Elevated Cholesterol",
    "very_high_chol_flag": "Markedly High Cholesterol",
    "high_gluc_flag": "Elevated Glucose",
    "lifestyle_risk_score": "Lifestyle Risk Count",
    "metabolic_risk_count": "Metabolic Risk Count (0-4)",
    "age_x_ap_hi": "Age x Systolic BP",
    "age_x_pulse_pressure": "Age x Pulse Pressure",
    "bmi_x_ap_hi": "BMI x Systolic BP",
    "bp_ratio": "Systolic / Diastolic Ratio",
    "chol_x_gluc": "Cholesterol x Glucose",
    # Phase 2 CDC features
    "high_bp": "Diagnosed High BP",
    "high_chol": "Diagnosed High Cholesterol",
    "chol_check": "Cholesterol Check (5y)",
    "smoker": "Ever Smoked (100+ cigs)",
    "stroke": "Prior Stroke History",
    "diabetes_status": "Diabetes / Prediabetes",
    "phys_activity": "Physical Activity (30d)",
    "fruits": "Daily Fruit Intake",
    "veggies": "Daily Vegetable Intake",
    "hvy_alcohol_consump": "Heavy Alcohol Use",
    "any_healthcare": "Healthcare Coverage",
    "no_doc_bc_cost": "Cost Barrier to Care",
    "gen_hlth": "General Health (1-5)",
    "ment_hlth": "Mental Unhealthy Days",
    "phys_hlth": "Physical Unhealthy Days",
    "diff_walk": "Mobility Difficulty",
    "education": "Education Level (1-6)",
    "income": "Income Bracket (1-8)",
    "total_unhealthy_days": "Total Unhealthy Days (30d)",
    "poor_health_flag": "Fair or Poor Self-Health",
    "cardiometabolic_count": "Cardiometabolic Count (0-5)",
    "healthy_diet_score": "Fruit & Veg Score (0-2)",
    "access_barrier_flag": "Healthcare Access Barrier",
    "age_x_high_bp": "Age x High BP",
    "age_x_gen_hlth": "Age x General Health",
    "age_x_cardiometabolic": "Age x Cardiometabolic Count",
    "mobility_x_phys_hlth": "Mobility x Physical Days",
    "socioeconomic_index": "Socioeconomic Index",
}


def pretty_feature_name(col: str) -> str:
    """Return a clean editorial clinical label for a raw feature column."""
    return FEATURE_LABELS.get(col, col.replace("_", " ").title())


def apply_pub_style() -> None:
    """Apply clean Lancet / NEJM clinical editorial rcParams across all plots."""
    sns.set_theme(style="white", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT_GRAY,
            "grid.linestyle": "-",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": CHARCOAL,
            "axes.labelsize": 10.2,
            "axes.labelcolor": CHARCOAL,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.96,
            "legend.fontsize": 9.0,
        }
    )


def style_bar_axes(ax: Any, orientation: str = "vertical") -> None:
    """Show clean hairline gridlines only along the value axis of bar charts."""
    if orientation == "horizontal":
        ax.xaxis.grid(True, color=LIGHT_GRAY, linewidth=0.65)
        ax.yaxis.grid(False)
    else:
        ax.yaxis.grid(True, color=LIGHT_GRAY, linewidth=0.65)
        ax.xaxis.grid(False)


def add_header_and_footer(
    fig: Figure,
    title: str,
    subtitle: str,
    footer: str | None = None,
    title_y: float = 0.98,
    subtitle_y: float = 0.928,
) -> None:
    """Attach clean left-aligned editorial title, subtitle, and source footer (no em dashes)."""
    resolved_footer = (
        footer
        if footer is not None
        else (
            f"Source: {PHASE_CONFIG['dataset_name']} | Gideon ML Lab: 02_HealthML "
            f"(Phase {ACTIVE_PHASE}) | Educational research only; not for clinical diagnosis."
        )
    )
    fig.suptitle(title, x=0.04, y=title_y, ha="left", fontsize=14.0, fontweight="bold", color=CHARCOAL)
    fig.text(0.04, subtitle_y, subtitle, ha="left", fontsize=9.8, color=MUTED_GRAY)
    fig.text(0.04, 0.012, resolved_footer, ha="left", fontsize=8.0, color="#64748B")


def save_fig(fig: Figure, out_path: Path, logger: Any | None = None) -> Path:
    """Save figure at 300 DPI with tight bounding box and close it cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if logger is not None:
        logger.info("Saved chart -> %s (%.1f KB)", out_path, out_path.stat().st_size / 1024.0)
    return out_path

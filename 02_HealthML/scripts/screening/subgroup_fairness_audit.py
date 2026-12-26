# ==============================================================================
# FILE: scripts/screening/subgroup_fairness_audit.py
# PURPOSE: Demographic & Intersectional Subgroup Fairness Auditor on Locked Test
#          (evaluating Sensitivity, False-Negative Rate, Specificity, PR-AUC,
#          and Calibration Error across Sex, Age Brackets, and Sex x Age)
# ==============================================================================

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    AGE_GROUP_COL,
    CLINICAL_DISCLAIMER,
    PHASE_CONFIG,
    SEX_COL,
    SEX_LABELS,
    SUBGROUP_FAIRNESS_CSV,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.evaluation.fairness import audit_subgroup_fairness
from scripts.evaluation.metrics import compute_binary_metrics
from scripts.models.common import load_active_split, predict_calibrated_from_artifact
from scripts.screening.common import load_champion_or_best
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner

AGE_ORDER = ["<45", "45-54", "55-64", "65+"]


def _audit_intersectional(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Evaluate intersectional Sex x Age Group cells (minimum n >= 20)."""
    sex_labels = np.array([SEX_LABELS.get(int(v), str(v)) for v in test_df[SEX_COL].to_numpy()])
    age_labels = np.array([str(v) for v in test_df[AGE_GROUP_COL].to_numpy()])
    present_ages = [a for a in AGE_ORDER if a in set(age_labels)]

    rows: list[dict[str, Any]] = []
    for sex_lbl in ("Female", "Male"):
        for age_lbl in present_ages:
            mask = (sex_labels == sex_lbl) & (age_labels == age_lbl)
            cnt = int(np.sum(mask))
            if cnt < 20:
                continue
            m = compute_binary_metrics(y_test[mask], p_test[mask], threshold=threshold)
            rows.append(
                {
                    "sex_label": sex_lbl,
                    "age_group": age_lbl,
                    "subgroup": f"{sex_lbl} | {age_lbl}",
                    "n": cnt,
                    "prevalence": round(float(np.mean(y_test[mask])), 4),
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "brier_score": m["brier_score"],
                    "ece": m["ece"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "fn_rate": m["fn_rate"],
                    "ppv": m["ppv"],
                    "fn_count": int(m["fn"]),
                }
            )

    if rows:
        max_sens = max(float(r["sensitivity"]) for r in rows)
        for r in rows:
            gap = round(max_sens - float(r["sensitivity"]), 4)
            r["sensitivity_gap"] = gap
            r["fairness_flag"] = "HIGH DISPARITY" if gap >= 0.12 else ("WARN" if gap >= 0.06 else "OK")
    return pd.DataFrame(rows)


def _write_markdown_fairness_report(
    champion_name: str,
    threshold: float,
    fair_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    out_md: Path,
) -> None:
    lines: list[str] = [
        f"# 02_HealthML: Phase {ACTIVE_PHASE} Subgroup Fairness and Error Audit",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Dataset:** {PHASE_CONFIG['dataset_name']}",
        f"- **Audited Model:** `{champion_name}` at Validation-tuned screening threshold `{threshold:.3f}`",
        "",
        "## 1. Marginal Subgroup Performance (Sex and Age Bracket)",
        "",
        "| Axis | Subgroup | Patients (n) | CVD Prevalence | PR-AUC | Brier | ECE | Sensitivity | False-Neg Rate | Specificity | Gap vs Best | Flag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in fair_df.to_dict(orient="records"):
        lines.append(
            f"| {r['axis']} | {r['subgroup']} | {int(r['n']):,} | {float(r['prevalence'])*100:.1f}% | "
            f"{float(r['pr_auc']):.4f} | {float(r['brier_score']):.4f} | {float(r['ece']):.4f} | "
            f"{float(r['sensitivity'])*100:.1f}% | {float(r['fn_rate'])*100:.1f}% | "
            f"{float(r['specificity'])*100:.1f}% | {float(r['sensitivity_gap'])*100:.1f} pp | {r['fairness_flag']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Intersectional Performance (Sex by Age Bracket)",
            "",
            "| Intersectional Group | Patients (n) | CVD Prevalence | PR-AUC | Brier | Sensitivity | False-Neg Rate | Specificity | Flag |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in inter_df.to_dict(orient="records"):
        lines.append(
            f"| {r['subgroup']} | {int(r['n']):,} | {float(r['prevalence'])*100:.1f}% | "
            f"{float(r['pr_auc']):.4f} | {float(r['brier_score']):.4f} | "
            f"{float(r['sensitivity'])*100:.1f}% | {float(r['fn_rate'])*100:.1f}% | "
            f"{float(r['specificity'])*100:.1f}% | {r['fairness_flag']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Clinical Screening Interpretation and Limitations",
            "",
            "1. **Base-rate effect on single global thresholds:** Because baseline cardiovascular prevalence rises sharply with age, a single global probability threshold naturally yields higher sensitivity (and lower specificity) in older cohorts while producing more conservative sensitivity in younger `<45` adults whose predicted probabilities cluster below the global cutoff.",
            "2. **Calibration vs. operating threshold:** Compare `ECE` and `Brier` across groups alongside `Sensitivity`. Well-calibrated probabilities (`ECE < 0.03`) mean predicted risk percentages remain honest within each demographic group even when a uniform cutoff produces different referral rates.",
            f"3. **Scope notice:** {CLINICAL_DISCLAIMER}",
            "",
        ]
    )
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_project_dirs()
    log_name = phase_log_stem("subgroup_fairness_audit")
    logger = get_file_logger("subgroup_fairness_audit", log_name)
    t0 = time.perf_counter()

    champion = load_champion_or_best()
    split = load_active_split()
    thr = float(champion["thresholds"]["screening_threshold"])
    p_test = predict_calibrated_from_artifact(champion, split.X_test)

    print_banner(
        f"subgroup_fairness_audit.py: Locked Test Fairness & False-Negative Audit | {PHASE_CONFIG['short_label']}",
        [
            f"[cyan]Champion Model:[/cyan] {champion['display_name']} | Locked Test n = {len(split.y_test):,}",
            f"[cyan]Operating Threshold:[/cyan] {thr:.3f} (Validation-calibrated >=90% overall Sensitivity)",
        ],
        border_style="bright_cyan",
    )

    fair_df = audit_subgroup_fairness(
        df_eval=split.test_df,
        y_true=split.y_test,
        y_prob=p_test,
        threshold=thr,
    )
    inter_df = _audit_intersectional(
        test_df=split.test_df,
        y_test=split.y_test,
        p_test=p_test,
        threshold=thr,
    )

    inter_csv = phase_report_path("intersectional_fairness", ext="csv")
    report_md = phase_report_path("subgroup_fairness_report", ext="md")
    fair_df.to_csv(SUBGROUP_FAIRNESS_CSV, index=False)
    inter_df.to_csv(inter_csv, index=False)
    _write_markdown_fairness_report(str(champion["display_name"]), thr, fair_df, inter_df, report_md)
    logger.info("Saved fairness CSVs=%s, %s | report=%s", SUBGROUP_FAIRNESS_CSV, inter_csv, report_md)

    elapsed = time.perf_counter() - t0
    table = make_table(
        f"Phase {ACTIVE_PHASE} Marginal Subgroup Fairness Audit ({elapsed:.2f}s)",
        [
            ("Axis", "left", "cyan"),
            ("Subgroup", "left", "bold white"),
            ("Test n", "right", "dim"),
            ("Prevalence", "right", "white"),
            ("PR-AUC", "right", "green"),
            ("ECE", "right", "yellow"),
            ("Sensitivity", "right", "bold white"),
            ("FN Rate", "right", "magenta"),
            ("Specificity", "right", "white"),
            ("Status", "center", "bold"),
        ],
    )
    for r in fair_df.to_dict(orient="records"):
        flag = str(r["fairness_flag"])
        badge = (
            "[green]OK[/green]"
            if flag in ("OK", "BASELINE")
            else ("[yellow]WARN[/yellow]" if flag == "WARN" else "[red]HIGH DISPARITY[/red]")
        )
        table.add_row(
            str(r["axis"]),
            str(r["subgroup"]),
            f"{int(r['n']):,}",
            f"{float(r['prevalence']) * 100:.1f}%",
            f"{float(r['pr_auc']):.4f}",
            f"{float(r['ece']):.4f}",
            f"{float(r['sensitivity']) * 100:.1f}%",
            f"{float(r['fn_rate']) * 100:.1f}%",
            f"{float(r['specificity']) * 100:.1f}%",
            badge,
        )

    console.print()
    console.print(table)
    console.print(f"[bold green]Saved marginal CSV       ->[/bold green] {SUBGROUP_FAIRNESS_CSV.relative_to(PROJECT_ROOT)}")
    console.print(f"[bold green]Saved intersectional CSV ->[/bold green] {inter_csv.relative_to(PROJECT_ROOT)}")
    console.print(f"[bold green]Saved Markdown audit     ->[/bold green] {report_md.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

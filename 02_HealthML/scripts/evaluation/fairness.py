# ==============================================================================
# FILE: scripts/evaluation/fairness.py
# PURPOSE: Subgroup Fairness & False-Negative Disparity Auditor across
#          demographic groups (sex, age_group) for responsible clinical ML
# ==============================================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.config import AGE_GROUP_COL, SEX_COL, SEX_LABELS
from scripts.evaluation.metrics import compute_binary_metrics


def audit_subgroup_fairness(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    group_cols: tuple[str, ...] = (SEX_COL, AGE_GROUP_COL),
) -> pd.DataFrame:
    """
    Evaluate discrimination, calibration, Sensitivity, Specificity, and False-Negative
    Rate across every subgroup, flagging Sensitivity disparities > 5% / > 10%.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    rows: list[dict[str, object]] = []

    # Overall baseline row
    overall = compute_binary_metrics(y_t, p, threshold=threshold)
    rows.append(
        {
            "axis": "Overall",
            "subgroup": "All Patients",
            "n": len(y_t),
            "prevalence": round(float(np.mean(y_t)), 4),
            "pr_auc": overall["pr_auc"],
            "roc_auc": overall["roc_auc"],
            "brier_score": overall["brier_score"],
            "ece": overall["ece"],
            "sensitivity": overall["sensitivity"],
            "specificity": overall["specificity"],
            "fn_rate": overall["fn_rate"],
            "ppv": overall["ppv"],
            "fn_count": int(overall["fn"]),
            "sensitivity_gap": 0.0,
            "fairness_flag": "BASELINE",
        }
    )

    for col in group_cols:
        if col not in df_eval.columns:
            continue

        raw_vals = df_eval[col].to_numpy()
        if col == SEX_COL:
            labels = np.array([SEX_LABELS.get(int(v), str(v)) for v in raw_vals])
            unique_groups = ["Female", "Male"]
            unique_groups = [g for g in unique_groups if g in set(labels)]
        else:
            labels = np.array([str(v) for v in raw_vals])
            preferred = ["<45", "45-54", "55-64", "65+"]
            present = set(labels)
            unique_groups = [g for g in preferred if g in present] + sorted(present - set(preferred))

        axis_rows: list[dict[str, object]] = []
        for grp in unique_groups:
            mask = labels == grp
            cnt = int(np.sum(mask))
            if cnt < 10:
                continue
            m = compute_binary_metrics(y_t[mask], p[mask], threshold=threshold)
            axis_rows.append(
                {
                    "axis": col,
                    "subgroup": grp,
                    "n": cnt,
                    "prevalence": round(float(np.mean(y_t[mask])), 4),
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

        if axis_rows:
            max_sens = max(float(str(r["sensitivity"])) for r in axis_rows)
            for r in axis_rows:
                gap = round(max_sens - float(str(r["sensitivity"])), 4)
                r["sensitivity_gap"] = gap
                if gap >= 0.10:
                    r["fairness_flag"] = "HIGH DISPARITY"
                elif gap >= 0.05:
                    r["fairness_flag"] = "WARN"
                else:
                    r["fairness_flag"] = "OK"
                rows.append(r)

    return pd.DataFrame(rows)

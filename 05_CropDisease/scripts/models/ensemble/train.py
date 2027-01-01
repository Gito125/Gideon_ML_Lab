# ==============================================================================
# FILE: scripts/models/ensemble/train.py
# PURPOSE: Combine top diverse deep vision families via calibrated logit
#          ensembling (Equal Logit Soft-Vote, Optimal Simplex Logit Blend,
#          and Balanced Logistic Meta-Stacker), select overall Champion
#          strictly by Validation Macro-F1 (tie-broken by Val Log Loss),
#          compute data-efficiency learning curve, and emit
#          reports/generated/test_finalists_summary_phase{1,2}.json.
# ==============================================================================

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    LEARNING_CURVE_CSV,
    MODELS_DIR,
    NUM_CLASSES,
    PHASE_CONFIG,
    PROBLEM_STATEMENT,
    PROJECT_NAME,
    PROJECT_SLUG,
    RANDOM_SEED,
    RESEARCH_QUESTION,
    TEST_FINALISTS_SUMMARY_JSON,
    embedding_cache_path,
    model_artifact_path,
    model_checkpoint_path,
    oof_predictions_path,
    phase_log_stem,
)
from scripts.evaluation.calibration import probs_to_logits
from scripts.evaluation.splits import load_vision_splits
from scripts.models.common import evaluate_and_record_from_logits
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def _load_logits(slug: str, phase: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(oof_predictions_path(slug, phase=phase))
    lcols = [f"logit_{k}" for k in range(NUM_CLASSES)]
    val_l = df[df["split"] == "val"][lcols].to_numpy(dtype=float)
    test_l = df[df["split"] == "test"][lcols].to_numpy(dtype=float)
    return val_l, test_l


def _optimize_logit_weights(val_logits_list: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    k = len(val_logits_list)
    w0 = np.full(k, 1.0 / k, dtype=float)

    def nll_obj(w: np.ndarray) -> float:
        comb = sum(w[i] * val_logits_list[i] for i in range(k))
        probs = softmax(comb, axis=1)
        p_true = np.clip(probs[np.arange(len(y_val)), y_val], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(
        nll_obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / max(float(np.sum(w)), 1e-8)


def _compute_embedding_learning_curve(splits: Any, phase: str) -> pd.DataFrame:
    """Label-efficiency learning curve (10%..100% training labels) on best available embedding cache."""
    chosen_npz = None
    chosen_name = ""
    for fam, spec in BACKBONE_REGISTRY.items():
        p = embedding_cache_path(spec["slug"], phase=phase)
        if p.exists():
            chosen_npz = p
            chosen_name = spec["timm_name"]
            break
    if chosen_npz is None:
        return pd.DataFrame()

    with np.load(chosen_npz, allow_pickle=False) as d:
        emb = d["embeddings"]
        ids = d["image_ids"]
    idx_map = {str(iid): i for i, iid in enumerate(ids)}

    X_va = emb[[idx_map[str(i)] for i in splits.val["image_id"]]]
    y_va = splits.val["label"].to_numpy(dtype=int)
    X_te = emb[[idx_map[str(i)] for i in splits.test["image_id"]]]
    y_te = splits.test["label"].to_numpy(dtype=int)

    from scripts.config import CLASS_NAMES
    from scripts.evaluation.metrics import compute_classification_metrics
    from sklearn.preprocessing import StandardScaler

    rows = []
    for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
        sub_tr = pd.concat(
            [
                g.sample(max(2, int(round(len(g) * frac))), random_state=RANDOM_SEED)
                for _, g in splits.train.groupby("label", sort=True)
            ],
            ignore_index=True,
        )
        X_tr = emb[[idx_map[str(i)] for i in sub_tr["image_id"]]]
        y_tr = sub_tr["label"].to_numpy(dtype=int)
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)
        clf.fit(sc.transform(X_tr), y_tr)
        vm = compute_classification_metrics(y_va, clf.predict_proba(sc.transform(X_va)), CLASS_NAMES)
        tm = compute_classification_metrics(y_te, clf.predict_proba(sc.transform(X_te)), CLASS_NAMES)
        rows.append(
            {
                "phase": phase,
                "backbone": chosen_name,
                "train_fraction": frac,
                "n_train_images": len(sub_tr),
                "val_macro_f1": vm["macro_f1"],
                "test_macro_f1": tm["macro_f1"],
                "val_log_loss": vm["log_loss"],
                "test_log_loss": tm["log_loss"],
            }
        )
    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(LEARNING_CURVE_CSV, index=False)
    return lc_df


def run_ensemble_and_finalists(phase: str = ACTIVE_PHASE) -> dict[str, Any]:
    logger = get_file_logger(__name__, phase_log_stem("train_ensemble", phase))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print_banner(
        f"{PROJECT_NAME} - Multi-Architecture Ensembling & Champion Selection (Phase {phase})",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )

    if not LEADERBOARD_CSV.exists():
        raise FileNotFoundError(f"Missing {LEADERBOARD_CSV}. Train base vision models first.")

    lb = pd.read_csv(LEADERBOARD_CSV)
    sub = lb[lb["phase"].astype(str) == str(phase)].copy()
    singles = sub[~sub["family"].isin(["Baselines", "Ensemble"])].sort_values(
        ["val_macro_f1", "val_log_loss"], ascending=[False, True]
    )
    if singles.empty:
        raise ValueError(f"No trained non-baseline models found for phase={phase}.")

    # Prefer fine-tuned CNN/ViT models for ensembling; fall back to probes/classical if needed
    deep_ft = singles[~singles["family"].isin(["Classical CV", "Linear Probes"])]
    pool = deep_ft if len(deep_ft) >= 2 else singles
    top_diverse = pool.drop_duplicates(subset=["family"], keep="first").head(5)
    member_slugs = [str(s) for s in top_diverse["slug"].tolist() if oof_predictions_path(str(s), phase).exists()]
    if len(member_slugs) < 2:
        member_slugs = [str(s) for s in singles["slug"].head(3).tolist() if oof_predictions_path(str(s), phase).exists()]

    splits = load_vision_splits(phase)
    y_va = splits.val["label"].to_numpy(dtype=int)

    val_l_list, test_l_list = [], []
    for s in member_slugs:
        vl, tl = _load_logits(s, phase)
        # Normalize logit scale per member via unit-std centering before blending
        vl = (vl - vl.mean(axis=1, keepdims=True)) / max(float(vl.std()), 1e-6)
        tl = (tl - tl.mean(axis=1, keepdims=True)) / max(float(tl.std()), 1e-6)
        val_l_list.append(vl)
        test_l_list.append(tl)

    # 1. Equal-weight logit soft-vote
    w_eq = np.full(len(member_slugs), 1.0 / len(member_slugs))
    eq_va = sum(w_eq[i] * val_l_list[i] for i in range(len(member_slugs)))
    eq_te = sum(w_eq[i] * test_l_list[i] for i in range(len(member_slugs)))

    # 2. Optimal simplex-weighted logit blend
    w_opt = _optimize_logit_weights(val_l_list, y_va)
    opt_va = sum(w_opt[i] * val_l_list[i] for i in range(len(member_slugs)))
    opt_te = sum(w_opt[i] * test_l_list[i] for i in range(len(member_slugs)))

    # 3. Balanced Logistic Meta-Stacker on concatenated member logits
    X_meta_va = np.hstack(val_l_list)
    X_meta_te = np.hstack(test_l_list)
    meta_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)
    meta_clf.fit(X_meta_va, y_va)
    st_va = probs_to_logits(meta_clf.predict_proba(X_meta_va))
    st_te = probs_to_logits(meta_clf.predict_proba(X_meta_te))

    ens_specs = [
        ("ensemble_logit_softvote", "Ensemble: Multi-Backbone Equal Logit Soft-Vote", eq_va, eq_te, w_eq, None),
        ("ensemble_optimal_weighted", "Ensemble: Optimal Weighted Multi-Backbone", opt_va, opt_te, w_opt, None),
        ("ensemble_stacking_logit", "Ensemble: Stacking (Balanced Logit-OOF)", st_va, st_te, None, meta_clf),
    ]

    ens_results: list[dict[str, Any]] = []
    for slug, disp, vl, tl, w_vec, m_clf in ens_specs:
        eval_out, scaler = evaluate_and_record_from_logits(
            slug, disp, "Ensemble", splits, vl, tl, 0.2,
            {"members": member_slugs}, phase=phase, logger=logger,
        )
        ens_results.append(
            {
                "slug": slug,
                "display_name": disp,
                "temperature": scaler.temperature,
                "weights": w_vec.tolist() if w_vec is not None else None,
                "meta_model": m_clf,
                **eval_out,
            }
        )

    best_single_row = singles.iloc[0]
    best_ens = sorted(
        ens_results,
        key=lambda r: (-r["val_metrics"]["macro_f1"], r["val_metrics"]["log_loss"]),
    )[0]

    # Best fine-tuned single PyTorch backbone (always exported to standalone ONNX in diagnostics!)
    best_ft_slug = str(deep_ft.iloc[0]["slug"]) if not deep_ft.empty else None
    best_ft_ckpt = str(model_checkpoint_path(best_ft_slug, phase, tag="best").name) if best_ft_slug else None

    if (
        best_ens["val_metrics"]["macro_f1"],
        -best_ens["val_metrics"]["log_loss"],
    ) >= (
        float(best_single_row["val_macro_f1"]),
        -float(best_single_row["val_log_loss"]),
    ):
        champ_slug = str(best_ens["slug"])
        champ_name = str(best_ens["display_name"])
        champ_role = "Best Ensemble"
        champ_val_m = best_ens["val_metrics"]
        champ_test_m = best_ens["test_metrics"]
        champ_preds = pd.read_parquet(oof_predictions_path(champ_slug, phase=phase))
    else:
        champ_slug = str(best_single_row["slug"])
        champ_name = str(best_single_row["display_name"])
        champ_role = "Best Single Model"
        champ_preds = pd.read_parquet(oof_predictions_path(champ_slug, phase=phase))
        # Re-read full metrics from its prediction parquet
        from scripts.config import CLASS_NAMES
        from scripts.evaluation.metrics import compute_classification_metrics
        pcols = [f"prob_{k}" for k in range(NUM_CLASSES)]
        va_p = champ_preds[champ_preds["split"] == "val"]
        te_p = champ_preds[champ_preds["split"] == "test"]
        champ_val_m = compute_classification_metrics(va_p["label"].to_numpy(int), va_p[pcols].to_numpy(float), CLASS_NAMES)
        champ_test_m = compute_classification_metrics(te_p["label"].to_numpy(int), te_p[pcols].to_numpy(float), CLASS_NAMES)

    champ_preds.to_parquet(oof_predictions_path("champion", phase=phase), index=False)
    joblib.dump(
        {
            "slug": champ_slug,
            "display_name": champ_name,
            "role": champ_role,
            "phase": phase,
            "member_slugs": member_slugs,
            "best_finetuned_backbone_slug": best_ft_slug,
            "best_finetuned_checkpoint": best_ft_ckpt,
            "ensemble_weights": best_ens["weights"] if champ_role == "Best Ensemble" else None,
            "ensemble_meta_model": best_ens["meta_model"] if champ_role == "Best Ensemble" else None,
            "temperature": best_ens["temperature"] if champ_role == "Best Ensemble" else float(best_single_row["temperature"]),
            "val_metrics": champ_val_m,
            "test_metrics": champ_test_m,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        model_artifact_path("champion", phase=phase),
    )

    _compute_embedding_learning_curve(splits, phase=phase)

    # Assemble standardized test_finalists_summary_phase{1,2}.json
    finalists: list[dict[str, Any]] = []
    for role_label, fam_filter in [
        ("Baseline Floor", ["Baselines"]),
        ("Best Classical CV", ["Classical CV"]),
        ("Best Frozen Representation Probe", ["Linear Probes"]),
        ("Best Fine-Tuned Deep Backbone", ["MobileNet", "ResNet", "DenseNet", "EfficientNet", "ConvNeXt", "VisionTransformer"]),
    ]:
        f_sub = sub[sub["family"].isin(fam_filter)].sort_values(["val_macro_f1", "val_log_loss"], ascending=[False, True])
        if not f_sub.empty:
            r = f_sub.iloc[0]
            finalists.append(
                {
                    "role": role_label,
                    "slug": str(r["slug"]),
                    "display_name": str(r["display_name"]),
                    "family": str(r["family"]),
                    "temperature": float(r["temperature"]),
                    "val_metrics": {
                        "macro_f1": float(r["val_macro_f1"]),
                        "balanced_accuracy": float(r["val_bal_acc"]),
                        "accuracy": float(r["val_accuracy"]),
                        "log_loss": float(r["val_log_loss"]),
                        "ece": float(r["val_ece"]),
                    },
                    "test_metrics": {
                        "macro_f1": float(r["test_macro_f1"]),
                        "balanced_accuracy": float(r["test_bal_acc"]),
                        "accuracy": float(r["test_accuracy"]),
                        "log_loss": float(r["test_log_loss"]),
                        "brier_score": float(r["test_brier"]),
                        "ece": float(r["test_ece"]),
                        "minority_min_recall": float(r["test_min_recall"]),
                    },
                }
            )

    finalists.append(
        {
            "role": "Best Ensemble",
            "slug": str(best_ens["slug"]),
            "display_name": str(best_ens["display_name"]),
            "family": "Ensemble",
            "temperature": best_ens["temperature"],
            "members": member_slugs,
            "val_metrics": {k: v for k, v in best_ens["val_metrics"].items() if not isinstance(v, (dict, list))},
            "test_metrics": best_ens["test_metrics"],
        }
    )

    summary = {
        "project_slug": PROJECT_SLUG,
        "phase": str(phase),
        "phase_name": PHASE_CONFIG["name"],
        "short_label": PHASE_CONFIG["short_label"],
        "problem_statement": PROBLEM_STATEMENT,
        "research_question": RESEARCH_QUESTION,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "split_summary": {
            "n_train": int(len(splits.train)),
            "n_val": int(len(splits.val)),
            "n_test": int(len(splits.test)),
            "split_method": "Perceptual-hash (phash) grouped Stratified 70/15/15 split (zero hash overlap)",
        },
        "primary_metric": "macro_f1",
        "champion_slug": champ_slug,
        "champion_display_name": champ_name,
        "champion_role": champ_role,
        "best_single_deep_backbone_slug": best_ft_slug,
        "finalists": finalists,
    }
    TEST_FINALISTS_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    table = make_table(
        f"Finalists & Champion (Phase {phase} - Selected by Val Macro-F1)",
        [
            ("Role", "left", "dim"),
            ("Model", "left", "bold cyan"),
            ("Val Macro-F1", "right", "bold green"),
            ("Test Macro-F1", "right", "bold yellow"),
            ("Test Top-1", "right", "white"),
            ("Test ECE", "right", "magenta"),
        ],
    )
    for f in finalists:
        mark = " *" if f["slug"] == champ_slug else ""
        table.add_row(
            str(f["role"]),
            f"{f['display_name']}{mark}",
            f"{f['val_metrics']['macro_f1']:.4f}",
            f"{f['test_metrics']['macro_f1']:.4f}",
            f"{f['test_metrics']['accuracy']:.4f}",
            f"{f['test_metrics']['ece']:.4f}",
        )
    console.print(table)
    console.print(f"[bold green]Champion bundle saved:[/bold green] {model_artifact_path('champion', phase)}")
    return summary


if __name__ == "__main__":
    run_ensemble_and_finalists()

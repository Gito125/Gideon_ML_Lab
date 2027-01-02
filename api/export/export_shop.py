"""Export ShopML (03_ShopML Phases 1, 2 & 3) static JSON files for the web interface.

Reads from 03_ShopML/ (read-only), verifies full-test Discovery NDCG@10 against
the saved test summaries, fits softmax temperature on validation 4-item sets
(drawn by the exact popularity-weighted decoy rule) to record the calibration
decision, exports up to 500 anonymised test shoppers per dataset (seed=42, zero
user IDs, zero review text), and generates catalog + prepared cart examples via
ShopEngine.
"""

from __future__ import annotations

import json
import math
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
from scipy.optimize import minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOP_ROOT = REPO_ROOT / "03_ShopML"
OUT_DIR = REPO_ROOT / "web/public/data/shop"
CHARTS_DIR = OUT_DIR / "charts"

sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
for p in (str(SHOP_ROOT), str(SHOP_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from api.serve.shop_engine import ShopEngine, clean_price, clean_title  # noqa: E402

SAMPLE_SIZE = 500
SAMPLE_SEED = 42
CATALOG_SIZE = 48

DATASET_SPECS = [
    ("1", "retail", "Online retail"),
    ("2", "beauty", "Beauty"),
    ("3", "appliances", "Appliances"),
]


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
        "project": "03_ShopML",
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


def _softmax_rows(scores: np.ndarray, temp: float) -> np.ndarray:
    scaled = scores / max(temp, 1e-3)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _ece_multiclass(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    p_flat = probs.ravel()
    y_flat = one_hot.ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(p_flat)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_flat >= lo) & (p_flat <= hi if i == n_bins - 1 else p_flat < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(p_flat[mask].mean()) - float(y_flat[mask].mean()))
    return float(ece)


def _draw_four_item_sets(
    eval_users: np.ndarray,
    discovery_targets: dict[int, set[int]],
    all_targets: dict[int, set[int]],
    seen_by_user: dict[int, set[int]],
    item_pop_counts: np.ndarray,
    seed: int,
    max_cases: int,
) -> list[tuple[int, int, list[int]]]:
    """Draw (user_idx, actual_pos_in_4, [item0, item1, item2, item3]) using popularity-weighted decoys."""
    rng = np.random.default_rng(seed)
    users = np.asarray(eval_users, dtype=np.int64)
    if len(users) > max_cases:
        users = np.sort(rng.choice(users, size=max_cases, replace=False))

    n_items = len(item_pop_counts)
    pop_weights = np.maximum(item_pop_counts.astype(np.float64), 0.0)
    if pop_weights.sum() <= 0:
        pop_weights = np.ones(n_items, dtype=np.float64)
    all_item_ids = np.arange(n_items, dtype=np.int64)

    drawn: list[tuple[int, int, list[int]]] = []
    for u in users:
        u_int = int(u)
        pos_items = sorted(discovery_targets.get(u_int, set()))
        if not pos_items:
            continue
        true_item = int(rng.choice(pos_items))
        forbidden = set(seen_by_user.get(u_int, set())) | set(all_targets.get(u_int, set()))
        forbidden.add(true_item)

        # Popularity-weighted decoy sampling without replacement
        w = pop_weights.copy()
        for f_idx in forbidden:
            if 0 <= f_idx < n_items:
                w[f_idx] = 0.0
        if (w > 0).sum() < 3:
            w = np.ones(n_items, dtype=np.float64)
            for f_idx in forbidden:
                if 0 <= f_idx < n_items:
                    w[f_idx] = 0.0
        probs = w / w.sum()
        decoys = rng.choice(all_item_ids, size=3, replace=False, p=probs).tolist()
        cands = [true_item] + [int(d) for d in decoys]
        order = rng.permutation(4)
        shuffled = [cands[int(i)] for i in order]
        actual_pos = shuffled.index(true_item)
        drawn.append((u_int, actual_pos, shuffled))
    return drawn


def _score_drawn_sets(est: Any, drawn: list[tuple[int, int, list[int]]]) -> np.ndarray:
    """Return (N, 4) raw ranker scores from est.score_all_items_batch in memory-safe batches."""
    n = len(drawn)
    out = np.zeros((n, 4), dtype=np.float64)
    batch_size = 128
    for start in range(0, n, batch_size):
        chunk = drawn[start : start + batch_size]
        u_arr = np.array([c[0] for c in chunk], dtype=np.int64)
        all_scores = est.score_all_items_batch(u_arr)
        for j, (_, _, cands) in enumerate(chunk):
            out[start + j] = all_scores[j, cands]
    return out


def _export_phase(
    phase: str,
    ds_key: str,
    ds_label: str,
    engine: ShopEngine,
) -> dict[str, Any]:
    os.environ["SHOP_PHASE"] = phase
    import scripts.config as cfg
    import scripts.evaluation.metrics as met
    import scripts.evaluation.splits as spl

    reload(cfg)
    reload(met)
    reload(spl)

    art = joblib.load(SHOP_ROOT / f"models/champion_phase{phase}.joblib")
    est = art["estimator"]
    split = spl.load_temporal_split()
    items_df = split.items_df
    gt_test = spl.build_ground_truth_window(split.train_val_df, split.test_df, split.n_users, split.n_items)

    # 1. Verify full-test Discovery NDCG@10 matches test_finalists_summary_phase{phase}.json
    eval_users = np.asarray(gt_test.eval_users_discovery, dtype=np.int64)
    if len(eval_users) > cfg.MAX_EVAL_USERS:
        rng = np.random.default_rng(cfg.RANDOM_SEED)
        eval_users = np.sort(rng.choice(eval_users, size=cfg.MAX_EVAL_USERS, replace=False))
    recs = est.recommend_for_users(eval_users, user_seen_items=gt_test.user_seen_items, k=20)
    m_test = met.compute_ranking_metrics_at_ks(eval_users, recs, gt_test.discovery_targets, k_values=cfg.K_VALUES)

    summary_json = json.loads(
        (SHOP_ROOT / f"reports/generated/test_finalists_summary_phase{phase}.json").read_text()
    )
    expected_ndcg = float(summary_json["best_hybrid_finalist"]["test_metrics"]["ndcg_at_10"])
    assert abs(m_test["ndcg_at_10"] - expected_ndcg) < 1e-4, (
        f"Shop P{phase} NDCG@10 mismatch: {m_test['ndcg_at_10']} vs {expected_ndcg}"
    )

    # 2. Fit softmax temperature on VALIDATION 4-item sets using the TRAIN-ONLY
    # artifact (hybrid_xgboost_ltr_phase{phase}.joblib) so validation history is
    # genuinely out-of-sample (champion_phase{phase}.joblib was refitted on train+val).
    val_only_art = joblib.load(SHOP_ROOT / f"models/hybrid_xgboost_ltr_phase{phase}.joblib")
    val_only_est = val_only_art["estimator"]

    gt_val = spl.build_ground_truth_window(split.train_df, split.val_df, split.n_users, split.n_items)
    val_drawn = _draw_four_item_sets(
        gt_val.eval_users_discovery,
        gt_val.discovery_targets,
        gt_val.all_targets,
        gt_val.user_seen_items,
        gt_val.item_history_counts,
        seed=SAMPLE_SEED,
        max_cases=min(400, len(gt_val.eval_users_discovery)),
    )
    val_raw_scores = _score_drawn_sets(val_only_est, val_drawn)
    val_y = np.array([c[1] for c in val_drawn], dtype=int)

    def _val_nll(temp: float) -> float:
        p = np.clip(_softmax_rows(val_raw_scores, temp), 1e-9, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(val_y)), val_y])))

    opt = minimize_scalar(_val_nll, bounds=(0.1, 50.0), method="bounded")
    best_temp = float(opt.x)
    val_probs = _softmax_rows(val_raw_scores, best_temp)
    val_ll = _val_nll(best_temp)
    val_ece = _ece_multiclass(val_probs, val_y)
    val_top1 = float(np.mean(np.argmax(val_raw_scores, axis=1) == val_y))
    # Calibration decision: Brier if val ECE <= 0.08 and val log-loss beats uniform (ln(4)=1.3863)
    scoring_mode = "brier" if (val_ece <= 0.08 and val_ll < math.log(4) - 0.01) else "top1"

    # 3. Draw up to 500 TEST 4-item cases (seed=42, zero user IDs, zero review text)
    test_drawn = _draw_four_item_sets(
        eval_users,
        gt_test.discovery_targets,
        gt_test.all_targets,
        gt_test.user_seen_items,
        gt_test.item_history_counts,
        seed=SAMPLE_SEED,
        max_cases=SAMPLE_SIZE,
    )
    test_raw_scores = _score_drawn_sets(est, test_drawn)
    test_probs = _softmax_rows(test_raw_scores, best_temp)
    test_y = np.array([c[1] for c in test_drawn], dtype=int)
    test_top1 = float(np.mean(np.argmax(test_raw_scores, axis=1) == test_y))
    test_brier = float(np.mean(np.sum((test_probs - np.eye(4)[test_y]) ** 2, axis=1)))

    # Pre-index recent user history (titles + categories only, max 5 items)
    hist_grouped = (
        split.train_val_df.sort_values("timestamp")
        .groupby("user_idx")["item_idx"]
        .apply(lambda s: list(dict.fromkeys(s.tolist()))[-5:])
        .to_dict()
    )

    letters = ["A", "B", "C", "D"]
    cases: list[dict[str, Any]] = []
    for idx_case, (u_int, actual_pos, cands) in enumerate(test_drawn):
        hist_ids = hist_grouped.get(u_int, [])
        history_items = [
            {
                "title": clean_title(items_df.iloc[int(i)]["title"]),
                "category": str(items_df.iloc[int(i)]["category"])
                if pd.notna(items_df.iloc[int(i)]["category"])
                else "General",
                "price": clean_price(items_df.iloc[int(i)]["unit_price"]),
            }
            for i in hist_ids
        ]
        options = []
        for pos_i, item_i in enumerate(cands):
            row = items_df.iloc[int(item_i)]
            options.append(
                {
                    "letter": letters[pos_i],
                    "item_idx": int(item_i),
                    "title": clean_title(row["title"]),
                    "category": str(row["category"]) if pd.notna(row["category"]) else "General",
                    "price": clean_price(row["unit_price"]),
                    "model_prob": round(float(test_probs[idx_case, pos_i]), 5),
                    "raw_score": round(float(test_raw_scores[idx_case, pos_i]), 4),
                }
            )
        cases.append(
            {
                "id": f"{ds_key}-{idx_case + 1:03d}",
                "shopper_label": f"Shopper {idx_case + 1}",
                "history": history_items,
                "options": options,
                "actual_index": int(actual_pos),
            }
        )

    calibration_record = {
        "scoring_mode": scoring_mode,
        "temperature": round(best_temp, 4),
        "val_n_cases": len(val_drawn),
        "val_log_loss": round(val_ll, 4),
        "val_ece": round(val_ece, 4),
        "val_top1_acc": round(val_top1, 4),
        "test_4item_top1_acc": round(test_top1, 4),
        "test_4item_brier": round(test_brier, 4),
        "uniform_log_loss": round(math.log(4), 4),
        "uniform_brier": 0.75,
        "note": (
            f"Softmax temperature T={best_temp:.2f} fitted out-of-sample (train-only model on "
            f"{len(val_drawn)} validation 4-item sets: val ECE {val_ece:.4f}, val log loss "
            f"{val_ll:.4f} vs 1.3863 uniform). "
            + (
                "Calibration passes (ECE <= 0.08 and beats uniform log loss); Challenge scores rounds by 4-class Brier."
                if scoring_mode == "brier"
                else "Validation log loss did not beat uniform (1.3863) under ultra-high sparsity; Challenge scores rounds right/wrong (top-1 pick)."
            )
        ),
    }

    _write_json(
        OUT_DIR / f"cases_{ds_key}.json",
        {
            "meta": _meta(
                [
                    f"03_ShopML/models/champion_phase{phase}.joblib",
                    f"03_ShopML/data/processed/items_clean_phase{phase}.parquet",
                    f"03_ShopML/data/processed/interactions_clean_phase{phase}.parquet",
                ],
                model_name=str(art["display_name"]),
                phase=int(phase),
                dataset_label=ds_label,
                seed=SAMPLE_SEED,
            ),
            "verified_full_test": {
                "n_eval_users": int(len(eval_users)),
                "n_catalog_items": int(split.n_items),
                "ndcg_at_10": round(float(m_test["ndcg_at_10"]), 5),
                "recall_at_10": round(float(m_test["recall_at_10"]), 5),
                "hit_rate_at_10": round(float(m_test["hit_rate_at_10"]), 5),
            },
            "calibration": calibration_record,
            "sample_size": len(cases),
            "cases": cases,
        },
    )
    print(
        f"[OK] cases_{ds_key}.json ({len(cases)} shoppers) | "
        f"NDCG@10={m_test['ndcg_at_10']:.5f} | T={best_temp:.2f}, valECE={val_ece:.4f}, mode={scoring_mode}"
    )

    # 4. Build browsable catalog (top 48 popular items) + 4 deterministic prepared carts via ShopEngine
    top_pop_idx = np.argsort(gt_test.item_history_counts)[::-1][:CATALOG_SIZE]
    catalog = []
    for idx in top_pop_idx:
        row = items_df.iloc[int(idx)]
        catalog.append(
            {
                "item_idx": int(idx),
                "title": clean_title(row["title"]),
                "category": str(row["category"]) if pd.notna(row["category"]) else "General",
                "price": clean_price(row["unit_price"]),
            }
        )

    cart_defs = [
        ("cart-1", "Single bestseller (#1)", [int(top_pop_idx[0])]),
        ("cart-2", "Two popular items (#1, #4)", [int(top_pop_idx[0]), int(top_pop_idx[3])]),
        ("cart-3", "Three-item basket (#2, #6, #11)", [int(top_pop_idx[1]), int(top_pop_idx[5]), int(top_pop_idx[10])]),
        ("cart-4", "Second-tier pair (#3, #9)", [int(top_pop_idx[2]), int(top_pop_idx[8])]),
        ("cart-5", "Mid-popularity pair (#16, #26)", [int(top_pop_idx[15]), int(top_pop_idx[25])]),
        ("cart-6", "Mixed 4-item basket (#5, #12, #20, #30)", [int(top_pop_idx[4]), int(top_pop_idx[11]), int(top_pop_idx[19]), int(top_pop_idx[29])]),
        ("cart-7", "Longer-tail pair (#36, #42)", [int(top_pop_idx[35]), int(top_pop_idx[41])]),
    ]
    prepared_carts = []
    for cid, clabel, citems in cart_defs:
        rec = engine.recommend(ds_key, citems, k=8)
        prepared_carts.append(
            {
                "id": cid,
                "label": clabel,
                "cart_items": [
                    {
                        "item_idx": i,
                        "title": clean_title(items_df.iloc[i]["title"]),
                        "category": str(items_df.iloc[i]["category"])
                        if pd.notna(items_df.iloc[i]["category"])
                        else "General",
                        "price": clean_price(items_df.iloc[i]["unit_price"]),
                    }
                    for i in citems
                ],
                "result": rec,
            }
        )

    return {
        "phase": int(phase),
        "key": ds_key,
        "label": ds_label,
        "summary_json": summary_json,
        "calibration": calibration_record,
        "n_catalog_items": int(split.n_items),
        "n_eval_users": int(len(eval_users)),
        "catalog": catalog,
        "prepared_carts": prepared_carts,
    }


def main() -> None:
    engine = ShopEngine()
    results: dict[str, dict[str, Any]] = {}
    for phase, ds_key, ds_label in DATASET_SPECS:
        results[ds_key] = _export_phase(phase, ds_key, ds_label, engine)

    # Export summary.json
    datasets_summary = {}
    for _, ds_key, ds_label in DATASET_SPECS:
        r = results[ds_key]
        sj = r["summary_json"]
        hyb = sj["best_hybrid_finalist"]["test_metrics"]
        pure = sj["best_pure_finalist"]["test_metrics"]
        pop = sj["baseline_popularity_test"]["metrics"]
        datasets_summary[ds_key] = {
            "dataset": ds_key,
            "label": ds_label,
            "champion_name": sj["champion_display_name"],
            "n_catalog_items": r["n_catalog_items"],
            "n_eval_users": r["n_eval_users"],
            "test_ndcg_at_10": hyb["ndcg_at_10"],
            "test_coverage_at_10": hyb["catalog_coverage_at_10"],
            "test_repeat_ndcg_at_10": hyb["repeat_inclusive_ndcg_at_10"],
            "best_pure_name": sj["best_pure_finalist"]["display_name"],
            "best_pure_ndcg_at_10": pure["ndcg_at_10"],
            "popularity_ndcg_at_10": pop["ndcg_at_10"],
            "calibration": r["calibration"],
        }

    _write_json(
        OUT_DIR / "summary.json",
        {
            "meta": _meta(
                [
                    "03_ShopML/reports/generated/test_finalists_summary_phase1.json",
                    "03_ShopML/reports/generated/test_finalists_summary_phase2.json",
                    "03_ShopML/reports/generated/test_finalists_summary_phase3.json",
                ],
                model_name="Two-Stage XGBoost Hybrid LTR",
                phase="1, 2 & 3",
                dataset_label="Online retail, Beauty & Appliances",
            ),
            "datasets": datasets_summary,
            "research": {
                "problem": "Real e-commerce catalogues are 98.4% to 99.999% sparse and suffer from constant new-item churn, causing popularity baselines to repeat bestsellers while pure collaborative filtering ignores zero-history cold products.",
                "research_question": "Does a two-stage hybrid recommender (multi-source Stage-1 retrieval with reserved content slots plus out-of-time Stage-2 XGBRanker) outperform popularity, pure content, and pure collaborative models on strict new-item discovery (NDCG@10) and catalog coverage across contrasting retail sparsity regimes?",
                "test_finding": "Confirmed across all three locked temporal test splits. Two-Stage XGBoost Hybrid LTR beats both global popularity and the best pure baseline on Online retail (0.1202 vs 0.0385 Pop / 0.0761 User-User CF, 20.8% Cov@10), Beauty (0.0342 vs 0.0007 Pop / 0.0083 Trending, 23.9% Cov@10), and Appliances (0.0439 vs 0.0107 Pop / 0.0289 ALS, 29.2% Cov@10).",
                "limitations": [
                    "Absolute discovery NDCG@10 remains modest under 99.999% sparsity (Beauty 0.0342, Appliances 0.0439); relative percent lifts over near-zero popularity (0.0007) must never be shown without absolute scores.",
                    "Under ultra-high sparsity on Beauty, validation temperature calibration did not beat uniform log loss (1.3911 vs 1.3863), so the 4-item challenge scores Beauty rounds by top-1 pick instead of Brier score.",
                    "Offline Top-K ranking measures historical purchase alignment only, without live session clickstream, price elasticity, inventory state, or online A/B conversion testing.",
                    "Generic per-item text explanations collapsed to identical boilerplate across top-ranked items and are intentionally omitted in favor of rank, category, price, and ranker score.",
                ],
            },
            "pipeline_steps": [
                {"id": "01", "label": "Raw interactions", "detail": "Online Retail II (1.07M), Amazon Beauty (701k), Appliances (2.13M)"},
                {"id": "02", "label": "Clean & deduplicate", "detail": "Valid timestamps, positive quantities, canonical item/user indices"},
                {"id": "03", "label": "Item & user features", "detail": "TF-IDF + 48-d SVD text, 30d/90d velocity, price tiers, repeat rates"},
                {"id": "04", "label": "Chronological split", "detail": "Strict temporal Train / Val / Locked Test; 82/18 out-of-time LTR split"},
                {"id": "05", "label": "Stage 1 retrieval", "detail": "ALS, BM25 item-KNN, SVD CF, Co-purchase, Content SVD & Trending (Top-100)"},
                {"id": "06", "label": "Stage 2 XGBRanker", "detail": "24-feature learning-to-rank (rank:ndcg) with 12 reserved content slots"},
                {"id": "07", "label": "Offline audit", "detail": "Discovery NDCG@10, catalog coverage, cold-start slices & exposure Gini"},
            ],
        },
    )
    print("[OK] summary.json")

    # Export examples.json (catalog + prepared carts per dataset)
    _write_json(
        OUT_DIR / "examples.json",
        {
            "meta": _meta(
                [
                    "03_ShopML/models/champion_phase1.joblib",
                    "03_ShopML/models/champion_phase2.joblib",
                    "03_ShopML/models/champion_phase3.joblib",
                ],
                model_name="Two-Stage XGBoost Hybrid LTR",
                phase="1, 2 & 3",
                dataset_label="Online retail, Beauty & Appliances",
            ),
            "selection_rule": "Top 48 items by training popularity for browsing; 4 deterministic carts per dataset scored via ShopEngine.recommend().",
            "retail": {"catalog": results["retail"]["catalog"], "carts": results["retail"]["prepared_carts"]},
            "beauty": {"catalog": results["beauty"]["catalog"], "carts": results["beauty"]["prepared_carts"]},
            "appliances": {"catalog": results["appliances"]["catalog"], "carts": results["appliances"]["prepared_carts"]},
        },
    )
    print("[OK] examples.json")

    # Export 4 charts across all 3 datasets
    lb_df = pd.read_csv(SHOP_ROOT / "reports/generated/model_leaderboard_all_phases.csv")

    ndcg_chart: dict[str, Any] = {}
    cov_chart: dict[str, Any] = {}
    cold_chart: dict[str, Any] = {}
    bias_chart: dict[str, Any] = {}

    for phase_str, ds_key, _ in DATASET_SPECS:
        p_int = int(phase_str)
        sub = lb_df[lb_df["phase"] == p_int].sort_values("val_ndcg_at_10", ascending=False)
        ndcg_chart[ds_key] = [
            {
                "name": str(r["display_name"]),
                "family": str(r["family"]),
                "ndcg_at_10": round(float(r["val_ndcg_at_10"]), 5),
                "recall_at_10": round(float(r["val_recall_at_10"]), 5),
            }
            for _, r in sub.iterrows()
        ]
        cov_chart[ds_key] = [
            {
                "name": str(r["display_name"]),
                "family": str(r["family"]),
                "ndcg_at_10": round(float(r["val_ndcg_at_10"]), 5),
                "coverage_at_10": round(float(r["val_catalog_coverage_at_10"]), 5),
                "exposure_gini": round(float(r["val_exposure_gini_at_10"]), 4),
            }
            for _, r in sub.iterrows()
        ]

        cs_df = pd.read_csv(SHOP_ROOT / f"reports/generated/cold_start_and_bias_audit_phase{phase_str}.csv")
        champ_cs = cs_df[
            (cs_df["model_name"].str.contains("Champion", case=False, na=False))
            & (cs_df["slice_dimension"] == "user_activity_tier")
        ]
        cold_chart[ds_key] = [
            {
                "group": str(r["slice_label"]),
                "n_users": int(r["n_users"]) if pd.notna(r["n_users"]) else 0,
                "ndcg_at_10": round(float(r["ndcg_at_10"]), 5) if pd.notna(r["ndcg_at_10"]) else 0.0,
                "hit_rate_at_10": round(float(r["hit_rate_at_10"]), 5) if pd.notna(r["hit_rate_at_10"]) else 0.0,
            }
            for _, r in champ_cs.iterrows()
        ]

        cs_json = json.loads(
            (SHOP_ROOT / f"reports/generated/cold_start_and_bias_audit_phase{phase_str}.json").read_text()
        )
        bias_chart[ds_key] = [
            {
                "model_name": str(r["model_name"]),
                "coverage_at_10": round(float(r["catalog_coverage_at_10"]), 5),
                "exposure_gini": round(float(r["exposure_gini_at_10"]), 4),
                "long_tail_share": round(float(r["long_tail_share_at_10"]), 5),
            }
            for r in cs_json.get("exposure_and_bias_summary", [])
        ]

    meta_charts = _meta(
        [
            "03_ShopML/reports/generated/model_leaderboard_all_phases.csv",
            "03_ShopML/reports/generated/cold_start_and_bias_audit_phase1.csv",
            "03_ShopML/reports/generated/cold_start_and_bias_audit_phase2.csv",
            "03_ShopML/reports/generated/cold_start_and_bias_audit_phase3.csv",
        ],
        model_name="All models",
        phase="1, 2 & 3",
        dataset_label="Online retail, Beauty & Appliances",
    )
    _write_json(CHARTS_DIR / "ndcg_vs_baselines.json", {"meta": meta_charts, **ndcg_chart})
    _write_json(CHARTS_DIR / "accuracy_vs_coverage.json", {"meta": meta_charts, **cov_chart})
    _write_json(CHARTS_DIR / "cold_start.json", {"meta": meta_charts, **cold_chart})
    _write_json(CHARTS_DIR / "popularity_bias.json", {"meta": meta_charts, **bias_chart})

    # 5. learning_curve.json
    lc_chart: dict[str, Any] = {}
    disc_rep_chart: dict[str, Any] = {}
    for phase_str, ds_key, _ in DATASET_SPECS:
        lc_df = pd.read_csv(SHOP_ROOT / f"reports/generated/learning_curve_phase{phase_str}.csv")
        lc_chart[ds_key] = [
            {
                "model": str(r["model_label"]),
                "fraction": round(float(r["history_fraction"]), 2),
                "events": int(r["history_events"]),
                "ndcg_at_10": round(float(r["test_ndcg_at_10"]), 5),
                "coverage_at_10": round(float(r["test_catalog_coverage_at_10"]), 5),
            }
            for _, r in lc_df.iterrows()
        ]
        sj = results[ds_key]["summary_json"]
        disc_rep_chart[ds_key] = [
            {
                "model": sj["baseline_popularity_test"]["display_name"],
                "discovery_ndcg": round(float(sj["baseline_popularity_test"]["metrics"]["ndcg_at_10"]), 5),
                "repeat_ndcg": round(float(sj["baseline_popularity_test"]["metrics"]["repeat_inclusive_ndcg_at_10"]), 5),
            },
            {
                "model": sj["best_pure_finalist"]["display_name"],
                "discovery_ndcg": round(float(sj["best_pure_finalist"]["test_metrics"]["ndcg_at_10"]), 5),
                "repeat_ndcg": round(float(sj["best_pure_finalist"]["test_metrics"]["repeat_inclusive_ndcg_at_10"]), 5),
            },
            {
                "model": sj["best_hybrid_finalist"]["display_name"],
                "discovery_ndcg": round(float(sj["best_hybrid_finalist"]["test_metrics"]["ndcg_at_10"]), 5),
                "repeat_ndcg": round(float(sj["best_hybrid_finalist"]["test_metrics"]["repeat_inclusive_ndcg_at_10"]), 5),
            },
        ]

    _write_json(CHARTS_DIR / "learning_curve.json", {"meta": meta_charts, **lc_chart})
    _write_json(CHARTS_DIR / "discovery_vs_repeat.json", {"meta": meta_charts, **disc_rep_chart})
    print("[OK] charts/*.json (6 charts)")
    print("[DONE] All ShopML static JSON exports written to", OUT_DIR)


if __name__ == "__main__":
    main()

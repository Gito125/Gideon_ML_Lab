# ==============================================================================
# FILE: scripts/feature_engineering/03_build_features.py
# PURPOSE: Build phase-scoped item content embeddings, Train-cutoff item & user
#          behavioral features, run automated 5-point temporal zero-leakage audit,
#          and export feature_bundle_phase{1|2}.joblib
# ==============================================================================

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    FEATURE_BUNDLE_JOBLIB,
    ITEM_FEATURES_PARQUET,
    PHASE_CONFIG,
    TIMESTAMP_COL,
    USER_FEATURES_PARQUET,
    ensure_project_dirs,
    phase_log_stem,
    phase_report_path,
)
from scripts.evaluation.splits import load_temporal_split
from scripts.feature_engineering import (
    compute_item_historical_features,
    compute_user_historical_features,
    fit_item_content_representations,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_table, print_banner


def run_temporal_leakage_audit(
    split_train_df: pd.DataFrame,
    split_val_df: pd.DataFrame,
    split_test_df: pd.DataFrame,
    train_cutoff_utc: pd.Timestamp,
    item_feat_df: pd.DataFrame,
    user_feat_df: pd.DataFrame,
) -> dict[str, bool]:
    """Execute 5 strict assertions verifying zero Validation/Test timestamps leaked."""
    checks: dict[str, bool] = {}

    # 1. Strict timestamp ordering across splits
    max_train_ts = cast(pd.Timestamp, pd.Timestamp(cast(Any, split_train_df[TIMESTAMP_COL].max())))
    min_val_ts = cast(pd.Timestamp, pd.Timestamp(cast(Any, split_val_df[TIMESTAMP_COL].min())))
    min_test_ts = cast(pd.Timestamp, pd.Timestamp(cast(Any, split_test_df[TIMESTAMP_COL].min())))
    checks["chronological_split_disjoint"] = bool(
        max_train_ts <= train_cutoff_utc < min_val_ts < min_test_ts
    )

    # 2. Sum of item historical events equals exact Train row count
    checks["item_event_sum_matches_train"] = bool(
        int(np.sum(item_feat_df["item_hist_events"].to_numpy())) == len(split_train_df)
    )

    # 3. Sum of user historical events equals exact Train row count
    checks["user_event_sum_matches_train"] = bool(
        int(np.sum(user_feat_df["user_hist_events"].to_numpy())) == len(split_train_df)
    )

    # 4. Zero-history cold catalog items carry exactly 0 historical events
    cold_mask = item_feat_df["is_cold_catalog_item"] == 1
    checks["cold_catalog_items_have_zero_history"] = bool(
        int(item_feat_df.loc[cold_mask, "item_hist_events"].sum()) == 0
    )

    # 5. All numeric feature columns are finite (no NaN or Inf)
    item_num = item_feat_df.select_dtypes(include=[np.number]).to_numpy()
    user_num = user_feat_df.select_dtypes(include=[np.number]).to_numpy()
    checks["all_numeric_features_finite"] = bool(
        np.all(np.isfinite(item_num)) and np.all(np.isfinite(user_num))
    )

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"Temporal leakage audit failed on checks: {failed}")
    return checks


def main() -> None:
    t0 = time.perf_counter()
    ensure_project_dirs()
    logger = get_file_logger("03_build_features", phase_log_stem("03_build_features"))

    print_banner(
        "03_ShopML: Feature Engineering & Temporal Leakage Audit",
        [
            f"Active Phase : {PHASE_CONFIG['name']}",
            f"Bundle Path  : {FEATURE_BUNDLE_JOBLIB.relative_to(PROJECT_ROOT)}",
        ],
    )

    split = load_temporal_split()
    logger.info(
        "Split loaded: Train=%d (<= %s), Val=%d (<= %s), Test=%d",
        len(split.train_df),
        split.train_cutoff_utc,
        len(split.val_df),
        split.val_cutoff_utc,
        len(split.test_df),
    )

    # 1. Fit TF-IDF + SVD product content representations
    content_rep = fit_item_content_representations(split.items_df)
    logger.info(
        "TF-IDF matrix shape=%s | SVD shape=%s | SVD explained variance=%.3f",
        content_rep["tfidf_matrix"].shape,
        content_rep["item_svd_embeddings"].shape,
        content_rep["svd_explained_variance"],
    )

    # 2. Compute Train-cutoff item & user historical features
    item_feat_df = compute_item_historical_features(
        split.items_df,
        split.train_df,
        split.train_cutoff_utc,
    )
    user_feat_df, train_user_svd_profiles = compute_user_historical_features(
        split.users_df,
        split.items_df,
        split.train_df,
        item_feat_df,
        content_rep["item_svd_embeddings"],
        split.train_cutoff_utc,
    )

    # 3. Run automated 5-point zero-leakage audit
    audit_checks = run_temporal_leakage_audit(
        split.train_df,
        split.val_df,
        split.test_df,
        split.train_cutoff_utc,
        item_feat_df,
        user_feat_df,
    )
    logger.info("All 5 temporal leakage audit checks passed: %s", audit_checks)

    item_feat_df.to_parquet(ITEM_FEATURES_PARQUET, index=False)
    user_feat_df.to_parquet(USER_FEATURES_PARQUET, index=False)
    log_dataframe_summary(logger, item_feat_df, "item_features_train_cutoff")
    log_dataframe_summary(logger, user_feat_df, "user_features_train_cutoff")

    bundle = {
        "phase": ACTIVE_PHASE,
        "train_cutoff_utc": str(split.train_cutoff_utc),
        "val_cutoff_utc": str(split.val_cutoff_utc),
        "vectorizer": content_rep["vectorizer"],
        "svd_model": content_rep["svd_model"],
        "tfidf_matrix": content_rep["tfidf_matrix"],
        "item_svd_embeddings": content_rep["item_svd_embeddings"],
        "train_user_svd_profiles": train_user_svd_profiles,
        "svd_explained_variance": content_rep["svd_explained_variance"],
        "leakage_audit_checks": audit_checks,
    }
    joblib.dump(bundle, FEATURE_BUNDLE_JOBLIB, compress=3)

    manifest_path = phase_report_path("feature_manifest", ext="json")
    manifest = {
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "train_rows": len(split.train_df),
        "val_rows": len(split.val_df),
        "test_rows": len(split.test_df),
        "train_cutoff_utc": str(split.train_cutoff_utc),
        "val_cutoff_utc": str(split.val_cutoff_utc),
        "tfidf_vocab_size": int(content_rep["tfidf_matrix"].shape[1]),
        "svd_components": int(content_rep["item_svd_embeddings"].shape[1]),
        "svd_explained_variance_ratio": round(float(content_rep["svd_explained_variance"]), 4),
        "item_feature_columns": list(item_feat_df.columns),
        "user_feature_columns": list(user_feat_df.columns),
        "leakage_audit_checks": audit_checks,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    table = make_table(
        f"Feature Engineering & Leakage Audit Summary (Phase {ACTIVE_PHASE})",
        [
            ("Artifact / Check", "left", "bold white"),
            ("Details", "left", "cyan"),
            ("Status", "center", "green"),
        ],
    )
    table.add_row(
        "Chronological Cutoffs",
        f"Train <= {str(split.train_cutoff_utc)[:10]} | Val <= {str(split.val_cutoff_utc)[:10]}",
        "VERIFIED",
    )
    table.add_row(
        "TF-IDF + SVD Item Matrix",
        f"{content_rep['tfidf_matrix'].shape[0]:,} items x {content_rep['tfidf_matrix'].shape[1]:,} terms "
        f"({content_rep['item_svd_embeddings'].shape[1]} SVD dims)",
        "SAVED",
    )
    table.add_row(
        "Item Historical Features",
        f"{len(item_feat_df):,} rows x {item_feat_df.shape[1]} cols",
        "PASS",
    )
    table.add_row(
        "User RFM & Price Features",
        f"{len(user_feat_df):,} rows x {user_feat_df.shape[1]} cols",
        "PASS",
    )
    table.add_row(
        "5-Point Zero-Leakage Audit",
        "Disjoint timestamps, exact Train sums, cold items zeroed, all finite",
        "5/5 PASS",
    )
    console.print(table)
    console.print(f"[dim]Feature engineering completed in {time.perf_counter() - t0:.1f}s.[/dim]")


if __name__ == "__main__":
    main()

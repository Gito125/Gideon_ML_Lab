# ==============================================================================
# FILE: scripts/diagnostics/pack_web_artifacts.py
# PURPOSE: Pack a lightweight (~45 MB) tarball of verified generated reports,
#          FP32 ONNX models, split manifests, test predictions, and seed-42
#          sampled test images so web/API exports can be transferred cleanly
#          between training and dev machines without moving 3+ GB of raw shards.
# ==============================================================================

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SEED = 42
SAMPLES_PER_PHASE = 48


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack lightweight web/API bundle for 05_CropDisease.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "crop_web_artifacts_bundle.tar.gz"),
        help="Output .tar.gz path.",
    )
    args = parser.parse_args()
    out_path = Path(args.out).resolve()

    include_files: list[Path] = []
    include_files.extend(sorted((PROJECT_ROOT / "reports/generated").glob("*")))
    for pat in (
        "champion_phase*.onnx",
        "champion_phase*.meta.json",
        "champion_phase*.joblib",
        "cnn_mobilenetv3_large_phase1_best.pt",
        "vit_mobilevit_s_phase2_best.pt",
    ):
        include_files.extend(sorted((PROJECT_ROOT / "models").glob(pat)))

    for pat in (
        "splits_phase*.parquet",
        "preds_ensemble_stacking_logit_phase*.parquet",
        "preds_cnn_mobilenetv3_large_phase1.parquet",
        "preds_vit_mobilevit_s_phase2.parquet",
    ):
        include_files.extend(sorted((PROJECT_ROOT / "data/processed").glob(pat)))

    for phase in ("1", "2"):
        sp = PROJECT_ROOT / f"data/processed/splits_phase{phase}.parquet"
        if not sp.exists():
            continue
        df = pd.read_parquet(sp)
        test_df = df[df["split"] == "test"].sort_values("image_id").reset_index(drop=True)
        rng = np.random.default_rng(SAMPLE_SEED)
        chosen = np.sort(
            rng.choice(len(test_df), size=min(SAMPLES_PER_PHASE, len(test_df)), replace=False)
        )
        for idx in chosen:
            row = test_df.iloc[int(idx)]
            cp = PROJECT_ROOT / str(row["cache_path"])
            if cp.exists():
                include_files.append(cp)
            mp_str = str(row.get("mask_cache_path", ""))
            if mp_str and mp_str != "nan":
                mp = PROJECT_ROOT / mp_str
                if mp.exists():
                    include_files.append(mp)

    seen: set[Path] = set()
    with tarfile.open(out_path, "w:gz") as tf:
        for fp in include_files:
            rp = fp.resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                arcname = rp.relative_to(PROJECT_ROOT)
                tf.add(rp, arcname=str(arcname))

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Packed {len(seen)} files ({size_mb:.2f} MB) -> {out_path}")


if __name__ == "__main__":
    main()

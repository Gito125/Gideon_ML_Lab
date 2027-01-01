# ==============================================================================
# FILE: scripts/data_processing/02_verify_and_profile.py
# PURPOSE: Stream through raw Parquet shards one row-group at a time (low RAM),
#          verify image integrity, fix EXIF orientation, compute brightness,
#          sharpness, perceptual hash (phash), and (for Phase 2) exact pixel-
#          mask necrosis percentage, while writing the 256x256 RGB disk cache.
# ==============================================================================

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CACHE_IMAGE_SIZE,
    CLASS_NAMES,
    PHASE_CONFIG,
    PROCESSED_DATA_DIR,
    PROJECT_NAME,
    RAW_PHASE_DIR,
    cache_image_dir,
    cache_mask_dir,
    phase_log_stem,
    profile_manifest_path,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner


def necrosis_pct_to_severity_label(necrosis_pct: float) -> int:
    """Map exact cassava root necrosis area percentage to 4 CBSD severity classes."""
    if necrosis_pct < 1.0:
        return 0  # Healthy / Trace (<1%)
    if necrosis_pct < 5.0:
        return 1  # Mild (1-5%)
    if necrosis_pct < 15.0:
        return 2  # Moderate (5-15%)
    return 3      # Severe (>=15%)


def compute_image_quality_stats(rgb_img: Image.Image) -> tuple[float, float, float, str]:
    """Return (brightness_mean, contrast_std, sharpness_laplacian, phash_hex)."""
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32) / 255.0
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    # Discrete 4-neighbor Laplacian variance for focus/blur auditing
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap) * 1000.0)
    phash_hex = str(imagehash.phash(rgb_img, hash_size=8))
    return brightness, contrast, sharpness, phash_hex


def profile_and_cache_dataset(
    raw_dir: Path = RAW_PHASE_DIR,
    phase: str = ACTIVE_PHASE,
    overwrite_cache: bool = False,
) -> pd.DataFrame:
    """Stream raw Parquet shards, build 256x256 RGB cache, and emit profile DataFrame."""
    logger = get_file_logger(__name__, phase_log_stem("02_verify_and_profile", phase))
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    img_cache = cache_image_dir(phase)
    img_cache.mkdir(parents=True, exist_ok=True)
    mask_cache = cache_mask_dir(phase)
    if phase == "2":
        mask_cache.mkdir(parents=True, exist_ok=True)

    pq_shards = sorted(raw_dir.glob("train_*.parquet"))
    if not pq_shards:
        raise FileNotFoundError(
            f"No train_*.parquet shards found in {raw_dir}. Run scripts/data_processing/01_download_data.py first."
        )

    label_lookup: dict[str, int] = {}
    if phase == "1":
        csv_path = raw_dir / "train.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing {csv_path}. Run 01_download_data.py first.")
        lbl_df = pd.read_csv(csv_path)
        label_lookup = {str(r["image_id"]).strip(): int(r["label"]) for _, r in lbl_df.iterrows()}

    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in pq_shards)
    records: list[dict[str, Any]] = []
    corrupt_count = 0
    unlabeled_count = 0
    global_idx = 0

    with make_progress() as progress:
        task = progress.add_task(f"Verifying & caching {total_rows:,} images", total=total_rows)
        for shard_path in pq_shards:
            pf = pq.ParquetFile(shard_path)
            for rg_idx in range(pf.num_row_groups):
                rg = pf.read_row_group(rg_idx)
                imgs_col = rg["image"].to_pylist()
                masks_col = rg["mask"].to_pylist() if ("mask" in rg.column_names and phase == "2") else None

                for row_i, im_struct in enumerate(imgs_col):
                    global_idx += 1
                    progress.advance(task)
                    raw_name = str(im_struct.get("path") or f"img_{global_idx:06d}.jpg")
                    image_id = Path(raw_name).name

                    if phase == "1" and image_id not in label_lookup:
                        unlabeled_count += 1
                        continue

                    try:
                        with Image.open(io.BytesIO(im_struct["bytes"])) as raw_im:
                            fixed = ImageOps.exif_transpose(raw_im).convert("RGB")
                            orig_w, orig_h = fixed.size
                            resized = fixed.resize((CACHE_IMAGE_SIZE, CACHE_IMAGE_SIZE), Image.Resampling.BILINEAR)
                    except Exception as exc:
                        corrupt_count += 1
                        logger.warning("corrupt_image=%s | err=%s", image_id, exc)
                        continue

                    necrosis_pct = 0.0
                    root_area_pct = 0.0
                    mask_rel_path = ""
                    if phase == "2" and masks_col is not None:
                        mk_struct = masks_col[row_i]
                        with Image.open(io.BytesIO(mk_struct["bytes"])) as raw_mk:
                            mk_arr = np.asarray(raw_mk)
                            if mk_arr.ndim == 3:
                                mk_arr = mk_arr[:, :, 0]
                            nec_px = int(np.sum(mk_arr == 1))
                            healthy_px = int(np.sum(mk_arr == 2))
                            root_px = nec_px + healthy_px
                            necrosis_pct = float(nec_px / max(root_px, 1) * 100.0)
                            root_area_pct = float(root_px / max(mk_arr.size, 1) * 100.0)

                            # Save binary necrosis mask (255 = necrosis, 0 = non-necrosis) at 256x256 for Grad-CAM IoU!
                            bin_mk = Image.fromarray(((mk_arr == 1).astype(np.uint8) * 255), mode="L")
                            bin_mk_256 = bin_mk.resize((CACHE_IMAGE_SIZE, CACHE_IMAGE_SIZE), Image.Resampling.NEAREST)
                            mk_dest = mask_cache / f"{Path(image_id).stem}_mask.png"
                            if overwrite_cache or not mk_dest.exists():
                                bin_mk_256.save(mk_dest, format="PNG")
                            mask_rel_path = str(mk_dest.relative_to(PROJECT_ROOT))

                        label = necrosis_pct_to_severity_label(necrosis_pct)
                    else:
                        label = label_lookup[image_id]

                    cache_fname = f"{Path(image_id).stem}.jpg"
                    cache_dest = img_cache / cache_fname
                    if overwrite_cache or not cache_dest.exists():
                        resized.save(cache_dest, format="JPEG", quality=94)

                    brightness, contrast, sharpness, phash_hex = compute_image_quality_stats(resized)
                    records.append(
                        {
                            "image_id": image_id,
                            "cache_path": str(cache_dest.relative_to(PROJECT_ROOT)),
                            "mask_cache_path": mask_rel_path,
                            "label": int(label),
                            "class_name": CLASS_NAMES[int(label)],
                            "orig_width": int(orig_w),
                            "orig_height": int(orig_h),
                            "brightness": round(brightness, 5),
                            "contrast": round(contrast, 5),
                            "sharpness": round(sharpness, 5),
                            "phash": phash_hex,
                            "necrosis_pct": round(necrosis_pct, 4),
                            "root_area_pct": round(root_area_pct, 4),
                        }
                    )

    prof_df = pd.DataFrame(records)
    out_path = profile_manifest_path(phase)
    prof_df.to_parquet(out_path, index=False)
    log_dataframe_summary(logger, prof_df, f"image_profile_phase{phase}")
    logger.info("verified=%d | corrupt=%d | unlabeled=%d", len(prof_df), corrupt_count, unlabeled_count)
    return prof_df


def main() -> None:
    print_banner(
        f"{PROJECT_NAME} - Step 02: Verify Images, Profile Quality & Build 256x256 Cache",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    prof_df = profile_and_cache_dataset()

    table = make_table(
        f"Verified Class Distribution (Phase {ACTIVE_PHASE})",
        [
            ("Label", "right", "dim"),
            ("Class Name", "left", "bold cyan"),
            ("Images", "right", "white"),
            ("Share %", "right", "yellow"),
            ("Mean Sharpness", "right", "green"),
        ],
    )
    n_tot = max(len(prof_df), 1)
    for lbl, grp in prof_df.groupby("label", sort=True):
        table.add_row(
            str(lbl),
            str(grp["class_name"].iloc[0]),
            f"{len(grp):,}",
            f"{len(grp) / n_tot * 100.0:.2f}%",
            f"{grp['sharpness'].mean():.3f}",
        )
    console.print(table)
    console.print(f"[green]Profile manifest saved:[/green] {profile_manifest_path()}")


if __name__ == "__main__":
    main()

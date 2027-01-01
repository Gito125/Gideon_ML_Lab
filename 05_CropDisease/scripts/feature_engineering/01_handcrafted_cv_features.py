# ==============================================================================
# FILE: scripts/feature_engineering/01_handcrafted_cv_features.py
# PURPOSE: Extract 44 domain-grounded classical computer-vision descriptors
#          (HSV histograms, Excess-Green & Necrosis-Brown indices, center-vs-
#          border contrast, Sobel edge & Laplacian texture statistics) in
#          parallel across CPU cores for non-deep-learning baselines.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    CPU_THREADS,
    PHASE_CONFIG,
    PROJECT_NAME,
    handcrafted_features_path,
    phase_log_stem,
    splits_manifest_path,
)
from scripts.utils.logging_setup import log_dataframe_summary
from scripts.utils.terminal_ui import console, get_file_logger, print_banner

HANDCRAFTED_COLS: list[str] = (
    [f"hsv_h_bin_{i}" for i in range(8)]
    + [f"hsv_s_bin_{i}" for i in range(8)]
    + [f"hsv_v_bin_{i}" for i in range(8)]
    + [
        "rgb_r_mean",
        "rgb_g_mean",
        "rgb_b_mean",
        "rgb_r_std",
        "rgb_g_std",
        "rgb_b_std",
        "excess_green_mean",
        "excess_green_std",
        "brown_necrosis_ratio_mean",
        "brown_necrosis_ratio_p90",
        "yellow_chlorosis_index",
        "green_fraction",
        "center_exg_diff",
        "center_v_diff",
        "center_brown_diff",
        "center_sat_diff",
        "sobel_edge_mean",
        "sobel_edge_p90",
        "laplacian_var",
        "local_patch_std",
    ]
)


def extract_single_image_descriptors(img_path: Path) -> np.ndarray:
    """Compute 44 classical color, vegetation-index, spatial & texture descriptors."""
    with Image.open(img_path) as im:
        rgb_im = im.convert("RGB")
        hsv_im = rgb_im.convert("HSV")
        rgb = np.asarray(rgb_im, dtype=np.float32) / 255.0
        hsv = np.asarray(hsv_im, dtype=np.float32) / 255.0

    # 1. 8-bin normalized histograms for H, S, V (24 features)
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=8, range=(0.0, 1.0), density=False)
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=8, range=(0.0, 1.0), density=False)
    v_hist, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0.0, 1.0), density=False)
    n_px = float(rgb.shape[0] * rgb.shape[1])
    h_hist = h_hist.astype(np.float32) / n_px
    s_hist = s_hist.astype(np.float32) / n_px
    v_hist = v_hist.astype(np.float32) / n_px

    # 2. RGB & agronomic pathology color indices (12 features)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    exg = 2.0 * g - r - b  # Excess Green index (healthy chlorophyll)
    brown_ratio = r / (g + 0.05)  # Red-over-green necrosis/blight shift
    yellow_idx = (r + g) * 0.5 - b  # Mosaic chlorosis yellowing
    green_frac = float(np.mean((g > r) & (g > b)))

    # 3. Center crop (foreground leaf/root) vs outer border contrast (4 features)
    h, w = r.shape
    h4, w4 = h // 4, w // 4
    c_mask = np.zeros((h, w), dtype=bool)
    c_mask[h4 : 3 * h4, w4 : 3 * w4] = True
    center_exg_diff = float(np.mean(exg[c_mask]) - np.mean(exg[~c_mask]))
    center_v_diff = float(np.mean(hsv[:, :, 2][c_mask]) - np.mean(hsv[:, :, 2][~c_mask]))
    center_brown_diff = float(np.mean(brown_ratio[c_mask]) - np.mean(brown_ratio[~c_mask]))
    center_sat_diff = float(np.mean(hsv[:, :, 1][c_mask]) - np.mean(hsv[:, :, 1][~c_mask]))

    # 4. Edge & texture statistics on grayscale (4 features)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = gray[:, 2:] - gray[:, :-2]
    gy = gray[2:, :] - gray[:-2, :]
    grad = np.hypot(gx[1:-1, :], gy[:, 1:-1])
    lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    # 8x8 block std captures mottled mosaic/streak patchiness
    gh, gw = (h // 8) * 8, (w // 8) * 8
    blocks = gray[:gh, :gw].reshape(gh // 8, 8, gw // 8, 8).std(axis=(1, 3))

    scalars = np.array(
        [
            float(np.mean(r)),
            float(np.mean(g)),
            float(np.mean(b)),
            float(np.std(r)),
            float(np.std(g)),
            float(np.std(b)),
            float(np.mean(exg)),
            float(np.std(exg)),
            float(np.mean(brown_ratio)),
            float(np.percentile(brown_ratio, 90)),
            float(np.mean(yellow_idx)),
            green_frac,
            center_exg_diff,
            center_v_diff,
            center_brown_diff,
            center_sat_diff,
            float(np.mean(grad)),
            float(np.percentile(grad, 90)),
            float(np.var(lap) * 100.0),
            float(np.mean(blocks)),
        ],
        dtype=np.float32,
    )
    return np.concatenate([h_hist, s_hist, v_hist, scalars]).astype(np.float32)


def build_handcrafted_feature_table(split_df: pd.DataFrame | None = None) -> pd.DataFrame:
    logger = get_file_logger(__name__, phase_log_stem("01_handcrafted_cv_features"))
    df = pd.read_parquet(splits_manifest_path()) if split_df is None else split_df.copy()
    paths = [PROJECT_ROOT / str(p) for p in df["cache_path"].tolist()]

    feats = Parallel(n_jobs=CPU_THREADS, prefer="threads")(
        delayed(extract_single_image_descriptors)(p) for p in paths
    )
    mat = np.vstack(feats)
    feat_df = pd.DataFrame(mat, columns=HANDCRAFTED_COLS, index=df.index)
    out = pd.concat([df[["image_id", "split", "label", "class_name"]], feat_df], axis=1)

    out_path = handcrafted_features_path()
    out.to_parquet(out_path, index=False)
    log_dataframe_summary(logger, out, f"handcrafted_cv_phase{ACTIVE_PHASE}")
    return out


def main() -> None:
    print_banner(
        f"{PROJECT_NAME} - Handcrafted Classical CV Descriptor Extraction",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Descriptors  : {len(HANDCRAFTED_COLS)} color, pathology-index, spatial & texture features",
        ],
    )
    out = build_handcrafted_feature_table()
    console.print(f"[green]Saved {len(out):,} x {len(HANDCRAFTED_COLS)} descriptors to:[/green] {handcrafted_features_path()}")


if __name__ == "__main__":
    main()

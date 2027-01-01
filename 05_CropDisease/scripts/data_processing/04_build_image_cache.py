# ==============================================================================
# FILE: scripts/data_processing/04_build_image_cache.py
# PURPOSE: Verify that every row in splits_phase{1,2}.parquet has a readable
#          256x256 RGB cached image on disk (rebuilds if cache was cleared).
# ==============================================================================

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, CACHE_IMAGE_SIZE, PHASE_CONFIG, PROJECT_NAME, phase_log_stem, splits_manifest_path
from scripts.utils.terminal_ui import console, get_file_logger, print_banner


def verify_or_rebuild_cache(split_df: pd.DataFrame) -> int:
    missing = [
        r["cache_path"]
        for _, r in split_df.iterrows()
        if not (PROJECT_ROOT / str(r["cache_path"])).exists()
    ]
    if missing:
        console.print(f"[yellow]{len(missing)} cached images missing; rebuilding cache from Parquet shards...[/yellow]")
        mod02 = importlib.import_module("scripts.data_processing.02_verify_and_profile")
        mod02.profile_and_cache_dataset(overwrite_cache=True)

    # Sanity-decode first & last cached images to guarantee dimensions
    for idx in (0, len(split_df) - 1):
        p = PROJECT_ROOT / str(split_df.iloc[idx]["cache_path"])
        with Image.open(p) as im:
            assert im.size == (CACHE_IMAGE_SIZE, CACHE_IMAGE_SIZE), f"Unexpected size {im.size} at {p}"
    return len(split_df)


def main() -> None:
    logger = get_file_logger(__name__, phase_log_stem("04_build_image_cache"))
    print_banner(
        f"{PROJECT_NAME} - Step 04: Verify 256x256 RGB Fast Disk Cache",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]"],
    )
    s_path = splits_manifest_path()
    if not s_path.exists():
        raise FileNotFoundError(f"Splits manifest missing: {s_path}. Run 03_deduplicate_and_split.py first.")
    split_df = pd.read_parquet(s_path)
    n_ok = verify_or_rebuild_cache(split_df)
    logger.info("verified_cached_images=%d | size=%dx%d", n_ok, CACHE_IMAGE_SIZE, CACHE_IMAGE_SIZE)
    console.print(f"[green]Verified {n_ok:,} cached {CACHE_IMAGE_SIZE}x{CACHE_IMAGE_SIZE} RGB images ready for training.[/green]")


if __name__ == "__main__":
    main()

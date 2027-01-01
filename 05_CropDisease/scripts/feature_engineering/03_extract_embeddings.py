# ==============================================================================
# FILE: scripts/feature_engineering/03_extract_embeddings.py
# PURPOSE: Resumable, streaming 1-pass pretrained backbone embedding extractor
#          across all 6 deep vision families (MobileNetV3-Large, ResNet-34,
#          DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny, MobileViT-S), writing
#          compressed .npz caches and feature_schema_phase{1,2}.json.
# ==============================================================================

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    CPU_THREADS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    GENERATED_REPORTS_DIR,
    PHASE_CONFIG,
    PROCESSED_DATA_DIR,
    PROJECT_NAME,
    embedding_cache_path,
    handcrafted_features_path,
    phase_log_stem,
    phase_report_path,
    splits_manifest_path,
)
from scripts.utils.terminal_ui import console, get_file_logger, make_progress, make_table, print_banner

_aug = importlib.import_module("scripts.feature_engineering.02_augmentations")
build_eval_transforms = _aug.build_eval_transforms
HANDCRAFTED_COLS = importlib.import_module("scripts.feature_engineering.01_handcrafted_cv_features").HANDCRAFTED_COLS


class CachedEvalImageDataset(Dataset):  # type: ignore[type-arg]
    def __init__(self, split_df: pd.DataFrame) -> None:
        self.paths = [PROJECT_ROOT / str(p) for p in split_df["cache_path"].tolist()]
        self.labels = split_df["label"].to_numpy(dtype=np.int64)
        self.splits = np.asarray(split_df["split"].tolist(), dtype="U16")
        self.image_ids = np.asarray(split_df["image_id"].tolist(), dtype="U128")
        self.tf = build_eval_transforms()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            tensor = self.tf(im.convert("RGB"))
        return tensor, int(self.labels[idx])


def extract_backbone_embeddings(
    family_key: str,
    split_df: pd.DataFrame,
    batch_size: int = DEFAULT_BATCH_SIZE * 2,
    num_workers: int = DEFAULT_NUM_WORKERS,
    force: bool = False,
    pretrained: bool = True,
) -> tuple[Path, int, float]:
    """Extract pooled penultimate feature vectors for one timm backbone."""
    spec = BACKBONE_REGISTRY[family_key]
    out_npz = embedding_cache_path(spec["slug"])
    if out_npz.exists() and not force:
        with np.load(out_npz, allow_pickle=False) as d:
            dim = int(d["embeddings"].shape[1])
        return out_npz, dim, 0.0

    torch.set_num_threads(CPU_THREADS)
    t0 = time.perf_counter()
    ds = CachedEvalImageDataset(split_df)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = timm.create_model(spec["timm_name"], pretrained=pretrained, num_classes=0).eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in loader:
            feats = model(xb)
            if feats.ndim > 2:
                feats = feats.mean(dim=tuple(range(2, feats.ndim)))
            chunks.append(feats.cpu().numpy().astype(np.float32))

    emb = np.vstack(chunks)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        embeddings=emb,
        labels=ds.labels,
        splits=ds.splits,
        image_ids=ds.image_ids,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return out_npz, int(emb.shape[1]), elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract handcrafted + 6-backbone deep embeddings.")
    parser.add_argument("--families", nargs="+", default=list(BACKBONE_REGISTRY.keys()), choices=list(BACKBONE_REGISTRY.keys()))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE * 2)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--force", action="store_true", help="Re-extract even if .npz cache exists.")
    args = parser.parse_args()

    logger = get_file_logger(__name__, phase_log_stem("03_extract_embeddings"))
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    split_df = pd.read_parquet(splits_manifest_path())

    print_banner(
        f"{PROJECT_NAME} - Multi-Backbone Feature & Embedding Extraction",
        [
            f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]",
            f"Images       : {len(split_df):,} (CPU threads={CPU_THREADS}, batch={args.batch_size})",
            f"Backbones    : {', '.join(BACKBONE_REGISTRY[k]['timm_name'] for k in args.families)}",
        ],
    )

    if not handcrafted_features_path().exists() or args.force:
        hc_mod = importlib.import_module("scripts.feature_engineering.01_handcrafted_cv_features")
        hc_mod.build_handcrafted_feature_table(split_df)

    table = make_table(
        f"Pretrained Backbone Embedding Caches (Phase {ACTIVE_PHASE})",
        [
            ("Family", "left", "bold cyan"),
            ("timm Architecture", "left", "white"),
            ("Embed Dim", "right", "yellow"),
            ("Status / Time", "right", "green"),
            ("Cache File", "left", "dim"),
        ],
    )

    schema_backbones: dict[str, Any] = {}
    with make_progress() as progress:
        task = progress.add_task("Extracting backbone embeddings", total=len(args.families))
        for fam in args.families:
            spec = BACKBONE_REGISTRY[fam]
            npz_path, dim, sec = extract_backbone_embeddings(
                fam,
                split_df,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                force=args.force,
            )
            status = "CACHED" if sec == 0.0 else f"{sec:.1f}s"
            logger.info("backbone=%s | dim=%d | sec=%.2f | path=%s", spec["timm_name"], dim, sec, npz_path.name)
            table.add_row(spec["family"], spec["timm_name"], str(dim), status, npz_path.name)
            schema_backbones[fam] = {
                "slug": spec["slug"],
                "timm_name": spec["timm_name"],
                "embedding_dim": dim,
                "cache_file": npz_path.name,
            }
            progress.advance(task)

    schema = {
        "project": PROJECT_NAME,
        "phase": ACTIVE_PHASE,
        "phase_name": PHASE_CONFIG["name"],
        "n_images": int(len(split_df)),
        "handcrafted_feature_count": len(HANDCRAFTED_COLS),
        "handcrafted_columns": HANDCRAFTED_COLS,
        "deep_backbones": schema_backbones,
    }
    schema_path = phase_report_path("feature_schema", ext="json")
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    console.print(table)
    console.print(f"[green]Feature schema saved:[/green] {schema_path}")


if __name__ == "__main__":
    main()

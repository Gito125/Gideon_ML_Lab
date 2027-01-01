# ==============================================================================
# FILE: scripts/visualization/02_plot_features_and_umap.py
# PURPOSE: Handcrafted pathology color-index separation vs 2D PCA projection
#          of pretrained deep backbone embeddings.
# ==============================================================================

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    PHASE_CONFIG,
    PHASE_VISUALIZATIONS_DIR,
    SHORT_CLASS_NAMES,
    embedding_cache_path,
    handcrafted_features_path,
)
from scripts.utils.terminal_ui import console
from scripts.visualization.viz_style import apply_style, save_figure


def main() -> None:
    apply_style()
    hc = pd.read_parquet(handcrafted_features_path())
    hc["short_class"] = hc["label"].map(SHORT_CLASS_NAMES)
    sub_hc = hc.sample(min(len(hc), 2500), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for lbl, grp in sub_hc.groupby("short_class", sort=True):
        axes[0].scatter(
            grp["excess_green_mean"],
            grp["brown_necrosis_ratio_mean"],
            s=12,
            alpha=0.4,
            label=str(lbl),
        )
    axes[0].set_title(f"Classical Color Indices: {PHASE_CONFIG['short_label']}")
    axes[0].set_xlabel("Excess Green Index (2G - R - B)")
    axes[0].set_ylabel("Brown / Necrosis Red-Green Ratio")
    axes[0].legend(frameon=False, fontsize=8)

    # Right: 2D PCA of first available cached deep backbone embedding
    npz_file = None
    bname = ""
    for spec in BACKBONE_REGISTRY.values():
        p = embedding_cache_path(spec["slug"])
        if p.exists():
            npz_file = p
            bname = spec["timm_name"]
            break

    if npz_file is not None:
        with np.load(npz_file, allow_pickle=False) as d:
            emb = d["embeddings"]
            lbls = d["labels"]
        rng = np.random.default_rng(42)
        idx = rng.choice(len(emb), size=min(len(emb), 2500), replace=False)
        coords = PCA(n_components=2, random_state=42).fit_transform(emb[idx])
        for k, sname in SHORT_CLASS_NAMES.items():
            m = lbls[idx] == k
            if np.any(m):
                axes[1].scatter(coords[m, 0], coords[m, 1], s=12, alpha=0.42, label=sname)
        axes[1].set_title(f"Deep Backbone Embedding PCA ({bname})")
        axes[1].set_xlabel("PC 1")
        axes[1].set_ylabel("PC 2")
        axes[1].legend(frameon=False, fontsize=8)

    out = save_figure(fig, PHASE_VISUALIZATIONS_DIR / f"02_features_and_embedding_pca_phase{ACTIVE_PHASE}.png")
    console.print(f"[green]Saved figure:[/green] {out}")


if __name__ == "__main__":
    main()

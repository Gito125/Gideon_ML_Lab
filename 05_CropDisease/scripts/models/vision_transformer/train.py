# ==============================================================================
# FILE: scripts/models/vision_transformer/train.py
# PURPOSE: Progressive end-to-end fine-tuning of MobileViT-S Hybrid Vision
#          Transformer (--resume).
# ==============================================================================

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import ACTIVE_PHASE, DEFAULT_BATCH_SIZE, DEFAULT_NUM_WORKERS, PHASE_CONFIG, PROJECT_NAME, phase_log_stem
from scripts.models.common import finetune_timm_backbone
from scripts.utils.terminal_ui import get_file_logger, print_banner


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MobileViT-S for crop disease diagnosis.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--init", choices=["imagenet", "phase1_leaf", "scratch"], default="imagenet")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    logger = get_file_logger(__name__, phase_log_stem("train_vision_transformer"))
    print_banner(
        f"{PROJECT_NAME} - Fine-Tuning MobileViT-S Hybrid ViT (Phase {ACTIVE_PHASE})",
        [f"Active Phase : [bold cyan]{PHASE_CONFIG['name']}[/bold cyan]", f"Init Weights : {args.init}"],
    )
    finetune_timm_backbone(
        "vision_transformer",
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        init_mode=args.init,
        resume=not args.no_resume,
        logger=logger,
    )


if __name__ == "__main__":
    main()

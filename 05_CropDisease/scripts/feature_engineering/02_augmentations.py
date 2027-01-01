# ==============================================================================
# FILE: scripts/feature_engineering/02_augmentations.py
# PURPOSE: Farm-realistic PyTorch image transforms, MixUp batch regularization,
#          and deterministic 4-view Test-Time Augmentation (TTA).
# ==============================================================================

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from scripts.config import CACHE_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, MODEL_INPUT_SIZE


def build_train_transforms(input_size: int = MODEL_INPUT_SIZE) -> transforms.Compose:
    """Strong field-realistic training augmentations (crop, flips, rotation, lighting)."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.22, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(input_size: int = MODEL_INPUT_SIZE) -> transforms.Compose:
    """Deterministic center-crop evaluation transform."""
    return transforms.Compose(
        [
            transforms.Resize(CACHE_IMAGE_SIZE),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_tta_tensor_stack(pil_img: Image.Image, input_size: int = MODEL_INPUT_SIZE) -> torch.Tensor:
    """Return a (4, 3, H, W) tensor stack of deterministic TTA views for a single image."""
    base_resize = pil_img.convert("RGB").resize((CACHE_IMAGE_SIZE, CACHE_IMAGE_SIZE), Image.Resampling.BILINEAR)
    cc = transforms.CenterCrop(input_size)(base_resize)
    hflip = cc.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    vflip = cc.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    tight = transforms.CenterCrop(int(CACHE_IMAGE_SIZE * 0.82))(base_resize).resize(
        (input_size, input_size), Image.Resampling.BILINEAR
    )

    to_norm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )
    return torch.stack([to_norm(v) for v in (cc, hflip, vflip, tight)], dim=0)


def apply_mixup(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    alpha: float = 0.2,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MixUp on a batch, returning mixed images and soft target distributions."""
    y_onehot = torch.nn.functional.one_hot(y, num_classes=num_classes).float()
    if alpha <= 0.0 or x.size(0) < 2:
        return x, y_onehot
    gen = rng if rng is not None else np.random.default_rng()
    lam = float(gen.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    perm = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[perm]
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[perm]
    return mixed_x, mixed_y

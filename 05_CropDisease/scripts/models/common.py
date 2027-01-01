# ==============================================================================
# FILE: scripts/models/common.py
# PURPOSE: Shared training, progressive fine-tuning, crash-safe per-epoch
#          checkpointing (--resume), cross-organ weight transfer, post-hoc
#          Temperature Scaling, and leaderboard persistence for 05_CropDisease.
# ==============================================================================

from __future__ import annotations

import importlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scripts.config import (
    ACTIVE_PHASE,
    BACKBONE_REGISTRY,
    CLASS_NAMES,
    CPU_THREADS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    GENERATED_REPORTS_DIR,
    LEADERBOARD_CSV,
    MODELS_DIR,
    NUM_CLASSES,
    PHASE_CONFIG,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    model_checkpoint_path,
    oof_predictions_path,
)
from scripts.evaluation.calibration import TemperatureScaler, probs_to_logits
from scripts.evaluation.metrics import compute_classification_metrics
from scripts.evaluation.splits import VisionSplits, load_vision_splits
from scripts.utils.logging_setup import log_experiment_metrics
from scripts.utils.terminal_ui import console, make_progress, make_table

_aug = importlib.import_module("scripts.feature_engineering.02_augmentations")
build_train_transforms = _aug.build_train_transforms
build_eval_transforms = _aug.build_eval_transforms
apply_mixup = _aug.apply_mixup


def seed_everything(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class VisionSplitDataset(Dataset):  # type: ignore[type-arg]
    def __init__(self, df: pd.DataFrame, is_train: bool) -> None:
        self.paths = [PROJECT_ROOT / str(p) for p in df["cache_path"].tolist()]
        self.labels = df["label"].to_numpy(dtype=np.int64)
        self.tf = build_train_transforms() if is_train else build_eval_transforms()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(self.labels[idx])


class ClassWeightedSoftTargetLoss(nn.Module):
    """Imbalance-aware soft-target Cross-Entropy + optional Focal modulation."""

    def __init__(self, class_weights: torch.Tensor, gamma: float = 1.0, label_smoothing: float = 0.04) -> None:
        super().__init__()
        self.register_buffer("weights", class_weights.float())
        self.gamma = float(gamma)
        self.smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        num_c = logits.size(1)
        if self.smoothing > 0.0:
            targets = soft_targets * (1.0 - self.smoothing) + (self.smoothing / num_c)
        else:
            targets = soft_targets
        log_probs = torch.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        focal = (1.0 - probs).clamp(min=1e-6) ** self.gamma
        w = self.weights.unsqueeze(0)  # type: ignore[operator]
        loss = -torch.sum(w * focal * targets * log_probs, dim=1)
        return loss.mean()


def compute_effective_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Damped inverse-sqrt class weights (prevents minority instability while boosting CBB recall)."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv_sqrt = 1.0 / np.sqrt(counts)
    norm_w = inv_sqrt / np.mean(inv_sqrt)
    return torch.tensor(norm_w, dtype=torch.float32)


def upsert_leaderboard(row: dict[str, Any]) -> pd.DataFrame:
    GENERATED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])
    if LEADERBOARD_CSV.exists():
        existing = pd.read_csv(LEADERBOARD_CSV)
        mask = (existing["phase"].astype(str) == str(row["phase"])) & (existing["slug"].astype(str) == str(row["slug"]))
        combined = pd.concat([existing[~mask], new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.sort_values(["phase", "val_macro_f1", "val_log_loss"], ascending=[True, False, True]).reset_index(drop=True)
    combined.to_csv(LEADERBOARD_CSV, index=False)
    return combined


def save_prediction_parquet(
    slug: str,
    splits: VisionSplits,
    val_logits: np.ndarray,
    test_logits: np.ndarray,
    val_probs: np.ndarray,
    test_probs: np.ndarray,
    phase: str = ACTIVE_PHASE,
) -> Path:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    num_c = val_probs.shape[1]

    def _pack(df_sub: pd.DataFrame, split_name: str, lgt: np.ndarray, prb: np.ndarray) -> pd.DataFrame:
        out = df_sub[["image_id", "label", "class_name"]].copy()
        out["split"] = split_name
        out["pred_label"] = np.argmax(prb, axis=1).astype(int)
        for k in range(num_c):
            out[f"logit_{k}"] = lgt[:, k]
            out[f"prob_{k}"] = prb[:, k]
        return out

    full_pred = pd.concat(
        [
            _pack(splits.val, "val", val_logits, val_probs),
            _pack(splits.test, "test", test_logits, test_probs),
        ],
        ignore_index=True,
    )
    out_path = oof_predictions_path(slug, phase=phase)
    full_pred.to_parquet(out_path, index=False)
    return out_path


def evaluate_and_record_from_logits(
    slug: str,
    display_name: str,
    family: str,
    splits: VisionSplits,
    val_logits: np.ndarray,
    test_logits: np.ndarray,
    fit_seconds: float,
    params: dict[str, Any],
    phase: str = ACTIVE_PHASE,
    logger: logging.Logger | None = None,
) -> tuple[dict[str, Any], TemperatureScaler]:
    """Fit post-hoc TemperatureScaler on val_logits, evaluate val & test, save OOF & leaderboard."""
    y_va = splits.val["label"].to_numpy(dtype=int)
    y_te = splits.test["label"].to_numpy(dtype=int)

    scaler = TemperatureScaler.fit(val_logits, y_va)
    val_probs = scaler.transform_logits(val_logits)
    test_probs = scaler.transform_logits(test_logits)

    val_m = compute_classification_metrics(y_va, val_probs, CLASS_NAMES)
    test_m = compute_classification_metrics(y_te, test_probs, CLASS_NAMES)
    save_prediction_parquet(slug, splits, val_logits, test_logits, val_probs, test_probs, phase=phase)

    lb_row = {
        "phase": str(phase),
        "phase_name": PHASE_CONFIG["short_label"],
        "family": family,
        "slug": slug,
        "display_name": display_name,
        "temperature": scaler.temperature,
        "val_macro_f1": val_m["macro_f1"],
        "val_bal_acc": val_m["balanced_accuracy"],
        "val_accuracy": val_m["accuracy"],
        "val_log_loss": val_m["log_loss"],
        "val_ece": val_m["ece"],
        "test_macro_f1": test_m["macro_f1"],
        "test_bal_acc": test_m["balanced_accuracy"],
        "test_accuracy": test_m["accuracy"],
        "test_log_loss": test_m["log_loss"],
        "test_brier": test_m["brier_score"],
        "test_ece": test_m["ece"],
        "test_min_recall": test_m["minority_min_recall"],
        "fit_seconds": round(fit_seconds, 2),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    upsert_leaderboard(lb_row)
    if logger:
        log_experiment_metrics(logger, slug, "val", {k: v for k, v in val_m.items() if not isinstance(v, (dict, list))}, params)
        log_experiment_metrics(logger, slug, "test", {k: v for k, v in test_m.items() if not isinstance(v, (dict, list))}, params)
    return {"val_metrics": val_m, "test_metrics": test_m, "lb_row": lb_row}, scaler


def _set_progressive_trainable_layers(model: nn.Module, gear: int) -> int:
    """Gear 1: train classifier head only. Gear 2: unfreeze top ~45% parameter tensors + head."""
    params = list(model.named_parameters())
    n_total = len(params)
    cutoff = int(n_total * 0.55)
    trainable = 0
    for idx, (name, p) in enumerate(params):
        is_head = any(k in name for k in ("classifier", "fc", "head"))
        if gear == 1:
            p.requires_grad = is_head
        else:
            p.requires_grad = is_head or (idx >= cutoff)
        if p.requires_grad:
            trainable += p.numel()
    return trainable


def _predict_loader_logits(model: nn.Module, loader: DataLoader) -> np.ndarray:  # type: ignore[type-arg]
    model.eval()
    outs: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in loader:
            outs.append(model(xb).cpu().numpy().astype(np.float64))
    return np.vstack(outs)


def load_backbone_with_init(
    timm_name: str,
    num_classes: int,
    init_mode: str = "imagenet",
    phase1_slug: str | None = None,
) -> tuple[nn.Module, str]:
    """Initialize timm model from ImageNet, Scratch, or Phase 1 Cassava-Leaf weights."""
    if init_mode == "scratch":
        return timm.create_model(timm_name, pretrained=False, num_classes=num_classes), "scratch"

    if init_mode == "phase1_leaf":
        p1_ckpt = model_checkpoint_path(phase1_slug or "", phase="1", tag="best")
        if p1_ckpt.exists():
            model = timm.create_model(timm_name, pretrained=False, num_classes=num_classes)
            ckpt = torch.load(p1_ckpt, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"]
            model_state = model.state_dict()
            filtered = {
                k: v for k, v in state.items()
                if k in model_state and model_state[k].shape == v.shape
            }
            model.load_state_dict(filtered, strict=False)
            return model, f"phase1_leaf ({len(filtered)}/{len(model_state)} tensors transferred)"
        console.print(f"[yellow]Phase 1 checkpoint {p1_ckpt.name} not found; falling back to ImageNet init.[/yellow]")

    return timm.create_model(timm_name, pretrained=True, num_classes=num_classes), "imagenet"


def finetune_timm_backbone(
    family_key: str,
    epochs: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    init_mode: str = "imagenet",
    slug_override: str | None = None,
    display_override: str | None = None,
    resume: bool = True,
    train_subset_frac: float = 1.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Two-gear progressive fine-tuning on 100% of training data with per-epoch --resume checkpoints."""
    seed_everything(RANDOM_SEED)
    torch.set_num_threads(CPU_THREADS)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    spec = BACKBONE_REGISTRY[family_key]
    slug = slug_override or str(spec["slug"])
    display_name = display_override or str(spec["display_name"])
    total_epochs = int(PHASE_CONFIG["default_epochs"] if epochs is None else epochs)

    splits = load_vision_splits(ACTIVE_PHASE)
    train_df = splits.train
    if 0.0 < train_subset_frac < 1.0:
        # Stratified subsample for data-efficiency learning curves
        train_df = pd.concat(
            [
                g.sample(max(2, int(round(len(g) * train_subset_frac))), random_state=RANDOM_SEED)
                for _, g in train_df.groupby("label", sort=True)
            ],
            ignore_index=True,
        )

    train_ds = VisionSplitDataset(train_df, is_train=True)
    val_ds = VisionSplitDataset(splits.val, is_train=False)
    test_ds = VisionSplitDataset(splits.test, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=num_workers)

    model, init_desc = load_backbone_with_init(
        spec["timm_name"], NUM_CLASSES, init_mode=init_mode, phase1_slug=str(spec["slug"])
    )
    class_w = compute_effective_class_weights(train_df["label"].to_numpy(dtype=int), NUM_CLASSES)
    criterion = ClassWeightedSoftTargetLoss(class_w, gamma=1.0, label_smoothing=0.04)

    last_ckpt_path = model_checkpoint_path(slug, ACTIVE_PHASE, tag="last")
    best_ckpt_path = model_checkpoint_path(slug, ACTIVE_PHASE, tag="best")

    start_epoch = 1
    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    elapsed_prior = 0.0

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        history = list(ckpt.get("history", []))
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))
        console.print(f"[cyan]Resuming {slug} from epoch {start_epoch}/{total_epochs} (best Val Macro-F1={best_val_f1:.4f})[/cyan]")

    warmup_epochs = min(2, max(1, total_epochs // 4))
    accum_steps = max(1, 32 // max(batch_size, 1))
    rng = np.random.default_rng(RANDOM_SEED)
    t_run_start = time.perf_counter()

    if start_epoch <= total_epochs:
        with make_progress() as progress:
            ep_task = progress.add_task(f"Fine-tuning {spec['timm_name']} ({init_desc})", total=total_epochs, completed=start_epoch - 1)
            for epoch in range(start_epoch, total_epochs + 1):
                ep_t0 = time.perf_counter()
                gear = 1 if epoch <= warmup_epochs else 2
                _set_progressive_trainable_layers(model, gear=gear)

                head_params, body_params = [], []
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if any(k in name for k in ("classifier", "fc", "head")):
                        head_params.append(p)
                    else:
                        body_params.append(p)

                # Cosine decay factor across epochs
                cos_mult = 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(total_epochs, 1)))
                lr_h = float(spec["lr_head"]) * max(0.15, float(cos_mult))
                lr_b = float(spec["lr_backbone"]) * max(0.15, float(cos_mult))
                opt = torch.optim.AdamW(
                    [
                        {"params": head_params, "lr": lr_h},
                        {"params": body_params, "lr": lr_b},
                    ],
                    weight_decay=1e-2,
                )

                model.train()
                opt.zero_grad()
                running_loss = 0.0
                n_seen = 0
                for step_i, (xb, yb) in enumerate(train_loader, start=1):
                    mix_alpha = 0.0 if gear == 1 else 0.2
                    xm, ym_soft = apply_mixup(xb, yb, NUM_CLASSES, alpha=mix_alpha, rng=rng)
                    logits = model(xm)
                    loss = criterion(logits, ym_soft) / accum_steps
                    loss.backward()
                    if step_i % accum_steps == 0 or step_i == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        opt.step()
                        opt.zero_grad()
                    running_loss += float(loss.item() * accum_steps) * xb.size(0)
                    n_seen += int(xb.size(0))

                val_logits = _predict_loader_logits(model, val_loader)
                val_probs = TemperatureScaler(1.0).transform_logits(val_logits)
                val_m = compute_classification_metrics(splits.val["label"].to_numpy(dtype=int), val_probs, CLASS_NAMES)
                ep_sec = round(time.perf_counter() - ep_t0, 2)
                tr_loss = round(running_loss / max(n_seen, 1), 5)

                ep_record = {
                    "epoch": epoch,
                    "gear": gear,
                    "train_loss": tr_loss,
                    "val_macro_f1": val_m["macro_f1"],
                    "val_log_loss": val_m["log_loss"],
                    "val_accuracy": val_m["accuracy"],
                    "epoch_seconds": ep_sec,
                }
                history.append(ep_record)

                total_elapsed = elapsed_prior + (time.perf_counter() - t_run_start)
                if val_m["macro_f1"] >= best_val_f1:
                    best_val_f1 = val_m["macro_f1"]
                    torch.save(
                        {
                            "slug": slug,
                            "display_name": display_name,
                            "timm_name": spec["timm_name"],
                            "num_classes": NUM_CLASSES,
                            "init_mode": init_mode,
                            "epoch": epoch,
                            "best_val_f1": best_val_f1,
                            "history": history,
                            "elapsed_seconds": total_elapsed,
                            "model_state_dict": model.state_dict(),
                        },
                        best_ckpt_path,
                    )

                torch.save(
                    {
                        "slug": slug,
                        "display_name": display_name,
                        "timm_name": spec["timm_name"],
                        "num_classes": NUM_CLASSES,
                        "init_mode": init_mode,
                        "epoch": epoch,
                        "best_val_f1": best_val_f1,
                        "history": history,
                        "elapsed_seconds": total_elapsed,
                        "model_state_dict": model.state_dict(),
                    },
                    last_ckpt_path,
                )
                progress.advance(ep_task)

    # Reload best validation checkpoint for final post-hoc calibration & untouched Test evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    val_logits = _predict_loader_logits(model, val_loader)
    test_logits = _predict_loader_logits(model, test_loader)
    total_fit_sec = float(best_ckpt.get("elapsed_seconds", time.perf_counter() - t_run_start))

    eval_out, scaler = evaluate_and_record_from_logits(
        slug=slug,
        display_name=display_name,
        family=str(spec["family"]),
        splits=splits,
        val_logits=val_logits,
        test_logits=test_logits,
        fit_seconds=total_fit_sec,
        params={"timm_name": spec["timm_name"], "epochs": total_epochs, "batch_size": batch_size, "init": init_mode},
        phase=ACTIVE_PHASE,
        logger=logger,
    )

    # Persist fitted temperature inside best checkpoint for standalone ONNX/PyTorch inference
    best_ckpt["temperature"] = scaler.temperature
    best_ckpt["val_metrics"] = eval_out["val_metrics"]
    best_ckpt["test_metrics"] = eval_out["test_metrics"]
    torch.save(best_ckpt, best_ckpt_path)

    table = make_table(
        f"{display_name} Summary (Phase {ACTIVE_PHASE})",
        [
            ("Best Epoch", "center", "cyan"),
            ("Temp T", "right", "yellow"),
            ("Val Macro-F1", "right", "bold green"),
            ("Test Macro-F1", "right", "bold yellow"),
            ("Test BalAcc", "right", "white"),
            ("Test ECE", "right", "magenta"),
            ("Total Time", "right", "dim"),
        ],
    )
    vm, tm = eval_out["val_metrics"], eval_out["test_metrics"]
    table.add_row(
        f"{best_ckpt['epoch']}/{total_epochs}",
        f"{scaler.temperature:.3f}",
        f"{vm['macro_f1']:.4f}",
        f"{tm['macro_f1']:.4f}",
        f"{tm['balanced_accuracy']:.4f}",
        f"{tm['ece']:.4f}",
        f"{total_fit_sec:.1f}s",
    )
    console.print(table)
    return {**eval_out, "history": history, "temperature": scaler.temperature, "best_checkpoint": str(best_ckpt_path)}

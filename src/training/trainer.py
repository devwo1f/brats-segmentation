"""
trainer.py — Training loop with mixed-precision, early stopping, and checkpointing.
"""

import os
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.training.config import TrainingConfig
from src.training.metrics import SegmentationMetrics


class Trainer:
    """
    Orchestrates the training and validation loop for a segmentation model.

    Features:
        - Mixed-precision training (fp16) via torch.cuda.amp
        - Early stopping based on validation mean Dice
        - Best + last model checkpointing
        - Per-epoch metric logging

    Args:
        model: Segmentation model (nn.Module with sigmoid output).
        criterion: Loss function.
        train_loader: DataLoader for training set.
        val_loader: DataLoader for validation set.
        config: TrainingConfig instance.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
    ) -> None:
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )

        self.scaler: Optional[GradScaler] = (
            GradScaler() if config.training.mixed_precision else None
        )

        self.metrics = SegmentationMetrics(num_classes=config.model.out_channels)

        # Early stopping state
        self.best_dice: float = 0.0
        self.patience_counter: int = 0

        # Ensure checkpoint directory exists
        Path(config.training.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def fit(self) -> Dict[str, list]:
        """
        Run the full training loop.

        Returns:
            History dictionary with per-epoch train/val loss and metrics.
        """
        history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "val_metrics": [],
        }

        for epoch in range(1, self.config.training.epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{self.config.training.epochs}")
            print(f"{'='*60}")

            train_loss = self._train_epoch()
            val_loss, val_metrics = self._validate_epoch()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_metrics"].append(val_metrics)

            # Log metrics
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Dice — WT: {val_metrics['dice_wt']:.4f}  "
                  f"TC: {val_metrics['dice_tc']:.4f}  "
                  f"ET: {val_metrics['dice_et']:.4f}  "
                  f"Mean: {val_metrics['mean_dice']:.4f}")

            # Checkpointing
            self._save_checkpoint(epoch, val_metrics["mean_dice"], is_last=True)

            if val_metrics["mean_dice"] > self.best_dice:
                self.best_dice = val_metrics["mean_dice"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_metrics["mean_dice"], is_best=True)
                print(f"  ★ New best model (mean Dice: {self.best_dice:.4f})")
            else:
                self.patience_counter += 1
                print(f"  No improvement ({self.patience_counter}/"
                      f"{self.config.training.early_stopping_patience})")

            if self._early_stopping_check():
                print(f"\n⛔ Early stopping triggered at epoch {epoch}")
                break

        return history

    def _train_epoch(self) -> float:
        """Run one training epoch. Returns mean loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc="  Training", leave=False)
        for images, masks in pbar:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            if self.scaler is not None:
                with autocast(device_type="cuda"):
                    preds = self.model(images)
                    loss = self.criterion(preds, masks)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                preds = self.model(images)
                loss = self.criterion(preds, masks)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def _validate_epoch(self) -> tuple:
        """Run one validation epoch. Returns (mean_loss, metrics_dict)."""
        self.model.eval()
        self.metrics.reset()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.val_loader, desc="  Validation", leave=False)
        for images, masks in pbar:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            if self.scaler is not None:
                with autocast(device_type="cuda"):
                    preds = self.model(images)
                    loss = self.criterion(preds, masks)
            else:
                preds = self.model(images)
                loss = self.criterion(preds, masks)

            total_loss += loss.item()
            num_batches += 1

            self.metrics.update(preds.cpu(), masks.cpu())

        mean_loss = total_loss / max(num_batches, 1)
        metrics = self.metrics.compute()
        return mean_loss, metrics

    def _save_checkpoint(
        self, epoch: int, dice: float, is_best: bool = False, is_last: bool = False
    ) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "mean_dice": dice,
            "config": self.config.to_dict(),
        }

        ckpt_dir = self.config.training.checkpoint_dir

        if is_best:
            path = os.path.join(ckpt_dir, "best_model.pt")
            torch.save(checkpoint, path)

        if is_last:
            path = os.path.join(ckpt_dir, "last_model.pt")
            torch.save(checkpoint, path)

    def _early_stopping_check(self) -> bool:
        """Check whether to trigger early stopping."""
        return self.patience_counter >= self.config.training.early_stopping_patience

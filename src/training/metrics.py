"""
metrics.py — Per-class segmentation metrics for WT / TC / ET evaluation.
"""

from typing import Dict

import torch
from torch import Tensor


class SegmentationMetrics:
    """
    Accumulates and computes per-class Dice, IoU, Precision, and Recall
    over an epoch for multi-channel binary segmentation.

    Channel mapping:
        0 — Whole Tumor  (WT)
        1 — Tumor Core   (TC)
        2 — Enhancing    (ET)

    Usage:
        metrics = SegmentationMetrics(num_classes=3, threshold=0.5)
        for pred, target in loader:
            metrics.update(pred, target)
        results = metrics.compute()
        metrics.reset()
    """

    CLASS_NAMES = ("wt", "tc", "et")

    def __init__(self, num_classes: int = 3, threshold: float = 0.5) -> None:
        self.num_classes = num_classes
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        """Reset all accumulators."""
        self._tp = torch.zeros(self.num_classes, dtype=torch.float64)
        self._fp = torch.zeros(self.num_classes, dtype=torch.float64)
        self._fn = torch.zeros(self.num_classes, dtype=torch.float64)
        self._tn = torch.zeros(self.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def update(self, pred: Tensor, target: Tensor) -> None:
        """
        Accumulate statistics from a batch.

        Args:
            pred:   (B, C, H, W) raw logits or probabilities.
            target: (B, C, H, W) ground truth binary masks.
        """
        pred_bin = (torch.sigmoid(pred) > self.threshold).float()

        for c in range(self.num_classes):
            p = pred_bin[:, c].reshape(-1)
            t = target[:, c].reshape(-1)

            self._tp[c] += (p * t).sum().item()
            self._fp[c] += (p * (1 - t)).sum().item()
            self._fn[c] += ((1 - p) * t).sum().item()
            self._tn[c] += ((1 - p) * (1 - t)).sum().item()

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated statistics.

        Returns:
            Dictionary with keys like 'dice_wt', 'iou_tc', 'precision_et', etc.
            Also includes mean_dice across all classes.
        """
        results: Dict[str, float] = {}
        dice_values = []

        eps = 1e-7

        for c in range(self.num_classes):
            name = self.CLASS_NAMES[c] if c < len(self.CLASS_NAMES) else f"c{c}"
            tp, fp, fn = self._tp[c], self._fp[c], self._fn[c]

            dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
            iou = (tp + eps) / (tp + fp + fn + eps)
            precision = (tp + eps) / (tp + fp + eps)
            recall = (tp + eps) / (tp + fn + eps)

            results[f"dice_{name}"] = dice.item()
            results[f"iou_{name}"] = iou.item()
            results[f"precision_{name}"] = precision.item()
            results[f"recall_{name}"] = recall.item()

            dice_values.append(dice.item())

        results["mean_dice"] = sum(dice_values) / len(dice_values)
        return results

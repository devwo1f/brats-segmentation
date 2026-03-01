"""
losses.py — Loss functions for multi-class segmentation.
"""

import torch
from torch import Tensor, nn


class MultiClassDiceLoss(nn.Module):
    """
    Per-channel soft Dice loss, averaged (optionally weighted) across channels.

    For multi-class BraTS segmentation, each channel (WT, TC, ET) is
    treated as an independent binary segmentation problem. The Dice
    coefficient is computed per channel and then combined.

    Args:
        smooth: Smoothing constant to avoid division by zero.
        channel_weights: Optional per-channel weights [w_WT, w_TC, w_ET].
    """

    def __init__(
        self,
        smooth: float = 1.0,
        channel_weights: list = None,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        if channel_weights is None:
            channel_weights = [1.0, 1.0, 1.0]
        self.register_buffer(
            "channel_weights",
            torch.tensor(channel_weights, dtype=torch.float32),
        )

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            pred:   (B, C, H, W) predictions in [0, 1].
            target: (B, C, H, W) ground truth binary masks.

        Returns:
            Scalar weighted Dice loss.
        """
        assert pred.shape == target.shape, (
            f"Shape mismatch: pred {pred.shape} vs target {target.shape}"
        )

        batch_size, num_channels = pred.shape[0], pred.shape[1]

        # Flatten spatial dims: (B, C, H*W)
        pred_flat = pred.view(batch_size, num_channels, -1)
        target_flat = target.view(batch_size, num_channels, -1)

        # Per-channel Dice: (B, C)
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice  # (B, C)

        # Weighted mean over channels, then mean over batch
        weighted = dice_loss * self.channel_weights.unsqueeze(0)
        return weighted.mean()


class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy + Dice loss, applied per channel.

    Loss = α · BCE + (1 - α) · Dice

    Args:
        alpha: Weight for BCE component (default 0.5).
        smooth: Smoothing constant for Dice.
        channel_weights: Optional per-channel weights for Dice.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        smooth: float = 1.0,
        channel_weights: list = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = MultiClassDiceLoss(
            smooth=smooth, channel_weights=channel_weights
        )

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        Args:
            pred:   (B, C, H, W) raw logits from the model.
            target: (B, C, H, W) ground truth binary masks.

        Returns:
            Scalar combined BCE + Dice loss.
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(torch.sigmoid(pred), target)
        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss

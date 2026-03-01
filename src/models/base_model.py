"""
base_model.py — Abstract base class for segmentation models.
"""

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class BaseSegmentationModel(ABC, nn.Module):
    """
    Abstract base class for all segmentation models.

    Subclasses must implement:
        - forward(x: Tensor) -> Tensor
    """

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Prediction tensor of shape (B, C_out, H, W) with values in [0, 1].
        """
        ...

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> str:
        """Return a human-readable summary of the model."""
        total = self.count_parameters()
        lines = [
            f"Model: {self.__class__.__name__}",
            f"Trainable parameters: {total:,}",
            f"Estimated size (fp32): {total * 4 / 1024**2:.1f} MB",
        ]
        return "\n".join(lines)

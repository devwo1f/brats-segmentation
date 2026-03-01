"""
blocks.py — Reusable building blocks for U-Net style architectures.
"""

import torch
from torch import Tensor, nn


class ConvBlock(nn.Module):
    """
    Double convolution block: (Conv2d → BN → ReLU) × 2.

    This is the fundamental building block used in both encoder and
    decoder stages of the U-Net architecture.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """
    Encoder stage: MaxPool2d → ConvBlock.

    Downsamples spatial dimensions by 2× and increases channel depth.
    Returns both the pooled output (for the next stage) and the
    pre-pooled features (for skip connections).
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_block = ConvBlock(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pool(x)
        x = self.conv_block(x)
        return x


class DecoderBlock(nn.Module):
    """
    Decoder stage: ConvTranspose2d (upsample) → Concatenate skip → ConvBlock.

    Upsamples spatial dimensions by 2× and concatenates the corresponding
    encoder skip connection before applying the ConvBlock.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        # After concatenation with skip, input channels = out_channels * 2
        self.conv_block = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        """
        Args:
            x:    Features from the previous decoder stage, (B, C_in, H, W).
            skip: Skip connection from the encoder, (B, C_out, 2H, 2W).

        Returns:
            Decoded features, (B, C_out, 2H, 2W).
        """
        x = self.upsample(x)

        # Handle potential size mismatches from odd dimensions
        if x.shape != skip.shape:
            x = nn.functional.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=True
            )

        x = torch.cat([skip, x], dim=1)
        x = self.conv_block(x)
        return x

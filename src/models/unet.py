"""
unet.py — Standard U-Net for 2D multi-channel segmentation.

4 encoder stages, a bottleneck, 4 decoder stages with skip connections,
and a final 1×1 convolution + sigmoid for multi-class output.
"""

from typing import List

import torch
from torch import Tensor, nn

from src.models.base_model import BaseSegmentationModel
from src.models.blocks import ConvBlock, EncoderBlock, DecoderBlock


class UNet(BaseSegmentationModel):
    """
    Standard U-Net architecture with configurable depth and channel widths.

    Default configuration (4-channel input, 3-channel WT/TC/ET output):
        Encoder: 4→64 → 128 → 256 → 512
        Bottleneck: 512 → 1024
        Decoder: 1024 → 512 → 256 → 128 → 64
        Head: 64 → 3 (sigmoid)

    Args:
        in_channels: Number of input channels (default=4 for T1/T1ce/T2/FLAIR).
        out_channels: Number of output channels (default=3 for WT/TC/ET).
        encoder_channels: List of channel widths for each encoder stage.
        bottleneck_channels: Channel width at the bottleneck.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        encoder_channels: List[int] = None,
        bottleneck_channels: int = 1024,
    ) -> None:
        super().__init__()

        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]

        self.in_channels = in_channels
        self.out_channels = out_channels

        # ----- Encoder -----
        # Initial conv block (no pooling)
        self.enc_input = ConvBlock(in_channels, encoder_channels[0])

        # Encoder stages with downsampling
        self.encoders = nn.ModuleList()
        for i in range(1, len(encoder_channels)):
            self.encoders.append(
                EncoderBlock(encoder_channels[i - 1], encoder_channels[i])
            )

        # ----- Bottleneck -----
        self.bottleneck = EncoderBlock(encoder_channels[-1], bottleneck_channels)

        # ----- Decoder -----
        decoder_in_channels = [bottleneck_channels] + list(reversed(encoder_channels[1:]))
        decoder_out_channels = list(reversed(encoder_channels))

        self.decoders = nn.ModuleList()
        for d_in, d_out in zip(decoder_in_channels, decoder_out_channels):
            self.decoders.append(DecoderBlock(d_in, d_out))

        # ----- Output head -----
        self.head = nn.Sequential(
            nn.Conv2d(encoder_channels[0], out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the U-Net.

        Args:
            x: Input tensor of shape (B, in_channels, H, W).

        Returns:
            Predictions of shape (B, out_channels, H, W) with values in [0, 1].
        """
        # Encoder path — collect skip connections
        skips: List[Tensor] = []

        x = self.enc_input(x)
        skips.append(x)

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path — use skip connections in reverse order
        skips = skips[::-1]
        for i, decoder in enumerate(self.decoders):
            x = decoder(x, skips[i])

        # Output
        return self.head(x)

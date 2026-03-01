"""
test_model.py — Unit tests for the U-Net model architecture.
"""

import pytest
import torch

from src.models.unet import UNet
from src.models.blocks import ConvBlock, EncoderBlock, DecoderBlock


class TestConvBlock:
    """Tests for the ConvBlock module."""

    def test_output_shape(self):
        block = ConvBlock(in_channels=4, out_channels=64)
        x = torch.randn(2, 4, 240, 240)
        out = block(x)
        assert out.shape == (2, 64, 240, 240)

    def test_different_channels(self):
        block = ConvBlock(in_channels=128, out_channels=256)
        x = torch.randn(1, 128, 60, 60)
        out = block(x)
        assert out.shape == (1, 256, 60, 60)


class TestEncoderBlock:
    """Tests for the EncoderBlock (MaxPool + ConvBlock)."""

    def test_output_shape_halved(self):
        block = EncoderBlock(in_channels=64, out_channels=128)
        x = torch.randn(2, 64, 240, 240)
        out = block(x)
        assert out.shape == (2, 128, 120, 120)


class TestDecoderBlock:
    """Tests for the DecoderBlock (Upsample + Skip + ConvBlock)."""

    def test_output_shape_doubled(self):
        block = DecoderBlock(in_channels=128, out_channels=64)
        x = torch.randn(2, 128, 60, 60)
        skip = torch.randn(2, 64, 120, 120)
        out = block(x, skip)
        assert out.shape == (2, 64, 120, 120)


class TestUNet:
    """Tests for the full U-Net model."""

    def test_output_shape_default(self):
        """Output shape should match (B, out_channels, H, W)."""
        model = UNet(in_channels=4, out_channels=3)
        x = torch.randn(2, 4, 240, 240)
        out = model(x)
        assert out.shape == (2, 3, 240, 240)

    def test_output_range(self):
        """Output should be raw logits (unbounded); sigmoid is applied in loss/inference."""
        model = UNet(in_channels=4, out_channels=3)
        x = torch.randn(1, 4, 240, 240)
        out = model(x)
        # Logits can be any real value; verify they're finite
        assert torch.isfinite(out).all()
        # After sigmoid, values should be in [0, 1]
        probs = torch.sigmoid(out)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_parameter_count_reasonable(self):
        """Parameter count should be in a reasonable range for U-Net."""
        model = UNet(in_channels=4, out_channels=3)
        params = model.count_parameters()
        # U-Net with [64,128,256,512] encoder + 1024 bottleneck ~ 31M params
        assert 20_000_000 < params < 50_000_000

    def test_summary_returns_string(self):
        model = UNet(in_channels=4, out_channels=3)
        summary = model.summary()
        assert isinstance(summary, str)
        assert "UNet" in summary

    def test_custom_encoder_channels(self):
        """Model works with custom encoder channel widths."""
        model = UNet(
            in_channels=4,
            out_channels=3,
            encoder_channels=[32, 64, 128],
            bottleneck_channels=256,
        )
        x = torch.randn(1, 4, 240, 240)
        out = model(x)
        assert out.shape == (1, 3, 240, 240)

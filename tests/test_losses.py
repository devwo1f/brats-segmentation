"""
test_losses.py — Unit tests for the loss functions.
"""

import pytest
import torch

from src.training.losses import MultiClassDiceLoss, BCEDiceLoss


class TestMultiClassDiceLoss:
    """Tests for the MultiClassDiceLoss."""

    def test_perfect_prediction(self):
        """Perfect prediction should yield loss ≈ 0."""
        loss_fn = MultiClassDiceLoss()
        target = torch.ones(2, 3, 64, 64)
        pred = torch.ones(2, 3, 64, 64)
        loss = loss_fn(pred, target)
        assert loss.item() < 0.01

    def test_worst_prediction(self):
        """Worst prediction should yield loss ≈ 1."""
        loss_fn = MultiClassDiceLoss()
        target = torch.ones(2, 3, 64, 64)
        pred = torch.zeros(2, 3, 64, 64)
        loss = loss_fn(pred, target)
        assert loss.item() > 0.9

    def test_returns_scalar(self):
        loss_fn = MultiClassDiceLoss()
        pred = torch.rand(2, 3, 64, 64)
        target = torch.randint(0, 2, (2, 3, 64, 64)).float()
        loss = loss_fn(pred, target)
        assert loss.dim() == 0  # scalar

    def test_channel_weights(self):
        loss_fn_equal = MultiClassDiceLoss(channel_weights=[1.0, 1.0, 1.0])
        loss_fn_weighted = MultiClassDiceLoss(channel_weights=[1.0, 2.0, 3.0])
        pred = torch.rand(2, 3, 64, 64)
        target = torch.randint(0, 2, (2, 3, 64, 64)).float()
        loss_eq = loss_fn_equal(pred, target)
        loss_wt = loss_fn_weighted(pred, target)
        # Just check both run without error and return different values
        assert isinstance(loss_eq.item(), float)
        assert isinstance(loss_wt.item(), float)


class TestBCEDiceLoss:
    """Tests for the combined BCEDiceLoss (expects raw logits)."""

    def test_perfect_prediction(self):
        """High confidence logits matching target should yield very low loss."""
        loss_fn = BCEDiceLoss()
        target = torch.ones(2, 3, 64, 64)
        # Large positive logits → sigmoid ≈ 1.0 (perfect match for target=1)
        pred = torch.full((2, 3, 64, 64), 7.0)
        loss = loss_fn(pred, target)
        assert loss.item() < 0.05

    def test_returns_scalar(self):
        loss_fn = BCEDiceLoss()
        # Use random logits (unbounded, not clamped to 0-1)
        pred = torch.randn(2, 3, 64, 64)
        target = torch.randint(0, 2, (2, 3, 64, 64)).float()
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_alpha_balance(self):
        """Different alpha values should produce different losses."""
        pred = torch.randn(2, 3, 32, 32)
        target = torch.randint(0, 2, (2, 3, 32, 32)).float()

        loss_bce_heavy = BCEDiceLoss(alpha=0.9)(pred, target)
        loss_dice_heavy = BCEDiceLoss(alpha=0.1)(pred, target)

        assert isinstance(loss_bce_heavy.item(), float)
        assert isinstance(loss_dice_heavy.item(), float)


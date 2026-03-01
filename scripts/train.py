"""
train.py — Training entry point for the BraTS 2020 segmentation pipeline.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/custom.yaml
    python scripts/train.py --epochs 10 --batch_size 2
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.config import TrainingConfig
from src.training.losses import BCEDiceLoss
from src.training.trainer import Trainer
from src.data.loader_factory import DataLoaderFactory
from src.models.unet import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BraTS 2020 segmentation model")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML config file"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    config = TrainingConfig.from_yaml(args.config)

    # Apply CLI overrides
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.lr is not None:
        config.training.learning_rate = args.lr

    print("=" * 60)
    print("BraTS 2020 — Multi-Class Brain Tumor Segmentation")
    print("=" * 60)
    print(f"  Data root:    {config.data.root_dir}")
    print(f"  Model:        {config.model.name}")
    print(f"  Out channels: {config.model.out_channels} (WT/TC/ET)")
    print(f"  Batch size:   {config.training.batch_size}")
    print(f"  Epochs:       {config.training.epochs}")
    print(f"  Mixed prec:   {config.training.mixed_precision}")
    print(f"  LR:           {config.training.learning_rate}")

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device:       {device}", end="")
    if torch.cuda.is_available():
        print(f" ({torch.cuda.get_device_name(0)})")
    else:
        print(" (CPU — CUDA not available!)")
    print(f"  PyTorch:      {torch.__version__}")
    print()

    # Create data loaders
    loader_factory = DataLoaderFactory(config.to_dict())
    loaders = loader_factory.create_all()

    print(f"  Train batches: {len(loaders['train'])}")
    print(f"  Val batches:   {len(loaders['val'])}")
    print(f"  Test batches:  {len(loaders['test'])}")
    print()

    # Create model
    model = UNet(
        in_channels=config.data.in_channels,
        out_channels=config.model.out_channels,
        encoder_channels=config.model.encoder_channels,
        bottleneck_channels=config.model.bottleneck_channels,
    )
    print(model.summary())
    print()

    # Create loss and trainer
    criterion = BCEDiceLoss(alpha=0.5)
    trainer = Trainer(
        model=model,
        criterion=criterion,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        config=config,
    )

    # Train
    history = trainer.fit()
    print("\n✅ Training complete!")
    print(f"Best mean Dice: {trainer.best_dice:.4f}")


if __name__ == "__main__":
    main()

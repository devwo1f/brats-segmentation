"""
predict.py — Inference + RANO metrology extraction.

Loads a trained model checkpoint, runs inference on the test set,
extracts RANO measurements per slice/region, and exports the report.

Usage:
    python scripts/predict.py
    python scripts/predict.py --checkpoint checkpoints/best_model.pt
    python scripts/predict.py --output results/rano_report.csv
"""

import sys
import os
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.config import TrainingConfig
from src.data.loader_factory import DataLoaderFactory
from src.models.unet import UNet
from src.metrology.rano_calculator import RANOCalculator
from src.metrology.report import MetrologyReport


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BraTS 2020 inference + RANO")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_model.pt",
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--output", type=str, default="results/rano_report.csv",
        help="Output path for RANO CSV report"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Binarization threshold for predictions"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = TrainingConfig.from_yaml(args.config)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = UNet(
        in_channels=config.data.in_channels,
        out_channels=config.model.out_channels,
        encoder_channels=config.model.encoder_channels,
        bottleneck_channels=config.model.bottleneck_channels,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(mean Dice: {checkpoint['mean_dice']:.4f})")

    # Create test loader
    loader_factory = DataLoaderFactory(config.to_dict())
    loaders = loader_factory.create_all()
    test_loader = loaders["test"]

    # RANO calculator
    rano_calc = RANOCalculator(
        min_contour_area=config.metrology.min_contour_area,
        pixel_spacing_mm=(1.0, 1.0),  # BraTS native is 1mm isotropic
    )
    report = MetrologyReport()

    print(f"\nRunning inference on {len(test_loader)} batches...")

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            preds = model(images)

            # Binarize predictions
            preds_bin = (preds > args.threshold).cpu().numpy().astype(np.float32)

            # Extract RANO metrics for each sample in the batch
            for i in range(preds_bin.shape[0]):
                global_idx = batch_idx * test_loader.batch_size + i
                sample = test_loader.dataset.samples[global_idx]
                patient_idx, slice_idx = sample
                patient_id = test_loader.dataset.patient_dirs[patient_idx].name

                mask_3ch = preds_bin[i]  # (3, H, W)
                region_metrics = rano_calc.compute_all_regions(mask_3ch)

                for region, metrics in region_metrics.items():
                    report.add(
                        patient_id=patient_id,
                        slice_id=slice_idx,
                        region=region,
                        metrics=metrics,
                    )

    # Export results
    report.to_csv(args.output)

    # Print summary
    summary = report.summary()
    if not summary.empty:
        print("\n" + "=" * 60)
        print("RANO Summary (max per patient, per region)")
        print("=" * 60)
        print(summary.to_string(index=False))

    print(f"\n✅ Inference complete. {len(report)} measurements saved to {args.output}")


if __name__ == "__main__":
    main()

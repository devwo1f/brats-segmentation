# BraTS 2020 — 2D Multi-Channel Brain Tumor Segmentation

A modular, OOP-based PyTorch pipeline for segmenting brain tumors from the
[BraTS 2020 dataset](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data).
Stacks 4 MRI modalities (T1, T1ce, T2, FLAIR) into 4-channel 2D inputs, trains a U-Net,
and extracts RANO clinical metrology metrics (cross-sectional area + perpendicular diameters)
for Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET).

Optimized for **NVIDIA RTX 4060 (8 GB VRAM)** with mixed-precision training.

---

## Project Structure

```
brats-segmentation/
├── configs/default.yaml        # Hyperparameters & paths
├── src/
│   ├── data/                   # Dataset, augmentations, data loaders
│   ├── models/                 # U-Net architecture (blocks + model)
│   ├── training/               # Losses, metrics, trainer, config
│   └── metrology/              # RANO contour extraction & reporting
├── scripts/
│   ├── train.py                # Training entry point
│   └── predict.py              # Inference + RANO extraction
└── tests/                      # Unit tests (pytest)
```

## Setup

```bash
# 1. Clone and enter project
cd brats-segmentation

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download BraTS 2020 data from Kaggle and place under:
#    data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/
```

## Training

```bash
python scripts/train.py                           # defaults from configs/default.yaml
python scripts/train.py --epochs 10 --batch_size 2 # quick sanity run
```

## Inference + RANO

```bash
python scripts/predict.py --checkpoint checkpoints/best_model.pt
```

Outputs a CSV with per-patient, per-slice, per-region RANO measurements.

## Testing

```bash
python -m pytest tests/ -v
```

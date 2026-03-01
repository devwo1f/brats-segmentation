# BraTS 2020 — 2D Multi-Channel Brain Tumor Segmentation

A modular, OOP-based PyTorch pipeline for **automated brain tumor segmentation** from MRI scans using the [BraTS 2020 dataset](https://www.kaggle.com/datasets/awsaf49/brats2020-training-data). The system trains a **U-Net** deep learning model on 4-channel MRI inputs, segments three hierarchical tumor sub-regions, and extracts **RANO clinical metrology measurements** for quantitative tumor assessment.

Optimized for **NVIDIA RTX 4060 (8 GB VRAM)** with FP16 mixed-precision training.

---

## Table of Contents

- [What This Project Solves](#what-this-project-solves)
- [Clinical Relevance](#clinical-relevance)
- [How It Works](#how-it-works)
- [Project Architecture](#project-architecture)
- [File-by-File Breakdown](#file-by-file-breakdown)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Testing](#testing)
- [Configuration Reference](#configuration-reference)

---

## What This Project Solves

Brain tumors (gliomas) are among the deadliest cancers, and **manual segmentation by radiologists is time-consuming, subjective, and error-prone**. A single MRI study can contain 155+ axial slices across 4 imaging modalities — manually delineating tumor boundaries on each slice takes considerable expertise and time.

This project builds an **end-to-end automated pipeline** that:

1. **Ingests** multi-modal MRI scans (T1, T1-contrast enhanced, T2, FLAIR)
2. **Segments** three hierarchical tumor sub-regions pixel-by-pixel using deep learning
3. **Extracts** standardized clinical measurements (RANO criteria) from the segmented tumors
4. **Exports** quantitative reports for clinical decision-making

### The Three Tumor Sub-Regions

Brain tumors are not uniform — they contain distinct biological regions that must be segmented separately:

| Region | Abbreviation | Clinical Significance |
|--------|-------------|----------------------|
| **Whole Tumor** | WT | The entire tumor extent including all sub-regions — defines the full tumor boundary |
| **Tumor Core** | TC | The active/necrotic tumor excluding surrounding edema — indicates tumor aggressiveness |
| **Enhancing Tumor** | ET | The contrast-enhanced portion — represents the most actively growing tumor tissue |

These regions are **hierarchically nested**: ET ⊆ TC ⊆ WT (every enhancing tumor pixel is also tumor core, and every tumor core pixel is also whole tumor).

---

## Clinical Relevance

### RANO Criteria

The **Response Assessment in Neuro-Oncology (RANO)** criteria are the international standard for evaluating brain tumor treatment response. They measure:

- **Bidimensional product**: The product of the longest diameter and its perpendicular — used to classify response as Complete Response, Partial Response, Stable Disease, or Progressive Disease
- **Cross-sectional area**: Total tumor area in each axial slice
- **Perpendicular diameters**: Major and minor axis lengths of the tumor contour

These measurements are critical for:
- **Treatment planning**: Deciding between surgery, radiation, chemotherapy
- **Treatment monitoring**: Tracking whether the tumor is responding to therapy
- **Clinical trials**: Standardized response evaluation across institutions

### Why Automation Matters

| Manual Process | Automated Pipeline |
|---------------|-------------------|
| 30-60 min per study | Seconds per study |
| Inter-observer variability | Consistent, reproducible |
| Subjective boundary decisions | Objective pixel-level prediction |
| Limited to 2D measurements | Full volumetric analysis |

---

## How It Works

### Pipeline Overview

```
MRI Scan (4 modalities)
        │
        ▼
┌──────────────────┐
│   Data Loading    │  Load pre-sliced HDF5 files (240×240×4 images)
│   & Augmentation  │  Random flips, rotations, contrast adjustments
└────────┬─────────┘
         ▼
┌──────────────────┐
│    U-Net Model    │  Encoder-Decoder with skip connections
│   (31M params)    │  Outputs 3-channel segmentation logits
└────────┬─────────┘
         ▼
┌──────────────────┐
│   Loss Function   │  BCE (with logits) + Dice Loss
│   & Optimization  │  AdamW + Mixed Precision (FP16)
└────────┬─────────┘
         ▼
┌──────────────────┐
│  RANO Metrology   │  Contour extraction → diameter measurement
│     Reporting     │  CSV/JSON export per patient/slice/region
└──────────────────┘
```

### Training Process

1. **Data** is split at the **volume level** (not slice level) into 80% train / 10% val / 10% test — this prevents data leakage where slices from the same patient appear in both training and validation
2. **Augmentation** is applied only to training data: random flips, rotations, brightness/contrast adjustments
3. The U-Net outputs **raw logits** for each of the 3 tumor classes
4. **BCEWithLogitsLoss + Dice Loss** provides a balanced training signal (pixel accuracy + region overlap)
5. **Mixed precision** (FP16) halves GPU memory usage and speeds training ~2x
6. **Early stopping** (patience=7) automatically stops training when validation performance plateaus
7. The best model checkpoint is saved based on mean Dice score across all 3 classes

---

## Project Architecture

```
brats-segmentation/
├── configs/
│   └── default.yaml             # All hyperparameters & paths
├── scripts/
│   ├── train.py                 # Training entry point
│   └── predict.py               # Inference + RANO report generation
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── base_dataset.py      # Abstract dataset interface
│   │   ├── brats_dataset.py     # BraTS HDF5 dataset loader
│   │   ├── augmentations.py     # Albumentations-based transforms
│   │   └── loader_factory.py    # DataLoader creation with volume splits
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py        # Abstract model interface
│   │   ├── blocks.py            # U-Net building blocks
│   │   └── unet.py              # Full U-Net architecture
│   ├── training/
│   │   ├── __init__.py
│   │   ├── config.py            # Configuration dataclasses
│   │   ├── losses.py            # Dice + BCE+Dice loss functions
│   │   ├── metrics.py           # Dice, IoU, Precision, Recall
│   │   └── trainer.py           # Training loop with mixed precision
│   └── metrology/
│       ├── __init__.py
│       ├── contour_extractor.py # OpenCV contour extraction
│       ├── rano_calculator.py   # RANO measurements (diameters, area)
│       └── report.py            # Aggregation & CSV/JSON export
├── tests/
│   ├── test_dataset.py          # Dataset loading tests
│   ├── test_losses.py           # Loss function tests
│   ├── test_model.py            # Model architecture tests
│   └── test_rano.py             # RANO calculation tests
├── requirements.txt
└── README.md
```

---

## File-by-File Breakdown

### Configuration

#### `configs/default.yaml`
Central configuration file containing all tunable parameters:
- **Data**: root directory path, image size (240), modality list, train/val/test split ratios
- **Model**: architecture name, encoder channel widths `[64, 128, 256, 512]`, bottleneck channels (1024), output channels (3 for WT/TC/ET)
- **Training**: batch size (4), epochs (50), learning rate (1e-4), weight decay (1e-5), mixed precision flag, early stopping patience (7)
- **Metrology**: minimum contour area threshold for RANO extraction

---

### Scripts (Entry Points)

#### `scripts/train.py`
The main training entry point. It:
1. Parses CLI arguments (config path, epochs, batch size, learning rate overrides)
2. Loads configuration from YAML and applies any CLI overrides
3. Prints a diagnostic banner showing device, PyTorch version, and GPU name
4. Creates volume-level-split data loaders via `DataLoaderFactory`
5. Instantiates the U-Net model and `BCEDiceLoss`
6. Creates a `Trainer` and calls `trainer.fit()` to run the full training loop
7. Reports the best mean Dice score upon completion

#### `scripts/predict.py`
Inference and RANO metrology extraction. It:
1. Loads a trained model checkpoint
2. Runs forward passes on the test set (with `torch.sigmoid()` for probability conversion)
3. Binarizes predictions at a configurable threshold (default 0.5)
4. Passes each segmentation mask through the RANO calculator (contour extraction → diameter measurement)
5. Aggregates all measurements into a `MetrologyReport`
6. Exports results to CSV (`results/rano_report.csv`) and JSON

---

### Data Module (`src/data/`)

#### `src/data/base_dataset.py`
Abstract base class (`BaseDataset`) extending PyTorch's `Dataset`. Defines the interface:
- `_load_sample(index)`: subclasses must implement to return `(image, mask)` arrays
- `__getitem__()`: calls `_load_sample()`, applies optional transforms, converts to PyTorch tensors
- Properties: `root_dir`, `transform`

#### `src/data/brats_dataset.py`
Concrete implementation for BraTS 2020 data stored as **pre-sliced HDF5 files**. Each `.h5` file contains:
- `image`: (240, 240, 4) float64 — z-score normalized T1/T1ce/T2/FLAIR
- `mask`: (240, 240, 3) uint8 — binary WT/TC/ET channels

Key mechanics:
- **Discovery**: scans `root_dir` for files matching `volume_*_slice_*.h5` using regex
- **Volume tracking**: parses volume IDs from filenames for patient-level splitting
- **Indexing**: builds a flat list of `(volume_id, slice_idx, filepath)` tuples
- **Empty slice filtering**: optionally removes slices with fewer than `min_tumor_area` foreground pixels
- **Loading**: opens H5 file, reads arrays, transposes from (H,W,C) → (C,H,W), casts to float32

#### `src/data/augmentations.py`
Wraps the [Albumentations](https://albumentations.ai/) library for consistent augmentation. Provides:
- **`train_transform`**: random horizontal/vertical flips, ±15° rotation, brightness/contrast jitter, Gaussian blur/noise — all applied identically to image and mask
- **`eval_transform`**: no augmentation, just ensures consistent format

The transforms operate on the spatial dimensions while preserving multi-channel alignment.

#### `src/data/loader_factory.py`
Factory class that creates train/val/test `DataLoader` instances. Critical design:
- **Volume-level splitting**: shuffles volume IDs (not individual slices) with a fixed seed, then assigns to 80/10/10 splits — this prevents data leakage where adjacent slices from the same patient appear in different splits
- **Efficient initialization**: creates datasets with `include_empty_slices=True` (fast, no I/O), filters by volume ID, then optionally removes empty slices only from the small val/test subsets
- Configures pinned memory, worker counts, and shuffling per split

---

### Model Module (`src/models/`)

#### `src/models/base_model.py`
Abstract base class for segmentation models, defining:
- `forward(x)`: abstract method — takes `(B, C, H, W)` input, returns `(B, out_channels, H, W)` logits
- `count_parameters()`: returns total trainable parameter count
- `summary()`: returns a formatted string with model name, parameter count, and estimated memory size

#### `src/models/blocks.py`
Reusable building blocks for the U-Net:

- **`ConvBlock`**: Two consecutive `Conv2d → BatchNorm → ReLU` layers. The fundamental feature extraction unit.
- **`EncoderBlock`**: `MaxPool2d(2) → ConvBlock`. Halves spatial resolution while doubling channels. Forms one encoder stage.
- **`DecoderBlock`**: `ConvTranspose2d(↑2x) → Concatenate(skip) → ConvBlock`. Upsamples features and fuses with skip connections.

#### `src/models/unet.py`
The full U-Net architecture (31M parameters):

```
Input (B, 4, 240, 240)
  │
  ▼ ConvBlock(4→64)          ──────────────────────┐ skip
  ▼ EncoderBlock(64→128)     ─────────────────┐    │
  ▼ EncoderBlock(128→256)    ────────────┐     │    │
  ▼ EncoderBlock(256→512)    ───────┐    │     │    │
  ▼ Bottleneck(512→1024)            │    │     │    │
  ▼ DecoderBlock(1024→512)  ◄───────┘    │     │    │
  ▼ DecoderBlock(512→256)   ◄────────────┘     │    │
  ▼ DecoderBlock(256→128)   ◄──────────────────┘    │
  ▼ DecoderBlock(128→64)    ◄───────────────────────┘
  ▼ Conv2d(64→3, 1×1)       Raw logits
  │
Output (B, 3, 240, 240)     Logits for WT, TC, ET
```

The model outputs **raw logits** (no sigmoid) — sigmoid is applied downstream in the loss function and inference pipeline. This design enables safe FP16 mixed-precision training.

---

### Training Module (`src/training/`)

#### `src/training/config.py`
Defines nested `@dataclass` classes for strongly-typed configuration:
- `DataConfig`: root_dir, image_size, split ratios, num_workers
- `ModelConfig`: architecture name, encoder channels, bottleneck channels
- `TrainingConfig`: learning rate, batch size, epochs, mixed precision, early stopping
- `to_dict()` / `from_yaml()`: serialization to/from YAML config files

#### `src/training/losses.py`
Two loss functions designed for multi-class segmentation:

- **`MultiClassDiceLoss`**: Computes per-channel Soft Dice loss (measures overlap between prediction and ground truth). Supports optional per-class weighting (e.g., weighting ET higher since it's the rarest class). Operates on probabilities (after sigmoid).

- **`BCEDiceLoss`**: Combined loss = `α × BCEWithLogits + (1-α) × Dice`. Uses `BCEWithLogitsLoss` for autocast-safe mixed precision training. Applies `sigmoid()` internally before Dice computation. The combination provides both pixel-level accuracy (BCE) and region-level overlap (Dice).

#### `src/training/metrics.py`
`SegmentationMetrics` class that tracks per-class (WT/TC/ET) metrics across batches:
- **Dice Coefficient**: 2·|P∩T| / (|P|+|T|) — the primary metric for segmentation quality
- **IoU (Jaccard)**: |P∩T| / |P∪T| — stricter overlap measure
- **Precision**: |P∩T| / |P| — how much of what we predicted is correct
- **Recall**: |P∩T| / |T| — how much of the actual tumor we detected

Internally tracks true positives, false positives, false negatives, and true negatives. Applies `sigmoid()` before thresholding logits at 0.5.

#### `src/training/trainer.py`
The main training loop orchestrator with:
- **Device management**: auto-selects CUDA if available
- **Mixed precision**: uses `torch.amp.GradScaler` and `autocast(device_type="cuda")` for FP16 training
- **Training epoch**: forward pass → loss → backward pass (with gradient scaling for FP16 stability)
- **Validation epoch**: forward pass → loss + metric computation (no gradients)
- **Early stopping**: tracks best validation Dice, stops if no improvement for `patience` epochs
- **Checkpointing**: saves model state dict to `checkpoints/best_model.pt` when a new best Dice is achieved

---

### Metrology Module (`src/metrology/`)

#### `src/metrology/contour_extractor.py`
`TumorContourExtractor` uses OpenCV to extract contours from binary segmentation masks:
- Applies `cv2.findContours()` to find all contour boundaries
- Filters out contours smaller than `min_contour_area` (removes noise)
- Returns sorted contours (largest first) for downstream measurement

#### `src/metrology/rano_calculator.py`
`RANOCalculator` computes RANO-standard measurements from contours:
- **Cross-sectional area**: `cv2.contourArea()` converted to mm² using pixel spacing
- **Perpendicular diameters**: fits a minimum-area rotated rectangle (`cv2.minAreaRect`), extracts the major (longest) and minor (perpendicular) axes in mm
- **Bidimensional product**: major × minor diameter — the key RANO metric for treatment response classification
- Processes all three regions (WT, TC, ET) and returns measurements per region

#### `src/metrology/report.py`
`MetrologyReport` aggregates RANO measurements across patients and slices:
- Stores measurements as a list of dictionaries with patient_id, slice_id, region, and all metrics
- `to_dataframe()`: converts to pandas DataFrame with summary statistics
- `to_csv()` / `to_json()`: exports to standard formats for clinical review

---

### Tests (`tests/`)

All 34 tests use **synthetic data** to verify correctness without requiring the actual BraTS dataset.

#### `tests/test_dataset.py` (8 tests)
- Verifies volume discovery from synthetic H5 files
- Checks output shapes: image `(4, 240, 240)`, mask `(3, 240, 240)`
- Validates mask is binary (0 and 1 only)
- Confirms hierarchical nesting: WT ⊇ TC ⊇ ET
- Tests empty slice filtering
- Verifies float32 output dtype

#### `tests/test_losses.py` (6 tests)
- Dice loss: perfect prediction → loss ≈ 0, worst prediction → loss ≈ 1
- BCE+Dice: high-confidence logits matching target → low loss
- Validates scalar output and channel weighting

#### `tests/test_model.py` (6 tests)
- U-Net output shape matches input spatial dimensions
- Output logits are finite (no NaN/Inf)
- Parameter count in expected range (20-50M)
- Custom encoder configurations work correctly

#### `tests/test_rano.py` (14 tests)
- Cross-sectional area calculation accuracy
- Perpendicular diameter extraction from known shapes
- Bidimensional product computation
- Edge cases: empty masks, multiple contours, tiny tumors

---

## Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/devwo1f/brats-segmentation.git
cd brats-segmentation

# 2. Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate              # Windows
# source venv/bin/activate         # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install PyTorch with CUDA (for GPU training)
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 5. Place BraTS 2020 data (pre-sliced HDF5 format) under:
#    src/data/BraTS2020_TrainingData/content/data/
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `torch>=2.1` | Deep learning framework |
| `torchvision>=0.16` | Image transforms and utilities |
| `numpy` | Numerical arrays |
| `h5py` | Loading HDF5 dataset files |
| `opencv-python-headless` | Contour extraction for RANO |
| `albumentations` | Data augmentation pipeline |
| `scikit-learn` | Utility functions |
| `pandas` | Metrology report tabulation |
| `pyyaml` | Configuration parsing |
| `tqdm` | Training progress bars |
| `pytest` | Unit testing |

---

## Usage

### Training

```bash
# Train with default config (50 epochs, batch size 4, mixed precision)
python scripts/train.py

# Override hyperparameters via CLI
python scripts/train.py --epochs 10 --batch_size 2 --lr 3e-4

# Use a custom config
python scripts/train.py --config configs/custom.yaml
```

Training will display per-epoch loss and Dice metrics. The best model is saved to `checkpoints/best_model.pt`.

### Inference & RANO Report

```bash
# Run inference on the test set and generate RANO measurements
python scripts/predict.py --checkpoint checkpoints/best_model.pt

# Custom threshold for binarization
python scripts/predict.py --checkpoint checkpoints/best_model.pt --threshold 0.4
```

Outputs:
- `results/rano_report.csv` — per-patient, per-slice, per-region RANO measurements
- `results/rano_report.json` — same data in JSON format

### Testing

```bash
# Run all 34 tests
python -m pytest tests/ -v
```

---

## Configuration Reference

```yaml
data:
  root_dir: "./src/data/BraTS2020_TrainingData/content/data"
  image_size: 240              # Input spatial resolution
  in_channels: 4               # T1, T1ce, T2, FLAIR
  modalities: ["t1", "t1ce", "t2", "flair"]
  min_tumor_area: 10           # Min foreground pixels to include slice
  train_split: 0.8             # 80% training
  val_split: 0.1               # 10% validation
  test_split: 0.1              # 10% testing
  num_workers: 2               # DataLoader worker processes

model:
  name: "UNet"
  encoder_channels: [64, 128, 256, 512]
  bottleneck_channels: 1024
  out_channels: 3              # WT, TC, ET

training:
  batch_size: 4                # Fits in 8GB VRAM with mixed precision
  epochs: 50                   # Max epochs (early stopping may terminate sooner)
  learning_rate: 1.0e-4        # AdamW learning rate
  weight_decay: 1.0e-5         # L2 regularization
  mixed_precision: true        # FP16 for speed and memory savings
  early_stopping_patience: 7   # Stop after 7 epochs without improvement
  checkpoint_dir: "./checkpoints"

metrology:
  min_contour_area: 50         # Ignore contours smaller than this (noise)
```

---

## Dataset

The project uses the **BraTS 2020 Training Dataset** in a pre-sliced HDF5 format (commonly found on Kaggle). The dataset contains:

- **369 patient volumes** split into **57,195 axial slices**
- **4 MRI modalities** per slice: T1, T1-contrast enhanced, T2, FLAIR
- **3 segmentation masks** per slice: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET)
- **Resolution**: 240 × 240 pixels per slice
- **Pre-processing**: images are already z-score normalized; masks are already encoded as binary channels

### Data Format

Each HDF5 file (`volume_X_slice_Y.h5`) contains:
```
├── image   (240, 240, 4)  float64  — normalized MRI intensities
└── mask    (240, 240, 3)  uint8    — binary segmentation labels
```

---

## License

This project is for educational and research purposes.

The BraTS 2020 dataset is provided by the [Medical Image Computing and Computer Assisted Intervention (MICCAI)](http://www.miccai.org/) society and should be used in accordance with its original license terms.

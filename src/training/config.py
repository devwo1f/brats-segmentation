"""
config.py — Training configuration dataclass loaded from YAML.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml


@dataclass
class DataConfig:
    """Data-related configuration."""
    root_dir: str = "./data/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
    image_size: int = 240
    in_channels: int = 4
    modalities: List[str] = field(default_factory=lambda: ["t1", "t1ce", "t2", "flair"])
    slice_axis: int = 2
    min_tumor_area: int = 10
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    num_workers: int = 2


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    name: str = "UNet"
    encoder_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    bottleneck_channels: int = 1024
    out_channels: int = 3


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    batch_size: int = 4
    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    mixed_precision: bool = True
    early_stopping_patience: int = 7
    checkpoint_dir: str = "./checkpoints"


@dataclass
class MetrologyConfig:
    """RANO metrology configuration."""
    min_contour_area: int = 50


@dataclass
class TrainingConfig:
    """
    Top-level configuration container aggregating all sub-configs.

    Can be loaded from a YAML file or instantiated with defaults.
    """
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    metrology: MetrologyConfig = field(default_factory=MetrologyConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainConfig(**raw.get("training", {})),
            metrology=MetrologyConfig(**raw.get("metrology", {})),
        )

    def to_dict(self) -> dict:
        """Serialize to a plain dictionary."""
        from dataclasses import asdict
        return asdict(self)

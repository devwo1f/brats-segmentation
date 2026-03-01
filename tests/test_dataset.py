"""
test_dataset.py — Unit tests for the BraTSDataset.

These tests use synthetic HDF5 data to verify shape, dtype, and mask encoding
without requiring the actual BraTS 2020 dataset to be downloaded.
"""

import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from src.data.brats_dataset import BraTSDataset


@pytest.fixture
def synthetic_h5_dir():
    """
    Create a temporary directory with synthetic BraTS-format HDF5 files
    for two volumes, each with 10 axial slices.
    """
    with tempfile.TemporaryDirectory() as tmp:
        for vol_num in range(1, 3):
            vol_id = f"volume_{vol_num}"

            for slice_idx in range(10):
                filepath = Path(tmp) / f"{vol_id}_slice_{slice_idx}.h5"

                # Create random image data (H, W, 4) — simulating z-score normalized
                image = np.random.randn(240, 240, 4).astype(np.float64)

                # Create mask data (H, W, 3)
                mask = np.zeros((240, 240, 3), dtype=np.uint8)

                # Place some tumor in slices 3-7
                if 3 <= slice_idx <= 7:
                    # WT (channel 0) — largest region
                    mask[100:140, 100:140, 0] = 1
                    # TC (channel 1) — subset of WT
                    mask[110:130, 110:130, 1] = 1
                    # ET (channel 2) — subset of TC
                    mask[115:125, 115:125, 2] = 1

                with h5py.File(str(filepath), "w") as f:
                    f.create_dataset("image", data=image)
                    f.create_dataset("mask", data=mask)

        yield tmp


class TestBraTSDataset:
    """Tests for the BraTSDataset class."""

    def test_discovers_volumes(self, synthetic_h5_dir):
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        assert len(ds.volume_ids) == 2

    def test_image_shape(self, synthetic_h5_dir):
        """Image should be (4, 240, 240)."""
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        image, mask = ds[0]
        assert image.shape == (4, 240, 240)

    def test_mask_shape(self, synthetic_h5_dir):
        """Mask should be (3, 240, 240) for WT/TC/ET."""
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        image, mask = ds[0]
        assert mask.shape == (3, 240, 240)

    def test_mask_is_binary(self, synthetic_h5_dir):
        """Each mask channel should contain only 0s and 1s."""
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        _, mask = ds[5]  # slice with tumor
        unique_vals = set(mask.unique().numpy().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_mask_hierarchy(self, synthetic_h5_dir):
        """WT should contain TC, TC should contain ET: WT ⊇ TC ⊇ ET."""
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        # Find a slice with tumor
        for i in range(len(ds)):
            _, mask = ds[i]
            if mask[0].sum() > 0 and mask[2].sum() > 0:
                wt, tc, et = mask[0].numpy(), mask[1].numpy(), mask[2].numpy()
                # Every TC pixel should also be WT
                assert np.all(tc <= wt)
                # Every ET pixel should also be TC
                assert np.all(et <= tc)
                break

    def test_total_samples(self, synthetic_h5_dir):
        """With include_empty_slices=True, should have 2 volumes × 10 slices = 20."""
        ds = BraTSDataset(
            root_dir=synthetic_h5_dir,
            include_empty_slices=True,
        )
        assert len(ds) == 20

    def test_filtering_removes_empty(self, synthetic_h5_dir):
        """With include_empty_slices=False, should have fewer samples."""
        ds_all = BraTSDataset(
            root_dir=synthetic_h5_dir,
            include_empty_slices=True,
        )
        ds_filtered = BraTSDataset(
            root_dir=synthetic_h5_dir,
            include_empty_slices=False,
            min_tumor_area=1,
        )
        assert len(ds_filtered) < len(ds_all)
        assert len(ds_filtered) > 0

    def test_image_dtype(self, synthetic_h5_dir):
        """Output tensors should be float32."""
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        image, mask = ds[0]
        assert image.dtype.is_floating_point
        assert mask.dtype.is_floating_point

    def test_repr(self, synthetic_h5_dir):
        ds = BraTSDataset(root_dir=synthetic_h5_dir)
        r = repr(ds)
        assert "BraTSDataset" in r
        assert "volumes=2" in r

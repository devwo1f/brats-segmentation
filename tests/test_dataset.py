"""
test_dataset.py — Unit tests for the BraTSDataset.

These tests use synthetic data to verify shape, dtype, and mask encoding
without requiring the actual BraTS 2020 dataset to be downloaded.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib
import pytest

from src.data.brats_dataset import BraTSDataset


@pytest.fixture
def synthetic_brats_dir():
    """
    Create a temporary directory with synthetic BraTS-format NIfTI files
    for two patients, each with 10 axial slices.
    """
    with tempfile.TemporaryDirectory() as tmp:
        for patient_num in range(1, 3):
            patient_id = f"BraTS20_Training_{patient_num:03d}"
            patient_dir = Path(tmp) / patient_id
            patient_dir.mkdir()

            shape = (240, 240, 10)  # 10 slices for speed

            # Create modality volumes (random data)
            for mod in ("t1", "t1ce", "t2", "flair"):
                data = np.random.randn(*shape).astype(np.float32)
                nii = nib.Nifti1Image(data, affine=np.eye(4))
                nib.save(nii, str(patient_dir / f"{patient_id}_{mod}.nii.gz"))

            # Create segmentation mask
            seg = np.zeros(shape, dtype=np.float32)
            # Place some tumor in slices 3-7
            seg[100:140, 100:140, 3:8] = 1.0  # necrotic
            seg[110:130, 110:130, 4:7] = 2.0  # edema
            seg[115:125, 115:125, 5:6] = 4.0  # enhancing
            nii = nib.Nifti1Image(seg, affine=np.eye(4))
            nib.save(nii, str(patient_dir / f"{patient_id}_seg.nii.gz"))

        yield tmp


class TestBraTSDataset:
    """Tests for the BraTSDataset class."""

    def test_discovers_patients(self, synthetic_brats_dir):
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        assert len(ds.patient_dirs) == 2

    def test_image_shape(self, synthetic_brats_dir):
        """Image should be (4, 240, 240)."""
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        image, mask = ds[0]
        assert image.shape == (4, 240, 240)

    def test_mask_shape(self, synthetic_brats_dir):
        """Mask should be (3, 240, 240) for WT/TC/ET."""
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        image, mask = ds[0]
        assert mask.shape == (3, 240, 240)

    def test_mask_is_binary(self, synthetic_brats_dir):
        """Each mask channel should contain only 0s and 1s."""
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        _, mask = ds[5]  # slice with tumor
        unique_vals = set(mask.unique().numpy().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_mask_hierarchy(self, synthetic_brats_dir):
        """WT should contain TC, TC should contain ET: WT ⊇ TC ⊇ ET."""
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        # Find a slice with tumor (slice index 5 should have all labels)
        for i in range(len(ds)):
            _, mask = ds[i]
            if mask[0].sum() > 0 and mask[2].sum() > 0:
                wt, tc, et = mask[0].numpy(), mask[1].numpy(), mask[2].numpy()
                # Every TC pixel should also be WT
                assert np.all(tc <= wt)
                # Every ET pixel should also be TC
                assert np.all(et <= tc)
                break

    def test_total_samples(self, synthetic_brats_dir):
        """With include_empty_slices=True, should have 2 patients × 10 slices = 20."""
        ds = BraTSDataset(
            root_dir=synthetic_brats_dir,
            include_empty_slices=True,
        )
        assert len(ds) == 20

    def test_filtering_removes_empty(self, synthetic_brats_dir):
        """With include_empty_slices=False, should have fewer samples."""
        ds_all = BraTSDataset(
            root_dir=synthetic_brats_dir,
            include_empty_slices=True,
        )
        ds_filtered = BraTSDataset(
            root_dir=synthetic_brats_dir,
            include_empty_slices=False,
            min_tumor_area=1,
        )
        assert len(ds_filtered) < len(ds_all)
        assert len(ds_filtered) > 0

    def test_image_dtype(self, synthetic_brats_dir):
        """Output tensors should be float32."""
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        image, mask = ds[0]
        assert image.dtype.is_floating_point
        assert mask.dtype.is_floating_point

    def test_repr(self, synthetic_brats_dir):
        ds = BraTSDataset(root_dir=synthetic_brats_dir)
        r = repr(ds)
        assert "BraTSDataset" in r
        assert "patients=2" in r

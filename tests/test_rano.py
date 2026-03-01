"""
test_rano.py — Unit tests for the RANO metrology modules.
"""

import math

import numpy as np
import pytest

from src.metrology.contour_extractor import TumorContourExtractor
from src.metrology.rano_calculator import RANOCalculator


class TestTumorContourExtractor:
    """Tests for contour extraction."""

    def test_extract_circle(self):
        """A circle mask should produce exactly one contour."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        cv2.circle(mask, (120, 120), 30, 1.0, -1)

        extractor = TumorContourExtractor(min_area=10)
        contours = extractor.extract(mask)
        assert len(contours) == 1

    def test_no_contours_on_empty(self):
        """An empty mask should return no contours."""
        mask = np.zeros((240, 240), dtype=np.float32)

        extractor = TumorContourExtractor(min_area=10)
        contours = extractor.extract(mask)
        assert len(contours) == 0

    def test_min_area_filter(self):
        """Small contours below min_area should be filtered out."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        # Small circle (area ≈ π*3² ≈ 28)
        cv2.circle(mask, (50, 50), 3, 1.0, -1)
        # Large circle (area ≈ π*30² ≈ 2827)
        cv2.circle(mask, (120, 120), 30, 1.0, -1)

        extractor = TumorContourExtractor(min_area=100)
        contours = extractor.extract(mask)
        assert len(contours) == 1  # only the large one

    def test_largest_contour(self):
        """largest_contour should return the biggest one."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        cv2.circle(mask, (50, 50), 10, 1.0, -1)
        cv2.circle(mask, (150, 150), 30, 1.0, -1)

        extractor = TumorContourExtractor(min_area=10)
        largest = extractor.largest_contour(mask)
        assert largest is not None
        area = cv2.contourArea(largest)
        assert area > 2500  # π*30² ≈ 2827


class TestRANOCalculator:
    """Tests for RANO measurements."""

    def test_circle_area(self):
        """Area of a circle mask should approximate π·r²."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        radius = 40
        cv2.circle(mask, (120, 120), radius, 1.0, -1)

        calc = RANOCalculator(min_contour_area=50)
        result = calc.compute(mask)

        expected_area = math.pi * radius ** 2
        assert result["area_mm2"] is not None
        assert abs(result["area_mm2"] - expected_area) / expected_area < 0.05

    def test_circle_diameters(self):
        """Diameters of a circle should each approximate 2·r."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        radius = 40
        cv2.circle(mask, (120, 120), radius, 1.0, -1)

        calc = RANOCalculator(min_contour_area=50)
        result = calc.compute(mask)

        expected_diameter = 2.0 * radius
        assert result["major_diameter_mm"] is not None
        assert abs(result["major_diameter_mm"] - expected_diameter) / expected_diameter < 0.1
        assert abs(result["perp_diameter_mm"] - expected_diameter) / expected_diameter < 0.1

    def test_empty_mask_returns_none(self):
        """Empty mask should return None for all measurements."""
        mask = np.zeros((240, 240), dtype=np.float32)
        calc = RANOCalculator(min_contour_area=50)
        result = calc.compute(mask)
        assert result["area_mm2"] is None
        assert result["major_diameter_mm"] is None

    def test_compute_all_regions(self):
        """compute_all_regions should return metrics for WT, TC, ET."""
        mask_3ch = np.zeros((3, 240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        # WT has a large circle
        cv2.circle(mask_3ch[0], (120, 120), 40, 1.0, -1)
        # TC has a medium circle
        cv2.circle(mask_3ch[1], (120, 120), 25, 1.0, -1)
        # ET has a small circle
        cv2.circle(mask_3ch[2], (120, 120), 10, 1.0, -1)

        calc = RANOCalculator(min_contour_area=50)
        results = calc.compute_all_regions(mask_3ch)

        assert "wt" in results
        assert "tc" in results
        assert "et" in results
        assert results["wt"]["area_mm2"] > results["tc"]["area_mm2"]
        assert results["tc"]["area_mm2"] > results["et"]["area_mm2"]

    def test_bidimensional_product(self):
        """Bidimensional product should equal major × perp."""
        mask = np.zeros((240, 240), dtype=np.float32)
        cv2 = __import__("cv2")
        cv2.circle(mask, (120, 120), 30, 1.0, -1)

        calc = RANOCalculator(min_contour_area=50)
        result = calc.compute(mask)

        expected = result["major_diameter_mm"] * result["perp_diameter_mm"]
        assert abs(result["bidimensional_product_mm2"] - expected) < 1.0

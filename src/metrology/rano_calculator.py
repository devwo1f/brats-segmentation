"""
rano_calculator.py — RANO criteria measurements from segmentation masks.

Computes maximum 2D cross-sectional area and perpendicular diameters
(longest axis + its perpendicular) for tumor response assessment.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.metrology.contour_extractor import TumorContourExtractor


class RANOCalculator:
    """
    Computes RANO-standard bidimensional measurements from binary masks.

    RANO criteria:
        1. Maximum cross-sectional area of the largest tumor contour.
        2. Two perpendicular diameters:
           - Longest diameter across the tumor.
           - Longest perpendicular diameter to the first.

    Args:
        min_contour_area: Minimum contour area (px²) for analysis.
        pixel_spacing_mm: (row_spacing, col_spacing) in mm. If provided,
                          measurements are converted from pixels to mm/mm².
    """

    REGION_NAMES = ("wt", "tc", "et")

    def __init__(
        self,
        min_contour_area: int = 50,
        pixel_spacing_mm: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.extractor = TumorContourExtractor(min_area=min_contour_area)
        self.pixel_spacing_mm = pixel_spacing_mm or (1.0, 1.0)

    def max_cross_sectional_area(self, contour: np.ndarray) -> float:
        """
        Compute the area of a contour in mm².

        Args:
            contour: OpenCV contour array.

        Returns:
            Area in mm² (or px² if pixel_spacing is (1, 1)).
        """
        area_px = cv2.contourArea(contour)
        row_sp, col_sp = self.pixel_spacing_mm
        return area_px * row_sp * col_sp

    def perpendicular_diameters(
        self, contour: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute the longest diameter and its longest perpendicular diameter.

        Uses the minimum-area bounding rectangle as a robust approximation.
        The longer side = major diameter, shorter side = perpendicular diameter.

        For more precise measurements on irregular contours, a rotating
        calipers algorithm could be substituted.

        Args:
            contour: OpenCV contour array.

        Returns:
            (major_diameter_mm, perpendicular_diameter_mm)
        """
        rect = cv2.minAreaRect(contour)
        (_, _), (w, h), _ = rect

        # Width and height in pixel units
        major_px = max(w, h)
        minor_px = min(w, h)

        row_sp, col_sp = self.pixel_spacing_mm
        # Average spacing for rotated measurements
        avg_spacing = (row_sp + col_sp) / 2.0

        return major_px * avg_spacing, minor_px * avg_spacing

    def compute(self, mask: np.ndarray) -> Dict[str, Optional[float]]:
        """
        Compute RANO measurements for a single 2D binary mask.

        Args:
            mask: 2D binary mask, shape (H, W).

        Returns:
            Dictionary with keys:
                - 'area_mm2': cross-sectional area
                - 'major_diameter_mm': longest diameter
                - 'perp_diameter_mm': perpendicular diameter
                - 'bidimensional_product_mm2': major × perp (RANO product)
            All values are None if no valid contour is found.
        """
        contour = self.extractor.largest_contour(mask)

        if contour is None:
            return {
                "area_mm2": None,
                "major_diameter_mm": None,
                "perp_diameter_mm": None,
                "bidimensional_product_mm2": None,
            }

        area = self.max_cross_sectional_area(contour)
        major, perp = self.perpendicular_diameters(contour)

        return {
            "area_mm2": round(area, 2),
            "major_diameter_mm": round(major, 2),
            "perp_diameter_mm": round(perp, 2),
            "bidimensional_product_mm2": round(major * perp, 2),
        }

    def compute_all_regions(
        self, mask_3ch: np.ndarray
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """
        Compute RANO measurements for all three tumor regions.

        Args:
            mask_3ch: 3-channel mask of shape (3, H, W) — WT, TC, ET.

        Returns:
            Dictionary keyed by region name ('wt', 'tc', 'et'), each
            containing the RANO measurement dict from compute().
        """
        results: Dict[str, Dict[str, Optional[float]]] = {}
        for i, name in enumerate(self.REGION_NAMES):
            results[name] = self.compute(mask_3ch[i])
        return results

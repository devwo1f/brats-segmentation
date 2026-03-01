"""
contour_extractor.py — Extracts tumor contours from binary segmentation masks.
"""

from typing import List, Optional

import cv2
import numpy as np


class TumorContourExtractor:
    """
    Extracts contours from a binary segmentation mask using OpenCV.

    Filters out small contours below a configurable area threshold
    to remove noise artifacts from the segmentation output.

    Args:
        min_area: Minimum contour area (in pixels) to keep.
    """

    def __init__(self, min_area: int = 50) -> None:
        self.min_area = min_area

    def extract(self, mask: np.ndarray) -> List[np.ndarray]:
        """
        Extract all contours from a binary mask above min_area.

        Args:
            mask: 2D binary mask, shape (H, W), values in {0, 1} or {0, 255}.

        Returns:
            List of contour arrays, each of shape (N, 1, 2).
        """
        # Ensure uint8 format
        mask_uint8 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)

        contours, _ = cv2.findContours(
            mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter by area
        filtered = [c for c in contours if cv2.contourArea(c) >= self.min_area]
        return filtered

    def largest_contour(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Return the largest contour from the mask, or None if no valid contours.

        Args:
            mask: 2D binary mask, shape (H, W).

        Returns:
            Largest contour array or None.
        """
        contours = self.extract(mask)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

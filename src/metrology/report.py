"""
report.py — Aggregates RANO metrics across slices/patients and exports results.
"""

import json
from typing import Dict, List, Optional

import pandas as pd


class MetrologyReport:
    """
    Collects RANO measurements across patients and slices, then
    exports them as CSV or JSON for clinical review.

    Usage:
        report = MetrologyReport()
        report.add("Patient_001", slice_id=42, region="wt", metrics={...})
        report.to_csv("rano_results.csv")
    """

    def __init__(self) -> None:
        self._records: List[Dict] = []

    def add(
        self,
        patient_id: str,
        slice_id: int,
        region: str,
        metrics: Dict[str, Optional[float]],
    ) -> None:
        """
        Add a single measurement record.

        Args:
            patient_id: Patient identifier string.
            slice_id: Axial slice index.
            region: Tumor region name ('wt', 'tc', or 'et').
            metrics: RANO metrics dict from RANOCalculator.compute().
        """
        record = {
            "patient_id": patient_id,
            "slice_id": slice_id,
            "region": region,
            **metrics,
        }
        self._records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        """Return all records as a pandas DataFrame."""
        return pd.DataFrame(self._records)

    def to_csv(self, path: str) -> None:
        """Export records to CSV."""
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        print(f"RANO report saved to {path} ({len(df)} records)")

    def to_json(self, path: str) -> None:
        """Export records to JSON."""
        with open(path, "w") as f:
            json.dump(self._records, f, indent=2)
        print(f"RANO report saved to {path} ({len(self._records)} records)")

    def summary(self) -> pd.DataFrame:
        """
        Generate a per-patient, per-region summary with max measurements.

        Returns a DataFrame aggregated by patient_id and region, showing
        the maximum area, major diameter, and perpendicular diameter
        across all slices — representing the worst-case (largest tumor).
        """
        df = self.to_dataframe()
        if df.empty:
            return df

        numeric_cols = ["area_mm2", "major_diameter_mm", "perp_diameter_mm", "bidimensional_product_mm2"]
        existing_cols = [c for c in numeric_cols if c in df.columns]

        summary = (
            df.groupby(["patient_id", "region"])[existing_cols]
            .max()
            .reset_index()
        )
        return summary

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return f"MetrologyReport(records={len(self._records)})"

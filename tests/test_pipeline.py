"""Unit tests validating the data cleaning pipeline and generated outputs."""

from __future__ import annotations

import unittest
from pathlib import Path
import pandas as pd

from src.generate_raw_data import generate_dataset
from src.clean_data import (
    standardize_text_columns,
    deduplicate_records,
    validate_and_handle_outliers,
    impute_missing_values,
    engineer_features,
)


class TestCleaningPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.raw = generate_dataset(n_rows=400, seed=7)

    def test_pipeline_produces_clean_invariants(self) -> None:
        std = standardize_text_columns(self.raw)
        dedup, dup_stats = deduplicate_records(std)
        self.assertGreater(dup_stats["total_duplicates_removed"], 0)
        self.assertTrue(dedup["listing_id"].is_unique)

        valid, _, _ = validate_and_handle_outliers(dedup)
        self.assertTrue((valid["sale_price"] >= 50_000).all())
        self.assertTrue((valid["sale_price"] <= 5_000_000).all())

        imputed, _ = impute_missing_values(valid)
        core_cols = [c for c in imputed.columns if c != "renovation_year"]
        self.assertEqual(int(imputed[core_cols].isna().sum().sum()), 0)

        final = engineer_features(imputed)
        self.assertIn("price_per_sqft", final.columns)
        self.assertTrue((final["price_per_sqft"] > 0).all())
        self.assertSetEqual(
            set(final["property_type"].unique()),
            {"Single Family", "Townhouse", "Condo", "Apartment"},
        )
        self.assertSetEqual(
            set(final["condition"].unique()),
            {"Excellent", "Good", "Fair", "Needs Work"},
        )


if __name__ == "__main__":
    unittest.main()

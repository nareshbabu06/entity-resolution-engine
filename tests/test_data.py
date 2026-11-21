"""Test suite for data generation and schema integrity.

Verifies schema, null distributions, duplicate ratios, and realistic noise injection
for the high-throughput entity resolution benchmark dataset.
"""

from pathlib import Path
from typing import Set

import pandas as pd
import pytest

from scripts.generate_data import RealisticDataGenerator, generate_and_save_data
from src.config import Settings, get_settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def dataset_df(settings: Settings) -> pd.DataFrame:
    """Generate or load the dataset for testing."""
    if not settings.raw_records_file.exists():
        generate_and_save_data(
            output_path=settings.raw_records_file,
            num_canonical=settings.num_canonical_entities,
            num_duplicates=settings.num_duplicate_records,
            seed=settings.random_seed,
        )
    return pd.read_parquet(settings.raw_records_file)


class TestDataSchemaAndCounts:
    """Tests verifying dataset shape, schema, and primary keys."""

    REQUIRED_COLUMNS: Set[str] = {
        "record_id",
        "true_entity_id",
        "name",
        "address",
        "city",
        "country",
        "phone",
        "domain",
        "category",
        "is_canonical",
    }

    def test_schema_columns(self, dataset_df: pd.DataFrame) -> None:
        """Verify that all required columns are present in the dataset."""
        missing_cols = self.REQUIRED_COLUMNS - set(dataset_df.columns)
        assert not missing_cols, f"Dataset missing expected columns: {missing_cols}"

    def test_total_record_count(self, dataset_df: pd.DataFrame, settings: Settings) -> None:
        """Verify total record count equals canonical + duplicates (20,000)."""
        expected_total = settings.num_canonical_entities + settings.num_duplicate_records
        assert len(dataset_df) == expected_total, f"Expected {expected_total} rows, got {len(dataset_df)}"

    def test_unique_record_ids(self, dataset_df: pd.DataFrame) -> None:
        """Verify each record has a unique record_id."""
        assert dataset_df["record_id"].nunique() == len(dataset_df), "Found duplicate record_ids"

    def test_canonical_and_duplicate_counts(self, dataset_df: pd.DataFrame, settings: Settings) -> None:
        """Verify exact counts of canonical vs duplicate records."""
        canonical_count = dataset_df["is_canonical"].sum()
        duplicate_count = (~dataset_df["is_canonical"]).sum()

        assert canonical_count == settings.num_canonical_entities, (
            f"Expected {settings.num_canonical_entities} canonical records, got {canonical_count}"
        )
        assert duplicate_count == settings.num_duplicate_records, (
            f"Expected {settings.num_duplicate_records} duplicate records, got {duplicate_count}"
        )

    def test_unique_entity_id_count(self, dataset_df: pd.DataFrame, settings: Settings) -> None:
        """Verify exactly 5,000 unique entity IDs exist."""
        unique_entities = dataset_df["true_entity_id"].nunique()
        assert unique_entities == settings.num_canonical_entities, (
            f"Expected {settings.num_canonical_entities} unique entities, got {unique_entities}"
        )


class TestNullDistributionsAndNoise:
    """Tests verifying null distribution characteristics and noise patterns."""

    def test_canonical_completeness(self, dataset_df: pd.DataFrame) -> None:
        """Verify canonical ground truth records have complete non-null fields."""
        canonical_df = dataset_df[dataset_df["is_canonical"]]
        # Name and true_entity_id must never be null
        assert canonical_df["name"].isna().sum() == 0, "Canonical names cannot be null"
        assert canonical_df["true_entity_id"].isna().sum() == 0, "Canonical entity IDs cannot be null"
        assert canonical_df["address"].isna().sum() == 0, "Canonical addresses cannot be null"
        assert canonical_df["city"].isna().sum() == 0, "Canonical cities cannot be null"
        assert canonical_df["country"].isna().sum() == 0, "Canonical countries cannot be null"
        assert canonical_df["phone"].isna().sum() == 0, "Canonical phones cannot be null"
        assert canonical_df["domain"].isna().sum() == 0, "Canonical domains cannot be null"
        assert canonical_df["category"].isna().sum() == 0, "Canonical categories cannot be null"

    def test_duplicate_null_distributions(self, dataset_df: pd.DataFrame) -> None:
        """Verify duplicate records have realistic field dropouts."""
        duplicates_df = dataset_df[~dataset_df["is_canonical"]]
        total_dups = len(duplicates_df)

        phone_null_ratio = duplicates_df["phone"].isna().sum() / total_dups
        domain_null_ratio = duplicates_df["domain"].isna().sum() / total_dups
        address_null_ratio = duplicates_df["address"].isna().sum() / total_dups
        category_null_ratio = duplicates_df["category"].isna().sum() / total_dups

        # Verify dropouts are within realistic bounds
        assert 0.15 <= phone_null_ratio <= 0.35, f"Unexpected phone null ratio: {phone_null_ratio:.2f}"
        assert 0.15 <= domain_null_ratio <= 0.35, f"Unexpected domain null ratio: {domain_null_ratio:.2f}"
        assert 0.05 <= address_null_ratio <= 0.25, f"Unexpected address null ratio: {address_null_ratio:.2f}"
        assert 0.05 <= category_null_ratio <= 0.20, f"Unexpected category null ratio: {category_null_ratio:.2f}"

    def test_duplicate_per_entity_distribution(self, dataset_df: pd.DataFrame) -> None:
        """Verify duplicate distribution across entities follows power-law / cluster pattern."""
        counts_per_entity = dataset_df.groupby("true_entity_id").size()

        # Every canonical entity should have at least 1 record
        assert (counts_per_entity >= 1).all(), "Every entity must have at least 1 record"

        # Check mean cluster size: 20000 / 5000 = 4.0 records per entity
        assert abs(counts_per_entity.mean() - 4.0) < 0.01

        # Check that cluster distribution has variance (some entities have > 10 records)
        assert counts_per_entity.max() > 10, "Expected cluster distribution variance"
        assert counts_per_entity.min() == 1, "Expected singletons in cluster distribution"

    def test_noise_presence_between_canonical_and_duplicates(self, dataset_df: pd.DataFrame) -> None:
        """Verify that duplicate records differ from their canonical records due to noise."""
        canonical_map = (
            dataset_df[dataset_df["is_canonical"]]
            .set_index("true_entity_id")["name"]
            .to_dict()
        )

        duplicates = dataset_df[~dataset_df["is_canonical"]]
        differing_names = 0

        for _, row in duplicates.iterrows():
            canon_name = canonical_map.get(row["true_entity_id"])
            if row["name"] != canon_name:
                differing_names += 1

        diff_ratio = differing_names / len(duplicates)
        # More than 80% of duplicate names should be perturbed by abbreviations, reordering, or typos
        assert diff_ratio >= 0.80, f"Expected >80% perturbed duplicate names, got {diff_ratio:.2%}"


class TestReproducibility:
    """Tests verifying deterministic generation."""

    def test_reproducible_generation(self) -> None:
        """Verify generator produces identical data when given the same random seed."""
        gen1 = RealisticDataGenerator(seed=123)
        gen2 = RealisticDataGenerator(seed=123)

        df1 = gen1.generate_full_dataset(num_canonical=50, num_duplicates=150)
        df2 = gen2.generate_full_dataset(num_canonical=50, num_duplicates=150)

        pd.testing.assert_frame_equal(df1, df2)

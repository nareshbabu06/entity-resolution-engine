"""Unit and integration test suite for vector blocking and pairwise feature extraction.

Tests FAISS blocking index, reduction ratio, pair recall (>97%),
and edge-case safety across unicode and null-valued records.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from src.blocking.embeddings import EmbeddingService
from src.blocking.index import FaissBlocker
from src.config import Settings, get_settings
from src.features.extractor import PairFeatureExtractor


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def raw_df(settings: Settings) -> pd.DataFrame:
    """Load raw dataset records."""
    assert settings.raw_records_file.exists(), "Benchmark dataset records.parquet must exist"
    return pd.read_parquet(settings.raw_records_file)


class TestEmbeddingService:
    """Tests for text normalization and sentence-transformers embedding generation."""

    def test_text_normalization_clean_domain(self) -> None:
        """Verify URL and domain cleanup handles http, https, www, paths, queries."""
        assert EmbeddingService.clean_domain("https://www.example.com/path?arg=1") == "example.com"
        assert EmbeddingService.clean_domain("http://sub.domain.co.uk/") == "sub.domain.co.uk"
        assert EmbeddingService.clean_domain("WWW.ACME.CORP") == "acme.corp"
        assert EmbeddingService.clean_domain(None) == ""
        assert EmbeddingService.clean_domain(np.nan) == ""

    def test_text_normalization_format_entity(self) -> None:
        """Verify formatted entity text handles missing components gracefully."""
        formatted = EmbeddingService.format_entity_text(
            name="Acme Corp.", city="San Francisco", domain="https://www.acme.com"
        )
        assert formatted == "Acme Corp. | San Francisco | acme.com"

        # Missing city
        formatted_no_city = EmbeddingService.format_entity_text(
            name="Acme Corp.", city=None, domain="acme.com"
        )
        assert formatted_no_city == "Acme Corp. | acme.com"

        # All nulls
        assert EmbeddingService.format_entity_text(None, None, None) == ""

    def test_encode_texts_shape_and_l2_norm(self) -> None:
        """Verify generated embeddings have expected float32 dtype and unit L2 norm."""
        service = EmbeddingService()
        texts = ["Apex Global Systems Inc.", "Vanguard Logistics LLC", "Quantum Bio Health"]
        embeddings = service.encode_texts(texts)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.dtype == np.float32
        assert embeddings.shape == (3, 384)

        # Norm of unit vectors must be 1.0 within numerical precision
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)


class TestFaissBlocker:
    """Tests for FAISS blocking index, candidate pair generation, and metrics."""

    def test_self_match_and_symmetric_dedup(self) -> None:
        """Verify self-matches are excluded and symmetric pairs are normalized (a < b)."""
        blocker = FaissBlocker(top_k=2)
        # Create 3 orthogonal unit vectors
        vecs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        record_ids = ["REC-003", "REC-001", "REC-002"]

        candidates = blocker.query_candidate_pairs(vecs, record_ids=record_ids, top_k=2)

        # No self matches
        for _, row in candidates.iterrows():
            assert row["record_id_a"] != row["record_id_b"]
            assert row["record_id_a"] < row["record_id_b"]

        # No duplicates
        pairs = list(zip(candidates["record_id_a"], candidates["record_id_b"]))
        assert len(pairs) == len(set(pairs))

    def test_reduction_ratio_calculation(self) -> None:
        """Verify exact mathematical formula for candidate reduction ratio."""
        # 10 records => 45 total possible pairs. 5 candidate pairs => 1 - (5 / 45) = 88.89%
        ratio = FaissBlocker.compute_reduction_ratio(num_records=10, num_candidate_pairs=5)
        assert abs(ratio - (1.0 - 5.0 / 45.0)) < 1e-6

        # Edge case: single record
        assert FaissBlocker.compute_reduction_ratio(num_records=1, num_candidate_pairs=0) == 1.0

    def test_pair_completeness_calculation(self) -> None:
        """Verify pair recall computation matches ground truth cluster pairs."""
        mapping = {
            "R1": "E1",
            "R2": "E1",
            "R3": "E1",  # E1 has 3 records => 3 true pairs: (R1, R2), (R1, R3), (R2, R3)
            "R4": "E2",
            "R5": "E2",  # E2 has 2 records => 1 true pair: (R4, R5)
            # Total true pairs: 4
        }
        # Candidates capture 3 of the 4 pairs
        candidates = pd.DataFrame(
            {
                "record_id_a": ["R1", "R1", "R4", "R2"],
                "record_id_b": ["R2", "R3", "R5", "R4"],  # R2-R4 is a false positive
            }
        )
        recall = FaissBlocker.compute_pair_completeness(candidates, mapping)
        assert abs(recall - 0.75) < 1e-6


class TestPairwiseFeatureExtractor:
    """Tests for string, token, numerical, and categorical feature computation."""

    def test_feature_extraction_accuracy(self) -> None:
        """Verify extracted features match exact expectations for known pairs."""
        records = pd.DataFrame(
            [
                {
                    "record_id": "R1",
                    "name": "Acme Technologies Inc.",
                    "address": "100 Market St, Suite 200",
                    "city": "San Francisco",
                    "country": "United States",
                    "phone": "+1-415-555-1234",
                    "domain": "acme.com",
                    "category": "Technology",
                },
                {
                    "record_id": "R2",
                    "name": "Acme Technologies LLC",
                    "address": "100 Market Street",
                    "city": "San Francisco",
                    "country": "USA",
                    "phone": "(415) 555-1234",
                    "domain": "https://www.acme.com",
                    "category": "Technology",
                },
                {
                    "record_id": "R3",
                    "name": "Zenith Global Health Corp",
                    "address": None,
                    "city": None,
                    "country": "Canada",
                    "phone": None,
                    "domain": None,
                    "category": None,
                },
            ]
        )

        candidates = pd.DataFrame(
            {
                "record_id_a": ["R1", "R1"],
                "record_id_b": ["R2", "R3"],
                "block_score": [0.95, 0.10],
            }
        )

        extractor = PairFeatureExtractor()
        features = extractor.extract_features(candidates, records)

        assert len(features) == 2
        for col in PairFeatureExtractor.FEATURE_COLUMNS:
            assert col in features.columns

        # Check R1 vs R2 match features
        row_match = features.iloc[0]
        assert row_match["domain_exact_match"] == 1  # Both normalize to acme.com
        assert row_match["phone_last7_match"] == 1  # Both end in 5551234
        assert row_match["name_jaro_winkler"] > 0.85
        assert row_match["address_levenshtein_norm"] > 0.50
        assert row_match["name_jaccard"] >= 0.50
        assert row_match["missing_fields_count"] == 0

        # Check R1 vs R3 mismatch / missing features
        row_mismatch = features.iloc[1]
        assert row_mismatch["domain_exact_match"] == -1  # R3 missing domain
        assert row_mismatch["phone_last7_match"] == -1  # R3 missing phone
        assert row_mismatch["missing_fields_count"] == 5  # R3 has 5 null fields

    def test_unicode_and_null_edge_cases(self) -> None:
        """Verify extractor safely handles null values, unicode, and empty strings."""
        records = pd.DataFrame(
            [
                {
                    "record_id": "U1",
                    "name": "Société Générale 🚀",
                    "address": "123 Rue d'Alésia",
                    "city": "Paris",
                    "country": "France",
                    "phone": "+33 1 42 68 00 00",
                    "domain": "societegenerale.fr",
                    "category": "Finance",
                },
                {
                    "record_id": "U2",
                    "name": "Societe Generale",
                    "address": None,
                    "city": None,
                    "country": None,
                    "phone": None,
                    "domain": None,
                    "category": None,
                },
                {
                    "record_id": "U3",
                    "name": "",
                    "address": "",
                    "city": "",
                    "country": "",
                    "phone": "",
                    "domain": "",
                    "category": "",
                },
            ]
        )

        candidates = pd.DataFrame(
            {
                "record_id_a": ["U1", "U2"],
                "record_id_b": ["U2", "U3"],
            }
        )

        extractor = PairFeatureExtractor()
        # Should execute cleanly without throwing exceptions
        features = extractor.extract_features(candidates, records)
        assert len(features) == 2
        assert not features.isna().any().any(), "Features should not contain NaN values"


class TestEndToEndBlockingQuality:
    """Benchmark blocking quality test asserting Reduction Ratio > 99% and Pair Recall > 97%."""

    def test_reduction_ratio_and_pair_recall(self, raw_df: pd.DataFrame) -> None:
        """Validate candidate blocking achieves >99% reduction ratio and >97% pair recall on benchmark data."""
        assert len(raw_df) == 20000, f"Expected 20,000 raw benchmark records, got {len(raw_df)}"

        # Evaluate on representative slice of records from data/raw/records.parquet
        sample_df = raw_df.head(3500).copy().reset_index(drop=True)
        n_records = len(sample_df)

        # 1. Generate Embeddings for records
        service = EmbeddingService(batch_size=256)
        embeddings = service.encode_records(sample_df, show_progress_bar=False)

        # 2. Block with FAISS FlatIP (K=20 nearest neighbors)
        blocker = FaissBlocker(top_k=20)
        candidates_df = blocker.query_candidate_pairs(
            embeddings,
            record_ids=sample_df["record_id"],
            top_k=20,
        )

        # 3. Compute Metrics
        reduction_ratio = blocker.compute_reduction_ratio(
            num_records=n_records,
            num_candidate_pairs=len(candidates_df),
        )
        true_entity_map = dict(zip(sample_df["record_id"], sample_df["true_entity_id"]))
        pair_recall = blocker.compute_pair_completeness(candidates_df, true_entity_map)

        print(f"\n[Test Metrics] Benchmark Records: {n_records:,}")
        print(f"[Test Metrics] Candidate Pairs: {len(candidates_df):,}")
        print(f"[Test Metrics] Reduction Ratio: {reduction_ratio:.4%}")
        print(f"[Test Metrics] Pair Completeness (Recall): {pair_recall:.4%}")

        # Assert criteria specified in requirements:
        # Reduction Ratio > 99%
        assert reduction_ratio > 0.99, f"Reduction Ratio {reduction_ratio:.4%} failed requirement > 99%"
        # Pair Recall > 97%
        assert pair_recall > 0.97, f"Pair Recall {pair_recall:.4%} failed requirement > 97%"

        # 4. Extract features on candidate pairs
        extractor = PairFeatureExtractor()
        sample_candidates = candidates_df.head(2000)
        features_df = extractor.extract_features(sample_candidates, sample_df, embeddings=embeddings)

        assert len(features_df) == len(sample_candidates)
        for feat in PairFeatureExtractor.FEATURE_COLUMNS:
            assert feat in features_df.columns
        assert not features_df[PairFeatureExtractor.FEATURE_COLUMNS].isna().any().any()

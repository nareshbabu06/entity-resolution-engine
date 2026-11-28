"""Tests for model training, predictor, graph clustering, and batch CLI."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from src.cli.batch import app
from src.clustering.resolver import EntityClusterResolver
from src.features.extractor import PairFeatureExtractor
from src.models.predictor import EnsemblePredictor
from src.models.trainer import ModelTrainer, TrainResult


@pytest.fixture
def sample_records() -> pd.DataFrame:
    """Fixture containing small multi-entity records with noisy variants."""
    return pd.DataFrame(
        [
            {
                "record_id": "REC-0001",
                "true_entity_id": "ENT-0001",
                "name": "Acme Innovations Inc.",
                "address": "100 Market St Suite 400",
                "city": "San Francisco",
                "country": "USA",
                "phone": "+1-415-555-0100",
                "domain": "acme.io",
                "category": "Technology",
                "is_canonical": True,
            },
            {
                "record_id": "REC-0002",
                "true_entity_id": "ENT-0001",
                "name": "Acme Innovations Ltd",
                "address": "100 Market St",
                "city": "San Francisco",
                "country": "USA",
                "phone": "+1-415-555-0100",
                "domain": "acme.io",
                "category": "Technology",
                "is_canonical": False,
            },
            {
                "record_id": "REC-0003",
                "true_entity_id": "ENT-0001",
                "name": "Acme Innovations",
                "address": None,
                "city": "San Francisco",
                "country": "USA",
                "phone": None,
                "domain": "acme.io",
                "category": "Technology",
                "is_canonical": False,
            },
            {
                "record_id": "REC-0004",
                "true_entity_id": "ENT-0002",
                "name": "Beta Health Systems",
                "address": "500 Elm Blvd",
                "city": "Boston",
                "country": "USA",
                "phone": "+1-617-555-0200",
                "domain": "betahealth.org",
                "category": "Healthcare",
                "is_canonical": True,
            },
            {
                "record_id": "REC-0005",
                "true_entity_id": "ENT-0002",
                "name": "Beta Health Inc.",
                "address": "500 Elm Boulevard",
                "city": "Boston",
                "country": "USA",
                "phone": None,
                "domain": "betahealth.org",
                "category": "Healthcare",
                "is_canonical": False,
            },
            {
                "record_id": "REC-0006",
                "true_entity_id": "ENT-0003",
                "name": "Gamma Retail Logistics",
                "address": "900 Industrial Pkwy",
                "city": "Chicago",
                "country": "USA",
                "phone": "+1-312-555-0300",
                "domain": "gammalogistics.com",
                "category": "Logistics",
                "is_canonical": True,
            },
        ]
    )


@pytest.fixture
def synthetic_training_features() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Generate synthetic candidate feature pairs and labels for testing model training."""
    cols = PairFeatureExtractor.FEATURE_COLUMNS
    rng = np.random.RandomState(42)

    # 100 positive pairs, 200 negative pairs for train
    n_pos_train = 100
    n_neg_train = 200
    pos_train_data = {
        "semantic_cosine": rng.uniform(0.85, 1.0, n_pos_train),
        "name_jaro_winkler": rng.uniform(0.80, 1.0, n_pos_train),
        "name_token_sort": rng.uniform(0.80, 1.0, n_pos_train),
        "name_partial_ratio": rng.uniform(0.85, 1.0, n_pos_train),
        "address_levenshtein_norm": rng.uniform(0.70, 1.0, n_pos_train),
        "name_jaccard": rng.uniform(0.60, 1.0, n_pos_train),
        "domain_exact_match": rng.choice([1.0, 0.0, -1.0], n_pos_train, p=[0.7, 0.1, 0.2]),
        "phone_last7_match": rng.choice([1.0, 0.0, -1.0], n_pos_train, p=[0.6, 0.1, 0.3]),
        "missing_fields_count": rng.randint(0, 3, n_pos_train).astype(float),
    }
    neg_train_data = {
        "semantic_cosine": rng.uniform(0.2, 0.65, n_neg_train),
        "name_jaro_winkler": rng.uniform(0.2, 0.60, n_neg_train),
        "name_token_sort": rng.uniform(0.2, 0.60, n_neg_train),
        "name_partial_ratio": rng.uniform(0.2, 0.60, n_neg_train),
        "address_levenshtein_norm": rng.uniform(0.1, 0.50, n_neg_train),
        "name_jaccard": rng.uniform(0.0, 0.30, n_neg_train),
        "domain_exact_match": rng.choice([1.0, 0.0, -1.0], n_neg_train, p=[0.05, 0.75, 0.2]),
        "phone_last7_match": rng.choice([1.0, 0.0, -1.0], n_neg_train, p=[0.05, 0.65, 0.3]),
        "missing_fields_count": rng.randint(0, 5, n_neg_train).astype(float),
    }
    X_train = pd.concat([pd.DataFrame(pos_train_data), pd.DataFrame(neg_train_data)], ignore_index=True)
    y_train = pd.Series([1] * n_pos_train + [0] * n_neg_train)

    # 40 positive pairs, 80 negative pairs for val
    n_pos_val = 40
    n_neg_val = 80
    pos_val_data = {
        "semantic_cosine": rng.uniform(0.85, 1.0, n_pos_val),
        "name_jaro_winkler": rng.uniform(0.80, 1.0, n_pos_val),
        "name_token_sort": rng.uniform(0.80, 1.0, n_pos_val),
        "name_partial_ratio": rng.uniform(0.85, 1.0, n_pos_val),
        "address_levenshtein_norm": rng.uniform(0.70, 1.0, n_pos_val),
        "name_jaccard": rng.uniform(0.60, 1.0, n_pos_val),
        "domain_exact_match": rng.choice([1.0, 0.0, -1.0], n_pos_val, p=[0.7, 0.1, 0.2]),
        "phone_last7_match": rng.choice([1.0, 0.0, -1.0], n_pos_val, p=[0.6, 0.1, 0.3]),
        "missing_fields_count": rng.randint(0, 3, n_pos_val).astype(float),
    }
    neg_val_data = {
        "semantic_cosine": rng.uniform(0.2, 0.65, n_neg_val),
        "name_jaro_winkler": rng.uniform(0.2, 0.60, n_neg_val),
        "name_token_sort": rng.uniform(0.2, 0.60, n_neg_val),
        "name_partial_ratio": rng.uniform(0.2, 0.60, n_neg_val),
        "address_levenshtein_norm": rng.uniform(0.1, 0.50, n_neg_val),
        "name_jaccard": rng.uniform(0.0, 0.30, n_neg_val),
        "domain_exact_match": rng.choice([1.0, 0.0, -1.0], n_neg_val, p=[0.05, 0.75, 0.2]),
        "phone_last7_match": rng.choice([1.0, 0.0, -1.0], n_neg_val, p=[0.05, 0.65, 0.3]),
        "missing_fields_count": rng.randint(0, 5, n_neg_val).astype(float),
    }
    X_val = pd.concat([pd.DataFrame(pos_val_data), pd.DataFrame(neg_val_data)], ignore_index=True)
    y_val = pd.Series([1] * n_pos_val + [0] * n_neg_val)

    return X_train[cols], y_train, X_val[cols], y_val


def test_split_records_by_entity_no_leakage(sample_records: pd.DataFrame):
    """Ensure train and validation splits have strictly zero entity overlap."""
    trainer = ModelTrainer(random_state=42)
    train_df, val_df = trainer.split_records_by_entity(sample_records, train_ratio=0.67)

    train_entities = set(train_df["true_entity_id"].unique())
    val_entities = set(val_df["true_entity_id"].unique())

    # Strictly disjoint
    assert len(train_entities.intersection(val_entities)) == 0
    # Combined covers all entities
    assert train_entities.union(val_entities) == set(sample_records["true_entity_id"].unique())
    assert len(train_df) + len(val_df) == len(sample_records)


def test_model_training_and_saving(
    synthetic_training_features: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    tmp_path: Path,
):
    """Test training LightGBM and CatBoost ensemble and saving model artifacts."""
    X_train, y_train, X_val, y_val = synthetic_training_features
    trainer = ModelTrainer(random_state=42)

    result = trainer.train_ensemble(X_train, y_train, X_val, y_val)

    assert isinstance(result, TrainResult)
    assert 0.1 <= result.optimal_threshold <= 0.9
    assert result.metrics["f1"] > 0.80
    assert result.metrics["pr_auc"] > 0.80
    assert result.metrics["roc_auc"] > 0.80

    # Save models
    saved_dir = trainer.save_models(result, model_dir=tmp_path)
    assert (saved_dir / "lgbm_model.txt").exists()
    assert (saved_dir / "catboost_model.cbm").exists()
    assert (saved_dir / "metadata.json").exists()


def test_ensemble_predictor_inference_and_concurrency(
    synthetic_training_features: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
    tmp_path: Path,
):
    """Verify thread-safe EnsemblePredictor loading and prediction accuracy."""
    X_train, y_train, X_val, y_val = synthetic_training_features
    trainer = ModelTrainer(random_state=42)
    result = trainer.train_ensemble(X_train, y_train, X_val, y_val)
    trainer.save_models(result, model_dir=tmp_path)

    predictor = EnsemblePredictor(model_dir=tmp_path)
    assert predictor.threshold == result.optimal_threshold

    # Single-thread prediction
    probs = predictor.predict_proba(X_val)
    assert len(probs) == len(X_val)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    preds = predictor.predict(X_val)
    assert set(np.unique(preds)).issubset({0, 1})

    # Thread-safe concurrent execution
    def worker():
        return predictor.predict_proba(X_val)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker) for _ in range(8)]
        results = [f.result() for f in futures]

    for res in results:
        np.testing.assert_allclose(res, probs, atol=1e-5)


def test_graph_transitive_clustering():
    """Verify transitive closure: (A~B, B~C => {A,B,C}) and singleton handling."""
    records_df = pd.DataFrame(
        [
            {"record_id": "REC-A"},
            {"record_id": "REC-B"},
            {"record_id": "REC-C"},
            {"record_id": "REC-D"},  # Disconnected singleton
        ]
    )

    scored_pairs = pd.DataFrame(
        [
            {"record_id_a": "REC-A", "record_id_b": "REC-B", "match_prob": 0.95},
            {"record_id_a": "REC-B", "record_id_b": "REC-C", "match_prob": 0.92},
            {"record_id_a": "REC-A", "record_id_b": "REC-D", "match_prob": 0.20},  # Low prob
        ]
    )

    resolver = EntityClusterResolver(default_threshold=0.80)
    clusters_df = resolver.resolve_clusters(records_df, scored_pairs)

    # Check all 4 records present
    assert len(clusters_df) == 4

    rec_map = dict(zip(clusters_df["record_id"], clusters_df["cluster_id"]))
    # Transitive cluster: A, B, and C must share the same cluster_id
    assert rec_map["REC-A"] == rec_map["REC-B"] == rec_map["REC-C"]
    # D must have a distinct cluster_id
    assert rec_map["REC-D"] != rec_map["REC-A"]

    size_map = dict(zip(clusters_df["record_id"], clusters_df["cluster_size"]))
    assert size_map["REC-A"] == 3
    assert size_map["REC-D"] == 1


def test_merge_golden_record_survivorship(sample_records: pd.DataFrame):
    """Test survivorship rules when creating canonical golden records."""
    resolver = EntityClusterResolver()

    # Get records belonging to ENT-0001
    cluster_1 = sample_records[sample_records["true_entity_id"] == "ENT-0001"]
    golden = resolver.merge_golden_record(cluster_1)

    # Anchor or longest frequent name should survive: "Acme Innovations Inc."
    assert "Acme Innovations" in golden["name"]
    # Anchor address: "100 Market St Suite 400"
    assert golden["address"] == "100 Market St Suite 400"
    assert golden["city"] == "San Francisco"
    assert golden["domain"] == "acme.io"
    assert golden["record_count"] == 3


def test_bcubed_and_clustering_metrics():
    """Verify B-Cubed precision, recall, and Adjusted Rand Index computation."""
    # Perfect clustering case
    true_labels = pd.Series(["E1", "E1", "E2", "E2", "E3"])
    pred_labels = pd.Series(["C1", "C1", "C2", "C2", "C3"])

    metrics = EntityClusterResolver.compute_bcubed_metrics(true_labels, pred_labels)
    assert pytest.approx(metrics["bcubed_precision"], 1e-4) == 1.0
    assert pytest.approx(metrics["bcubed_recall"], 1e-4) == 1.0
    assert pytest.approx(metrics["bcubed_f1"], 1e-4) == 1.0

    # Oversplit case: E1 split into C1 and C2
    pred_split = pd.Series(["C1", "C2", "C3", "C3", "C4"])
    metrics_split = EntityClusterResolver.compute_bcubed_metrics(true_labels, pred_split)
    # Precision is 1.0 (pure clusters), but Recall is reduced
    assert pytest.approx(metrics_split["bcubed_precision"], 1e-4) == 1.0
    assert metrics_split["bcubed_recall"] < 1.0


def test_cli_help():
    """Verify typer CLI displays train and deduplicate commands."""
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "train" in result.stdout
    assert "deduplicate" in result.stdout

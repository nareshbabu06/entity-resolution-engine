"""Model training pipeline with group-based entity splitting and threshold optimization.

Trains LightGBM and CatBoost classifiers on hard-negative candidate pairs from FAISS blocking,
optimizes soft-voting ensemble thresholds, and persists trained artifacts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
from rich.console import Console
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.blocking.embeddings import EmbeddingService
from src.blocking.index import FaissBlocker
from src.config import Settings, get_settings
from src.features.extractor import PairFeatureExtractor

console = Console()


@dataclass
class TrainResult:
    """Artifacts and evaluation results from training the ensemble."""

    lgbm_model: lgb.LGBMClassifier
    catboost_model: cb.CatBoostClassifier
    optimal_threshold: float
    feature_names: List[str]
    metrics: Dict[str, float]
    train_pairs_count: int
    val_pairs_count: int
    train_positives_count: int
    val_positives_count: int

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Convert result summary into JSON-serializable dictionary."""
        return {
            "optimal_threshold": round(self.optimal_threshold, 4),
            "feature_names": self.feature_names,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "train_pairs_count": self.train_pairs_count,
            "val_pairs_count": self.val_pairs_count,
            "train_positives_count": self.train_positives_count,
            "val_positives_count": self.val_positives_count,
        }


class ModelTrainer:
    """Trains and evaluates LightGBM and CatBoost ensemble classifiers for entity resolution."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        random_state: int = 42,
    ) -> None:
        self.settings = settings or get_settings()
        self.random_state = random_state
        self.feature_columns = PairFeatureExtractor.FEATURE_COLUMNS

    def split_records_by_entity(
        self,
        records_df: pd.DataFrame,
        train_ratio: float = 0.8,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split records by true_entity_id to ensure zero entity leakage between train and val."""
        if "true_entity_id" not in records_df.columns:
            raise ValueError("records_df must contain 'true_entity_id' for group splitting.")

        unique_entities = records_df["true_entity_id"].drop_duplicates().to_numpy()
        rng = np.random.RandomState(self.random_state)
        rng.shuffle(unique_entities)

        n_train_entities = int(len(unique_entities) * train_ratio)
        train_entities = set(unique_entities[:n_train_entities])
        val_entities = set(unique_entities[n_train_entities:])

        train_records = records_df[records_df["true_entity_id"].isin(train_entities)].copy().reset_index(drop=True)
        val_records = records_df[records_df["true_entity_id"].isin(val_entities)].copy().reset_index(drop=True)

        return train_records, val_records

    def generate_candidate_dataset(
        self,
        records_df: pd.DataFrame,
        embedding_service: EmbeddingService,
        blocker: FaissBlocker,
        feature_extractor: PairFeatureExtractor,
        top_k: int = 20,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Run blocking and feature extraction on records to produce labeled candidate pairs."""
        # 1. Encode records into dense L2-normalized vectors
        embeddings = embedding_service.encode_records(records_df, show_progress_bar=False)

        # 2. Block candidate pairs (retrieving Top-K neighbors + hard negatives)
        candidate_pairs = blocker.query_candidate_pairs(
            embeddings,
            record_ids=records_df["record_id"],
            top_k=top_k,
        )

        # 3. Extract pairwise similarity features
        features_df = feature_extractor.extract_features(
            candidate_pairs=candidate_pairs,
            records_df=records_df,
            embeddings=embeddings,
        )

        # 4. Construct ground-truth binary label
        entity_map = dict(zip(records_df["record_id"], records_df["true_entity_id"]))
        id_a = candidate_pairs["record_id_a"]
        id_b = candidate_pairs["record_id_b"]
        y = (id_a.map(entity_map) == id_b.map(entity_map)).astype(np.int32)

        return features_df, y

    def train_ensemble(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> TrainResult:
        """Train LightGBM and CatBoost classifiers and search for the optimal soft-voting F1 threshold."""
        feature_cols = self.feature_columns
        train_features = X_train[feature_cols]
        val_features = X_val[feature_cols]

        console.print("[bold cyan]Training LightGBM Classifier...[/bold cyan]")
        lgbm = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            random_state=self.random_state,
            class_weight="balanced",
            n_jobs=-1,
            verbose=-1,
        )
        lgbm.fit(train_features, y_train)

        console.print("[bold yellow]Training CatBoost Classifier...[/bold yellow]")
        catboost = cb.CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=self.random_state,
            auto_class_weights="Balanced",
            thread_count=-1,
            verbose=False,
        )
        catboost.fit(
            train_features,
            y_train,
            eval_set=(val_features, y_val),
            early_stopping_rounds=30,
            verbose=False,
        )

        # 1. Soft-voting probability aggregation
        p_lgbm_val = lgbm.predict_proba(val_features)[:, 1]
        p_cb_val = catboost.predict_proba(val_features)[:, 1]
        p_ensemble_val = 0.5 * p_lgbm_val + 0.5 * p_cb_val

        # 2. Optimal F1 threshold sweep across tau in [0.1, 0.9]
        best_threshold = 0.5
        best_f1 = -1.0
        best_precision = 0.0
        best_recall = 0.0

        thresholds = np.linspace(0.10, 0.90, 81)
        for tau in thresholds:
            preds = (p_ensemble_val >= tau).astype(int)
            f1 = float(f1_score(y_val, preds, zero_division=0))
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(tau)
                best_precision = float(precision_score(y_val, preds, zero_division=0))
                best_recall = float(recall_score(y_val, preds, zero_division=0))

        # 3. Overall AUC metrics
        pr_auc = float(average_precision_score(y_val, p_ensemble_val))
        roc_auc = float(roc_auc_score(y_val, p_ensemble_val))

        metrics = {
            "precision": best_precision,
            "recall": best_recall,
            "f1": best_f1,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
        }

        console.print(
            f"[bold green]Optimal Threshold: {best_threshold:.4f} | "
            f"F1: {best_f1:.4f} | Precision: {best_precision:.4f} | "
            f"Recall: {best_recall:.4f} | PR-AUC: {pr_auc:.4f}[/bold green]"
        )

        return TrainResult(
            lgbm_model=lgbm,
            catboost_model=catboost,
            optimal_threshold=best_threshold,
            feature_names=feature_cols,
            metrics=metrics,
            train_pairs_count=len(y_train),
            val_pairs_count=len(y_val),
            train_positives_count=int(y_train.sum()),
            val_positives_count=int(y_val.sum()),
        )

    def save_models(
        self,
        train_result: TrainResult,
        model_dir: Optional[Path] = None,
    ) -> Path:
        """Save lgbm_model.txt, catboost_model.cbm, and metadata.json to disk."""
        target_dir = model_dir or self.settings.model_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        lgbm_path = target_dir / "lgbm_model.txt"
        cb_path = target_dir / "catboost_model.cbm"
        meta_path = target_dir / "metadata.json"

        # Save LightGBM booster
        train_result.lgbm_model.booster_.save_model(str(lgbm_path))

        # Save CatBoost model
        train_result.catboost_model.save_model(str(cb_path))

        # Save metadata JSON
        meta_data = train_result.to_metadata_dict()
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        console.print(f"[bold green]Model artifacts successfully saved to {target_dir}[/bold green]")
        return target_dir

    def run_training_pipeline(
        self,
        records_df: Optional[pd.DataFrame] = None,
        train_ratio: float = 0.8,
        top_k: int = 20,
    ) -> TrainResult:
        """Execute complete end-to-end training pipeline and return results."""
        if records_df is None:
            if not self.settings.raw_records_file.exists():
                raise FileNotFoundError(f"Records dataset not found at {self.settings.raw_records_file}")
            records_df = pd.read_parquet(self.settings.raw_records_file)

        console.print(f"[bold cyan]Splitting {len(records_df):,} records into 80/20 entity groups...[/bold cyan]")
        train_df, val_df = self.split_records_by_entity(records_df, train_ratio=train_ratio)

        embedding_service = EmbeddingService()
        blocker = FaissBlocker(top_k=top_k)
        feature_extractor = PairFeatureExtractor()

        console.print(f"[bold blue]Building train dataset ({len(train_df):,} records)...[/bold blue]")
        X_train, y_train = self.generate_candidate_dataset(
            train_df, embedding_service, blocker, feature_extractor, top_k=top_k
        )

        console.print(f"[bold blue]Building validation dataset ({len(val_df):,} records)...[/bold blue]")
        X_val, y_val = self.generate_candidate_dataset(
            val_df, embedding_service, blocker, feature_extractor, top_k=top_k
        )

        result = self.train_ensemble(X_train, y_train, X_val, y_val)
        self.save_models(result)
        return result

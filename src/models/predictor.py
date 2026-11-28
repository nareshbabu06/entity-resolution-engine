"""Thread-safe EnsemblePredictor for high-throughput pairwise matching inference.

Loads pre-trained LightGBM and CatBoost models and executes fast soft-voting prediction.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.features.extractor import PairFeatureExtractor


class EnsemblePredictor:
    """Thread-safe predictor loading LightGBM + CatBoost models with soft-voting probability inference."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        threshold: Optional[float] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_dir = model_dir or self.settings.model_dir
        self.threshold = threshold
        self._lock = threading.Lock()

        self.lgbm_booster: Optional[lgb.Booster] = None
        self.catboost_model: Optional[cb.CatBoostClassifier] = None
        self.metadata: Dict[str, Union[float, List[str], Dict[str, float]]] = {}
        self.feature_columns: List[str] = PairFeatureExtractor.FEATURE_COLUMNS

        self._load_models()

    def _load_models(self) -> None:
        """Load trained models and configuration metadata from disk."""
        lgbm_path = self.model_dir / "lgbm_model.txt"
        cb_path = self.model_dir / "catboost_model.cbm"
        meta_path = self.model_dir / "metadata.json"

        if not lgbm_path.exists() or not cb_path.exists():
            raise FileNotFoundError(
                f"Model artifacts not found in {self.model_dir}. Please train models first."
            )

        # Load LightGBM booster
        self.lgbm_booster = lgb.Booster(model_file=str(lgbm_path))

        # Load CatBoost classifier
        self.catboost_model = cb.CatBoostClassifier()
        self.catboost_model.load_model(str(cb_path))

        # Load metadata JSON if present
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            if self.threshold is None and "optimal_threshold" in self.metadata:
                self.threshold = float(self.metadata["optimal_threshold"])
            if "feature_names" in self.metadata:
                self.feature_columns = list(self.metadata["feature_names"])

        if self.threshold is None:
            self.threshold = self.settings.match_threshold

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """Compute soft-voting match probability: 0.5 * P(LGBM) + 0.5 * P(CatBoost).

        Thread-safe inference using mutex lock.
        """
        if len(features_df) == 0:
            return np.array([], dtype=np.float32)

        X = features_df[self.feature_columns].to_numpy(dtype=np.float32)

        with self._lock:
            # LightGBM booster predict outputs probability for binary classification
            p_lgbm = self.lgbm_booster.predict(X).astype(np.float32)
            # CatBoost predict_proba outputs probabilities [P(0), P(1)]
            p_cb = self.catboost_model.predict_proba(X)[:, 1].astype(np.float32)

        p_ensemble = 0.5 * p_lgbm + 0.5 * p_cb
        return np.clip(p_ensemble, 0.0, 1.0)

    def predict(
        self,
        features_df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Predict binary match decisions (1 = match, 0 = non-match) given confidence threshold."""
        probs = self.predict_proba(features_df)
        t = threshold if threshold is not None else (self.threshold or 0.5)
        return (probs >= t).astype(np.int32)

    def score_candidate_pairs(
        self,
        candidate_pairs: pd.DataFrame,
        features_df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Augment candidate pairs with match_probability and binary is_match decision."""
        if len(candidate_pairs) == 0:
            res = candidate_pairs.copy()
            res["match_prob"] = []
            res["is_match"] = []
            return res

        probs = self.predict_proba(features_df)
        t = threshold if threshold is not None else (self.threshold or 0.5)
        is_match = (probs >= t).astype(np.int32)

        scored_df = candidate_pairs.copy()
        scored_df["match_prob"] = probs
        scored_df["is_match"] = is_match
        return scored_df

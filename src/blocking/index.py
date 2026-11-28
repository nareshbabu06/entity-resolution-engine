"""FAISS-based dense vector candidate blocking module.

Retrieves Top-K candidate pairs using IndexFlatIP on unit vectors (cosine similarity),
deduplicating symmetric pairs and computing blocking quality metrics.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Union

import faiss
import numpy as np
import pandas as pd

from src.config import get_settings


class FaissBlocker:
    """Vector candidate blocking using FAISS Flat Inner Product index."""

    def __init__(self, top_k: Optional[int] = None) -> None:
        self.top_k = top_k or get_settings().top_k_blocking
        self.index: Optional[faiss.IndexFlatIP] = None
        self.dimension: Optional[int] = None
        self._fitted_records_count: int = 0

    def build_index(self, embeddings: np.ndarray) -> None:
        """Build FAISS IndexFlatIP on normalized embedding vectors."""
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings matrix, got shape {embeddings.shape}")

        self._fitted_records_count, self.dimension = embeddings.shape
        self.index = faiss.IndexFlatIP(self.dimension)
        # FAISS requires contiguous float32 array
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(vectors)

    def query_candidate_pairs(
        self,
        embeddings: np.ndarray,
        record_ids: Sequence[str] | pd.Series,
        top_k: Optional[int] = None,
        rebuild_index: bool = True,
    ) -> pd.DataFrame:
        """Retrieve candidate pairs within Top-K neighbors per record.

        Filters out self-matches and deduplicates symmetric pairs (ensuring record_id_a < record_id_b).
        """
        if self.index is None or rebuild_index or self._fitted_records_count != embeddings.shape[0]:
            self.build_index(embeddings)

        k = (top_k or self.top_k) + 1  # Query K + 1 to account for self-match
        n_queries = embeddings.shape[0]
        rec_ids = np.asarray(record_ids)

        if len(rec_ids) != n_queries:
            raise ValueError(
                f"Mismatch between number of embeddings ({n_queries}) and record IDs ({len(rec_ids)})"
            )

        query_vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        # Search Top-(K+1) nearest neighbors
        scores_matrix, indices_matrix = self.index.search(query_vectors, k)

        row_indices = np.repeat(np.arange(n_queries), k)
        col_indices = indices_matrix.ravel()
        scores = scores_matrix.ravel()

        # Filter self-matches and invalid search results (-1)
        valid_mask = (col_indices >= 0) & (col_indices != row_indices)
        row_indices = row_indices[valid_mask]
        col_indices = col_indices[valid_mask]
        scores = scores[valid_mask]

        if len(row_indices) == 0:
            return pd.DataFrame(columns=["record_id_a", "record_id_b", "block_score"])

        id_a = rec_ids[row_indices]
        id_b = rec_ids[col_indices]

        # Enforce canonical symmetric ordering record_id_a < record_id_b
        swap_mask = id_a > id_b
        pair_a = np.where(swap_mask, id_b, id_a)
        pair_b = np.where(swap_mask, id_a, id_b)

        candidates_df = pd.DataFrame(
            {
                "record_id_a": pair_a,
                "record_id_b": pair_b,
                "block_score": scores.astype(np.float32),
            }
        )

        # Deduplicate symmetric pairs keeping maximum similarity score
        candidates_df = (
            candidates_df.sort_values("block_score", ascending=False)
            .drop_duplicates(subset=["record_id_a", "record_id_b"], keep="first")
            .reset_index(drop=True)
        )

        return candidates_df

    def block_candidates(
        self,
        records_df: pd.DataFrame,
        embeddings: np.ndarray,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Block candidate pairs directly from records DataFrame and embeddings."""
        return self.query_candidate_pairs(
            embeddings=embeddings,
            record_ids=records_df["record_id"],
            top_k=top_k,
            rebuild_index=True,
        )

    def reduction_ratio(self, num_records: int, num_candidate_pairs: int) -> float:
        """Compute reduction ratio convenience instance method."""
        return self.compute_reduction_ratio(num_records, num_candidate_pairs)

    def pair_completeness(
        self,
        candidate_pairs: pd.DataFrame,
        true_entity_mapping: Union[Dict[str, str], pd.Series],
    ) -> float:
        """Compute pair completeness convenience instance method."""
        return self.compute_pair_completeness(candidate_pairs, true_entity_mapping)

    @staticmethod
    def compute_reduction_ratio(num_records: int, num_candidate_pairs: int) -> float:
        """Compute candidate blocking Reduction Ratio: 1 - (candidates / total_possible_pairs)."""
        if num_records <= 1:
            return 1.0

        total_possible = (num_records * (num_records - 1)) / 2
        reduction = 1.0 - (num_candidate_pairs / total_possible)
        return float(np.clip(reduction, 0.0, 1.0))

    @staticmethod
    def compute_pair_completeness(
        candidate_pairs: pd.DataFrame,
        true_entity_mapping: Union[Dict[str, str], pd.Series],
    ) -> float:
        """Compute Pair Completeness (Recall): fraction of true duplicate pairs captured.

        True duplicate pairs are all unique pairs (a, b) where a < b and true_entity_id[a] == true_entity_id[b].
        """
        if len(candidate_pairs) == 0:
            return 0.0

        # Map record IDs to true entity IDs
        if isinstance(true_entity_mapping, dict):
            map_fn = true_entity_mapping.get
            ent_a = candidate_pairs["record_id_a"].map(map_fn)
            ent_b = candidate_pairs["record_id_b"].map(map_fn)
            entity_series = pd.Series(true_entity_mapping)
        else:
            ent_a = candidate_pairs["record_id_a"].map(true_entity_mapping)
            ent_b = candidate_pairs["record_id_b"].map(true_entity_mapping)
            entity_series = true_entity_mapping

        # Count total ground-truth duplicate pairs across clusters
        cluster_sizes = entity_series.value_counts().values
        total_true_pairs = np.sum((cluster_sizes * (cluster_sizes - 1)) // 2)

        if total_true_pairs == 0:
            return 1.0

        # Count captured true pairs in candidate set
        captured_true_pairs = np.sum((ent_a.notna()) & (ent_b.notna()) & (ent_a == ent_b))

        recall = captured_true_pairs / float(total_true_pairs)
        return float(np.clip(recall, 0.0, 1.0))

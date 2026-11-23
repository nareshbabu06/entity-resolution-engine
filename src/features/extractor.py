"""Pairwise feature extraction module for entity similarity scoring.

Computes semantic cosine, rapidfuzz string distances, token Jaccard,
exact domain matching, phone digit matching, and missing field counts.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein


class PairFeatureExtractor:
    """High-throughput pairwise feature extraction for candidate record pairs."""

    ATTRIBUTE_COLUMNS = [
        "name",
        "address",
        "city",
        "country",
        "phone",
        "domain",
        "category",
    ]

    FEATURE_COLUMNS = [
        "semantic_cosine",
        "name_jaro_winkler",
        "name_token_sort",
        "name_partial_ratio",
        "address_levenshtein_norm",
        "name_jaccard",
        "domain_exact_match",
        "phone_last7_match",
        "missing_fields_count",
    ]

    def __init__(self) -> None:
        pass

    @staticmethod
    def _clean_str(val: Optional[Union[str, float]]) -> str:
        """Sanitize string value, converting nulls/NaNs to empty string."""
        if val is None or pd.isna(val):
            return ""
        return str(val).strip()

    @staticmethod
    def _clean_domain(val: Optional[Union[str, float]]) -> Optional[str]:
        """Normalize domain string or return None if missing."""
        if val is None or pd.isna(val):
            return None
        d = str(val).strip().lower()
        d = re.sub(r"^https?://", "", d)
        d = re.sub(r"^www\.", "", d)
        d = d.split("/")[0].split("?")[0].strip()
        return d if d else None

    @staticmethod
    def _extract_last7_digits(val: Optional[Union[str, float]]) -> Optional[str]:
        """Extract last 7 digits from phone number or return None if insufficient digits."""
        if val is None or pd.isna(val):
            return None
        digits = re.sub(r"\D", "", str(val))
        if len(digits) < 7:
            return None
        return digits[-7:]

    @classmethod
    def _tokenize_name(cls, name: str) -> Set[str]:
        """Tokenize business name into set of alphanumeric lowercase tokens."""
        if not name:
            return set()
        tokens = re.findall(r"\w+", name.lower())
        return set(tokens)

    def extract_features(
        self,
        candidate_pairs: pd.DataFrame,
        records_df: pd.DataFrame,
        embeddings: Optional[Union[np.ndarray, Dict[str, np.ndarray]]] = None,
    ) -> pd.DataFrame:
        """Compute all 8 pairwise similarity features for every candidate pair (A, B).

        Args:
            candidate_pairs: DataFrame with columns 'record_id_a' and 'record_id_b'.
            records_df: DataFrame containing all entity records indexed or with 'record_id'.
            embeddings: Optional dense embeddings array or mapping {record_id: vector}.

        Returns:
            DataFrame with record_id_a, record_id_b, and all computed features.
        """
        if len(candidate_pairs) == 0:
            cols = ["record_id_a", "record_id_b"] + self.FEATURE_COLUMNS
            return pd.DataFrame(columns=cols)

        # Index records by record_id for fast lookup
        if "record_id" in records_df.columns:
            indexed_records = records_df.set_index("record_id")
        else:
            indexed_records = records_df

        id_a_list = candidate_pairs["record_id_a"].tolist()
        id_b_list = candidate_pairs["record_id_b"].tolist()
        n_pairs = len(id_a_list)

        # Locate attributes for records A and B
        records_a = indexed_records.reindex(id_a_list)
        records_b = indexed_records.reindex(id_b_list)

        # 1. Semantic Cosine Similarity
        if "block_score" in candidate_pairs.columns and embeddings is None:
            semantic_cosine = candidate_pairs["block_score"].to_numpy(dtype=np.float32)
        elif embeddings is not None:
            if isinstance(embeddings, dict):
                emb_dim = len(next(iter(embeddings.values())))
                zero_vec = np.zeros(emb_dim, dtype=np.float32)
                vecs_a = np.array([embeddings.get(i, zero_vec) for i in id_a_list], dtype=np.float32)
                vecs_b = np.array([embeddings.get(i, zero_vec) for i in id_b_list], dtype=np.float32)
                semantic_cosine = np.sum(vecs_a * vecs_b, axis=1, dtype=np.float32)
            elif isinstance(embeddings, np.ndarray):
                # If embeddings array aligns with indexed_records positional index
                rec_id_to_idx = {rid: idx for idx, rid in enumerate(indexed_records.index)}
                indices_a = [rec_id_to_idx[rid] for rid in id_a_list]
                indices_b = [rec_id_to_idx[rid] for rid in id_b_list]
                vecs_a = embeddings[indices_a]
                vecs_b = embeddings[indices_b]
                semantic_cosine = np.sum(vecs_a * vecs_b, axis=1, dtype=np.float32)
            else:
                semantic_cosine = np.zeros(n_pairs, dtype=np.float32)
        else:
            semantic_cosine = np.zeros(n_pairs, dtype=np.float32)

        # Clip cosine similarity to [-1.0, 1.0]
        semantic_cosine = np.clip(semantic_cosine, -1.0, 1.0)

        # Extract attribute series as Python lists for high-throughput computation
        names_a = [self._clean_str(x) for x in records_a["name"]]
        names_b = [self._clean_str(x) for x in records_b["name"]]

        addrs_a = [self._clean_str(x) if "address" in records_a.columns else "" for x in records_a.get("address", [""] * n_pairs)]
        addrs_b = [self._clean_str(x) if "address" in records_b.columns else "" for x in records_b.get("address", [""] * n_pairs)]

        domains_a = [self._clean_domain(x) if "domain" in records_a.columns else None for x in records_a.get("domain", [None] * n_pairs)]
        domains_b = [self._clean_domain(x) if "domain" in records_b.columns else None for x in records_b.get("domain", [None] * n_pairs)]

        phones_a = [self._extract_last7_digits(x) if "phone" in records_a.columns else None for x in records_a.get("phone", [None] * n_pairs)]
        phones_b = [self._extract_last7_digits(x) if "phone" in records_b.columns else None for x in records_b.get("phone", [None] * n_pairs)]

        # 2. String similarity features via rapidfuzz & token sets
        name_jw = np.zeros(n_pairs, dtype=np.float32)
        name_tsr = np.zeros(n_pairs, dtype=np.float32)
        name_pr = np.zeros(n_pairs, dtype=np.float32)
        addr_lev = np.zeros(n_pairs, dtype=np.float32)
        name_jaccard = np.zeros(n_pairs, dtype=np.float32)
        dom_match = np.zeros(n_pairs, dtype=np.int8)
        phone_match = np.zeros(n_pairs, dtype=np.int8)

        for i in range(n_pairs):
            na, nb = names_a[i], names_b[i]
            # Rapidfuzz similarities
            if na and nb:
                name_jw[i] = JaroWinkler.similarity(na, nb)
                name_tsr[i] = fuzz.token_sort_ratio(na, nb) / 100.0
                name_pr[i] = fuzz.partial_ratio(na, nb) / 100.0

                tokens_a = self._tokenize_name(na)
                tokens_b = self._tokenize_name(nb)
                union_len = len(tokens_a | tokens_b)
                if union_len > 0:
                    name_jaccard[i] = len(tokens_a & tokens_b) / union_len
            elif not na and not nb:
                name_jw[i] = 1.0
                name_tsr[i] = 1.0
                name_pr[i] = 1.0
                name_jaccard[i] = 1.0

            # Address Levenshtein normalized similarity
            aa, ab = addrs_a[i], addrs_b[i]
            if aa and ab:
                addr_lev[i] = Levenshtein.normalized_similarity(aa, ab)
            elif not aa and not ab:
                addr_lev[i] = 1.0

            # Domain exact match: 1 (match), 0 (mismatch), -1 (missing)
            da, db = domains_a[i], domains_b[i]
            if da is None or db is None:
                dom_match[i] = -1
            elif da == db:
                dom_match[i] = 1
            else:
                dom_match[i] = 0

            # Phone last 7 match: 1 (match), 0 (mismatch), -1 (missing)
            pa, pb = phones_a[i], phones_b[i]
            if pa is None or pb is None:
                phone_match[i] = -1
            elif pa == pb:
                phone_match[i] = 1
            else:
                phone_match[i] = 0

        # 3. Missing fields count across pair
        # Count null values in ATTRIBUTE_COLUMNS for records A and B
        avail_cols = [c for c in self.ATTRIBUTE_COLUMNS if c in records_a.columns]
        nulls_a = records_a[avail_cols].isna().sum(axis=1).to_numpy(dtype=np.int32)
        nulls_b = records_b[avail_cols].isna().sum(axis=1).to_numpy(dtype=np.int32)
        missing_count = nulls_a + nulls_b

        features_df = pd.DataFrame(
            {
                "record_id_a": id_a_list,
                "record_id_b": id_b_list,
                "semantic_cosine": semantic_cosine,
                "name_jaro_winkler": name_jw,
                "name_token_sort": name_tsr,
                "name_partial_ratio": name_pr,
                "address_levenshtein_norm": addr_lev,
                "name_jaccard": name_jaccard,
                "domain_exact_match": dom_match,
                "phone_last7_match": phone_match,
                "missing_fields_count": missing_count,
            }
        )

        return features_df

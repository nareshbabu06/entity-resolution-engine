"""Graph-based transitive entity clustering and golden record synthesis module.

Builds NetworkX graph from scored candidate pairs, resolves connected components,
synthesizes canonical golden records via survivorship rules, and computes B-Cubed metrics.
"""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.config import Settings, get_settings


class EntityClusterResolver:
    """Resolves pairwise matches into transitive clusters and generates canonical golden entities."""

    ATTRIBUTES_TO_MERGE = [
        "name",
        "address",
        "city",
        "country",
        "phone",
        "domain",
        "category",
    ]

    def __init__(
        self,
        default_threshold: Optional[float] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.default_threshold = (
            default_threshold if default_threshold is not None else self.settings.match_threshold
        )

    def build_graph(
        self,
        records_df: pd.DataFrame,
        scored_pairs: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> nx.Graph:
        """Construct NetworkX graph with record nodes and matched pair edges above threshold."""
        tau = threshold if threshold is not None else self.default_threshold
        G = nx.Graph()

        # Add all record IDs as nodes to ensure isolated singletons are preserved
        all_ids = records_df["record_id"].dropna().unique()
        G.add_nodes_from(all_ids)

        if len(scored_pairs) == 0:
            return G

        # Filter matching edges
        if "match_prob" in scored_pairs.columns:
            match_mask = scored_pairs["match_prob"] >= tau
        elif "is_match" in scored_pairs.columns:
            match_mask = scored_pairs["is_match"] == 1
        elif "block_score" in scored_pairs.columns:
            match_mask = scored_pairs["block_score"] >= tau
        else:
            match_mask = np.ones(len(scored_pairs), dtype=bool)

        matching_pairs = scored_pairs[match_mask]

        for _, row in matching_pairs.iterrows():
            id_a = row["record_id_a"]
            id_b = row["record_id_b"]
            weight = float(row["match_prob"]) if "match_prob" in row else 1.0
            G.add_edge(id_a, id_b, weight=weight)

        return G

    def resolve_clusters(
        self,
        records_df: pd.DataFrame,
        scored_pairs: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Extract transitive connected components from matched pairs graph.

        Returns DataFrame with ['record_id', 'cluster_id', 'cluster_size'].
        """
        G = self.build_graph(records_df, scored_pairs, threshold=threshold)

        # Extract connected components (transitive closure: A ~ B, B ~ C => {A, B, C})
        components = sorted(list(nx.connected_components(G)), key=len, reverse=True)

        record_to_cluster: Dict[str, str] = {}
        record_to_size: Dict[str, int] = {}

        for idx, component in enumerate(components, 1):
            cluster_id = f"CLUSTER-{idx:06d}"
            size = len(component)
            for rec_id in component:
                record_to_cluster[rec_id] = cluster_id
                record_to_size[rec_id] = size

        result_df = pd.DataFrame(
            {
                "record_id": records_df["record_id"],
                "cluster_id": records_df["record_id"].map(record_to_cluster),
                "cluster_size": records_df["record_id"].map(record_to_size),
            }
        )

        return result_df

    @classmethod
    def merge_golden_record(cls, cluster_records: pd.DataFrame) -> Dict[str, Any]:
        """Synthesize a canonical golden record from cluster member records via survivorship rules."""
        # 1. Canonical Record Anchor: prioritize fields from ground-truth canonical entity if present
        if "is_canonical" in cluster_records.columns:
            canonical_mask = cluster_records["is_canonical"].fillna(False).astype(bool)
            canonical_members = cluster_records[canonical_mask]
        else:
            canonical_members = cluster_records.iloc[0:0]
        anchor = canonical_members.iloc[0] if len(canonical_members) > 0 else None

        golden: Dict[str, Any] = {}

        # 2. Name survivorship: most frequent name, breaking ties by length/completeness
        names = cluster_records["name"].dropna().astype(str).tolist()
        if names:
            name_counts = collections.Counter(names)
            max_count = max(name_counts.values())
            frequent_names = [n for n, c in name_counts.items() if c == max_count]
            # Tie breaker: longest name with least abbreviations
            golden["name"] = max(frequent_names, key=len)
        else:
            golden["name"] = "Unknown Entity"

        # 3. Attribute survivorship for non-name fields
        for attr in ["address", "city", "country", "phone", "domain", "category"]:
            if attr not in cluster_records.columns:
                golden[attr] = None
                continue

            vals = cluster_records[attr].dropna().tolist()
            if not vals:
                golden[attr] = None
            elif anchor is not None and pd.notna(anchor.get(attr)):
                # If ground-truth anchor has this attribute, use it
                golden[attr] = anchor[attr]
            else:
                # Select most frequent non-null value (mode)
                val_counts = collections.Counter(vals)
                golden[attr] = val_counts.most_common(1)[0][0]

        golden["record_count"] = len(cluster_records)
        return golden

    def generate_golden_records(
        self,
        records_df: pd.DataFrame,
        cluster_assignments: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge all records assigned to each cluster into a golden records DataFrame."""
        merged_data = records_df.merge(
            cluster_assignments[["record_id", "cluster_id"]], on="record_id"
        )

        golden_rows: List[Dict[str, Any]] = []

        for cluster_id, group in merged_data.groupby("cluster_id"):
            record = self.merge_golden_record(group)
            record["cluster_id"] = cluster_id
            golden_rows.append(record)

        golden_df = pd.DataFrame(golden_rows)
        # Sort by cluster_id
        golden_df = golden_df.sort_values("cluster_id").reset_index(drop=True)
        return golden_df

    @staticmethod
    def compute_bcubed_metrics(
        true_labels: pd.Series,
        pred_labels: pd.Series,
    ) -> Dict[str, float]:
        """Compute standard B-Cubed precision, recall, and F1 clustering metrics."""
        df = pd.DataFrame({"true": true_labels, "pred": pred_labels})
        n_items = len(df)
        if n_items == 0:
            return {"bcubed_precision": 0.0, "bcubed_recall": 0.0, "bcubed_f1": 0.0}

        # Size of true entity clusters and predicted clusters
        true_cluster_sizes = df["true"].value_counts().to_dict()
        pred_cluster_sizes = df["pred"].value_counts().to_dict()

        # Intersection size between (pred_cluster, true_cluster)
        pair_counts = df.groupby(["pred", "true"]).size().to_dict()

        precisions = []
        recalls = []

        for _, row in df.iterrows():
            p_cluster = row["pred"]
            t_cluster = row["true"]

            intersection = pair_counts.get((p_cluster, t_cluster), 0)
            precision_i = intersection / float(pred_cluster_sizes.get(p_cluster, 1))
            recall_i = intersection / float(true_cluster_sizes.get(t_cluster, 1))

            precisions.append(precision_i)
            recalls.append(recall_i)

        avg_precision = float(np.mean(precisions))
        avg_recall = float(np.mean(recalls))

        if avg_precision + avg_recall > 0:
            f1 = 2.0 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        else:
            f1 = 0.0

        return {
            "bcubed_precision": float(avg_precision),
            "bcubed_recall": float(avg_recall),
            "bcubed_f1": float(f1),
        }

    def compute_clustering_metrics(
        self,
        cluster_assignments: pd.DataFrame,
        ground_truth_series: pd.Series,
    ) -> Dict[str, float]:
        """Compute Adjusted Rand Index, Normalized Mutual Info, and B-Cubed evaluation metrics."""
        true_labels = ground_truth_series.values
        pred_labels = cluster_assignments["cluster_id"].values

        ari = float(adjusted_rand_score(true_labels, pred_labels))
        nmi = float(normalized_mutual_info_score(true_labels, pred_labels))
        bcubed = self.compute_bcubed_metrics(
            pd.Series(true_labels), pd.Series(pred_labels)
        )

        return {
            "adjusted_rand_index": ari,
            "normalized_mutual_info": nmi,
            **bcubed,
        }

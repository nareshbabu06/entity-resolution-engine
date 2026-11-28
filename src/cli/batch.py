"""High-performance batch CLI for Entity Resolution and Deduplication.

Provides `er-cli` commands for model training and end-to-end batch deduplication.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.blocking.embeddings import EmbeddingService
from src.blocking.index import FaissBlocker
from src.clustering.resolver import EntityClusterResolver
from src.config import get_settings
from src.features.extractor import PairFeatureExtractor
from src.models.predictor import EnsemblePredictor
from src.models.trainer import ModelTrainer

app = typer.Typer(
    name="er-cli",
    help="High-Throughput Entity Resolution & Deduplication Engine CLI",
    add_completion=False,
)
console = Console()


@app.command("train")
def train_cmd(
    data_path: Path = typer.Option(
        Path("data/raw/records.parquet"),
        "--data-path",
        "-d",
        help="Path to raw records Parquet file containing 'true_entity_id'.",
    ),
    output_dir: Path = typer.Option(
        Path("data/models"),
        "--output-dir",
        "-o",
        help="Target directory to save trained model artifacts.",
    ),
    train_ratio: float = typer.Option(
        0.8,
        "--train-ratio",
        "-r",
        help="Ratio of entities allocated to training split (0.1 - 0.9).",
    ),
    top_k: int = typer.Option(
        20,
        "--top-k",
        "-k",
        help="Top-K nearest neighbors for candidate pair blocking.",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        "-s",
        help="Random seed for reproducible entity grouping and training.",
    ),
) -> None:
    """Train LightGBM and CatBoost ensemble classifiers on blocked hard negatives."""
    console.print(
        Panel.fit(
            f"[bold cyan]Entity Resolution Engine - Ensemble Training[/bold cyan]\n"
            f"Dataset: [green]{data_path}[/green] | Output: [green]{output_dir}[/green]\n"
            f"Train Ratio: [yellow]{train_ratio:.1%}[/yellow] | Top-K: [yellow]{top_k}[/yellow]",
            border_style="cyan",
        )
    )

    if not data_path.exists():
        console.print(f"[bold red]Error: Data file not found at {data_path}[/bold red]")
        raise typer.Exit(code=1)

    start_time = time.perf_counter()
    records_df = pd.read_parquet(data_path)

    trainer = ModelTrainer(random_state=seed)
    train_result = trainer.run_training_pipeline(
        records_df=records_df,
        train_ratio=train_ratio,
        top_k=top_k,
    )
    trainer.save_models(train_result, model_dir=output_dir)
    elapsed = time.perf_counter() - start_time

    # Rich results table
    table = Table(title="Ensemble Model Training Validation Results", border_style="green")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="bold yellow")
    table.add_column("Description", style="dim")

    table.add_row("Optimal Threshold (tau)", f"{train_result.optimal_threshold:.4f}", "Soft-voting decision boundary")
    table.add_row("Precision", f"{train_result.metrics['precision']:.4f}", "Validation pairwise precision")
    table.add_row("Recall", f"{train_result.metrics['recall']:.4f}", "Validation pairwise recall")
    table.add_row("F1 Score", f"{train_result.metrics['f1']:.4f}", "Validation harmonic mean of P & R")
    table.add_row("PR-AUC", f"{train_result.metrics['pr_auc']:.4f}", "Area under Precision-Recall curve")
    table.add_row("ROC-AUC", f"{train_result.metrics['roc_auc']:.4f}", "Area under ROC curve")
    table.add_row("Train Pairs", f"{train_result.train_pairs_count:,}", f"{train_result.train_positives_count:,} positive matches")
    table.add_row("Val Pairs", f"{train_result.val_pairs_count:,}", f"{train_result.val_positives_count:,} positive matches")
    table.add_row("Total Training Time", f"{elapsed:.2f} s", "End-to-end embedding, blocking, and training")

    console.print(table)
    console.print(f"[bold green]Models saved successfully to [white]{output_dir}[/white][/bold green]")


@app.command("deduplicate")
def deduplicate_cmd(
    input_path: Path = typer.Option(
        Path("data/raw/records.parquet"),
        "--input-path",
        "--input",
        "-i",
        help="Input records Parquet file to deduplicate.",
    ),
    output_path: Path = typer.Option(
        Path("data/processed/resolved_clusters.parquet"),
        "--output-path",
        "--output",
        "-o",
        help="Output path for resolved entity cluster assignments.",
    ),
    golden_output_path: Path = typer.Option(
        Path("data/processed/golden_records.parquet"),
        "--golden-output-path",
        "-g",
        help="Output path for canonical golden records.",
    ),
    model_dir: Path = typer.Option(
        Path("data/models"),
        "--model-dir",
        "-m",
        help="Directory containing trained model artifacts.",
    ),
    threshold: Optional[float] = typer.Option(
        None,
        "--threshold",
        "-t",
        help="Confidence threshold for pairwise matching (defaults to trained optimal threshold).",
    ),
    top_k: int = typer.Option(
        20,
        "--top-k",
        "-k",
        help="Top-K nearest neighbors to retrieve during FAISS blocking.",
    ),
    batch_size: int = typer.Option(
        256,
        "--batch-size",
        "-b",
        help="Batch size for dense embedding inference.",
    ),
) -> None:
    """Run end-to-end blocking, pairwise feature extraction, scoring, clustering, and golden record synthesis."""
    console.print(
        Panel.fit(
            f"[bold cyan]Entity Resolution Engine - Batch Deduplication Pipeline[/bold cyan]\n"
            f"Input: [green]{input_path}[/green] | Clusters Output: [green]{output_path}[/green]\n"
            f"Golden Output: [green]{golden_output_path}[/green] | Top-K: [yellow]{top_k}[/yellow]",
            border_style="cyan",
        )
    )

    if not input_path.exists():
        console.print(f"[bold red]Error: Input file not found at {input_path}[/bold red]")
        raise typer.Exit(code=1)

    t0 = time.perf_counter()

    # Step 1: Load records
    console.print(f"[bold blue]Step 1/6: Loading records from {input_path}...[/bold blue]")
    records_df = pd.read_parquet(input_path)
    n_records = len(records_df)
    console.print(f"Loaded [bold]{n_records:,}[/bold] records.")

    # Step 2: Dense embeddings
    console.print(f"[bold blue]Step 2/6: Encoding dense embeddings (batch size {batch_size})...[/bold blue]")
    t_emb_start = time.perf_counter()
    embedder = EmbeddingService(batch_size=batch_size)
    embeddings = embedder.encode_records(records_df)
    t_emb = time.perf_counter() - t_emb_start

    # Step 3: FAISS candidate pair blocking
    console.print(f"[bold blue]Step 3/6: Blocking candidate pairs with FAISS (Top-K = {top_k})...[/bold blue]")
    t_block_start = time.perf_counter()
    blocker = FaissBlocker(top_k=top_k)
    candidates_df = blocker.block_candidates(records_df, embeddings)
    n_candidates = len(candidates_df)
    rr = blocker.reduction_ratio(n_records, n_candidates)
    t_block = time.perf_counter() - t_block_start
    console.print(f"Generated [bold]{n_candidates:,}[/bold] candidate pairs (Reduction Ratio: [bold green]{rr:.4%}[/bold green]).")

    # Step 4: Vectorized feature extraction
    console.print(f"[bold blue]Step 4/6: Extracting pairwise similarity features...[/bold blue]")
    t_feat_start = time.perf_counter()
    extractor = PairFeatureExtractor()
    features_df = extractor.extract_features(candidates_df, records_df, embeddings)
    t_feat = time.perf_counter() - t_feat_start

    # Step 5: Soft-voting ensemble prediction
    console.print(f"[bold blue]Step 5/6: Scoring candidate pairs with LightGBM + CatBoost ensemble...[/bold blue]")
    t_pred_start = time.perf_counter()
    predictor = EnsemblePredictor(model_dir=model_dir, threshold=threshold)
    scored_pairs = predictor.score_candidate_pairs(candidates_df, features_df)
    applied_threshold = threshold if threshold is not None else predictor.threshold
    n_matches = int((scored_pairs["match_prob"] >= applied_threshold).sum())
    t_pred = time.perf_counter() - t_pred_start
    console.print(
        f"Scored {len(scored_pairs):,} pairs at threshold [yellow]{applied_threshold:.4f}[/yellow]: "
        f"[bold green]{n_matches:,}[/bold green] pairwise matches found."
    )

    # Step 6: Graph clustering and golden record synthesis
    console.print(f"[bold blue]Step 6/6: Resolving transitive graph clusters & synthesizing golden records...[/bold blue]")
    t_clust_start = time.perf_counter()
    resolver = EntityClusterResolver(default_threshold=applied_threshold)
    clusters_df = resolver.resolve_clusters(records_df, scored_pairs, threshold=applied_threshold)
    golden_df = resolver.generate_golden_records(records_df, clusters_df)
    t_clust = time.perf_counter() - t_clust_start

    # Persist outputs
    output_path.parent.mkdir(parents=True, exist_ok=True)
    golden_output_path.parent.mkdir(parents=True, exist_ok=True)
    clusters_df.to_parquet(output_path, index=False)
    golden_df.to_parquet(golden_output_path, index=False)

    total_time = time.perf_counter() - t0
    throughput = n_records / total_time if total_time > 0 else 0.0

    # Cluster summary
    n_unique_clusters = clusters_df["cluster_id"].nunique()
    cluster_sizes = clusters_df.groupby("cluster_id")["record_id"].count()
    n_singletons = int((cluster_sizes == 1).sum())
    n_multi = int((cluster_sizes > 1).sum())
    max_cluster_size = int(cluster_sizes.max()) if len(cluster_sizes) > 0 else 0

    # Summary table
    table = Table(title="Batch Deduplication Pipeline Summary", border_style="green")
    table.add_column("Phase / Metric", style="bold cyan")
    table.add_column("Value", style="bold yellow")
    table.add_column("Details", style="dim")

    table.add_row("Input Records", f"{n_records:,}", "Total records processed")
    table.add_row("Candidate Pairs", f"{n_candidates:,}", f"Reduction Ratio: {rr:.4%}")
    table.add_row("Pairwise Matches", f"{n_matches:,}", f"Confidence >= {applied_threshold:.4f}")
    table.add_row("Resolved Clusters", f"{n_unique_clusters:,}", f"{n_multi:,} multi-item, {n_singletons:,} singletons")
    table.add_row("Max Cluster Size", f"{max_cluster_size}", "Largest resolved cluster size")
    table.add_row("Golden Records", f"{len(golden_df):,}", "Synthesized canonical golden entities")
    table.add_row("Embedding Time", f"{t_emb:.2f} s", f"{n_records / max(t_emb, 1e-4):.1f} records/s")
    table.add_row("Blocking Time", f"{t_block:.2f} s", f"FAISS top-{top_k} search")
    table.add_row("Feature Time", f"{t_feat:.2f} s", f"{len(candidates_df) / max(t_feat, 1e-4):.1f} pairs/s")
    table.add_row("Scoring Time", f"{t_pred:.2f} s", f"{len(features_df) / max(t_pred, 1e-4):.1f} pairs/s")
    table.add_row("Clustering Time", f"{t_clust:.2f} s", f"Graph transitive resolution")
    table.add_row("Total Pipeline Time", f"{total_time:.2f} s", "End-to-end wall clock time")
    table.add_row("Overall Throughput", f"{throughput:.1f} rec/s", "[bold green]Overall records / sec[/bold green]")

    console.print(table)

    # Evaluation against ground truth if present
    if "true_entity_id" in records_df.columns:
        metrics = resolver.compute_clustering_metrics(clusters_df, records_df["true_entity_id"])
        eval_table = Table(title="Ground-Truth Cluster Evaluation Metrics", border_style="magenta")
        eval_table.add_column("Metric", style="bold magenta")
        eval_table.add_column("Score", style="bold green")
        eval_table.add_column("Target / Reference", style="dim")

        eval_table.add_row("Adjusted Rand Index (ARI)", f"{metrics['adjusted_rand_index']:.4f}", "Chance-adjusted cluster agreement [-1, 1]")
        eval_table.add_row("Normalized Mutual Info (NMI)", f"{metrics['normalized_mutual_info']:.4f}", "Information theoretic overlap [0, 1]")
        eval_table.add_row("B-Cubed Precision", f"{metrics['bcubed_precision']:.4f}", "Purity of predicted clusters")
        eval_table.add_row("B-Cubed Recall", f"{metrics['bcubed_recall']:.4f}", "Completeness of predicted clusters")
        eval_table.add_row("B-Cubed F1", f"{metrics['bcubed_f1']:.4f}", "Harmonic mean of B-Cubed P & R")

        console.print(eval_table)

    console.print(f"[bold green]Saved clusters to: [white]{output_path}[/white][/bold green]")
    console.print(f"[bold green]Saved golden records to: [white]{golden_output_path}[/white][/bold green]")


if __name__ == "__main__":
    app()

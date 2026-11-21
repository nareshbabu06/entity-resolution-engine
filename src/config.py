from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application and engine configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Base paths
    base_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent,
        description="Root project directory",
    )
    raw_data_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "raw",
        description="Directory for raw ingested data",
    )
    processed_data_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "processed",
        description="Directory for intermediate & processed tables",
    )
    model_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "models",
        description="Directory for trained models and vector indices",
    )

    # Raw dataset path
    raw_records_file: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "raw" / "records.parquet",
        description="Parquet file path for raw records benchmark dataset",
    )

    # Data generation parameters
    num_canonical_entities: int = Field(
        default=5_000,
        description="Number of ground-truth canonical business entities to generate",
    )
    num_duplicate_records: int = Field(
        default=15_000,
        description="Number of noisy duplicate records to generate",
    )
    random_seed: int = Field(
        default=42,
        description="Random seed for reproducibility across data generation & evaluation",
    )

    # Embedding and blocking configuration
    embedding_model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="HuggingFace sentence-transformer model name for dense semantic blocking",
    )
    top_k_blocking: int = Field(
        default=20,
        description="Top-k nearest neighbors retrieved per record during vector blocking",
    )
    blocking_ann_index_type: Literal["Flat", "HNSW", "IVFFlat"] = Field(
        default="HNSW",
        description="Faiss vector index type for dense approximate nearest neighbor blocking",
    )

    # Matching & Classification
    match_threshold: float = Field(
        default=0.75,
        description="Confidence threshold for classifying record pairs as matching entities",
    )

    # Database configuration
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/entity_resolution",
        description="Async SQLAlchemy database connection string",
    )

    def ensure_directories(self) -> None:
        """Create required storage directories if they do not exist."""
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton instance of engine settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings

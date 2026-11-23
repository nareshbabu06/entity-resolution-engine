"""Candidate blocking modules for high-throughput entity resolution."""

from src.blocking.embeddings import EmbeddingService
from src.blocking.index import FaissBlocker

__all__ = ["EmbeddingService", "FaissBlocker"]

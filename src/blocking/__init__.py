"""Candidate blocking modules for high-throughput entity resolution."""

from src.blocking.embeddings import EmbeddingService
from src.blocking.index import FaissBlocker
from src.blocking.pg_blocker import PgCandidate, PgVectorBlocker

__all__ = ["EmbeddingService", "FaissBlocker", "PgCandidate", "PgVectorBlocker"]

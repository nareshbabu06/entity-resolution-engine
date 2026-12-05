"""Pydantic request and response schemas for the Entity Resolution FastAPI service."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class MatchAction(str, Enum):
    """Decision action emitted by real-time entity resolution scoring."""

    LINK = "LINK"
    REVIEW = "REVIEW"
    CREATE_NEW = "CREATE_NEW"


class EntityPayload(BaseModel):
    """Incoming business entity record payload for matching or ingestion."""

    record_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional source system record identifier.",
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="Business or organization name.",
    )
    address: Optional[str] = Field(default=None, max_length=512)
    city: Optional[str] = Field(default=None, max_length=256)
    country: Optional[str] = Field(default=None, max_length=128)
    phone: Optional[str] = Field(default=None, max_length=64)
    domain: Optional[str] = Field(default=None, max_length=256)
    category: Optional[str] = Field(default=None, max_length=128)
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Optional override for Top-K candidate retrieval from pgvector.",
    )


class CandidateMatch(BaseModel):
    """Scored canonical entity candidate returned during matching."""

    canonical_id: UUID
    canonical_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    semantic_cosine: float = Field(..., ge=-1.0, le=1.0)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class MatchResponse(BaseModel):
    """Response payload for POST /v1/match."""

    action: MatchAction
    canonical_id: Optional[UUID] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    candidates: List[CandidateMatch] = Field(default_factory=list)


class IngestRequest(EntityPayload):
    """Incoming record payload for POST /v1/ingest."""


class IngestResponse(BaseModel):
    """Response payload for POST /v1/ingest detailing persisted entity resolution."""

    record_id: str
    action: MatchAction
    canonical_id: UUID
    canonical_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    created_new: bool
    attributes: Dict[str, Any] = Field(default_factory=dict)
    candidates: List[CandidateMatch] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Health check status for database connectivity, pgvector, and ML artifacts."""

    status: str
    database: str
    pgvector_enabled: bool
    models_loaded: bool
    embedding_model: str
    threshold: Optional[float] = None

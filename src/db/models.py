"""SQLAlchemy ORM models for canonical entities and linked record aliases."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, Index, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for Entity Resolution ORM models."""


class CanonicalEntity(Base):
    """Golden canonical entity persisted with 384-d semantic embedding in pgvector."""

    __tablename__ = "canonical_entities"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    canonical_name: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        index=True,
    )
    attributes: Mapped[Dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    embedding: Mapped[List[float]] = mapped_column(
        Vector(384),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    aliases: Mapped[List["EntityAlias"]] = relationship(
        "EntityAlias",
        back_populates="canonical_entity",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index(
            "ix_canonical_entities_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    def __repr__(self) -> str:
        return f"<CanonicalEntity(id={self.id}, canonical_name={self.canonical_name!r})>"


class EntityAlias(Base):
    """Source record alias linked to a CanonicalEntity."""

    __tablename__ = "entity_aliases"

    record_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )
    canonical_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("canonical_entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    raw_payload: Mapped[Dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
    )
    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=1.0,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )

    canonical_entity: Mapped["CanonicalEntity"] = relationship(
        "CanonicalEntity",
        back_populates="aliases",
    )

    def __repr__(self) -> str:
        return (
            f"<EntityAlias(record_id={self.record_id!r}, "
            f"canonical_id={self.canonical_id}, confidence={self.confidence:.4f})>"
        )

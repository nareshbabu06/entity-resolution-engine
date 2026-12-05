"""Async SQLAlchemy engine, session factory, and pgvector initialization."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.config import get_settings
from src.db.models import Base

_engine: Optional[AsyncEngine] = None
_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


def create_engine_from_url(database_url: Optional[str] = None) -> AsyncEngine:
    """Create a configured async SQLAlchemy engine for PostgreSQL + asyncpg."""
    url = database_url or get_settings().database_url
    return create_async_engine(
        url,
        echo=False,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
    )


def get_engine(database_url: Optional[str] = None) -> AsyncEngine:
    """Return the singleton AsyncEngine, creating it lazily if needed."""
    global _engine, _session_factory
    if _engine is None:
        _engine = create_engine_from_url(database_url)
        _session_factory = async_sessionmaker(
            bind=_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _engine


def AsyncSessionLocal() -> AsyncSession:
    """Create a new AsyncSession using the configured session factory."""
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory()


def get_session_factory(engine: Optional[AsyncEngine] = None) -> async_sessionmaker[AsyncSession]:
    """Return an async_sessionmaker bound to the provided or default engine."""
    target_engine = engine or get_engine()
    return async_sessionmaker(
        bind=target_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def dispose_engine() -> None:
    """Dispose the global async engine and reset cached session factory."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


async def init_db(engine: Optional[AsyncEngine] = None) -> None:
    """Enable the pgvector extension and create ORM tables and HNSW indexes."""
    target_engine = engine or get_engine()
    async with target_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an async SQLAlchemy session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise

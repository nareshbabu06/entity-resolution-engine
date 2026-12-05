"""Real-time vector candidate blocking using PostgreSQL pgvector (<=> cosine distance)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import get_settings
from src.db.models import CanonicalEntity


@dataclass(frozen=True)
class PgCandidate:
    """Candidate CanonicalEntity returned by pgvector similarity search."""

    entity: CanonicalEntity
    cosine_distance: float
    cosine_similarity: float


class PgVectorBlocker:
    """Real-time ANN candidate blocker backed by PostgreSQL pgvector HNSW cosine index."""

    def __init__(self, top_k: Optional[int] = None) -> None:
        self.top_k = top_k or get_settings().top_k_blocking

    async def find_candidates(
        self,
        session: AsyncSession,
        query_embedding: Union[np.ndarray, Sequence[float]],
        top_k: Optional[int] = None,
    ) -> List[PgCandidate]:
        """Fetch Top-K nearest canonical entities using pgvector's `<=>` cosine distance operator."""
        k = top_k or self.top_k
        vector_list = [float(x) for x in np.asarray(query_embedding, dtype=np.float32).ravel()]

        # CanonicalEntity.embedding.cosine_distance emits pgvector's `<=>` operator
        distance_expr = CanonicalEntity.embedding.cosine_distance(vector_list).label("cosine_distance")
        stmt = (
            select(CanonicalEntity, distance_expr)
            .order_by(distance_expr.asc())
            .limit(k)
        )

        result = await session.execute(stmt)
        rows = result.all()

        candidates: List[PgCandidate] = []
        for entity, distance in rows:
            dist_val = float(distance)
            sim_val = float(np.clip(1.0 - dist_val, -1.0, 1.0))
            candidates.append(
                PgCandidate(
                    entity=entity,
                    cosine_distance=dist_val,
                    cosine_similarity=sim_val,
                )
            )
        return candidates

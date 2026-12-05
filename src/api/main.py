"""FastAPI service for real-time Entity Resolution, pgvector blocking, and atomic ingestion."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.api.schemas import (
    CandidateMatch,
    EntityPayload,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MatchAction,
    MatchResponse,
)
from src.blocking.embeddings import EmbeddingService
from src.blocking.pg_blocker import PgCandidate, PgVectorBlocker
from src.config import Settings, get_settings
from src.db.models import CanonicalEntity, EntityAlias
from src.db.session import (
    create_engine_from_url,
    dispose_engine,
    get_db_session,
    get_engine,
    get_session_factory,
    init_db,
)
from src.features.extractor import PairFeatureExtractor
from src.models.predictor import EnsemblePredictor

ENTITY_ATTRIBUTE_KEYS = ("address", "city", "country", "phone", "domain", "category")


def _extract_attributes(payload: EntityPayload) -> Dict[str, Any]:
    """Extract normalized non-null entity attributes from an incoming payload."""
    attrs: Dict[str, Any] = {}
    for key in ENTITY_ATTRIBUTE_KEYS:
        val = getattr(payload, key, None)
        if val is not None:
            cleaned = str(val).strip()
            if cleaned:
                attrs[key] = cleaned
    return attrs


def _merge_golden_attributes(
    existing_name: str,
    existing_attrs: Dict[str, Any],
    payload: EntityPayload,
) -> Tuple[str, Dict[str, Any], bool]:
    """Merge incoming attributes into canonical golden entity using survivorship rules.

    Returns (updated_name, updated_attributes, embedding_needs_refresh).
    """
    merged = dict(existing_attrs or {})
    embedding_dirty = False

    # Preserve existing canonical name unless incoming is noticeably fuller without losing core text
    incoming_name = payload.name.strip()
    updated_name = existing_name
    if not existing_name and incoming_name:
        updated_name = incoming_name
        embedding_dirty = True

    incoming_attrs = _extract_attributes(payload)
    for key in ENTITY_ATTRIBUTE_KEYS:
        current_val = merged.get(key)
        new_val = incoming_attrs.get(key)
        if (current_val is None or str(current_val).strip() == "") and new_val:
            merged[key] = new_val
            if key in ("city", "domain"):
                embedding_dirty = True

    merged["record_count"] = int(merged.get("record_count", 1)) + 1
    return updated_name, merged, embedding_dirty


async def _score_incoming_payload(
    payload: EntityPayload,
    session: AsyncSession,
    embedding_service: EmbeddingService,
    blocker: PgVectorBlocker,
    extractor: PairFeatureExtractor,
    predictor: EnsemblePredictor,
    settings: Settings,
) -> Tuple[np.ndarray, MatchAction, Optional[uuid.UUID], float, float, List[CandidateMatch]]:
    """Encode incoming entity, retrieve pgvector candidates, extract features, and score."""
    entity_text = EmbeddingService.format_entity_text(
        name=payload.name,
        city=payload.city,
        domain=payload.domain,
    )
    embeddings_arr = await asyncio.to_thread(embedding_service.encode_texts, [entity_text])
    query_embedding = embeddings_arr[0].astype(np.float32)

    pg_candidates: List[PgCandidate] = await blocker.find_candidates(
        session=session,
        query_embedding=query_embedding,
        top_k=payload.top_k,
    )

    tau = float(predictor.threshold if predictor.threshold is not None else settings.match_threshold)
    review_floor = max(0.0, tau - 0.15)

    if not pg_candidates:
        return query_embedding, MatchAction.CREATE_NEW, None, 0.0, tau, []

    incoming_id = "__incoming__"
    records_rows: List[Dict[str, Any]] = [
        {
            "record_id": incoming_id,
            "name": payload.name,
            "address": payload.address,
            "city": payload.city,
            "country": payload.country,
            "phone": payload.phone,
            "domain": payload.domain,
            "category": payload.category,
        }
    ]
    embeddings_map: Dict[str, np.ndarray] = {incoming_id: query_embedding}
    pair_rows: List[Dict[str, Any]] = []
    candidate_lookup: Dict[str, PgCandidate] = {}

    for cand in pg_candidates:
        cid_str = str(cand.entity.id)
        candidate_lookup[cid_str] = cand
        attrs = cand.entity.attributes or {}
        records_rows.append(
            {
                "record_id": cid_str,
                "name": cand.entity.canonical_name,
                "address": attrs.get("address"),
                "city": attrs.get("city"),
                "country": attrs.get("country"),
                "phone": attrs.get("phone"),
                "domain": attrs.get("domain"),
                "category": attrs.get("category"),
            }
        )
        embeddings_map[cid_str] = np.asarray(cand.entity.embedding, dtype=np.float32)
        pair_rows.append(
            {
                "record_id_a": incoming_id,
                "record_id_b": cid_str,
                "block_score": cand.cosine_similarity,
            }
        )

    records_df = pd.DataFrame(records_rows)
    candidates_df = pd.DataFrame(pair_rows)

    def _featurize_and_score() -> Tuple[pd.DataFrame, np.ndarray]:
        features_df = extractor.extract_features(
            candidate_pairs=candidates_df,
            records_df=records_df,
            embeddings=embeddings_map,
        )
        probs = predictor.predict_proba(features_df)
        return features_df, probs

    features_df, probs = await asyncio.to_thread(_featurize_and_score)

    scored_candidates: List[CandidateMatch] = []
    for idx, cid_str in enumerate(candidates_df["record_id_b"]):
        cand = candidate_lookup[cid_str]
        sem_cos = float(features_df.iloc[idx]["semantic_cosine"])
        prob = float(probs[idx])
        scored_candidates.append(
            CandidateMatch(
                canonical_id=cand.entity.id,
                canonical_name=cand.entity.canonical_name,
                confidence=prob,
                semantic_cosine=sem_cos,
                attributes=dict(cand.entity.attributes or {}),
            )
        )

    scored_candidates.sort(key=lambda c: c.confidence, reverse=True)
    best = scored_candidates[0]
    best_conf = best.confidence

    if best_conf >= tau:
        action = MatchAction.LINK
        matched_id: Optional[uuid.UUID] = best.canonical_id
    elif best_conf >= review_floor:
        action = MatchAction.REVIEW
        matched_id = best.canonical_id
    else:
        action = MatchAction.CREATE_NEW
        matched_id = None

    return query_embedding, action, matched_id, best_conf, tau, scored_candidates


def create_app(
    database_url: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    """Create and configure the FastAPI Entity Resolution application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        engine: Optional[AsyncEngine] = None
        owns_engine = False
        if database_url:
            engine = create_engine_from_url(database_url)
            owns_engine = True
        else:
            engine = get_engine(app_settings.database_url)

        fastapi_app.state.settings = app_settings
        fastapi_app.state.engine = engine
        fastapi_app.state.session_factory = get_session_factory(engine)

        await init_db(engine)

        # Load ML artifacts once into app state and warm up embedding weights
        embedding_service = EmbeddingService(model_name=app_settings.embedding_model_name)
        _ = await asyncio.to_thread(lambda: embedding_service.model)
        predictor = await asyncio.to_thread(EnsemblePredictor, app_settings.model_dir, None, app_settings)

        fastapi_app.state.embedding_service = embedding_service
        fastapi_app.state.predictor = predictor
        fastapi_app.state.extractor = PairFeatureExtractor()
        fastapi_app.state.blocker = PgVectorBlocker(top_k=app_settings.top_k_blocking)

        try:
            yield
        finally:
            if owns_engine and engine is not None:
                await engine.dispose()
            elif not owns_engine:
                await dispose_engine()

    fastapi_app = FastAPI(
        title="Entity Resolution & Deduplication API",
        version="0.1.0",
        description="Real-time pgvector semantic blocking and LightGBM + CatBoost entity matching service.",
        lifespan=lifespan,
    )

    async def _request_session(request: Request):
        session_factory = getattr(request.app.state, "session_factory", None)
        if session_factory is not None:
            async with session_factory() as session:
                try:
                    yield session
                except Exception:
                    await session.rollback()
                    raise
        else:
            async for session in get_db_session():
                yield session

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health_check(
        request: Request,
        session: AsyncSession = Depends(_request_session),
    ) -> JSONResponse:
        """Verify PostgreSQL connectivity, pgvector extension, and loaded ML artifacts."""
        db_status = "connected"
        pgvector_enabled = False
        db_ok = False

        try:
            await session.execute(text("SELECT 1"))
            ext_res = await session.execute(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            )
            pgvector_enabled = bool(ext_res.scalar())
            db_ok = pgvector_enabled
            if not pgvector_enabled:
                db_status = "pgvector extension missing"
        except Exception as exc:
            db_status = f"error: {type(exc).__name__}"

        embedding_service: Optional[EmbeddingService] = getattr(
            request.app.state, "embedding_service", None
        )
        predictor: Optional[EnsemblePredictor] = getattr(request.app.state, "predictor", None)

        models_loaded = bool(
            embedding_service is not None
            and embedding_service._model is not None
            and predictor is not None
            and predictor.lgbm_booster is not None
            and predictor.catboost_model is not None
        )

        is_healthy = db_ok and models_loaded
        payload = HealthResponse(
            status="healthy" if is_healthy else "degraded",
            database=db_status,
            pgvector_enabled=pgvector_enabled,
            models_loaded=models_loaded,
            embedding_model=app_settings.embedding_model_name,
            threshold=float(predictor.threshold) if predictor and predictor.threshold is not None else None,
        )
        http_status = status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=http_status, content=payload.model_dump(mode="json"))

    @fastapi_app.post("/v1/match", response_model=MatchResponse)
    async def match_entity(
        payload: EntityPayload,
        request: Request,
        session: AsyncSession = Depends(_request_session),
    ) -> MatchResponse:
        """Score an incoming entity against pgvector canonical entities without mutating DB."""
        embedding_service: EmbeddingService = request.app.state.embedding_service
        predictor: EnsemblePredictor = request.app.state.predictor
        extractor: PairFeatureExtractor = request.app.state.extractor
        blocker: PgVectorBlocker = request.app.state.blocker

        _, action, matched_id, best_conf, tau, candidates = await _score_incoming_payload(
            payload=payload,
            session=session,
            embedding_service=embedding_service,
            blocker=blocker,
            extractor=extractor,
            predictor=predictor,
            settings=app_settings,
        )

        return MatchResponse(
            action=action,
            canonical_id=matched_id,
            confidence=best_conf,
            threshold=tau,
            candidates=candidates,
        )

    @fastapi_app.post("/v1/ingest", response_model=IngestResponse)
    async def ingest_entity(
        payload: IngestRequest,
        request: Request,
        session: AsyncSession = Depends(_request_session),
    ) -> IngestResponse:
        """Match an incoming record and atomically persist/update CanonicalEntity & EntityAlias."""
        embedding_service: EmbeddingService = request.app.state.embedding_service
        predictor: EnsemblePredictor = request.app.state.predictor
        extractor: PairFeatureExtractor = request.app.state.extractor
        blocker: PgVectorBlocker = request.app.state.blocker

        record_id = payload.record_id or f"REC-{uuid.uuid4().hex[:12]}"
        raw_payload = payload.model_dump(exclude_none=True)

        query_embedding, action, matched_id, best_conf, _, candidates = await _score_incoming_payload(
            payload=payload,
            session=session,
            embedding_service=embedding_service,
            blocker=blocker,
            extractor=extractor,
            predictor=predictor,
            settings=app_settings,
        )

        try:
            created_new = False
            canonical_entity: Optional[CanonicalEntity] = None

            if action == MatchAction.LINK and matched_id is not None:
                res = await session.execute(
                    select(CanonicalEntity)
                    .where(CanonicalEntity.id == matched_id)
                    .with_for_update()
                )
                canonical_entity = res.scalar_one_or_none()

            if canonical_entity is not None:
                new_name, merged_attrs, emb_dirty = _merge_golden_attributes(
                    canonical_entity.canonical_name,
                    canonical_entity.attributes,
                    payload,
                )
                canonical_entity.canonical_name = new_name
                canonical_entity.attributes = merged_attrs
                canonical_entity.updated_at = datetime.now(timezone.utc)

                if emb_dirty:
                    refreshed_text = EmbeddingService.format_entity_text(
                        name=new_name,
                        city=merged_attrs.get("city"),
                        domain=merged_attrs.get("domain"),
                    )
                    refreshed_emb = await asyncio.to_thread(
                        embedding_service.encode_texts, [refreshed_text]
                    )
                    canonical_entity.embedding = refreshed_emb[0].astype(np.float32).tolist()

                alias_confidence = best_conf
            else:
                created_new = True
                attrs = _extract_attributes(payload)
                attrs["record_count"] = 1
                if action == MatchAction.REVIEW and matched_id is not None:
                    attrs["needs_review"] = True
                    attrs["review_candidate_id"] = str(matched_id)
                    attrs["review_confidence"] = round(best_conf, 4)

                canonical_entity = CanonicalEntity(
                    id=uuid.uuid4(),
                    canonical_name=payload.name.strip(),
                    attributes=attrs,
                    embedding=query_embedding.tolist(),
                    updated_at=datetime.now(timezone.utc),
                )
                session.add(canonical_entity)
                await session.flush()
                alias_confidence = 1.0 if action == MatchAction.CREATE_NEW else best_conf

            existing_alias_res = await session.execute(
                select(EntityAlias).where(EntityAlias.record_id == record_id)
            )
            existing_alias = existing_alias_res.scalar_one_or_none()
            if existing_alias is not None:
                existing_alias.canonical_id = canonical_entity.id
                existing_alias.raw_payload = raw_payload
                existing_alias.confidence = alias_confidence
            else:
                session.add(
                    EntityAlias(
                        record_id=record_id,
                        canonical_id=canonical_entity.id,
                        raw_payload=raw_payload,
                        confidence=alias_confidence,
                    )
                )

            await session.commit()
            await session.refresh(canonical_entity)
        except Exception:
            await session.rollback()
            raise

        return IngestResponse(
            record_id=record_id,
            action=action,
            canonical_id=canonical_entity.id,
            canonical_name=canonical_entity.canonical_name,
            confidence=alias_confidence if not created_new else best_conf,
            created_new=created_new,
            attributes=dict(canonical_entity.attributes or {}),
            candidates=candidates,
        )

    return fastapi_app


app = create_app()

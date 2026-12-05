"""Async integration tests for the FastAPI Entity Resolution & pgvector service."""

from __future__ import annotations

import uuid
from typing import AsyncGenerator

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from src.api.main import create_app
from src.config import get_settings
from src.db.models import CanonicalEntity, EntityAlias


@pytest_asyncio.fixture
async def api_client() -> AsyncGenerator[tuple[httpx.AsyncClient, object], None]:
    """Spin up FastAPI app with full lifespan and yield an AsyncClient + session factory."""
    settings = get_settings()
    app = create_app(database_url=settings.database_url, settings=settings)

    async with app.router.lifespan_context(app):
        session_factory = app.state.session_factory

        # Clean tables before test run for deterministic matching
        async with session_factory() as session:
            await session.execute(delete(EntityAlias))
            await session.execute(delete(CanonicalEntity))
            await session.commit()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, session_factory

        # Clean tables after test run
        async with session_factory() as session:
            await session.execute(delete(EntityAlias))
            await session.execute(delete(CanonicalEntity))
            await session.commit()


@pytest.mark.asyncio
async def test_health_endpoint(api_client: tuple[httpx.AsyncClient, object]) -> None:
    """Verify /health confirms PostgreSQL, pgvector extension, and ML artifacts."""
    client, _ = api_client
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] == "connected"
    assert body["pgvector_enabled"] is True
    assert body["models_loaded"] is True
    assert body["threshold"] is not None


@pytest.mark.asyncio
async def test_ingest_match_and_duplicate_linking(
    api_client: tuple[httpx.AsyncClient, object],
) -> None:
    """Verify ingesting a clean entity, matching, and linking a dirty duplicate to its UUID."""
    client, session_factory = api_client

    # 1. Ingest initial canonical business entity (with missing phone to test survivorship enrichment)
    clean_payload = {
        "record_id": "SRC-TEST-001",
        "name": "Apex Quantum Technologies Incorporated",
        "address": "450 Mission Street, Suite 300",
        "city": "San Francisco",
        "country": "USA",
        "phone": None,
        "domain": "apexquantum.io",
        "category": "Software",
    }
    ingest_res_1 = await client.post("/v1/ingest", json=clean_payload)
    assert ingest_res_1.status_code == 200
    data_1 = ingest_res_1.json()
    assert data_1["record_id"] == "SRC-TEST-001"
    assert data_1["action"] == "CREATE_NEW"
    assert data_1["created_new"] is True
    canonical_uuid = uuid.UUID(data_1["canonical_id"])

    # 2. Query /v1/match with a dirty duplicate (abbreviated legal suffix + typo + reordered/dropped field)
    dirty_match_payload = {
        "name": "Apex Quantum Tech Inc.",
        "address": "450 Mission St",
        "city": "San Francisco",
        "country": "USA",
        "phone": "+1-415-889-4422",
        "domain": "https://www.apexquantum.io/about",
        "category": "Software",
    }
    match_res = await client.post("/v1/match", json=dirty_match_payload)
    assert match_res.status_code == 200
    match_data = match_res.json()
    assert match_data["action"] == "LINK"
    assert match_data["canonical_id"] == str(canonical_uuid)
    assert match_data["confidence"] >= match_data["threshold"]
    assert len(match_data["candidates"]) >= 1
    assert match_data["candidates"][0]["canonical_id"] == str(canonical_uuid)

    # 3. Ingest the dirty duplicate and verify it atomically links to existing canonical UUID
    dirty_ingest_payload = {
        "record_id": "SRC-TEST-002",
        **dirty_match_payload,
    }
    ingest_res_2 = await client.post("/v1/ingest", json=dirty_ingest_payload)
    assert ingest_res_2.status_code == 200
    data_2 = ingest_res_2.json()
    assert data_2["record_id"] == "SRC-TEST-002"
    assert data_2["action"] == "LINK"
    assert data_2["created_new"] is False
    assert data_2["canonical_id"] == str(canonical_uuid)
    assert data_2["confidence"] >= match_data["threshold"]
    # Survivorship enrichment: phone was previously missing, now populated on golden entity
    assert data_2["attributes"]["phone"] == "+1-415-889-4422"
    assert data_2["attributes"]["record_count"] == 2

    # 4. Query /v1/match with an unrelated company -> CREATE_NEW
    unrelated_payload = {
        "name": "Bluewater Maritime Shipping GmbH",
        "address": "Hafenstrasse 18",
        "city": "Hamburg",
        "country": "Germany",
        "phone": "+49-40-5550199",
        "domain": "bluewater-shipping.de",
        "category": "Logistics",
    }
    unrelated_match = await client.post("/v1/match", json=unrelated_payload)
    assert unrelated_match.status_code == 200
    unrelated_data = unrelated_match.json()
    assert unrelated_data["action"] == "CREATE_NEW"
    assert unrelated_data["canonical_id"] is None

    # 5. Verify PostgreSQL persistence state directly via SQLAlchemy
    async with session_factory() as session:
        entities = (await session.execute(select(CanonicalEntity))).scalars().all()
        aliases = (await session.execute(select(EntityAlias))).scalars().all()
        assert len(entities) == 1
        assert entities[0].id == canonical_uuid
        assert len(aliases) == 2
        assert {a.record_id for a in aliases} == {"SRC-TEST-001", "SRC-TEST-002"}
        assert all(a.canonical_id == canonical_uuid for a in aliases)

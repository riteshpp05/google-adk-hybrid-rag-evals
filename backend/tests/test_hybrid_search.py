from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pgvector import Vector

from app.services.hybrid_search import HybridSearchService


class _FakeCursor:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows
        self.executed_query: str | None = None
        self.executed_params: tuple | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query: str, params: tuple) -> None:
        self.executed_query = query
        self.executed_params = params

    async def fetchall(self) -> list[dict]:
        return self._rows


class _FakeConn:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    def cursor(self) -> _FakeCursor:
        return self._cursor


class _FakeDB:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    @asynccontextmanager
    async def connection(self):
        yield _FakeConn(self._cursor)


@pytest.mark.asyncio
async def test_hybrid_search_maps_rrf_chunks_and_citations(test_settings) -> None:
    doc_id = uuid4()
    chunk_id = uuid4()
    conv_id = uuid4()

    rows = [
        {
            "chunk_id": chunk_id,
            "document_id": doc_id,
            "filename": "architecture.pdf",
            "page_number": 3,
            "chunk_index": 4,
            "content": "A" * 300,
            "metadata": {"source": "architecture.pdf"},
            "vector_similarity": 0.91234,
            "vector_rank": 1,
            "fts_score": 0.45678,
            "fts_rank": 2,
            "rrf_score": (1.0 / 61) + (1.0 / 62),
        }
    ]
    cursor = _FakeCursor(rows)
    embeddings = MagicMock()
    embeddings.embed_query = AsyncMock(return_value=[0.05] * 1024)

    service = HybridSearchService(db=_FakeDB(cursor), embeddings=embeddings, settings=test_settings)
    chunks, citations, timings = await service.search(
        query_text="hybrid search RRF",
        conversation_id=conv_id,
        top_k=5,
    )

    assert cursor.executed_query is not None
    assert "hybrid_search_chunks" in cursor.executed_query
    assert cursor.executed_params == (
        "hybrid search RRF",
        Vector([0.05] * 1024),
        conv_id,
        5,
        test_settings.hybrid_search_rrf_k,
        test_settings.hybrid_search_candidate_limit,
    )
    assert len(chunks) == 1
    assert chunks[0].index == 1
    assert chunks[0].vector_rank == 1
    assert chunks[0].fts_rank == 2
    assert len(citations) == 1
    assert citations[0].excerpt.endswith("...")
    assert len(citations[0].excerpt) <= 260
    assert "embedding_ms" in timings and "retrieval_ms" in timings

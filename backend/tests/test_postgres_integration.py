import asyncio
import os
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.core.database import DatabasePool
from app.schemas.chat import EvalTracePayload
from app.services.hybrid_search import HybridSearchService
from app.services.persistence import PersistenceService

_RUN_PG = os.getenv("RUN_PG_TESTS") == "1"


async def _run_postgres_roundtrip() -> None:
    dsn = os.getenv(
        "TEST_DATABASE_URL",
        "postgresql://rag_user:change_me_in_production@127.0.0.1:5433/multimodal_rag",
    )
    settings = Settings(database_url=dsn, warmup_embeddings_on_startup=False)
    db = DatabasePool(dsn=dsn, min_size=1, max_size=4)
    await db.open()
    conv_id = None
    try:
        health = await db.healthcheck()
        assert health["connected"] is True
        assert health["pgvector"] is True

        persistence = PersistenceService(db=db)
        conv = await persistence.create_conversation(title="PG Integration Check")
        conv_id = conv.id

        vec = [0.01] * 1024
        doc_id = uuid4()
        async with db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (id, conversation_id, filename, content_type, file_size_bytes, sha256_hash, status)
                VALUES (%s, %s, 'pg_test.md', 'text/markdown', 120, %s, 'indexed')
                """,
                (doc_id, conv_id, f"hash_{doc_id.hex}"[:64]),
            )
            await cur.execute(
                """
                INSERT INTO document_chunks (document_id, chunk_index, page_number, content, token_count, embedding)
                VALUES (%s, 0, 1, 'Cairn hybrid RRF combines pgvector cosine similarity with tsvector keyword ranking.', 12, %s)
                """,
                (doc_id, vec),
            )

        class _StaticEmbed:
            async def embed_query(self, text: str) -> list[float]:
                del text
                return vec

        search = HybridSearchService(db=db, embeddings=_StaticEmbed(), settings=settings)  # type: ignore[arg-type]
        chunks, citations, timings = await search.search(
            query_text="hybrid RRF pgvector tsvector",
            conversation_id=conv_id,
            top_k=3,
        )
        assert any(c.document_id == doc_id for c in chunks)
        assert len(citations) >= 1
        assert timings["retrieval_ms"] >= 0.0

        msg_id = await persistence.insert_message(
            conversation_id=conv_id,
            role="assistant",
            content="Verified [1].",
            citations=citations[:1],
        )
        await persistence.insert_eval_trace(
            msg_id,
            EvalTracePayload(
                request_id=uuid4(),
                active_model="openai/gpt-oss-120b",
                routed_intent="rag_qa",
                ttft_ms=100.0,
                total_latency_ms=250.0,
            ),
        )
        detail = await persistence.get_conversation_detail(conv_id)
        assert len(detail.messages) == 1
        assert detail.messages[0].eval_trace is not None

        pruned = await persistence.prune_expired_traces(retention_days=90)
        assert pruned >= 0
    finally:
        if conv_id is not None:
            await PersistenceService(db=db).delete_conversation(conv_id)
        await db.close()


@pytest.mark.skipif(not _RUN_PG, reason="Set RUN_PG_TESTS=1 to run live PostgreSQL + pgvector tests.")
def test_postgres_hybrid_search_and_persistence_roundtrip() -> None:
    # Psycopg3 async requires SelectorEventLoop on Windows hosts
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(_run_postgres_roundtrip())

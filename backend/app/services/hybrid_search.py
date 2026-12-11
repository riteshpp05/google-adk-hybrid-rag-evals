import logging
import time
from uuid import UUID

from pgvector import Vector

from app.core.config import Settings
from app.core.database import DatabasePool
from app.schemas.chat import CitationItem, RetrievedChunkTelemetry
from app.services.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class HybridSearchService:
    """Executes Reciprocal Rank Fusion (pgvector HNSW + PostgreSQL tsvector GIN)."""

    def __init__(
        self,
        db: DatabasePool,
        embeddings: EmbeddingService,
        settings: Settings,
    ) -> None:
        self._db = db
        self._embeddings = embeddings
        self._settings = settings

    async def search(
        self,
        *,
        query_text: str,
        conversation_id: UUID | None,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunkTelemetry], list[CitationItem], dict[str, float]]:
        """Embed query and retrieve fused chunks via PostgreSQL hybrid_search_chunks()."""
        effective_top_k = top_k or self._settings.hybrid_search_top_k

        embed_start = time.perf_counter()
        query_embedding = await self._embeddings.embed_query(query_text)
        embed_ms = round((time.perf_counter() - embed_start) * 1000.0, 2)

        db_start = time.perf_counter()
        sql = """
                    SELECT
                        chunk_id,
                        document_id,
                        filename,
                        page_number,
                        chunk_index,
                        content,
                        metadata,
                        vector_similarity,
                        vector_rank,
                        fts_score,
                        fts_rank,
                        rrf_score
                    FROM hybrid_search_chunks(
                        %s::text,
                        %s::vector,
                        %s::uuid,
                        %s::int,
                        %s::int,
                        %s::int
                    )
                    """
        params = (
            query_text,
            Vector(query_embedding),
            conversation_id,
            effective_top_k,
            self._settings.hybrid_search_rrf_k,
            self._settings.hybrid_search_candidate_limit,
        )
        async with self._db.connection() as conn:
            if hasattr(conn, "transaction"):
                async with conn.transaction(), conn.cursor() as cur:
                    # Ensure filtered HNSW scans keep pulling neighbors when scoped by conversation
                    await cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
                    await cur.execute(sql, params)
                    rows = await cur.fetchall()
            else:
                async with conn.cursor() as cur:
                    await cur.execute(sql, params)
                    rows = await cur.fetchall()
        retrieval_ms = round((time.perf_counter() - db_start) * 1000.0, 2)

        chunks: list[RetrievedChunkTelemetry] = []
        citations: list[CitationItem] = []

        for idx, row in enumerate(rows, start=1):
            vector_sim = (
                round(float(row["vector_similarity"]), 4)
                if row["vector_similarity"] is not None
                else None
            )
            fts_score = round(float(row["fts_score"]), 4) if row["fts_score"] is not None else None
            rrf_score = round(float(row["rrf_score"]), 6)

            chunks.append(
                RetrievedChunkTelemetry(
                    index=idx,
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    filename=row["filename"],
                    page_number=row["page_number"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    vector_similarity=vector_sim,
                    vector_rank=int(row["vector_rank"]) if row["vector_rank"] is not None else None,
                    fts_score=fts_score,
                    fts_rank=int(row["fts_rank"]) if row["fts_rank"] is not None else None,
                    rrf_score=rrf_score,
                )
            )
            excerpt = row["content"].strip()
            if len(excerpt) > 260:
                excerpt = excerpt[:257].rstrip() + "..."
            citations.append(
                CitationItem(
                    index=idx,
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    filename=row["filename"],
                    page_number=row["page_number"],
                    chunk_index=row["chunk_index"],
                    excerpt=excerpt,
                    rrf_score=rrf_score,
                    vector_similarity=vector_sim,
                    fts_score=fts_score,
                )
            )

        return chunks, citations, {"embedding_ms": embed_ms, "retrieval_ms": retrieval_ms}

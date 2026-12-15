import json
from typing import Any
from uuid import UUID

from app.core.database import DatabasePool
from app.core.exceptions import NotFoundError
from app.schemas.chat import (
    CitationItem,
    ConversationDetail,
    ConversationSummary,
    EvalTracePayload,
    MessageOut,
)
from app.schemas.document import DocumentOut


class PersistenceService:
    """Async repository for conversations, messages, documents, and eval traces."""

    def __init__(self, db: DatabasePool) -> None:
        self._db = db

    async def ensure_schema(self) -> None:
        """Apply idempotent additive migrations on pre-existing database volumes."""
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                ALTER TABLE message_eval_traces
                ADD COLUMN IF NOT EXISTS search_tool_queries JSONB NOT NULL DEFAULT '[]'::jsonb
                """
            )
            await conn.commit()

    async def create_conversation(self, title: str = "New Conversation") -> ConversationSummary:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    INSERT INTO conversations (title)
                    VALUES (%s)
                    RETURNING id, title, created_at, updated_at
                    """,
                (title[:200],),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return ConversationSummary(**row, message_count=0)

    async def ensure_conversation(self, conversation_id: UUID | None, title_hint: str) -> UUID:
        if conversation_id is not None:
            async with self._db.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM conversations WHERE id = %s",
                    (conversation_id,),
                )
                row = await cur.fetchone()
            if not row:
                raise NotFoundError(f"Conversation {conversation_id} was not found.")
            return conversation_id

        clean_title = " ".join(title_hint.split())[:64] or "New Conversation"
        created = await self.create_conversation(title=clean_title)
        return created.id

    async def list_conversations(
        self, limit: int = 50, offset: int = 0
    ) -> list[ConversationSummary]:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT
                        c.id,
                        c.title,
                        c.created_at,
                        c.updated_at,
                        COUNT(m.id)::INT AS message_count
                    FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    GROUP BY c.id
                    ORDER BY c.updated_at DESC
                    LIMIT %s OFFSET %s
                    """,
                (limit, offset),
            )
            rows = await cur.fetchall()
        return [ConversationSummary(**row) for row in rows]

    async def get_conversation_detail(self, conversation_id: UUID) -> ConversationDetail:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = %s",
                (conversation_id,),
            )
            conv_row = await cur.fetchone()
            if not conv_row:
                raise NotFoundError(f"Conversation {conversation_id} was not found.")

            await cur.execute(
                """
                    SELECT
                        m.id,
                        m.conversation_id,
                        m.role,
                        m.content,
                        m.attachments,
                        m.citations,
                        m.created_at,
                        t.request_id,
                        t.active_model,
                        t.router_model,
                        t.routed_intent,
                        t.rewritten_query,
                        t.guardrail_score,
                        t.guardrail_flagged,
                        t.ttft_ms,
                        t.total_latency_ms,
                        t.stage_timings_ms,
                        t.retrieved_chunks,
                        t.search_tool_queries,
                        t.faithfulness_score,
                        t.faithfulness_reason,
                        t.token_usage
                    FROM messages m
                    LEFT JOIN message_eval_traces t ON t.message_id = m.id
                    WHERE m.conversation_id = %s
                    ORDER BY m.created_at ASC
                    """,
                (conversation_id,),
            )
            msg_rows = await cur.fetchall()

        messages: list[MessageOut] = []
        for row in msg_rows:
            eval_trace: EvalTracePayload | None = None
            if row["request_id"] is not None:
                eval_trace = EvalTracePayload(
                    request_id=row["request_id"],
                    active_model=row["active_model"],
                    router_model=row["router_model"],
                    routed_intent=row["routed_intent"],
                    rewritten_query=row["rewritten_query"],
                    guardrail_score=row["guardrail_score"],
                    guardrail_flagged=bool(row["guardrail_flagged"]),
                    ttft_ms=row["ttft_ms"],
                    total_latency_ms=row["total_latency_ms"],
                    stage_timings_ms=row["stage_timings_ms"] or {},
                    retrieved_chunks=row["retrieved_chunks"] or [],
                    search_tool_queries=row["search_tool_queries"] or [],
                    faithfulness_score=row["faithfulness_score"],
                    faithfulness_reason=row["faithfulness_reason"],
                    token_usage=row["token_usage"] or {},
                )

            citations = [CitationItem(**c) for c in (row["citations"] or [])]
            messages.append(
                MessageOut(
                    id=row["id"],
                    conversation_id=row["conversation_id"],
                    role=row["role"],
                    content=row["content"],
                    attachments=row["attachments"] or [],
                    citations=citations,
                    eval_trace=eval_trace,
                    created_at=row["created_at"],
                )
            )

        return ConversationDetail(**conv_row, messages=messages)

    async def delete_conversation(self, conversation_id: UUID) -> None:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM conversations WHERE id = %s RETURNING id",
                (conversation_id,),
            )
            deleted = await cur.fetchone()
            await conn.commit()
        if not deleted:
            raise NotFoundError(f"Conversation {conversation_id} was not found.")

    async def get_recent_history(
        self, conversation_id: UUID, limit: int = 8
    ) -> list[dict[str, str]]:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = %s AND role IN ('user', 'assistant')
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                (conversation_id, limit),
            )
            rows = await cur.fetchall()
        rows.reverse()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    async def insert_message(
        self,
        *,
        conversation_id: UUID,
        role: str,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        citations: list[CitationItem] | None = None,
    ) -> UUID:
        citations_json = [c.model_dump(mode="json") for c in (citations or [])]
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    INSERT INTO messages (conversation_id, role, content, attachments, citations)
                    VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                    RETURNING id
                    """,
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(attachments or [], default=str),
                    json.dumps(citations_json, default=str),
                ),
            )
            row = await cur.fetchone()
            await conn.commit()
        assert row is not None
        return row["id"]

    async def insert_eval_trace(self, message_id: UUID, trace: EvalTracePayload) -> None:
        chunks_json = [c.model_dump(mode="json") for c in trace.retrieved_chunks]
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    INSERT INTO message_eval_traces (
                        message_id, request_id, active_model, router_model,
                        routed_intent, rewritten_query, guardrail_score, guardrail_flagged,
                        ttft_ms, total_latency_ms, stage_timings_ms, retrieved_chunks,
                        search_tool_queries, faithfulness_score, faithfulness_reason, token_usage
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s::jsonb, %s::jsonb,
                        %s::jsonb, %s, %s, %s::jsonb
                    )
                    """,
                (
                    message_id,
                    trace.request_id,
                    trace.active_model,
                    trace.router_model,
                    trace.routed_intent,
                    trace.rewritten_query,
                    trace.guardrail_score,
                    trace.guardrail_flagged,
                    trace.ttft_ms,
                    trace.total_latency_ms,
                    json.dumps(trace.stage_timings_ms),
                    json.dumps(chunks_json, default=str),
                    json.dumps(trace.search_tool_queries),
                    trace.faithfulness_score,
                    trace.faithfulness_reason,
                    json.dumps(trace.token_usage),
                ),
            )
            await conn.commit()

    async def has_accessible_documents(self, conversation_id: UUID | None) -> bool:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                    SELECT EXISTS (
                        SELECT 1 FROM documents
                        WHERE status = 'indexed'
                          AND (conversation_id IS NULL OR conversation_id = %s)
                    ) AS has_docs
                    """,
                (conversation_id,),
            )
            row = await cur.fetchone()
        return bool(row["has_docs"]) if row else False

    async def list_documents(
        self,
        conversation_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentOut]:
        async with self._db.connection() as conn, conn.cursor() as cur:
            if conversation_id is None:
                await cur.execute(
                    """
                        SELECT d.*, COUNT(c.id)::INT AS chunk_count
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.document_id = d.id
                        WHERE d.conversation_id IS NULL
                        GROUP BY d.id
                        ORDER BY d.created_at DESC
                        LIMIT %s OFFSET %s
                        """,
                    (limit, offset),
                )
            else:
                await cur.execute(
                    """
                        SELECT d.*, COUNT(c.id)::INT AS chunk_count
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.document_id = d.id
                        WHERE d.conversation_id IS NULL OR d.conversation_id = %s
                        GROUP BY d.id
                        ORDER BY d.created_at DESC
                        LIMIT %s OFFSET %s
                        """,
                    (conversation_id, limit, offset),
                )
            rows = await cur.fetchall()
        return [DocumentOut(**row) for row in rows]

    async def prune_expired_traces(self, retention_days: int = 90) -> int:
        """Delete eval traces older than retention_days in accordance with SEC-2026-09."""
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM message_eval_traces WHERE created_at < NOW() - make_interval(days => %s)",
                (retention_days,),
            )
            deleted = max(0, cur.rowcount or 0)
            await conn.commit()
        return deleted

    async def delete_document(self, document_id: UUID) -> None:
        async with self._db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM documents WHERE id = %s RETURNING id",
                (document_id,),
            )
            deleted = await cur.fetchone()
            await conn.commit()
        if not deleted:
            raise NotFoundError(f"Document {document_id} was not found.")

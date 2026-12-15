import logging
import time
from typing import Any
from uuid import UUID

from google.adk.tools import FunctionTool, ToolContext

from app.adk.state import (
    STATE_CHUNKS,
    STATE_CITATIONS,
    STATE_CONVERSATION_ID,
    STATE_HAS_DOCUMENTS,
    STATE_REWRITTEN_QUERY,
    STATE_SEARCH_TOOL_CALLS,
    STATE_SEARCH_TOOL_QUERIES,
    STATE_TIMINGS,
    extract_chunks,
    extract_citations,
)
from app.services.hybrid_search import HybridSearchService

logger = logging.getLogger(__name__)

MAX_AGENTIC_SEARCH_CALLS = 1


def build_search_knowledge_base_tool(
    search: HybridSearchService,
    *,
    max_calls: int = MAX_AGENTIC_SEARCH_CALLS,
) -> FunctionTool:
    """Create the ADK FunctionTool for agentic second-hop pgvector + tsvector RRF search."""

    async def search_knowledge_base(
        query: str,
        top_k: int = 3,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Search indexed project and conversation documents using hybrid vector + keyword RRF.

        Use this tool when the initial retrieved excerpts do not contain enough detail
        to answer the question completely, or when you need a narrower follow-up query.

        Args:
            query: Concise keyword and semantic search phrase targeting the missing fact.
            top_k: Number of candidate chunks to retrieve (1 to 4, default 3).
        """
        if tool_context is None:
            return {"results": [], "error": "Missing ADK tool_context."}

        state = tool_context.state
        if not state.get(STATE_HAS_DOCUMENTS):
            return {
                "results": [],
                "note": "No indexed documents are available in this conversation.",
            }

        calls_made = int(state.get(STATE_SEARCH_TOOL_CALLS) or 0)
        if calls_made >= max_calls:
            return {
                "results": [],
                "note": (
                    f"Agentic search call limit ({max_calls}) reached for this turn. "
                    "Answer using the numbered sources already in context."
                ),
            }

        clean_query = query.strip()
        if not clean_query:
            return {"results": [], "error": "query must not be empty."}

        effective_top_k = max(1, min(int(top_k or 3), 4))
        conv_raw = state.get(STATE_CONVERSATION_ID)
        conversation_id = UUID(str(conv_raw)) if conv_raw else None

        started = time.perf_counter()
        new_chunks, new_citations, timings = await search.search(
            query_text=clean_query,
            conversation_id=conversation_id,
            top_k=effective_top_k,
        )
        call_ms = round((time.perf_counter() - started) * 1000.0, 2)

        merged_chunks = extract_chunks(state)
        merged_citations = extract_citations(state)
        existing_by_id = {str(c.chunk_id): c for c in merged_chunks}

        citation_by_chunk = {str(c.chunk_id): c for c in new_citations}
        returned_results: list[dict[str, Any]] = []
        added_count = 0

        for chunk in new_chunks:
            chunk_key = str(chunk.chunk_id)
            if chunk_key in existing_by_id:
                existing = existing_by_id[chunk_key]
                returned_results.append(
                    {
                        "citation_index": existing.index,
                        "filename": existing.filename,
                        "page_number": existing.page_number,
                        "rrf_score": existing.rrf_score,
                        "already_in_context": True,
                        "note": f"Already provided in retrieved context as [{existing.index}].",
                    }
                )
                continue

            next_index = len(merged_chunks) + 1
            indexed_chunk = chunk.model_copy(update={"index": next_index})
            merged_chunks.append(indexed_chunk)
            existing_by_id[chunk_key] = indexed_chunk

            matched_cit = citation_by_chunk.get(chunk_key)
            if matched_cit is not None:
                merged_citations.append(matched_cit.model_copy(update={"index": next_index}))

            added_count += 1
            returned_results.append(
                {
                    "citation_index": next_index,
                    "filename": indexed_chunk.filename,
                    "page_number": indexed_chunk.page_number,
                    "rrf_score": indexed_chunk.rrf_score,
                    "already_in_context": False,
                    "content": indexed_chunk.content,
                }
            )

        updated_timings = dict(state.get(STATE_TIMINGS) or {})
        updated_timings["embedding_ms"] = round(
            float(updated_timings.get("embedding_ms") or 0.0)
            + float(timings.get("embedding_ms") or 0.0),
            2,
        )
        updated_timings["retrieval_ms"] = round(
            float(updated_timings.get("retrieval_ms") or 0.0)
            + float(timings.get("retrieval_ms") or 0.0),
            2,
        )
        updated_timings["agentic_search_ms"] = round(
            float(updated_timings.get("agentic_search_ms") or 0.0) + call_ms,
            2,
        )

        queries = list(state.get(STATE_SEARCH_TOOL_QUERIES) or [])
        queries.append(clean_query)

        state[STATE_CHUNKS] = [c.model_dump(mode="json") for c in merged_chunks]
        state[STATE_CITATIONS] = [c.model_dump(mode="json") for c in merged_citations]
        state[STATE_TIMINGS] = updated_timings
        state[STATE_SEARCH_TOOL_CALLS] = calls_made + 1
        state[STATE_SEARCH_TOOL_QUERIES] = queries
        if not state.get(STATE_REWRITTEN_QUERY):
            state[STATE_REWRITTEN_QUERY] = clean_query

        logger.info(
            "ADK FunctionTool search_knowledge_base query=%r total_hits=%d new_chunks=%d ms=%.1f",
            clean_query,
            len(new_chunks),
            added_count,
            call_ms,
        )
        return {
            "query": clean_query,
            "new_chunks_added": added_count,
            "total_context_chunks": len(merged_chunks),
            "results": returned_results,
        }

    return FunctionTool(search_knowledge_base)

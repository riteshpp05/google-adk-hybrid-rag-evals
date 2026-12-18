import time
from typing import Any
from uuid import UUID, uuid4

from app.schemas.chat import (
    CitationItem,
    EvalTracePayload,
    ImageAttachmentIn,
    RetrievedChunkTelemetry,
)

# Canonical ADK session.state keys shared across pipeline sub-agents
STATE_REQUEST_ID = "request_id"
STATE_CONVERSATION_ID = "conversation_id"
STATE_USER_MESSAGE = "user_message"
STATE_HISTORY = "history"
STATE_IMAGES = "images"
STATE_HAS_DOCUMENTS = "has_documents"
STATE_TOP_K = "top_k"
STATE_STARTED_AT = "started_at_perf"

STATE_GUARDRAIL_SCORE = "guardrail_score"
STATE_GUARDRAIL_FLAGGED = "guardrail_flagged"
STATE_TEXT_GUARDRAIL_SCORE = "text_guardrail_score"
STATE_TEXT_GUARDRAIL_FLAGGED = "text_guardrail_flagged"
STATE_GUARDRAIL_LATENCY_MS = "guardrail_latency_ms"
STATE_VISION_GUARDRAIL_SCORE = "vision_guardrail_score"
STATE_VISION_GUARDRAIL_FLAGGED = "vision_guardrail_flagged"
STATE_VISION_LATENCY_MS = "vision_latency_ms"
STATE_TURN_TERMINATED = "turn_terminated"
STATE_VISUAL_CONTEXT = "visual_context"

STATE_ROUTER_MODEL = "router_model"
STATE_LLM_PROVIDER = "llm_provider"
STATE_ROUTED_INTENT = "routed_intent"
STATE_REWRITTEN_QUERY = "rewritten_query"
STATE_ROUTE_COMPLEXITY = "route_complexity"
STATE_ACTIVE_MODEL = "active_model"

STATE_CHUNKS = "retrieved_chunks"
STATE_CITATIONS = "citations"
STATE_PASS1_CHUNK_COUNT = "pass1_chunk_count"
STATE_SEARCH_TOOL_CALLS = "search_tool_calls"
STATE_SEARCH_TOOL_QUERIES = "search_tool_queries"

STATE_ASSISTANT_RESPONSE = "assistant_response"
STATE_TTFT_MS = "ttft_ms"
STATE_TOKEN_USAGE = "token_usage"

STATE_FAITHFULNESS_SCORE = "faithfulness_score"
STATE_FAITHFULNESS_REASON = "faithfulness_reason"
STATE_TIMINGS = "stage_timings_ms"
STATE_TOTAL_LATENCY_MS = "total_latency_ms"


def build_initial_session_state(
    *,
    conversation_id: UUID,
    user_message: str,
    history: list[dict[str, str]],
    images: list[ImageAttachmentIn],
    has_documents: bool,
    top_k: int | None = None,
    llm_provider: str = "groq",
    request_id: UUID | None = None,
) -> dict[str, Any]:
    """Build JSON-serializable initial session.state for a single ADK turn."""
    return {
        STATE_REQUEST_ID: str(request_id or uuid4()),
        STATE_CONVERSATION_ID: str(conversation_id),
        STATE_USER_MESSAGE: user_message,
        STATE_HISTORY: history,
        STATE_IMAGES: [img.model_dump(mode="json") for img in images],
        STATE_HAS_DOCUMENTS: has_documents,
        STATE_TOP_K: top_k,
        STATE_LLM_PROVIDER: llm_provider,
        STATE_ROUTE_COMPLEXITY: "frontier",
        STATE_STARTED_AT: time.perf_counter(),
        STATE_CHUNKS: [],
        STATE_CITATIONS: [],
        STATE_PASS1_CHUNK_COUNT: 0,
        STATE_SEARCH_TOOL_CALLS: 0,
        STATE_SEARCH_TOOL_QUERIES: [],
        STATE_TIMINGS: {},
        STATE_TOKEN_USAGE: {},
        STATE_GUARDRAIL_FLAGGED: False,
        STATE_TEXT_GUARDRAIL_FLAGGED: False,
        STATE_VISION_GUARDRAIL_FLAGGED: False,
        STATE_TURN_TERMINATED: False,
    }


def extract_citations(state: Any) -> list[CitationItem]:
    raw_items = state.get(STATE_CITATIONS) or []
    return [c if isinstance(c, CitationItem) else CitationItem(**c) for c in raw_items]


def extract_chunks(state: Any) -> list[RetrievedChunkTelemetry]:
    raw_items = state.get(STATE_CHUNKS) or []
    return [
        c if isinstance(c, RetrievedChunkTelemetry) else RetrievedChunkTelemetry(**c)
        for c in raw_items
    ]


def to_eval_trace_payload(state: Any) -> EvalTracePayload:
    """Convert final ADK session.state into an EvalTracePayload for persistence and SSE done."""
    return EvalTracePayload(
        request_id=UUID(str(state[STATE_REQUEST_ID])),
        active_model=str(state.get(STATE_ACTIVE_MODEL) or ""),
        router_model=state.get(STATE_ROUTER_MODEL),
        routed_intent=str(state.get(STATE_ROUTED_INTENT) or "direct_chat"),
        rewritten_query=state.get(STATE_REWRITTEN_QUERY),
        guardrail_score=state.get(STATE_GUARDRAIL_SCORE),
        guardrail_flagged=bool(state.get(STATE_GUARDRAIL_FLAGGED, False)),
        ttft_ms=state.get(STATE_TTFT_MS),
        total_latency_ms=state.get(STATE_TOTAL_LATENCY_MS),
        stage_timings_ms=dict(state.get(STATE_TIMINGS) or {}),
        retrieved_chunks=extract_chunks(state),
        search_tool_queries=list(state.get(STATE_SEARCH_TOOL_QUERIES) or []),
        faithfulness_score=state.get(STATE_FAITHFULNESS_SCORE),
        faithfulness_reason=state.get(STATE_FAITHFULNESS_REASON),
        token_usage=dict(state.get(STATE_TOKEN_USAGE) or {}),
    )

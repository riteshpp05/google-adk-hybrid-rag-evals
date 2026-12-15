import json
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ImageAttachmentIn(BaseModel):
    """Base64-encoded image passed inline with a multimodal chat turn."""

    filename: str = Field(min_length=1, max_length=255)
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    data_base64: str = Field(min_length=1)

    @field_validator("data_base64")
    @classmethod
    def strip_data_uri_prefix(cls, value: str) -> str:
        if value.startswith("data:") and "," in value:
            return value.split(",", 1)[1]
        return value


class AttachmentSummary(BaseModel):
    """Stored attachment metadata attached to a user message."""

    kind: Literal["image", "pdf", "text", "audio"]
    filename: str
    mime_type: str
    document_id: UUID | None = None
    page_count: int | None = None
    preview_data_url: str | None = None
    transcript: str | None = None


class ChatStreamRequest(BaseModel):
    """Payload accepted by POST /api/v1/chat/stream."""

    conversation_id: UUID | None = None
    message: str = Field(min_length=1, max_length=32000)
    images: list[ImageAttachmentIn] = Field(default_factory=list, max_length=4)
    attachments: list[AttachmentSummary] = Field(default_factory=list, max_length=10)
    top_k: int | None = Field(default=None, ge=1, le=20)
    llm_provider: Literal["groq", "gemini"] | None = None

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class CitationItem(BaseModel):
    """Clickable inline citation mapping [index] -> source chunk."""

    index: int = Field(ge=1)
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int | None = None
    chunk_index: int
    excerpt: str
    rrf_score: float
    vector_similarity: float | None = None
    fts_score: float | None = None


class RetrievedChunkTelemetry(BaseModel):
    """Detailed hybrid retrieval chunk record surfaced in the Eval Inspector drawer."""

    index: int = Field(ge=1)
    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int | None = None
    chunk_index: int
    content: str
    vector_similarity: float | None = None
    vector_rank: int | None = None
    fts_score: float | None = None
    fts_rank: int | None = None
    rrf_score: float


class EvalTracePayload(BaseModel):
    """Per-turn architecture & evaluation telemetry rendered in the Inspector drawer."""

    request_id: UUID
    active_model: str
    router_model: str | None = None
    routed_intent: str
    rewritten_query: str | None = None
    guardrail_score: float | None = Field(default=None, ge=0.0, le=1.0)
    guardrail_flagged: bool = False
    ttft_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieved_chunks: list[RetrievedChunkTelemetry] = Field(default_factory=list)
    search_tool_queries: list[str] = Field(default_factory=list)
    faithfulness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness_reason: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)


class MessageOut(BaseModel):
    """Persisted message returned inside conversation history."""

    id: UUID
    conversation_id: UUID
    role: Literal["user", "assistant", "system"]
    content: str
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    eval_trace: EvalTracePayload | None = None
    created_at: datetime


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=200)


class ConversationSummary(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetail(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut] = Field(default_factory=list)


class SSEEvent(BaseModel):
    """Typed Server-Sent Event wrapper for streaming Google ADK pipeline milestones."""

    event: Literal[
        "status",
        "guardrail",
        "routing",
        "retrieval",
        "token",
        "citations",
        "eval",
        "done",
        "error",
    ]
    data: dict[str, Any]

    def to_sse_frame(self) -> str:
        payload = json.dumps(self.data, default=str)
        return f"event: {self.event}\ndata: {payload}\n\n"

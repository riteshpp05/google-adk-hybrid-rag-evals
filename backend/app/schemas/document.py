from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    """Indexed document metadata."""

    id: UUID
    conversation_id: UUID | None = None
    filename: str
    content_type: str
    file_size_bytes: int
    page_count: int | None = None
    chunk_count: int = 0
    status: Literal["processing", "indexed", "failed"]
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class DocumentIngestResponse(BaseModel):
    """Response returned after document parsing, chunking, and BGE-M3 indexing."""

    document: DocumentOut
    deduplicated: bool = False
    chunks_created: int = Field(ge=0)
    ingestion_latency_ms: float = Field(ge=0.0)


class DocumentListResponse(BaseModel):
    documents: list[DocumentOut] = Field(default_factory=list)

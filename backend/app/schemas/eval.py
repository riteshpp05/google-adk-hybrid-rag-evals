from typing import Literal

from pydantic import BaseModel, Field


class FaithfulnessResult(BaseModel):
    """Structured live faithfulness verdict produced by the lightweight Groq judge."""

    score: float = Field(ge=0.0, le=1.0)
    reason: str
    supported_claims: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)


class AudioTranscriptionResponse(BaseModel):
    """Response returned by POST /api/v1/audio/transcribe."""

    text: str
    model: str
    duration_ms: float = Field(ge=0.0)


class HealthStatusResponse(BaseModel):
    """Response returned by GET /api/v1/health."""

    status: Literal["ok", "degraded"]
    database_connected: bool
    pgvector_enabled: bool
    embedding_model: str
    embedding_ready: bool
    models: dict[str, str]
    providers: dict[str, bool] = {}
    default_provider: str = "groq"

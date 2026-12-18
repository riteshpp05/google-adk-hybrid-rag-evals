from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    backend_host: str = "0.0.0.0"
    backend_port: int = Field(default=8000, ge=1, le=65535)
    api_bearer_token: str = Field(default="", repr=False)
    rate_limit_rpm: int = Field(default=60, ge=0, le=10000)
    trace_retention_days: int = Field(default=90, ge=1, le=3650)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:3000",
            "http://localhost:8080",
        ]
    )

    # Groq API & Model Routing
    groq_api_key: str = Field(default="", repr=False)
    groq_primary_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_router_model: str = "openai/gpt-oss-20b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_guardrail_model: str = "meta-llama/llama-prompt-guard-2-86m"
    groq_timeout_seconds: float = Field(default=60.0, gt=0.0)
    groq_max_retries: int = Field(default=3, ge=0, le=10)
    prompt_guard_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Google Gemini API & Multi-Provider Routing
    gemini_api_key: str = Field(default="", repr=False)
    gemini_primary_model: str = "gemini-3.5-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_vision_model: str = "gemini-3.5-flash"
    gemini_decisions_model: str = "gemini-decision-2"
    gemini_timeout_seconds: float = Field(default=60.0, gt=0.0)
    default_llm_provider: str = Field(default="groq", pattern="^(groq|gemini)$")
    enable_decisions_classifier: bool = True
    enable_cost_cascade: bool = True

    # Local Embeddings (FastEmbed)
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, ge=1)
    fastembed_cache_path: str = "/app/.cache/fastembed"
    warmup_embeddings_on_startup: bool = True

    # PostgreSQL + pgvector
    database_url: str = "postgresql://rag_user:change_me_in_production@postgres:5432/multimodal_rag"
    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)

    # Ingestion & Hybrid Search
    chunk_size_chars: int = Field(default=1200, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    hybrid_search_top_k: int = Field(default=6, ge=1, le=25)
    hybrid_search_rrf_k: int = Field(default=60, ge=1, le=200)
    hybrid_search_candidate_limit: int = Field(default=30, ge=5, le=200)
    max_upload_size_mb: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def validate_relationships(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_size_chars")
        if self.db_pool_max_size < self.db_pool_min_size:
            raise ValueError("db_pool_max_size must be >= db_pool_min_size")
        if self.app_env == "production" and not self.api_bearer_token.strip():
            raise ValueError("api_bearer_token must be configured when app_env is 'production'")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @staticmethod
    def _is_configured_secret(value: str | None) -> bool:
        cleaned = (value or "").strip()
        if not cleaned or cleaned in {"your-api-key-here", "replace_with_your_gemini_api_key"}:
            return False
        return not cleaned.startswith("replace_with_")

    @property
    def has_groq_key(self) -> bool:
        return self._is_configured_secret(self.groq_api_key)

    @property
    def has_gemini_key(self) -> bool:
        return self._is_configured_secret(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()

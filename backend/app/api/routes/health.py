from fastapi import APIRouter, Depends

from app.api.dependencies import ServiceContainer, get_container
from app.schemas.eval import HealthStatusResponse

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthStatusResponse)
async def health_check(
    container: ServiceContainer = Depends(get_container),
) -> HealthStatusResponse:
    """Check PostgreSQL, pgvector extension, and local FastEmbed readiness."""
    db_ok = False
    pgvector_ok = False
    try:
        status = await container.db.healthcheck()
        db_ok = status["connected"]
        pgvector_ok = status["pgvector"]
    except Exception:
        db_ok = False
        pgvector_ok = False

    embedding_ready = container.embeddings.is_ready
    overall = "ok" if (db_ok and pgvector_ok) else "degraded"
    settings = container.settings

    return HealthStatusResponse(
        status=overall,
        database_connected=db_ok,
        pgvector_enabled=pgvector_ok,
        embedding_model=settings.embedding_model,
        embedding_ready=embedding_ready,
        models={
            "primary": settings.groq_primary_model,
            "fast": settings.groq_fast_model,
            "router": settings.groq_router_model,
            "vision": settings.groq_vision_model,
            "stt": settings.groq_stt_model,
            "guardrail": settings.groq_guardrail_model,
            "gemini_primary": settings.gemini_primary_model,
            "gemini_fast": settings.gemini_fast_model,
            "gemini_vision": settings.gemini_vision_model,
            "gemini_decisions": settings.gemini_decisions_model,
        },
        providers={
            "groq": bool(settings.groq_api_key.strip()),
            "gemini": bool(settings.gemini_api_key.strip()),
        },
        default_provider=settings.default_llm_provider,
    )

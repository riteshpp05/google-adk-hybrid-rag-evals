import hmac
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.adk.agents import build_adk_orchestrator
from app.adk.runner import AdkChatRuntime
from app.api.dependencies import ServiceContainer
from app.api.routes import audio, chat, documents, health
from app.core.config import Settings, get_settings
from app.core.database import DatabasePool
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, request_id_ctx
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiService
from app.services.groq_client import GroqService
from app.services.hybrid_search import HybridSearchService
from app.services.ingestion import IngestionService
from app.services.live_eval import LiveEvalService
from app.services.persistence import PersistenceService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    db = DatabasePool(
        dsn=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    )
    await db.open()

    embeddings = EmbeddingService(settings)
    if settings.warmup_embeddings_on_startup:
        try:
            await embeddings.warmup()
        except Exception as exc:
            logger.warning("Embedding warmup deferred (will load on first request): %s", exc)

    # Pre-import litellm off the event loop so the first ADK turn avoids cold-import latency
    try:
        import asyncio
        await asyncio.to_thread(__import__, "litellm")
    except Exception as exc:
        logger.warning("LiteLLM pre-import skipped: %s", exc)

    groq = GroqService(settings)
    gemini = GeminiService(settings)
    search = HybridSearchService(db=db, embeddings=embeddings, settings=settings)
    ingestion = IngestionService(
        db=db, embeddings=embeddings, groq=groq, gemini=gemini, settings=settings
    )
    persistence = PersistenceService(db=db)
    await persistence.ensure_schema()
    live_eval = LiveEvalService(groq=groq, settings=settings, gemini=gemini)

    try:
        pruned = await persistence.prune_expired_traces(settings.trace_retention_days)
        if pruned:
            logger.info("Pruned %d expired eval traces", pruned)
    except Exception as exc:
        logger.warning("Trace retention cleanup skipped at startup: %s", exc)

    if settings.app_env != "development" and not settings.api_bearer_token.strip():
        logger.warning("API_BEARER_TOKEN is empty outside development mode")

    orchestrator = build_adk_orchestrator(
        groq=groq,
        gemini=gemini,
        search=search,
        live_eval=live_eval,
        settings=settings,
    )
    adk_runtime = AdkChatRuntime(orchestrator)

    app.state.container = ServiceContainer(
        settings=settings,
        db=db,
        embeddings=embeddings,
        groq=groq,
        gemini=gemini,
        search=search,
        ingestion=ingestion,
        persistence=persistence,
        live_eval=live_eval,
        adk_runtime=adk_runtime,
    )

    try:
        yield
    finally:
        await db.close()


def register_http_middlewares(app: FastAPI, settings: Settings) -> None:
    """Attach CORS, request-ID correlation, bearer auth, and rate-limiting middleware."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    # shortcut: in-process rate limiter per worker; replace with Redis/gateway for multi-replica scale
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    rate_limited_paths = {
        "/api/v1/chat/stream",
        "/api/v1/documents/ingest",
        "/api/v1/audio/transcribe",
    }

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        token = request_id_ctx.set(req_id)
        try:
            expected_token = settings.api_bearer_token.strip()
            path = request.url.path
            if (
                expected_token
                and request.method != "OPTIONS"
                and path.startswith("/api/v1/")
                and path != "/api/v1/health"
            ):
                auth_header = request.headers.get("Authorization", "")
                provided = (
                    auth_header[7:].strip()
                    if auth_header.startswith("Bearer ")
                    else ""
                )
                if not hmac.compare_digest(provided, expected_token):
                    return JSONResponse(
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer", "X-Request-ID": req_id},
                        content={
                            "error": {
                                "code": "unauthorized",
                                "message": "Invalid or missing bearer token.",
                                "details": {},
                                "request_id": req_id,
                            }
                        },
                    )

            if (
                settings.rate_limit_rpm > 0
                and request.method == "POST"
                and path in rate_limited_paths
            ):
                client_ip = (
                    request.headers.get("X-Real-IP")
                    or (request.client.host if request.client else "unknown")
                )
                now = time.monotonic()
                if len(rate_buckets) > 4096:
                    stale = [ip for ip, dq in rate_buckets.items() if not dq or now - dq[-1] >= 60.0]
                    for ip in stale:
                        rate_buckets.pop(ip, None)
                bucket = rate_buckets[client_ip]
                while bucket and now - bucket[0] >= 60.0:
                    bucket.popleft()
                if len(bucket) >= settings.rate_limit_rpm:
                    return JSONResponse(
                        status_code=429,
                        headers={"Retry-After": "60", "X-Request-ID": req_id},
                        content={
                            "error": {
                                "code": "rate_limit_exceeded",
                                "message": "Rate limit exceeded. Retry in 60 seconds.",
                                "details": {},
                                "request_id": req_id,
                            }
                        },
                    )
                bucket.append(now)

            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Cairn API",
        version="0.3.0",
        description="Google ADK multi-agent workbench with Groq/Gemini routing, pgvector RRF hybrid search, and live claim verification.",
        lifespan=lifespan,
    )

    register_http_middlewares(app, settings)

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(audio.router)

    return app


app = create_app()

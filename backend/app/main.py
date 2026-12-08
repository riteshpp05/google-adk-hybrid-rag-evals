import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.adk.agents import build_adk_orchestrator
from app.adk.runner import AdkChatRuntime
from app.api.dependencies import ServiceContainer
from app.api.routes import audio, chat, documents, health
from app.core.config import get_settings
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
    ingestion = IngestionService(db=db, embeddings=embeddings, groq=groq, settings=settings)
    persistence = PersistenceService(db=db)
    live_eval = LiveEvalService(groq=groq, settings=settings, gemini=gemini)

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


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Multimodal RAG Chatbot API",
        version="0.2.0",
        description="Enterprise Multimodal AI Chatbot orchestrated with Google ADK, Groq inference, pgvector RRF hybrid search, and automated evals",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        token = request_id_ctx.set(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(token)

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(audio.router)

    return app


app = create_app()

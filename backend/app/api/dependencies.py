from dataclasses import dataclass

from fastapi import Request

from app.adk.runner import AdkChatRuntime
from app.core.config import Settings
from app.core.database import DatabasePool
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiService
from app.services.groq_client import GroqService
from app.services.hybrid_search import HybridSearchService
from app.services.ingestion import IngestionService
from app.services.live_eval import LiveEvalService
from app.services.persistence import PersistenceService


@dataclass(slots=True)
class ServiceContainer:
    """Holds application-scoped singletons initialized during FastAPI lifespan."""

    settings: Settings
    db: DatabasePool
    embeddings: EmbeddingService
    groq: GroqService
    search: HybridSearchService
    ingestion: IngestionService
    persistence: PersistenceService
    live_eval: LiveEvalService
    adk_runtime: AdkChatRuntime
    gemini: GeminiService | None = None


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container

"""Standard Google ADK CLI entrypoint (`adk web` / `adk run`) exposing Cairn's App & root_agent."""

from google.adk.apps import App

from app.adk.agents import build_adk_orchestrator
from app.adk.plugins import build_adk_plugins
from app.core.config import get_settings
from app.core.database import DatabasePool
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiService
from app.services.groq_client import GroqService
from app.services.hybrid_search import HybridSearchService
from app.services.live_eval import LiveEvalService


def build_cli_app() -> App:
    """Construct a standalone ADK App wrapper without opening heavy I/O resources at import time."""
    settings = get_settings()
    db = DatabasePool(
        dsn=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
    )
    embeddings = EmbeddingService(settings)
    groq = GroqService(settings)
    gemini = GeminiService(settings)
    search = HybridSearchService(db=db, embeddings=embeddings, settings=settings)
    live_eval = LiveEvalService(groq=groq, settings=settings, gemini=gemini)

    orchestrator = build_adk_orchestrator(
        groq=groq,
        gemini=gemini,
        search=search,
        live_eval=live_eval,
        settings=settings,
    )
    return App(
        name="cairn",
        root_agent=orchestrator,
        plugins=build_adk_plugins(),
    )


app = build_cli_app()
root_agent = app.root_agent

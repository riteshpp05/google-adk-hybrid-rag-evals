from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.adk.agents import build_adk_orchestrator
from app.adk.runner import AdkChatRuntime
from app.api.dependencies import ServiceContainer
from app.api.routes import audio, chat, documents, health
from app.core.exceptions import register_exception_handlers
from app.main import register_http_middlewares
from app.schemas.document import DocumentIngestResponse, DocumentOut
from app.schemas.eval import FaithfulnessResult
from app.services.groq_client import RouteDecision


class _RouteTestLlm(BaseLlm):
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request
        if stream:
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text="Hello ")]),
                partial=True,
            )
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text="world!")]),
                partial=True,
            )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text="Hello world!")]),
            partial=False,
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=12,
                candidates_token_count=2,
                total_token_count=14,
            ),
        )


def _build_test_app(test_settings) -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(audio.router)

    db = MagicMock()
    db.healthcheck = AsyncMock(return_value={"connected": True, "pgvector": True})

    embeddings = MagicMock()
    embeddings.is_ready = True

    groq = MagicMock()
    groq.check_prompt_guard = AsyncMock(return_value=(0.01, False))
    groq.route_and_rewrite = AsyncMock(
        return_value=RouteDecision(
            intent="direct_chat",
            rewritten_query="hello",
            rationale="Greeting",
        )
    )
    groq.transcribe_audio = AsyncMock(return_value="transcribed voice test")

    gemini = MagicMock()
    gemini.route_and_rewrite = AsyncMock(
        return_value=RouteDecision(
            intent="direct_chat",
            rewritten_query="hello",
            rationale="Greeting",
        )
    )

    search = MagicMock()
    search.search = AsyncMock(return_value=([], [], {}))

    live_eval = MagicMock()
    live_eval.score_faithfulness = AsyncMock(
        return_value=FaithfulnessResult(score=1.0, reason="OK", supported_claims=1, total_claims=1)
    )

    conv_id = uuid4()
    msg_id = uuid4()
    persistence = MagicMock()
    persistence.ensure_conversation = AsyncMock(return_value=conv_id)
    persistence.create_conversation = AsyncMock()
    persistence.list_conversations = AsyncMock(return_value=[])
    persistence.list_documents = AsyncMock(return_value=[])
    persistence.get_recent_history = AsyncMock(return_value=[])
    persistence.has_accessible_documents = AsyncMock(return_value=False)
    persistence.insert_message = AsyncMock(return_value=msg_id)
    persistence.insert_eval_trace = AsyncMock()

    ingestion = MagicMock()
    ingestion.ingest_bytes = AsyncMock(
        return_value=DocumentIngestResponse(
            document=DocumentOut(
                id=uuid4(),
                filename="note.txt",
                content_type="text/plain",
                file_size_bytes=5,
                chunk_count=1,
                status="indexed",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
            ),
            chunks_created=1,
            ingestion_latency_ms=1.0,
        )
    )

    stub_llm = _RouteTestLlm(model="stub-primary")
    orchestrator = build_adk_orchestrator(
        groq=groq,
        gemini=gemini,
        search=search,
        live_eval=live_eval,
        settings=test_settings,
        primary_llm=stub_llm,
        groq_fast_llm=stub_llm,
        vision_llm=stub_llm,
        gemini_primary_llm=stub_llm,
        gemini_vision_llm=stub_llm,
        gemini_fallback_llm=stub_llm,
    )
    adk_runtime = AdkChatRuntime(orchestrator)

    app.state.container = ServiceContainer(
        settings=test_settings,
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
    return app


@pytest.mark.asyncio
async def test_health_and_audio_routes(test_settings) -> None:
    app = _build_test_app(test_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health_res = await client.get("/api/v1/health")
        assert health_res.status_code == 200
        body = health_res.json()
        assert body["status"] == "ok"
        assert body["pgvector_enabled"] is True
        assert "gemini_primary" in body["models"]
        assert body["providers"]["groq"] is True

        audio_res = await client.post(
            "/api/v1/audio/transcribe",
            files={"file": ("voice.webm", b"RIFF0000WAVE", "audio/webm")},
        )
        assert audio_res.status_code == 200
        assert audio_res.json()["text"] == "transcribed voice test"
        assert audio_res.json()["model"] == test_settings.groq_stt_model


@pytest.mark.asyncio
async def test_chat_stream_sse_emits_expected_events(test_settings) -> None:
    app = _build_test_app(test_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/api/v1/chat/stream",
            json={"message": "Say hello"},
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        raw = res.text
        assert "event: guardrail" in raw
        assert "event: routing" in raw
        assert "event: token" in raw
        assert "Hello " in raw
        assert "event: eval" in raw
        assert "event: done" in raw


@pytest.mark.asyncio
async def test_chat_stream_sse_supports_gemini_provider(test_settings) -> None:
    app = _build_test_app(test_settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        fast_res = await client.post(
            "/api/v1/chat/stream",
            json={"message": "Say hello", "llm_provider": "gemini"},
        )
        assert fast_res.status_code == 200
        fast_raw = fast_res.text
        assert "event: routing" in fast_raw
        assert test_settings.gemini_fast_model in fast_raw
        assert "Hello " in fast_raw
        assert "event: done" in fast_raw

        frontier_res = await client.post(
            "/api/v1/chat/stream",
            json={"message": "Compare latency and plot a chart", "llm_provider": "gemini"},
        )
        assert frontier_res.status_code == 200
        assert test_settings.gemini_primary_model in frontier_res.text


@pytest.mark.asyncio
async def test_bounded_uploads_reject_oversized_and_invalid_files(test_settings) -> None:
    tiny_settings = test_settings.model_copy(update={"max_upload_size_mb": 1})
    app = _build_test_app(tiny_settings)
    transport = httpx.ASGITransport(app=app)
    oversized = b"x" * (1024 * 1024 + 128)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        doc_res = await client.post(
            "/api/v1/documents/ingest",
            files={"file": ("huge.txt", oversized, "text/plain")},
        )
        assert doc_res.status_code == 413
        app.state.container.ingestion.ingest_bytes.assert_not_awaited()

        bad_audio = await client.post(
            "/api/v1/audio/transcribe",
            files={"file": ("archive.zip", b"PK\x03\x04", "application/zip")},
        )
        assert bad_audio.status_code == 422


@pytest.mark.asyncio
async def test_auth_and_rate_limit_middlewares(test_settings) -> None:
    secured = test_settings.model_copy(update={"api_bearer_token": "top-secret", "rate_limit_rpm": 1})
    app = _build_test_app(secured)
    register_http_middlewares(app, secured)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/v1/health")).status_code == 200
        unauth = await client.get("/api/v1/conversations")
        assert unauth.status_code == 401

        authed = await client.get(
            "/api/v1/conversations",
            headers={"Authorization": "Bearer top-secret"},
        )
        assert authed.status_code == 200

        first = await client.post(
            "/api/v1/audio/transcribe",
            headers={"Authorization": "Bearer top-secret"},
            files={"file": ("voice.webm", b"RIFF0000WAVE", "audio/webm")},
        )
        assert first.status_code == 200

        limited = await client.post(
            "/api/v1/audio/transcribe",
            headers={"Authorization": "Bearer top-secret"},
            files={"file": ("voice.webm", b"RIFF0000WAVE", "audio/webm")},
        )
        assert limited.status_code == 429
        assert limited.headers.get("Retry-After") == "60"


@pytest.mark.asyncio
async def test_chat_stream_sanitizes_internal_errors(test_settings) -> None:
    app = _build_test_app(test_settings)
    app.state.container.adk_runtime.stream_turn = MagicMock(
        side_effect=RuntimeError("SECRET_DB_DSN=postgresql://user:pass@host/db")
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/v1/chat/stream", json={"message": "hello"})
        assert res.status_code == 200
        assert "event: error" in res.text
        assert "SECRET_DB_DSN" not in res.text
        assert "Internal processing error" in res.text

from collections.abc import AsyncIterator
from contextlib import suppress
from uuid import UUID, uuid4

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.adk.agents import MultimodalRagOrchestrator
from app.adk.plugins import build_adk_plugins
from app.adk.state import (
    STATE_ASSISTANT_RESPONSE,
    build_initial_session_state,
    extract_citations,
    to_eval_trace_payload,
)
from app.schemas.chat import (
    CitationItem,
    EvalTracePayload,
    ImageAttachmentIn,
    SSEEvent,
)

_APP_NAME = "cairn"


class AdkChatRuntime:
    """Manages Google ADK App, Plugins, Runner execution, SSE event streaming, and session lifecycle."""

    def __init__(self, orchestrator: MultimodalRagOrchestrator) -> None:
        self._orchestrator = orchestrator
        self._session_service = InMemorySessionService()
        self._app = App(
            name=_APP_NAME,
            root_agent=orchestrator,
            plugins=build_adk_plugins(),
        )
        self._runner = Runner(
            app=self._app,
            session_service=self._session_service,
        )

    @property
    def app(self) -> App:
        """Expose configured ADK App (root_agent + plugins) for inspection and tests."""
        return self._app

    async def stream_turn(
        self,
        *,
        conversation_id: UUID,
        user_message: str,
        history: list[dict[str, str]],
        images: list[ImageAttachmentIn],
        has_documents: bool,
        top_k: int | None = None,
        llm_provider: str = "groq",
        request_id: UUID | None = None,
    ) -> AsyncIterator[tuple[SSEEvent | None, dict[str, object] | None]]:
        """Execute one ADK turn with StreamingMode.SSE, yielding SSEEvents and final state."""
        req_id = request_id or uuid4()
        user_id = str(conversation_id)
        session = await self._session_service.create_session(
            app_name=_APP_NAME,
            user_id=user_id,
            state=build_initial_session_state(
                conversation_id=conversation_id,
                user_message=user_message,
                history=history,
                images=images,
                has_documents=has_documents,
                top_k=top_k,
                llm_provider=llm_provider,
                request_id=req_id,
            ),
        )

        new_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
        run_config = RunConfig(streaming_mode=StreamingMode.SSE)

        try:
            async for adk_event in self._runner.run_async(
                user_id=user_id,
                session_id=session.id,
                new_message=new_message,
                run_config=run_config,
            ):
                if adk_event.error_code or adk_event.error_message:
                    raise RuntimeError(
                        adk_event.error_message or f"ADK execution error ({adk_event.error_code})"
                    )
                metadata = adk_event.custom_metadata or {}
                sse_payload = metadata.get("sse")
                if isinstance(sse_payload, dict):
                    yield SSEEvent(**sse_payload), None

            final_session = await self._session_service.get_session(
                app_name=_APP_NAME,
                user_id=user_id,
                session_id=session.id,
            )
            final_state = dict(final_session.state) if final_session else dict(session.state)
            yield None, final_state
        finally:
            with suppress(Exception):
                await self._session_service.delete_session(
                    app_name=_APP_NAME,
                    user_id=user_id,
                    session_id=session.id,
                )

    async def run_turn(
        self,
        *,
        conversation_id: UUID,
        user_message: str,
        history: list[dict[str, str]],
        images: list[ImageAttachmentIn],
        has_documents: bool,
        top_k: int | None = None,
        llm_provider: str = "groq",
        request_id: UUID | None = None,
    ) -> tuple[str, list[CitationItem], EvalTracePayload, list[SSEEvent]]:
        """Execute a complete ADK turn and return final response, citations, trace, and emitted SSE events."""
        emitted: list[SSEEvent] = []
        final_state: dict[str, object] = {}
        async for sse_evt, maybe_state in self.stream_turn(
            conversation_id=conversation_id,
            user_message=user_message,
            history=history,
            images=images,
            has_documents=has_documents,
            top_k=top_k,
            llm_provider=llm_provider,
            request_id=request_id,
        ):
            if sse_evt is not None:
                emitted.append(sse_evt)
            if maybe_state is not None:
                final_state = maybe_state

        assistant_text = str(final_state.get(STATE_ASSISTANT_RESPONSE) or "")
        citations = extract_citations(final_state)
        eval_trace = to_eval_trace_payload(final_state)
        return assistant_text, citations, eval_trace, emitted

import asyncio
import logging
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse

from app.adk.state import (
    STATE_ASSISTANT_RESPONSE,
    extract_citations,
    to_eval_trace_payload,
)
from app.api.dependencies import ServiceContainer, get_container
from app.core.exceptions import AppError
from app.schemas.chat import (
    ChatStreamRequest,
    ConversationCreateRequest,
    ConversationDetail,
    ConversationSummary,
    SSEEvent,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["chat"])


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: ServiceContainer = Depends(get_container),
) -> list[ConversationSummary]:
    return await container.persistence.list_conversations(limit=limit, offset=offset)


@router.post("/conversations", response_model=ConversationSummary, status_code=201)
async def create_conversation(
    payload: ConversationCreateRequest,
    container: ServiceContainer = Depends(get_container),
) -> ConversationSummary:
    return await container.persistence.create_conversation(title=payload.title)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: UUID,
    container: ServiceContainer = Depends(get_container),
) -> ConversationDetail:
    return await container.persistence.get_conversation_detail(conversation_id)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: UUID,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    await container.persistence.delete_conversation(conversation_id)
    return {"deleted": True, "conversation_id": str(conversation_id)}


@router.post("/chat/stream")
async def stream_chat(
    request: Request,
    payload: ChatStreamRequest,
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    """Execute the Google ADK multi-agent RAG pipeline and stream real-time SSE events."""
    request_id = uuid4()
    conversation_id = await container.persistence.ensure_conversation(
        payload.conversation_id,
        title_hint=payload.message,
    )
    history = await container.persistence.get_recent_history(conversation_id)
    has_documents = await container.persistence.has_accessible_documents(conversation_id)

    stored_attachments = [att.model_dump(mode="json") for att in payload.attachments]
    for img in payload.images:
        stored_attachments.append(
            {
                "kind": "image",
                "filename": img.filename,
                "mime_type": img.mime_type,
            }
        )

    await container.persistence.insert_message(
        conversation_id=conversation_id,
        role="user",
        content=payload.message,
        attachments=stored_attachments,
    )

    provider = payload.llm_provider or container.settings.default_llm_provider

    async def event_stream():
        final_state: dict[str, object] = {}
        try:
            async for sse_evt, maybe_state in container.adk_runtime.stream_turn(
                conversation_id=conversation_id,
                user_message=payload.message,
                history=history,
                images=payload.images,
                has_documents=has_documents,
                top_k=payload.top_k,
                llm_provider=provider,
                request_id=request_id,
            ):
                if await request.is_disconnected():
                    logger.info("Client disconnected during stream %s", request_id)
                    return
                if sse_evt is not None:
                    yield sse_evt.to_sse_frame()
                if maybe_state is not None:
                    final_state = maybe_state

            if not final_state:
                return

            eval_trace = to_eval_trace_payload(final_state)
            citations = extract_citations(final_state)
            assistant_text = str(final_state.get(STATE_ASSISTANT_RESPONSE) or "")

            assistant_message_id = await container.persistence.insert_message(
                conversation_id=conversation_id,
                role="assistant",
                content=assistant_text,
                citations=citations,
            )
            await container.persistence.insert_eval_trace(assistant_message_id, eval_trace)

            done_event = SSEEvent(
                event="done",
                data={
                    "conversation_id": str(conversation_id),
                    "message_id": str(assistant_message_id),
                    "citations": [c.model_dump(mode="json") for c in citations],
                    "eval_trace": eval_trace.model_dump(mode="json"),
                },
            )
            yield done_event.to_sse_frame()
        except asyncio.CancelledError:
            raise
        except AppError as exc:
            logger.warning("Chat stream domain error: %s", exc.message)
            yield SSEEvent(
                event="error",
                data={"code": exc.code, "message": exc.message},
            ).to_sse_frame()
        except Exception:
            logger.exception("Unhandled error during ADK chat streaming (request_id=%s)", request_id)
            yield SSEEvent(
                event="error",
                data={
                    "code": "stream_failure",
                    "message": f"Internal processing error (request_id={request_id}).",
                },
            ).to_sse_frame()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

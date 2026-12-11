import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.chat import ChatStreamRequest, ImageAttachmentIn, SSEEvent


def test_settings_rejects_invalid_overlap() -> None:
    with pytest.raises(ValidationError):
        Settings(chunk_size_chars=500, chunk_overlap_chars=500)


def test_settings_rejects_invalid_pool_sizes() -> None:
    with pytest.raises(ValidationError):
        Settings(db_pool_min_size=5, db_pool_max_size=2)


def test_settings_requires_bearer_token_in_production() -> None:
    with pytest.raises(ValidationError):
        Settings(app_env="production", api_bearer_token="")
    prod = Settings(app_env="production", api_bearer_token="cairn-prod-token")
    assert prod.api_bearer_token == "cairn-prod-token"


def test_image_attachment_strips_data_uri_prefix() -> None:
    img = ImageAttachmentIn(
        filename="diagram.png",
        mime_type="image/png",
        data_base64="data:image/png;base64,iVBORw0KGgo=",
    )
    assert img.data_base64 == "iVBORw0KGgo="


def test_chat_stream_request_rejects_blank_message() -> None:
    with pytest.raises(ValidationError):
        ChatStreamRequest(message="   \n\t  ")


def test_sse_event_serialization() -> None:
    req_id = uuid4()
    evt = SSEEvent(event="routing", data={"request_id": req_id, "intent": "rag_qa"})
    frame = evt.to_sse_frame()
    assert frame.startswith("event: routing\ndata: ")
    assert frame.endswith("\n\n")
    payload = json.loads(frame.split("data: ", 1)[1].strip())
    assert payload["request_id"] == str(req_id)
    assert payload["intent"] == "rag_qa"

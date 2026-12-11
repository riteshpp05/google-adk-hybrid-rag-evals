from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from PIL import Image

from app.core.exceptions import PayloadTooLargeError, ValidationDomainError
from app.schemas.document import DocumentOut
from app.services.ingestion import IngestionService, _infer_content_type, chunk_text


def test_chunk_text_respects_boundaries_and_overlap() -> None:
    text = (
        "Paragraph one describes vector search using HNSW cosine distance. "
        "It enables fast semantic retrieval over dense embeddings.\n\n"
        "Paragraph two describes full-text search using PostgreSQL tsvector and GIN indexes. "
        "It captures exact identifiers and SKUs accurately.\n\n"
        "Paragraph three explains Reciprocal Rank Fusion merging both ranked lists."
    )
    chunks = chunk_text(
        text,
        page_number=2,
        chunk_size=140,
        overlap=30,
        start_index=0,
        metadata={"source": "arch.pdf"},
    )
    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page_number == 2 for c in chunks)
    assert all(len(c.content) <= 160 for c in chunks)
    assert chunks[0].metadata["source"] == "arch.pdf"


def test_chunk_text_empty_returns_empty() -> None:
    assert chunk_text("   \n\t  ", page_number=1, chunk_size=500, overlap=50) == []


def test_infer_content_type_supported_and_rejected() -> None:
    assert _infer_content_type("spec.PDF", None) == "application/pdf"
    assert _infer_content_type("notes.md", "application/octet-stream") == "text/markdown"
    assert _infer_content_type("chart.webp", None) == "image/webp"
    with pytest.raises(ValidationDomainError):
        _infer_content_type("archive.zip", "application/zip")


@pytest.mark.asyncio
async def test_ingest_rejects_oversized_payload(test_settings) -> None:
    tiny_settings = test_settings.model_copy(update={"max_upload_size_mb": 1})
    svc = IngestionService(
        db=MagicMock(),
        embeddings=MagicMock(),
        groq=MagicMock(),
        settings=tiny_settings,
    )
    oversized = b"a" * (1024 * 1024 + 1)
    with pytest.raises(PayloadTooLargeError):
        await svc.ingest_bytes(filename="big.txt", file_bytes=oversized)


@pytest.mark.asyncio
async def test_ingest_image_uses_vision_index_and_embeds(test_settings) -> None:
    buf = BytesIO()
    Image.new("RGB", (64, 64), color=(32, 128, 220)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    mock_groq = MagicMock()
    mock_groq.analyze_images = AsyncMock(
        return_value="Architecture diagram showing FastAPI, Google ADK, and pgvector."
    )
    mock_embeddings = MagicMock()
    mock_embeddings.embed_documents = AsyncMock(return_value=[[0.1] * 1024])

    svc = IngestionService(
        db=MagicMock(),
        embeddings=mock_embeddings,
        groq=mock_groq,
        settings=test_settings,
    )
    svc._find_existing = AsyncMock(return_value=None)  # type: ignore[method-assign]
    now = datetime.now(UTC)
    fake_doc = DocumentOut(
        id=uuid4(),
        conversation_id=None,
        filename="diagram.png",
        content_type="image/png",
        file_size_bytes=len(png_bytes),
        page_count=1,
        chunk_count=1,
        status="indexed",
        created_at=now,
        updated_at=now,
    )
    svc._persist_document_and_chunks = AsyncMock(return_value=fake_doc)  # type: ignore[method-assign]

    res = await svc.ingest_bytes(
        filename="diagram.png",
        file_bytes=png_bytes,
        provided_mime="image/png",
    )

    assert res.deduplicated is False
    assert res.chunks_created == 1
    mock_groq.analyze_images.assert_awaited_once()
    mock_embeddings.embed_documents.assert_awaited_once()

import asyncio
import base64
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from io import BytesIO
from uuid import UUID

from PIL import Image
from pypdf import PdfReader

from app.core.config import Settings
from app.core.database import DatabasePool
from app.core.exceptions import ConfigurationError, PayloadTooLargeError, ValidationDomainError
from app.schemas.chat import ImageAttachmentIn
from app.schemas.document import DocumentIngestResponse, DocumentOut
from app.services.embeddings import EmbeddingService
from app.services.gemini_client import GeminiService
from app.services.groq_client import GroqService

logger = logging.getLogger(__name__)

SUPPORTED_TEXT_MIME = {"text/plain", "text/markdown", "text/csv", "application/json"}
SUPPORTED_IMAGE_MIME = {"image/png", "image/jpeg", "image/webp"}
SUPPORTED_PDF_MIME = {"application/pdf"}


@dataclass(slots=True)
class ChunkDraft:
    content: str
    page_number: int | None
    chunk_index: int
    token_count: int
    metadata: dict[str, object]


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars/token) for chunk metadata."""
    return max(1, len(text) // 4) if text.strip() else 0


def chunk_text(
    text: str,
    *,
    page_number: int | None,
    chunk_size: int,
    overlap: int,
    start_index: int = 0,
    metadata: dict[str, object] | None = None,
) -> list[ChunkDraft]:
    """Split text along paragraph/sentence boundaries with controlled overlap."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [
            ChunkDraft(
                content=normalized,
                page_number=page_number,
                chunk_index=start_index,
                token_count=estimate_tokens(normalized),
                metadata=dict(metadata or {}),
            )
        ]

    chunks: list[ChunkDraft] = []
    cursor = 0
    idx = start_index
    n = len(normalized)

    while cursor < n:
        end = min(cursor + chunk_size, n)
        if end < n:
            # Prefer paragraph, newline, or sentence boundary inside the trailing 30% of the window
            min_split = cursor + int(chunk_size * 0.7)
            window = normalized[min_split:end]
            split_offset = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = window.rfind(sep)
                if pos != -1:
                    split_offset = pos + len(sep)
                    break
            if split_offset > 0:
                end = min_split + split_offset

        piece = normalized[cursor:end].strip()
        if piece:
            chunks.append(
                ChunkDraft(
                    content=piece,
                    page_number=page_number,
                    chunk_index=idx,
                    token_count=estimate_tokens(piece),
                    metadata=dict(metadata or {}),
                )
            )
            idx += 1

        if end >= n:
            break
        next_cursor = max(end - overlap, cursor + 1)
        cursor = next_cursor

    return chunks


def _infer_content_type(filename: str, provided_mime: str | None) -> str:
    lower = filename.lower()
    if (
        provided_mime
        and provided_mime != "application/octet-stream"
        and provided_mime in SUPPORTED_PDF_MIME | SUPPORTED_IMAGE_MIME | SUPPORTED_TEXT_MIME
    ):
        return provided_mime
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".md"):
        return "text/markdown"
    if lower.endswith(".txt"):
        return "text/plain"
    if lower.endswith(".csv"):
        return "text/csv"
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    raise ValidationDomainError(
        f"Unsupported file type for '{filename}'. Allowed: PDF, PNG, JPEG, WEBP, TXT, MD, CSV, JSON."
    )


def _normalize_image_for_vision(raw_bytes: bytes, mime_type: str) -> tuple[str, dict[str, int]]:
    """Validate image integrity and downscale oversized images before Vision inference."""
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            width, height = img.size
            max_dim = 1800
            if max(width, height) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out_buf = BytesIO()
            fmt = "PNG" if mime_type == "image/png" else ("WEBP" if mime_type == "image/webp" else "JPEG")
            if fmt == "JPEG" and img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            img.save(out_buf, format=fmt, quality=90)
            encoded = base64.b64encode(out_buf.getvalue()).decode("ascii")
            return encoded, {"width": width, "height": height}
    except Exception as exc:
        raise ValidationDomainError(f"Invalid or corrupted image file: {exc}") from exc


class IngestionService:
    """Parses PDFs, text files, and images into indexed BGE-M3 + tsvector document chunks."""

    def __init__(
        self,
        db: DatabasePool,
        embeddings: EmbeddingService,
        groq: GroqService,
        settings: Settings,
        gemini: GeminiService | None = None,
    ) -> None:
        self._db = db
        self._embeddings = embeddings
        self._groq = groq
        self._gemini = gemini
        self._settings = settings

    async def ingest_bytes(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        provided_mime: str | None = None,
        conversation_id: UUID | None = None,
    ) -> DocumentIngestResponse:
        started = time.perf_counter()

        if not file_bytes:
            raise ValidationDomainError("Uploaded file is empty.")
        if len(file_bytes) > self._settings.max_upload_size_bytes:
            raise PayloadTooLargeError(
                f"File '{filename}' exceeds max upload limit of {self._settings.max_upload_size_mb} MB."
            )

        content_type = _infer_content_type(filename, provided_mime)
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()

        existing = await self._find_existing(sha256_hash, conversation_id)
        if existing and existing.status == "indexed":
            return DocumentIngestResponse(
                document=existing,
                deduplicated=True,
                chunks_created=0,
                ingestion_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        drafts: list[ChunkDraft] = []
        page_count: int | None = None
        doc_metadata: dict[str, object] = {"source_type": content_type}

        if content_type in SUPPORTED_PDF_MIME:
            drafts, page_count = await asyncio.to_thread(
                self._extract_pdf_chunks, file_bytes, filename
            )
        elif content_type in SUPPORTED_TEXT_MIME:
            text = file_bytes.decode("utf-8", errors="replace")
            drafts = chunk_text(
                text,
                page_number=None,
                chunk_size=self._settings.chunk_size_chars,
                overlap=self._settings.chunk_overlap_chars,
                metadata={"source": filename},
            )
            if not drafts:
                raise ValidationDomainError(f"File '{filename}' contains no extractable text.")
        elif content_type in SUPPORTED_IMAGE_MIME:
            encoded_b64, dims = _normalize_image_for_vision(file_bytes, content_type)
            doc_metadata.update(dims)
            vision_prompt = (
                f"Create a thorough visual and OCR index description for uploaded file '{filename}' "
                "so users can search and ask detailed questions about its contents."
            )
            img_payload = [
                ImageAttachmentIn(
                    filename=filename,
                    mime_type=content_type,  # type: ignore[arg-type]
                    data_base64=encoded_b64,
                )
            ]
            use_gemini = (
                self._settings.default_llm_provider == "gemini"
                or not self._settings.groq_api_key.strip()
            ) and self._gemini is not None
            if use_gemini and self._gemini is not None:
                vision_summary = await self._gemini.analyze_images(prompt=vision_prompt, images=img_payload)
            else:
                try:
                    vision_summary = await self._groq.analyze_images(prompt=vision_prompt, images=img_payload)
                except ConfigurationError:
                    if self._gemini is None:
                        raise
                    vision_summary = await self._gemini.analyze_images(prompt=vision_prompt, images=img_payload)
            if not vision_summary.strip():
                raise ValidationDomainError(f"Vision model extracted no content from '{filename}'.")
            drafts = chunk_text(
                f"[Image: {filename}]\n{vision_summary}",
                page_number=1,
                chunk_size=self._settings.chunk_size_chars,
                overlap=self._settings.chunk_overlap_chars,
                metadata={"source": filename, "vision_indexed": True},
            )
            page_count = 1

        vectors = await self._embeddings.embed_documents([d.content for d in drafts])

        doc_out = await self._persist_document_and_chunks(
            conversation_id=conversation_id,
            filename=filename,
            content_type=content_type,
            file_size_bytes=len(file_bytes),
            sha256_hash=sha256_hash,
            page_count=page_count,
            metadata=doc_metadata,
            drafts=drafts,
            vectors=vectors,
        )

        return DocumentIngestResponse(
            document=doc_out,
            deduplicated=False,
            chunks_created=len(drafts),
            ingestion_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def _extract_pdf_chunks(self, file_bytes: bytes, filename: str) -> tuple[list[ChunkDraft], int]:
        try:
            reader = PdfReader(BytesIO(file_bytes))
        except Exception as exc:
            raise ValidationDomainError(f"Failed to parse PDF '{filename}': {exc}") from exc

        page_count = len(reader.pages)
        if page_count == 0:
            raise ValidationDomainError(f"PDF '{filename}' has zero pages.")

        all_drafts: list[ChunkDraft] = []
        next_idx = 0
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            page_drafts = chunk_text(
                raw_text,
                page_number=page_num,
                chunk_size=self._settings.chunk_size_chars,
                overlap=self._settings.chunk_overlap_chars,
                start_index=next_idx,
                metadata={"source": filename, "page": page_num},
            )
            all_drafts.extend(page_drafts)
            next_idx += len(page_drafts)

        if not all_drafts:
            raise ValidationDomainError(
                f"PDF '{filename}' has no extractable text layer (scanned image-only PDFs should be attached as images)."
            )
        return all_drafts, page_count

    async def _find_existing(
        self, sha256_hash: str, conversation_id: UUID | None
    ) -> DocumentOut | None:
        async with self._db.connection() as conn, conn.cursor() as cur:
            if conversation_id is None:
                await cur.execute(
                    """
                        SELECT d.*, COUNT(c.id)::INT AS chunk_count
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.document_id = d.id
                        WHERE d.sha256_hash = %s AND d.conversation_id IS NULL
                        GROUP BY d.id
                        """,
                    (sha256_hash,),
                )
            else:
                await cur.execute(
                    """
                        SELECT d.*, COUNT(c.id)::INT AS chunk_count
                        FROM documents d
                        LEFT JOIN document_chunks c ON c.document_id = d.id
                        WHERE d.sha256_hash = %s AND d.conversation_id = %s
                        GROUP BY d.id
                        """,
                    (sha256_hash, conversation_id),
                )
            row = await cur.fetchone()
            return DocumentOut(**row) if row else None

    async def _persist_document_and_chunks(
        self,
        *,
        conversation_id: UUID | None,
        filename: str,
        content_type: str,
        file_size_bytes: int,
        sha256_hash: str,
        page_count: int | None,
        metadata: dict[str, object],
        drafts: list[ChunkDraft],
        vectors: list[list[float]],
    ) -> DocumentOut:
        async with self._db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            # Remove any stale failed row with same hash before inserting fresh indexed row
            if conversation_id is None:
                await cur.execute(
                    "DELETE FROM documents WHERE sha256_hash = %s AND conversation_id IS NULL AND status = 'failed'",
                    (sha256_hash,),
                )
            else:
                await cur.execute(
                    "DELETE FROM documents WHERE sha256_hash = %s AND conversation_id = %s AND status = 'failed'",
                    (sha256_hash, conversation_id),
                )

            await cur.execute(
                """
                INSERT INTO documents (
                    conversation_id, filename, content_type, file_size_bytes,
                    sha256_hash, page_count, status, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'indexed', %s::jsonb)
                RETURNING id, conversation_id, filename, content_type, file_size_bytes,
                          page_count, status, error_message, metadata, created_at, updated_at
                """,
                (
                    conversation_id,
                    filename,
                    content_type,
                    file_size_bytes,
                    sha256_hash,
                    page_count,
                    json.dumps(metadata),
                ),
            )
            doc_row = await cur.fetchone()
            assert doc_row is not None
            document_id = doc_row["id"]

            chunk_rows = [
                (
                    document_id,
                    draft.chunk_index,
                    draft.page_number,
                    draft.content,
                    draft.token_count,
                    vec,
                    json.dumps(draft.metadata),
                )
                for draft, vec in zip(drafts, vectors, strict=True)
            ]
            if chunk_rows:
                await cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        document_id, chunk_index, page_number, content,
                        token_count, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    chunk_rows,
                )

        return DocumentOut(**doc_row, chunk_count=len(drafts))

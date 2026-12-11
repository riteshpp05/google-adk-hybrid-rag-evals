from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile

from app.api.dependencies import ServiceContainer, get_container, read_upload_bounded
from app.schemas.document import DocumentIngestResponse, DocumentListResponse

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("/ingest", response_model=DocumentIngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    conversation_id: UUID | None = Form(default=None),
    container: ServiceContainer = Depends(get_container),
) -> DocumentIngestResponse:
    """Parse, chunk, embed locally (BAAI/bge-m3), and index a PDF, text file, or image."""
    file_bytes = await read_upload_bounded(
        file,
        max_bytes=container.settings.max_upload_size_bytes,
        max_mb=container.settings.max_upload_size_mb,
        label="Document",
    )
    filename = file.filename or "uploaded_document"
    return await container.ingestion.ingest_bytes(
        filename=filename,
        file_bytes=file_bytes,
        provided_mime=file.content_type,
        conversation_id=conversation_id,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    conversation_id: UUID | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    container: ServiceContainer = Depends(get_container),
) -> DocumentListResponse:
    """List global and conversation-scoped indexed documents."""
    docs = await container.persistence.list_documents(
        conversation_id=conversation_id,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(documents=docs)


@router.delete("/{document_id}")
async def delete_document(
    document_id: UUID,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, object]:
    """Delete a document and its indexed chunks."""
    await container.persistence.delete_document(document_id)
    return {"deleted": True, "document_id": str(document_id)}

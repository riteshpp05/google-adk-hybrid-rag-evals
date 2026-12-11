import time

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.dependencies import ServiceContainer, get_container, read_upload_bounded
from app.core.exceptions import ValidationDomainError
from app.schemas.eval import AudioTranscriptionResponse

router = APIRouter(prefix="/api/v1/audio", tags=["audio"])

_ALLOWED_AUDIO_MIME = {
    "audio/webm",
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/ogg",
    "audio/flac",
    "video/webm",
}


@router.post("/transcribe", response_model=AudioTranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    container: ServiceContainer = Depends(get_container),
) -> AudioTranscriptionResponse:
    """Transcribe recorded voice input via Groq whisper-large-v3-turbo."""
    started = time.perf_counter()
    filename = file.filename or "recording.webm"
    content_type = (file.content_type or "audio/webm").split(";")[0].strip().lower()
    if content_type not in _ALLOWED_AUDIO_MIME and not filename.lower().endswith(
        (".webm", ".wav", ".mp3", ".m4a", ".ogg", ".flac")
    ):
        raise ValidationDomainError(f"Unsupported audio format: {content_type}")

    audio_bytes = await read_upload_bounded(
        file,
        max_bytes=container.settings.max_upload_size_bytes,
        max_mb=container.settings.max_upload_size_mb,
        label="Audio",
    )

    text = await container.groq.transcribe_audio(
        audio_bytes=audio_bytes,
        filename=filename,
        content_type=content_type,
    )
    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return AudioTranscriptionResponse(
        text=text,
        model=container.settings.groq_stt_model,
        duration_ms=duration_ms,
    )

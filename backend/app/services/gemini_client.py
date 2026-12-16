import base64
import logging
from typing import Any

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ExternalServiceError
from app.schemas.chat import ImageAttachmentIn
from app.services.groq_client import (
    RouteDecision,
    _extract_json_object,
    build_router_prompts,
    fallback_route_decision,
    normalize_route_decision,
)

logger = logging.getLogger(__name__)

_PLACEHOLDER_GEMINI_KEYS = {"", "replace_with_your_gemini_api_key", "your-api-key-here"}


def _is_retryable_gemini_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError)):
        return True
    if isinstance(exc, APIError):
        if exc.code == 429:
            msg = str(exc).lower()
            return not any(
                marker in msg
                for marker in ("requests per day", "(rpd)", "per_day", "daily limit", "limit 0,")
            )
        return exc.code in {500, 502, 503, 504}
    return False


class GeminiService:
    """Async Google Gemini client for vision extraction, fast intent routing, and live eval grading."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        api_key = self._settings.gemini_api_key.strip()
        if api_key in _PLACEHOLDER_GEMINI_KEYS:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set a valid Gemini API key in .env."
            )
        if self._client is None:
            timeout_ms = int(self._settings.gemini_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    def _make_retry_decorator(self):
        return retry(
            reraise=True,
            stop=stop_after_attempt(min(self._settings.groq_max_retries, 3) + 1),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=10.0),
            retry=retry_if_exception(_is_retryable_gemini_error),
        )

    async def analyze_images(
        self,
        prompt: str,
        images: list[ImageAttachmentIn],
    ) -> str:
        """Extract rich visual understanding and OCR text using Gemini Vision."""
        if not images:
            return ""
        client = self._get_client()
        retrying = self._make_retry_decorator()

        contents: list[Any] = [
            (
                "Analyze the attached image(s) with high precision. Extract all visible text (OCR), "
                "diagrams, table values, labels, errors, and structural details relevant to the user's request.\n\n"
                f"User request: {prompt}"
            )
        ]
        for img in images:
            contents.append(
                types.Part.from_bytes(
                    data=base64.b64decode(img.data_base64),
                    mime_type=img.mime_type,
                )
            )

        async def _call(model_name: str):
            @retrying
            async def _invoke():
                return await client.aio.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=1536,
                    ),
                )

            return await _invoke()

        target_model = self._settings.gemini_vision_model
        try:
            resp = await _call(target_model)
        except Exception as exc:
            fallback_model = self._settings.gemini_fast_model
            if fallback_model != target_model and (
                isinstance(exc, APIError) and exc.code in {429, 500, 502, 503, 504}
            ):
                logger.warning(
                    "Gemini vision model %s failed (%s); falling back to %s",
                    target_model,
                    exc,
                    fallback_model,
                )
                try:
                    resp = await _call(fallback_model)
                except Exception as fallback_exc:
                    raise ExternalServiceError(
                        f"Gemini vision analysis failed: {fallback_exc}",
                        details={"model": fallback_model},
                    ) from fallback_exc
            else:
                raise ExternalServiceError(
                    f"Gemini vision analysis failed: {exc}",
                    details={"model": target_model},
                ) from exc

        return (resp.text or "").strip()

    async def route_and_rewrite(
        self,
        *,
        user_query: str,
        history: list[dict[str, str]],
        has_images: bool,
        has_documents: bool,
        visual_context: str = "",
    ) -> RouteDecision:
        """Classify intent and rewrite query for hybrid retrieval using gemini-3.5-flash-lite."""
        client = self._get_client()
        retrying = self._make_retry_decorator()
        system_prompt, user_payload = build_router_prompts(
            user_query=user_query,
            history=history,
            has_images=has_images,
            has_documents=has_documents,
            visual_context=visual_context,
        )

        @retrying
        async def _call():
            return await client.aio.models.generate_content(
                model=self._settings.gemini_fast_model,
                contents=user_payload,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.0,
                    max_output_tokens=1024,
                    response_mime_type="application/json",
                ),
            )

        try:
            resp = await _call()
            parsed = _extract_json_object(resp.text or "{}")
        except Exception as exc:
            logger.warning("Gemini router fallback triggered due to error: %s", exc)
            return fallback_route_decision(
                user_query=user_query,
                has_images=has_images,
                has_documents=has_documents,
            )

        return normalize_route_decision(
            parsed=parsed,
            user_query=user_query,
            has_images=has_images,
            has_documents=has_documents,
        )

    async def complete_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_completion_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Run a deterministic JSON-mode completion with fast-model fallback."""
        client = self._get_client()
        retrying = self._make_retry_decorator()
        candidate_models = [model]
        if model != self._settings.gemini_fast_model:
            candidate_models.append(self._settings.gemini_fast_model)

        last_exc: Exception | None = None
        for idx, candidate_model in enumerate(candidate_models):

            @retrying
            async def _call(m: str = candidate_model):
                return await client.aio.models.generate_content(
                    model=m,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        max_output_tokens=max(max_completion_tokens, 1024),
                        response_mime_type="application/json",
                    ),
                )

            try:
                resp = await _call()
                return _extract_json_object(resp.text or "{}")
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(candidate_models):
                    logger.warning(
                        "Gemini JSON completion failed for %s (%s); falling back to %s",
                        candidate_model,
                        exc,
                        candidate_models[idx + 1],
                    )

        raise ExternalServiceError(
            f"Gemini JSON completion failed: {last_exc}",
            details={"model": model},
        ) from last_exc

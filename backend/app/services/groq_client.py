import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    RateLimitError,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ExternalServiceError
from app.schemas.chat import ImageAttachmentIn

logger = logging.getLogger(__name__)

_PLACEHOLDER_API_KEYS = {"", "gsk_replace_with_your_groq_api_key", "your-api-key-here"}


def _is_retryable_groq_error(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError):
        msg = str(exc).lower()
        return not any(
            marker in msg
            for marker in ("requests per day", "(rpd)", "per_day", "daily limit", "limit 0,")
        )
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    return bool(isinstance(exc, APIStatusError) and exc.status_code >= 500)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely even if a model surrounds output with markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Model response did not contain a valid JSON object: {raw_text[:200]}")


def _chunk_for_prompt_guard(text: str, window_chars: int = 1500, overlap: int = 250) -> list[str]:
    """Split long inputs into overlapping segments to respect Prompt Guard's 512-token window."""
    stripped = text.strip()
    if len(stripped) <= window_chars:
        return [stripped]
    segments: list[str] = []
    start = 0
    step = max(window_chars - overlap, 256)
    while start < len(stripped):
        segments.append(stripped[start : start + window_chars])
        if start + window_chars >= len(stripped):
            break
        start += step
    return segments


@dataclass(slots=True)
class RouteDecision:
    intent: Literal["rag_qa", "direct_chat", "vision_qa"]
    rewritten_query: str
    rationale: str
    complexity: Literal["fast", "frontier"] = "frontier"
    is_fallback: bool = False


_FRONTIER_CUE_RE = re.compile(
    r"\b(chart|graph|plot|diagram|mermaid|flowchart|visual(?:ize| format)?|"
    r"compare|comparison|versus|vs\.?|benchmark|trade[- ]?off|architecture|"
    r"refactor|debug|implement|multi[- ]?step|in depth|detailed analysis)\b|```",
    re.IGNORECASE,
)


def classify_query_complexity(
    user_query: str,
    history: list[dict[str, str]] | None = None,
    *,
    has_images: bool = False,
) -> Literal["fast", "frontier"]:
    """Conservative heuristic separating lightweight turns from frontier-grade tasks."""
    if has_images:
        return "frontier"
    stripped = user_query.strip()
    if len(stripped) >= 260 or len(history or []) >= 6:
        return "frontier"
    if _FRONTIER_CUE_RE.search(stripped):
        return "frontier"
    return "fast"


def build_router_prompts(
    *,
    user_query: str,
    history: list[dict[str, str]],
    has_images: bool,
    has_documents: bool,
    visual_context: str = "",
) -> tuple[str, str]:
    """Build consistent system/user prompts for intent routing across providers."""
    recent_turns = "\n".join(
        f"{m['role'].upper()}: {m['content'][:400]}" for m in history[-4:]
    )
    system_prompt = (
        "You are a fast query router and retrieval query rewriter for Cairn, a hybrid-search document workbench.\n"
        "Return STRICT JSON with keys: intent, rewritten_query, complexity, rationale.\n"
        "Allowed intent values:\n"
        '- "rag_qa": when documents exist in the knowledge base and the user asks about uploaded documents, '
        "facts, specs, policies, codebases, or anything that could benefit from knowledge-base retrieval.\n"
        '- "vision_qa": when images are attached and no external document retrieval is needed.\n'
        '- "direct_chat": purely conversational greetings, general programming/math questions unrelated to indexed documents, '
        "or when no documents exist and no images are attached.\n"
        "Allowed complexity values:\n"
        '- "fast": greetings, single-fact lookups, definitions, or straightforward Q&A.\n'
        '- "frontier": multi-document comparisons, financial table synthesis, structured charts/graphs/Mermaid diagrams, '
        "code generation, or complex multi-step reasoning.\n"
        "For rewritten_query: resolve pronouns from recent history and expand key entities/acronyms into a concise "
        "standalone search string optimized for both dense vector and BM25/tsvector keyword retrieval."
    )
    user_payload = json.dumps(
        {
            "query": user_query,
            "has_images": has_images,
            "has_indexed_documents": has_documents,
            "visual_context_preview": visual_context[:500] if visual_context else "",
            "recent_history": recent_turns,
        }
    )
    return system_prompt, user_payload


def fallback_route_decision(
    *,
    user_query: str,
    has_images: bool,
    has_documents: bool,
    rationale: str = "Fallback route applied after router JSON failure.",
) -> RouteDecision:
    fallback_intent: Literal["rag_qa", "direct_chat", "vision_qa"] = (
        "rag_qa" if has_documents else ("vision_qa" if has_images else "direct_chat")
    )
    return RouteDecision(
        intent=fallback_intent,
        rewritten_query=user_query,
        rationale=rationale,
        complexity=classify_query_complexity(user_query, has_images=has_images),
        is_fallback=True,
    )


def normalize_route_decision(
    *,
    parsed: dict[str, Any],
    user_query: str,
    has_images: bool,
    has_documents: bool,
) -> RouteDecision:
    """Validate and normalize parsed router JSON into a RouteDecision."""
    raw_intent = str(parsed.get("intent", "")).strip()
    if raw_intent not in {"rag_qa", "direct_chat", "vision_qa"}:
        raw_intent = "rag_qa" if has_documents else ("vision_qa" if has_images else "direct_chat")
    if raw_intent == "rag_qa" and not has_documents:
        raw_intent = "vision_qa" if has_images else "direct_chat"

    raw_complexity = str(parsed.get("complexity", "")).strip().lower()
    if raw_complexity not in {"fast", "frontier"}:
        complexity: Literal["fast", "frontier"] = "frontier"
    elif classify_query_complexity(user_query, has_images=has_images) == "frontier":
        complexity = "frontier"
    else:
        complexity = raw_complexity  # type: ignore[assignment]

    rewritten = str(parsed.get("rewritten_query") or user_query).strip() or user_query
    rationale = str(parsed.get("rationale") or "").strip()
    return RouteDecision(
        intent=raw_intent,  # type: ignore[arg-type]
        rewritten_query=rewritten,
        rationale=rationale,
        complexity=complexity,
    )


class GroqService:
    """Async Groq API client orchestrating reasoning, routing, vision, STT, and guardrails."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: AsyncGroq | None = None

    def _get_client(self) -> AsyncGroq:
        api_key = self._settings.groq_api_key.strip()
        if api_key in _PLACEHOLDER_API_KEYS:
            raise ConfigurationError(
                "GROQ_API_KEY is not configured. Set a valid Groq API key in .env."
            )
        if self._client is None:
            self._client = AsyncGroq(
                api_key=api_key,
                timeout=self._settings.groq_timeout_seconds,
                max_retries=0,  # handled explicitly via tenacity
            )
        return self._client

    def _make_retry_decorator(self):
        return retry(
            reraise=True,
            stop=stop_after_attempt(self._settings.groq_max_retries + 1),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
            retry=retry_if_exception(_is_retryable_groq_error),
        )

    async def check_prompt_guard(self, text: str) -> tuple[float, bool]:
        """Score user input with meta-llama/llama-prompt-guard-2-86m across overlapping windows."""
        client = self._get_client()
        segments = _chunk_for_prompt_guard(text)
        retrying = self._make_retry_decorator()

        async def _score_segment(segment: str) -> float:
            @retrying
            async def _call():
                return await client.chat.completions.create(
                    model=self._settings.groq_guardrail_model,
                    messages=[{"role": "user", "content": segment}],
                    temperature=0.0,
                    max_completion_tokens=16,
                )

            resp = await _call()
            raw = (resp.choices[0].message.content or "").strip()
            upper = raw.upper()
            if upper in {"MALICIOUS", "JAILBREAK", "INJECTION"}:
                return 1.0
            if upper == "BENIGN":
                return 0.0
            match = re.search(r"\d+(?:\.\d+)?", raw)
            if not match:
                logger.warning("Unexpected Prompt Guard output: %r", raw)
                return 0.0
            return max(0.0, min(1.0, float(match.group(0))))

        try:
            scores = [await _score_segment(seg) for seg in segments]
        except Exception as exc:
            raise ExternalServiceError(
                f"Prompt Guard check failed: {exc}",
                details={"model": self._settings.groq_guardrail_model},
            ) from exc

        max_score = max(scores, default=0.0)
        flagged = max_score >= self._settings.prompt_guard_threshold
        return round(max_score, 4), flagged

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
    ) -> str:
        """Transcribe uploaded voice audio using whisper-large-v3-turbo."""
        client = self._get_client()
        retrying = self._make_retry_decorator()

        @retrying
        async def _call():
            return await client.audio.transcriptions.create(
                model=self._settings.groq_stt_model,
                file=(filename, audio_bytes, content_type),
                response_format="json",
            )

        try:
            transcript = await _call()
        except Exception as exc:
            raise ExternalServiceError(
                f"Speech-to-text transcription failed: {exc}",
                details={"model": self._settings.groq_stt_model},
            ) from exc

        return (getattr(transcript, "text", "") or "").strip()

    async def analyze_images(
        self,
        prompt: str,
        images: list[ImageAttachmentIn],
    ) -> str:
        """Extract rich visual understanding & OCR text using qwen/qwen3.8-27b."""
        if not images:
            return ""
        client = self._get_client()
        retrying = self._make_retry_decorator()

        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Analyze the attached image(s) with high precision. Extract all visible text (OCR), "
                    "diagrams, table values, labels, errors, and structural details relevant to the user's request.\n\n"
                    f"User request: {prompt}"
                ),
            }
        ]
        for img in images:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{img.mime_type};base64,{img.data_base64}"},
                }
            )

        @retrying
        async def _call():
            return await client.chat.completions.create(
                model=self._settings.groq_vision_model,
                messages=[{"role": "user", "content": content_parts}],
                temperature=0.1,
                max_completion_tokens=1536,
            )

        try:
            resp = await _call()
        except Exception as exc:
            raise ExternalServiceError(
                f"Vision analysis failed: {exc}",
                details={"model": self._settings.groq_vision_model},
            ) from exc

        return (resp.choices[0].message.content or "").strip()

    async def route_and_rewrite(
        self,
        *,
        user_query: str,
        history: list[dict[str, str]],
        has_images: bool,
        has_documents: bool,
        visual_context: str = "",
    ) -> RouteDecision:
        """Use openai/gpt-oss-20b to classify intent and rewrite query for hybrid retrieval."""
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
            kwargs: dict[str, Any] = {
                "model": self._settings.groq_router_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                "temperature": 0.0,
                "max_completion_tokens": 1024,
                "response_format": {"type": "json_object"},
            }
            if "gpt-oss" in self._settings.groq_router_model:
                kwargs["reasoning_effort"] = "low"
            return await client.chat.completions.create(**kwargs)

        try:
            resp = await _call()
            raw = resp.choices[0].message.content or "{}"
            parsed = _extract_json_object(raw)
        except Exception as exc:
            logger.warning("Router fallback triggered due to error: %s", exc)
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
        max_completion_tokens: int = 512,
    ) -> dict[str, Any]:
        """Run a deterministic JSON-mode completion for grading/evaluation."""
        client = self._get_client()
        retrying = self._make_retry_decorator()

        @retrying
        async def _call():
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_completion_tokens": max(max_completion_tokens, 1024),
                "response_format": {"type": "json_object"},
            }
            if "gpt-oss" in model:
                kwargs["reasoning_effort"] = "low"
            return await client.chat.completions.create(**kwargs)

        try:
            resp = await _call()
            raw = resp.choices[0].message.content or "{}"
            return _extract_json_object(raw)
        except Exception as exc:
            raise ExternalServiceError(
                f"Groq JSON completion failed: {exc}",
                details={"model": model},
            ) from exc

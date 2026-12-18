import base64
import logging
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from google import genai
from google.adk.labs.classifiers import (
    Binary,
    BinaryAnswer,
    Choice,
    ChoiceAnswer,
    GeminiDecisionsClassifier,
    RefusalAnswer,
    Score,
    ScoreAnswer,
)
from google.genai import types
from google.genai.errors import APIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ExternalServiceError
from app.schemas.chat import ImageAttachmentIn
from app.schemas.eval import FaithfulnessResult
from app.services.groq_client import (
    RouteDecision,
    _extract_json_object,
    build_router_prompts,
    classify_query_complexity,
    fallback_route_decision,
    normalize_route_decision,
)

logger = logging.getLogger(__name__)

_PLACEHOLDER_GEMINI_KEYS = {"", "replace_with_your_gemini_api_key", "your-api-key-here"}


@dataclass(slots=True)
class DecisionRouteResult:
    """Zero-output-token control-plane classification returned by Gemini Decisions."""

    intent: Literal["rag_qa", "direct_chat", "vision_qa"]
    needs_rewrite: bool
    complexity: Literal["fast", "frontier"]
    confidence: float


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

    def __init__(
        self,
        settings: Settings,
        *,
        decisions_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._client: genai.Client | None = None
        self._decisions_http_client = decisions_http_client
        self._decisions_classifier: GeminiDecisionsClassifier | None = None

    def _get_decisions_classifier(self) -> GeminiDecisionsClassifier:
        api_key = self._settings.gemini_api_key.strip()
        if api_key in _PLACEHOLDER_GEMINI_KEYS:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Set a valid Gemini API key in .env."
            )
        if self._decisions_classifier is None:
            self._decisions_classifier = GeminiDecisionsClassifier(
                model=self._settings.gemini_decisions_model,
                api_key=api_key,
                timeout=min(self._settings.gemini_timeout_seconds, 15.0),
                http_client=self._decisions_http_client,
            )
        return self._decisions_classifier

    async def classify_turn(
        self,
        *,
        user_query: str,
        history: list[dict[str, str]],
        has_images: bool,
        has_documents: bool,
        visual_context: str = "",
    ) -> DecisionRouteResult:
        """Classify intent, rewrite need, and synthesis complexity with 0 output tokens."""
        classifier = self._get_decisions_classifier()
        intent_criteria: dict[str, str] = {}
        if has_documents:
            intent_criteria["rag_qa"] = (
                "Question asks about uploaded documents, facts, metrics, policies, specs, or tables."
            )
        if has_images:
            intent_criteria["vision_qa"] = (
                "Question asks about attached images without needing document retrieval."
            )
        intent_criteria["direct_chat"] = (
            "Greeting, general conversation, math, or coding unrelated to uploaded files or images."
        )

        payload = {
            "query": user_query,
            "has_documents": has_documents,
            "has_images": has_images,
            "history_turns": len(history),
            "recent_history": [
                {"role": m["role"], "content": m["content"][:250]} for m in history[-4:]
            ],
            "visual_preview": visual_context[:350] if visual_context else "",
        }
        response = await classifier.classify(
            input=payload,
            questions={
                "intent": Choice(
                    instructions="Select the best routing target for this turn.",
                    criteria=intent_criteria,
                ),
                "needs_rewrite": Binary(
                    instructions=(
                        "Does the query depend on recent_history, pronouns (it/that/they), or "
                        "implicit context requiring query rewriting before search?"
                    ),
                ),
                "complexity": Choice(
                    instructions="Select synthesis tier based on task difficulty.",
                    criteria={
                        "fast": "Greeting, single-fact lookup, definition, or brief Q&A.",
                        "frontier": (
                            "Multi-document comparison, structured chart/graph/Mermaid output, "
                            "code synthesis, or complex multi-step reasoning."
                        ),
                    },
                ),
            },
        )

        intent_ans = response.answers["intent"]
        rewrite_ans = response.answers["needs_rewrite"]
        tier_ans = response.answers["complexity"]
        if any(
            isinstance(ans, RefusalAnswer) for ans in (intent_ans, rewrite_ans, tier_ans)
        ):
            raise ExternalServiceError(
                "Gemini Decisions classifier refused input",
                details={"model": self._settings.gemini_decisions_model},
            )

        assert isinstance(intent_ans, ChoiceAnswer)
        assert isinstance(rewrite_ans, BinaryAnswer)
        assert isinstance(tier_ans, ChoiceAnswer)

        chosen_intent = intent_ans.choice
        if chosen_intent == "rag_qa" and not has_documents:
            chosen_intent = "vision_qa" if has_images else "direct_chat"

        floor = classify_query_complexity(user_query, history, has_images=has_images)
        complexity: Literal["fast", "frontier"] = (
            "frontier" if (floor == "frontier" or tier_ans.choice == "frontier") else "fast"
        )
        return DecisionRouteResult(
            intent=chosen_intent,  # type: ignore[arg-type]
            needs_rewrite=rewrite_ans.probability >= 0.5,
            complexity=complexity,
            confidence=round(float(intent_ans.confidence or 0.0), 4),
        )

    async def score_faithfulness_decision(
        self,
        *,
        user_query: str,
        context_text: str,
        assistant_response: str,
    ) -> FaithfulnessResult:
        """Score groundedness via Gemini Decisions Score rubric with zero output tokens."""
        classifier = self._get_decisions_classifier()
        response = await classifier.classify(
            input={
                "question": user_query,
                "context": context_text[:14000],
                "assistant_answer": assistant_response[:6000],
            },
            questions={
                "groundedness": Score(
                    instructions=(
                        "Rate whether every factual claim in assistant_answer is supported by context."
                    ),
                    criteria=[
                        "Unfaithful: contradicts context or fabricates key facts.",
                        "Mostly unfaithful: several claims lack support in context.",
                        "Mixed: roughly half of claims supported, half unsupported.",
                        "Mostly faithful: minor wording gaps, core claims supported.",
                        "Fully faithful: all factual claims supported or gap clearly stated.",
                    ],
                )
            },
        )
        ans = response.answers["groundedness"]
        if isinstance(ans, RefusalAnswer):
            raise ExternalServiceError(
                "Gemini Decisions scorer refused input",
                details={"model": self._settings.gemini_decisions_model},
            )
        assert isinstance(ans, ScoreAnswer)
        normalized = round(min(max(ans.score / 4.0, 0.0), 1.0), 4)
        conf_pct = round(float(ans.confidence or 1.0) * 100.0, 1)
        return FaithfulnessResult(
            score=normalized,
            reason=f"Verified via Gemini Decisions ({self._settings.gemini_decisions_model}, confidence {conf_pct}%).",
            supported_claims=1 if normalized >= 0.75 else 0,
            total_claims=1,
        )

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

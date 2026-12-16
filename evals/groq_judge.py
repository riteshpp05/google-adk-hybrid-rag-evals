import json
import os
import re
from typing import TypeVar

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    BadRequestError,
    Groq,
    RateLimitError,
)
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()

T = TypeVar("T", bound=BaseModel)


def _clean_secret(value: str | None) -> str:
    cleaned = (value or "").strip()
    if not cleaned or cleaned.startswith("replace_with_"):
        return ""
    return cleaned


def _is_daily_rate_limit(exc: BaseException) -> bool:
    """Return True for daily/hard quota exhaustion where retrying the same model is futile."""
    response_text = ""
    resp = getattr(exc, "response", None)
    if resp is not None:
        response_text = getattr(resp, "text", "") or ""
    msg = f"{exc} {response_text}".lower()
    return (
        "requests per day" in msg
        or "(rpd)" in msg
        or "per_day" in msg
        or "daily limit" in msg
        or "quota exceeded for quota metric" in msg
        or "limit 0," in msg
    )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError):
        return not _is_daily_rate_limit(exc)
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        return True
    return bool(isinstance(exc, APIStatusError) and exc.status_code >= 500)


def _is_retryable_gemini_http(exc: BaseException) -> bool:
    import httpx

    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, TimeoutError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code == 429:
            return not _is_daily_rate_limit(exc)
        return code in {500, 502, 503, 504}
    return False


def _extract_gemini_text(payload: dict) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        return ""
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()


def _extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    raise ValueError(f"Groq judge returned non-JSON payload: {raw[:200]}")


class GroqDeepEvalJudge(DeepEvalBaseLLM):
    """DeepEval LLM judge with multi-model Groq failover and Gemini REST fallback."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        *,
        gemini_api_key: str | None = None,
        groq_fallback_models: list[str] | None = None,
        gemini_fallback_models: list[str] | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("GROQ_EVAL_JUDGE_MODEL", "openai/gpt-oss-120b")
        groq_key = _clean_secret(api_key if api_key is not None else os.getenv("GROQ_API_KEY", ""))
        gemini_key = _clean_secret(
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")
        )
        if not groq_key and not gemini_key:
            raise RuntimeError(
                "GROQ_API_KEY or GEMINI_API_KEY must be set to run DeepEval with GroqDeepEvalJudge."
            )
        self._sync_client = Groq(api_key=groq_key) if groq_key else None
        self._async_client = AsyncGroq(api_key=groq_key) if groq_key else None
        self._gemini_api_key = gemini_key

        default_groq_fallbacks = [
            m.strip()
            for m in os.getenv(
                "GROQ_EVAL_FALLBACK_MODELS",
                ",".join(
                    [
                        os.getenv("GROQ_ROUTER_MODEL", "openai/gpt-oss-20b"),
                        os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b"),
                    ]
                ),
            ).split(",")
            if m.strip()
        ]
        self._groq_models = list(
            dict.fromkeys(
                [
                    self.model_name,
                    *(groq_fallback_models if groq_fallback_models is not None else default_groq_fallbacks),
                ]
            )
        )

        default_gemini = [
            os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash"),
            os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"),
        ]
        self._gemini_models = list(
            dict.fromkeys(
                m.strip()
                for m in (
                    gemini_fallback_models if gemini_fallback_models is not None else default_gemini
                )
                if m.strip()
            )
        )
        self._last_used_model = (
            f"groq/{self.model_name}"
            if groq_key
            else f"gemini/{self._gemini_models[0]}"
        )
        self._cooldown_targets: set[tuple[str, str]] = set()
        self._gemini_semaphore: object | None = None

    def load_model(self) -> Groq:
        return self._sync_client

    def get_model_name(self) -> str:
        return f"groq/{self.model_name}"

    def _build_messages(self, prompt: str, schema: type[BaseModel] | None) -> list[dict[str, str]]:
        if schema is None:
            return [{"role": "user", "content": prompt}]
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        system = (
            "You are an automated evaluation judge. "
            "Respond ONLY with a single valid JSON object (no markdown or commentary) "
            "matching this exact JSON Schema:\n"
            f"{schema_json}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

    def _build_kwargs(
        self, prompt: str, schema: type[BaseModel] | None, *, json_mode: bool
    ) -> dict:
        kwargs: dict = {
            "model": self.model_name,
            "messages": self._build_messages(prompt, schema),
            "temperature": 0.0,
            "max_completion_tokens": 4096,
        }
        if "gpt-oss" in self.model_name:
            kwargs["reasoning_effort"] = "low"
        if schema is not None and json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _candidate_targets(self, *, is_async: bool) -> list[tuple[str, str]]:
        targets: list[tuple[str, str]] = []
        has_groq = self._async_client is not None if is_async else self._sync_client is not None
        if has_groq:
            targets.extend(("groq", model) for model in self._groq_models)
        if self._gemini_api_key:
            targets.extend(("gemini", model) for model in self._gemini_models)
        available = [t for t in targets if t not in self._cooldown_targets]
        return available or targets

    def _build_gemini_request(
        self, model: str, prompt: str, schema: type[T] | None
    ) -> tuple[str, dict[str, str], dict]:
        kwargs = self._build_kwargs(prompt, schema, json_mode=True)
        messages = kwargs.get("messages") or []
        sys_parts = [
            str(m["content"])
            for m in messages
            if m.get("role") == "system" and m.get("content")
        ]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        if not contents:
            contents = [{"role": "user", "parts": [{"text": prompt}]}]

        generation_config: dict = {"temperature": 0.0, "maxOutputTokens": 4096}
        if schema is not None:
            generation_config["responseMimeType"] = "application/json"

        body: dict = {"contents": contents, "generationConfig": generation_config}
        if sys_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": self._gemini_api_key,
            "Content-Type": "application/json",
        }
        return url, headers, body

    @staticmethod
    def _parse_judge_output(content: str, schema: type[T] | None) -> T | str:
        text = content.strip()
        if not text:
            raise ValueError("Judge returned empty response.")
        if schema is not None:
            return schema.model_validate(_extract_json(text))
        return text

    def _invoke_groq_sync(self, model: str, prompt: str, schema: type[T] | None) -> str:
        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0),
            retry=retry_if_exception(_is_retryable),
        )
        def _call(json_mode: bool):
            kwargs = self._build_kwargs(prompt, schema, json_mode=json_mode)
            kwargs["model"] = model
            return self._sync_client.chat.completions.create(**kwargs)

        try:
            resp = _call(json_mode=True)
        except BadRequestError:
            resp = _call(json_mode=False)
        return (resp.choices[0].message.content or "").strip()

    async def _invoke_groq_async(self, model: str, prompt: str, schema: type[T] | None) -> str:
        @retry(
            reraise=True,
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0),
            retry=retry_if_exception(_is_retryable),
        )
        async def _call(json_mode: bool):
            kwargs = self._build_kwargs(prompt, schema, json_mode=json_mode)
            kwargs["model"] = model
            return await self._async_client.chat.completions.create(**kwargs)

        try:
            resp = await _call(json_mode=True)
        except BadRequestError:
            resp = await _call(json_mode=False)
        return (resp.choices[0].message.content or "").strip()

    def _invoke_gemini_sync(self, model: str, prompt: str, schema: type[T] | None) -> str:
        import httpx

        url, headers, body = self._build_gemini_request(model, prompt, schema)

        @retry(
            reraise=True,
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=2.0, min=4.0, max=25.0),
            retry=retry_if_exception(_is_retryable_gemini_http),
        )
        def _call() -> dict:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                return resp.json()

        return _extract_gemini_text(_call())

    async def _invoke_gemini_async(self, model: str, prompt: str, schema: type[T] | None) -> str:
        import asyncio

        import httpx

        url, headers, body = self._build_gemini_request(model, prompt, schema)
        if self._gemini_semaphore is None:
            self._gemini_semaphore = asyncio.Semaphore(2)

        @retry(
            reraise=True,
            stop=stop_after_attempt(5),
            wait=wait_exponential(multiplier=2.0, min=4.0, max=25.0),
            retry=retry_if_exception(_is_retryable_gemini_http),
        )
        async def _call() -> dict:
            async with self._gemini_semaphore, httpx.AsyncClient(timeout=60.0) as client:  # type: ignore[union-attr]
                resp = await client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                return resp.json()

        return _extract_gemini_text(await _call())

    def generate(self, prompt: str, schema: type[T] | None = None) -> T | str:
        import logging

        last_exc: Exception | None = None
        for provider, model in self._candidate_targets(is_async=False):
            try:
                content = (
                    self._invoke_groq_sync(model, prompt, schema)
                    if provider == "groq"
                    else self._invoke_gemini_sync(model, prompt, schema)
                )
                result = self._parse_judge_output(content, schema)
                self._last_used_model = f"{provider}/{model}"
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_daily_rate_limit(exc):
                    self._cooldown_targets.add((provider, model))
                logging.getLogger(__name__).warning(
                    "DeepEval judge %s/%s failed (%s); falling back to next candidate.",
                    provider,
                    model,
                    exc,
                )
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No judge provider configured for GroqDeepEvalJudge.")

    async def a_generate(self, prompt: str, schema: type[T] | None = None) -> T | str:
        import logging

        last_exc: Exception | None = None
        for provider, model in self._candidate_targets(is_async=True):
            try:
                content = (
                    await self._invoke_groq_async(model, prompt, schema)
                    if provider == "groq"
                    else await self._invoke_gemini_async(model, prompt, schema)
                )
                result = self._parse_judge_output(content, schema)
                self._last_used_model = f"{provider}/{model}"
                return result
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_daily_rate_limit(exc):
                    self._cooldown_targets.add((provider, model))
                logging.getLogger(__name__).warning(
                    "DeepEval judge %s/%s failed (%s); falling back to next candidate.",
                    provider,
                    model,
                    exc,
                )
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No judge provider configured for GroqDeepEvalJudge.")

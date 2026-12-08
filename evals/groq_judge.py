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


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    return bool(isinstance(exc, APIStatusError) and exc.status_code >= 500)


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
    """DeepEval custom LLM judge backed by Groq Chat Completions (sync + async + schema)."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv("GROQ_EVAL_JUDGE_MODEL", "openai/gpt-oss-120b")
        resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
        if not resolved_key:
            raise RuntimeError("GROQ_API_KEY must be set to run DeepEval with GroqDeepEvalJudge.")
        self._sync_client = Groq(api_key=resolved_key)
        self._async_client = AsyncGroq(api_key=resolved_key)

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

    def generate(self, prompt: str, schema: type[T] | None = None) -> T | str:
        @retry(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
            retry=retry_if_exception(_is_retryable),
        )
        def _call(json_mode: bool):
            return self._sync_client.chat.completions.create(
                **self._build_kwargs(prompt, schema, json_mode=json_mode)
            )

        try:
            resp = _call(json_mode=True)
        except BadRequestError:
            resp = _call(json_mode=False)

        content = (resp.choices[0].message.content or "").strip()
        if schema is not None:
            return schema.model_validate(_extract_json(content))
        return content

    async def a_generate(self, prompt: str, schema: type[T] | None = None) -> T | str:
        @retry(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=1.0, min=1.0, max=12.0),
            retry=retry_if_exception(_is_retryable),
        )
        async def _call(json_mode: bool):
            return await self._async_client.chat.completions.create(
                **self._build_kwargs(prompt, schema, json_mode=json_mode)
            )

        try:
            resp = await _call(json_mode=True)
        except BadRequestError:
            resp = await _call(json_mode=False)

        content = (resp.choices[0].message.content or "").strip()
        if schema is not None:
            return schema.model_validate(_extract_json(content))
        return content

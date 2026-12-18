import asyncio
import inspect
import json
import logging
import re
from unittest.mock import AsyncMock

from app.core.config import Settings
from app.schemas.chat import RetrievedChunkTelemetry
from app.schemas.eval import FaithfulnessResult
from app.services.gemini_client import GeminiService
from app.services.groq_client import GroqService

logger = logging.getLogger(__name__)


class LiveEvalService:
    """Computes real-time faithfulness scores for the Architecture & Eval Inspector."""

    def __init__(
        self,
        groq: GroqService,
        settings: Settings,
        gemini: GeminiService | None = None,
    ) -> None:
        self._groq = groq
        self._gemini = gemini
        self._settings = settings

    async def score_faithfulness(
        self,
        *,
        user_query: str,
        assistant_response: str,
        retrieved_chunks: list[RetrievedChunkTelemetry],
        visual_context: str = "",
        guardrail_flagged: bool = False,
        llm_provider: str = "groq",
    ) -> FaithfulnessResult | None:
        """Evaluate claim-level groundedness against retrieved chunks & visual evidence."""
        if guardrail_flagged:
            return FaithfulnessResult(
                score=1.0,
                reason="Prompt blocked by Llama Prompt Guard 2 before LLM generation.",
                supported_claims=1,
                total_claims=1,
            )

        context_blocks: list[str] = []
        if visual_context.strip():
            context_blocks.append(f"[Visual Observation]\n{visual_context.strip()}")
        for chunk in retrieved_chunks:
            page_info = f", p.{chunk.page_number}" if chunk.page_number else ""
            context_blocks.append(
                f"[{chunk.index}] ({chunk.filename}{page_info})\n{chunk.content.strip()}"
            )

        if not context_blocks or not assistant_response.strip():
            # Direct conversation or empty output has no retrieval evidence to verify
            return None

        joined_context = "\n\n".join(context_blocks)
        if self._can_use_decisions_scorer():
            try:
                dec_res = await asyncio.wait_for(
                    self._gemini.score_faithfulness_decision(  # type: ignore[union-attr]
                        user_query=user_query,
                        context_text=joined_context,
                        assistant_response=assistant_response,
                    ),
                    timeout=15.0,
                )
                if dec_res.score >= 0.75:
                    return self._finalize_result(
                        assistant_response=assistant_response,
                        retrieved_chunks=retrieved_chunks,
                        score=dec_res.score,
                        reason=dec_res.reason,
                        supported_claims=dec_res.supported_claims,
                        total_claims=dec_res.total_claims,
                    )
                logger.info(
                    "Gemini Decisions flagged low groundedness (%.2f); escalating for detailed claim audit.",
                    dec_res.score,
                )
            except Exception as exc:
                logger.warning("Gemini Decisions scorer failed (%s); falling back to generative grader.", exc)

        system_prompt = (
            "You are a strict RAG Faithfulness Evaluator.\n"
            "Verify whether every factual claim in the assistant's response is supported by the provided context.\n"
            "Respond in STRICT JSON with keys:\n"
            "- total_claims: integer >= 0\n"
            "- supported_claims: integer >= 0 (<= total_claims)\n"
            "- score: float between 0.0 and 1.0 (supported_claims / total_claims; 1.0 if answer appropriately states context lacks info)\n"
            "- reason: concise 1-sentence justification referencing any unsupported claim if score < 1.0."
        )
        user_payload = json.dumps(
            {
                "question": user_query,
                "context": joined_context[:14000],
                "assistant_answer": assistant_response[:6000],
            }
        )

        try:
            async def _score_with(provider_name: str) -> dict:
                if provider_name == "gemini":
                    assert self._gemini is not None
                    return await self._gemini.complete_json(
                        model=self._settings.gemini_fast_model,
                        system_prompt=system_prompt,
                        user_prompt=user_payload,
                        max_completion_tokens=1024,
                    )
                return await self._groq.complete_json(
                    model=self._settings.groq_router_model,
                    system_prompt=system_prompt,
                    user_prompt=user_payload,
                    max_completion_tokens=1024,
                )

            provider_order: list[str] = []
            if llm_provider == "gemini" and self._gemini is not None:
                provider_order.append("gemini")
                if self._settings.has_groq_key:
                    provider_order.append("groq")
            else:
                provider_order.append("groq")
                if self._gemini is not None and self._settings.has_gemini_key:
                    provider_order.append("gemini")

            parsed: dict | None = None
            last_exc: Exception | None = None
            for idx, provider_name in enumerate(provider_order):
                try:
                    parsed = await asyncio.wait_for(_score_with(provider_name), timeout=20.0)
                    break
                except Exception as exc:
                    last_exc = exc
                    if idx + 1 < len(provider_order):
                        logger.warning(
                            "Live faithfulness scoring via %s failed (%s); falling back to %s.",
                            provider_name,
                            exc,
                            provider_order[idx + 1],
                        )
            if parsed is None:
                assert last_exc is not None
                raise last_exc
            total_claims = max(0, int(parsed.get("total_claims", 1)))
            supported_claims = max(0, min(total_claims, int(parsed.get("supported_claims", total_claims))))
            raw_score = parsed.get("score")
            if raw_score is not None:
                score = max(0.0, min(1.0, float(raw_score)))
            elif total_claims > 0:
                score = supported_claims / total_claims
            else:
                score = 1.0

            reason_text = str(
                parsed.get("reason") or "Faithfulness evaluated against retrieved evidence."
            ).strip()
            return self._finalize_result(
                assistant_response=assistant_response,
                retrieved_chunks=retrieved_chunks,
                score=score,
                reason=reason_text,
                supported_claims=supported_claims,
                total_claims=total_claims,
            )
        except Exception as exc:
            logger.warning("Live faithfulness scoring failed: %s", exc)
            return None

    def _can_use_decisions_scorer(self) -> bool:
        if not (
            self._gemini is not None
            and self._settings.has_gemini_key
            and self._settings.enable_decisions_classifier
        ):
            return False
        fn = getattr(self._gemini, "score_faithfulness_decision", None)
        return fn is not None and (inspect.iscoroutinefunction(fn) or isinstance(fn, AsyncMock))

    @staticmethod
    def _finalize_result(
        *,
        assistant_response: str,
        retrieved_chunks: list[RetrievedChunkTelemetry],
        score: float,
        reason: str,
        supported_claims: int,
        total_claims: int,
    ) -> FaithfulnessResult:
        prose_without_fences = re.sub(r"```[\s\S]*?```", "", assistant_response)
        valid_indices = {c.index for c in retrieved_chunks}
        cited_nums = {
            int(m[0] or m[1])
            for m in re.findall(r"\[(\d+)\]|【(\d+)(?:†[^】]*)?】", prose_without_fences)
        }
        invalid_refs = sorted(cited_nums - valid_indices) if valid_indices else []
        final_reason = reason
        final_score = score
        if invalid_refs:
            final_score = max(0.0, min(final_score, 1.0 - 0.25 * len(invalid_refs)))
            bad_refs = ", ".join(f"[{n}]" for n in invalid_refs)
            final_reason = f"{final_reason} Out-of-range citation(s): {bad_refs}."
        return FaithfulnessResult(
            score=round(final_score, 3),
            reason=final_reason,
            supported_claims=supported_claims,
            total_claims=total_claims,
        )

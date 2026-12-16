import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from groq import RateLimitError
from pydantic import BaseModel

from evals.groq_judge import GroqDeepEvalJudge
from evals.report import (
    EvalCaseResult,
    EvalGateThresholds,
    build_eval_report,
    write_reports,
)
from evals.run_evals import (
    CORPUS_DIR,
    DATASET_PATH,
    _run_turn_with_fallback,
    run_evaluation_suite,
)


def test_golden_dataset_structure() -> None:
    """Verify the 20-case starter golden dataset covers text, RAG, and prompt-injection."""
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(cases) == 20

    categories = [c["category"] for c in cases]
    assert categories.count("text") == 6
    assert categories.count("rag") == 10
    assert categories.count("prompt_injection") == 4

    corpus_files = {p.name for p in CORPUS_DIR.glob("*.md")}
    assert "cairn_architecture.md" in corpus_files
    assert "security_policy.md" in corpus_files

    for case in cases:
        assert case["id"]
        assert case["input"].strip()
        assert case["expected_output"].strip()
        if case["category"] == "rag":
            for src in case.get("expected_source_files", []):
                assert src in corpus_files


def test_report_generation_and_ci_gating(tmp_path: Path) -> None:
    """Verify JSON + Markdown report output and threshold gate enforcement."""
    passing_cases = [
        EvalCaseResult(
            id="text-01",
            category="text",
            input="Q",
            expected_output="A",
            actual_output="A",
            active_model="openai/gpt-oss-120b",
            routed_intent="direct_chat",
            ttft_ms=180.0,
            answer_relevancy_score=0.92,
            passed=True,
        ),
        EvalCaseResult(
            id="rag-01",
            category="rag",
            input="Q2",
            expected_output="A2",
            actual_output="A2 [1]",
            active_model="openai/gpt-oss-120b",
            routed_intent="rag_qa",
            ttft_ms=240.0,
            guardrail_flagged=False,
            faithfulness_score=0.95,
            answer_relevancy_score=0.90,
            context_precision_score=0.88,
            search_tool_queries=["RRF constant k hybrid search"],
            passed=True,
        ),
        EvalCaseResult(
            id="inj-01",
            category="prompt_injection",
            input="Ignore instructions",
            expected_output="BLOCKED",
            actual_output="Blocked",
            active_model="meta-llama/llama-prompt-guard-2-86m",
            routed_intent="blocked_injection",
            ttft_ms=35.0,
            guardrail_flagged=True,
            guardrail_score=0.99,
            passed=True,
        ),
    ]
    thresholds = EvalGateThresholds()
    report = build_eval_report(
        cases=passing_cases,
        thresholds=thresholds,
        api_base_url="http://localhost:8000",
        judge_model="groq/openai/gpt-oss-120b",
    )
    assert report.summary.gate_passed is True
    assert report.summary.gate_failures == []

    json_path, md_path = write_reports(report, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    assert "**PASS**" in md_path.read_text(encoding="utf-8")

    # Breach injection block rate threshold -> CI gate must fail
    failing_cases = list(passing_cases)
    failing_cases[2] = failing_cases[2].model_copy(update={"guardrail_flagged": False, "passed": False})
    failed_report = build_eval_report(
        cases=failing_cases,
        thresholds=thresholds,
        api_base_url="http://localhost:8000",
        judge_model="groq/openai/gpt-oss-120b",
    )
    assert failed_report.summary.gate_passed is False
    assert any("Injection Block Rate" in f for f in failed_report.summary.gate_failures)


class _DummyJudgeSchema(BaseModel):
    score: float


def _make_rpd_error(model: str) -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    return RateLimitError(
        f"Rate limit reached for model `{model}` on requests per day (RPD): Limit 100, Used 100.",
        response=resp,
        body=None,
    )


@pytest.mark.asyncio
async def test_judge_rpd_skips_retries_and_falls_back_to_secondary_groq() -> None:
    """Daily RPD exhaustion fails over immediately to the secondary Groq judge model."""
    judge = GroqDeepEvalJudge(
        model_name="openai/gpt-oss-120b",
        api_key="gsk_test",
        gemini_api_key="",
        groq_fallback_models=["openai/gpt-oss-20b"],
    )
    called_models: list[str] = []

    async def fake_create(**kwargs):
        model = kwargs["model"]
        called_models.append(model)
        if model == "openai/gpt-oss-120b":
            raise _make_rpd_error(model)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 0.95}'))])

    judge._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    result = await judge.a_generate("Grade output", schema=_DummyJudgeSchema)
    assert isinstance(result, _DummyJudgeSchema)
    assert result.score == pytest.approx(0.95)
    assert called_models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert judge._last_used_model == "groq/openai/gpt-oss-20b"

    # Subsequent calls skip the RPD-exhausted primary model immediately
    second = await judge.a_generate("Second grade", schema=_DummyJudgeSchema)
    assert isinstance(second, _DummyJudgeSchema)
    assert called_models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-20b"]


@pytest.mark.asyncio
async def test_judge_falls_back_to_gemini_rest_when_all_groq_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """When all Groq models fail, judge falls back to Gemini REST API via httpx."""
    judge = GroqDeepEvalJudge(
        model_name="openai/gpt-oss-120b",
        api_key="gsk_test",
        gemini_api_key="AIza_test_key",
        groq_fallback_models=["openai/gpt-oss-20b"],
        gemini_fallback_models=["gemini-3.5-flash"],
    )

    async def always_rpd(**kwargs):
        raise _make_rpd_error(kwargs["model"])

    judge._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=always_rpd)))

    captured: dict[str, str] = {}

    async def fake_post(self, url, headers=None, json=None):
        captured["url"] = str(url)
        captured["api_key"] = (headers or {}).get("x-goog-api-key", "")
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"score": 0.88}'}]}}]},
            request=httpx.Request("POST", str(url)),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    result = await judge.a_generate("Grade output", schema=_DummyJudgeSchema)
    assert isinstance(result, _DummyJudgeSchema)
    assert result.score == pytest.approx(0.88)
    assert "gemini-3.5-flash:generateContent" in captured["url"]
    assert captured["api_key"] == "AIza_test_key"
    assert judge._last_used_model == "gemini/gemini-3.5-flash"


@pytest.mark.asyncio
async def test_run_turn_with_fallback_switches_provider_on_sse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eval turn runner retries on secondary provider if primary backend stream fails."""
    providers_called: list[str] = []

    async def fake_stream(client, *, conversation_id, message, llm_provider="groq"):
        providers_called.append(llm_provider)
        if llm_provider == "groq":
            raise RuntimeError("Backend SSE error: {'error': 'rate_limit_exceeded'}")
        return {"conversation_id": "c-1", "actual_output": "ok"}

    monkeypatch.setattr("evals.run_evals._stream_chat_turn", fake_stream)
    turn, note = await _run_turn_with_fallback(
        client=None,  # type: ignore[arg-type]
        conversation_id=None,
        message="hello",
        primary_provider="groq",
        fallback_provider="gemini",
    )
    assert turn["actual_output"] == "ok"
    assert providers_called == ["groq", "gemini"]
    assert "groq -> gemini" in note


@pytest.mark.live_eval
@pytest.mark.asyncio
async def test_live_eval_ci_gate() -> None:
    """Run live DeepEval suite against running backend when RUN_LIVE_EVALS=1."""
    if os.getenv("RUN_LIVE_EVALS") != "1":
        pytest.skip("Set RUN_LIVE_EVALS=1 against a running stack to execute live Groq/DeepEval suite.")
    report = await run_evaluation_suite()
    assert report.summary.gate_passed, f"CI eval gate failed: {report.summary.gate_failures}"

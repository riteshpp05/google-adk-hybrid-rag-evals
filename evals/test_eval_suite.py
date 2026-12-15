import json
import os
from pathlib import Path

import pytest

from evals.report import (
    EvalCaseResult,
    EvalGateThresholds,
    build_eval_report,
    write_reports,
)
from evals.run_evals import CORPUS_DIR, DATASET_PATH, run_evaluation_suite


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


@pytest.mark.live_eval
@pytest.mark.asyncio
async def test_live_eval_ci_gate() -> None:
    """Run live DeepEval suite against running backend when RUN_LIVE_EVALS=1."""
    if os.getenv("RUN_LIVE_EVALS") != "1":
        pytest.skip("Set RUN_LIVE_EVALS=1 against a running stack to execute live Groq/DeepEval suite.")
    report = await run_evaluation_suite()
    assert report.summary.gate_passed, f"CI eval gate failed: {report.summary.gate_failures}"

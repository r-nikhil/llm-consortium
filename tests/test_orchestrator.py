from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_consortium import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MODELS,
    CandidateAnswer,
    ConsortiumOrchestrator,
    ConsortiumProviderError,
    JudgeAnswer,
)
from tests.fakes import FakeOpenAIClient, FakeOutcome, candidate, judge


def successful_members() -> dict[str, FakeOutcome]:
    return {
        model: FakeOutcome(candidate(f"Answer from {model}"))
        for model in DEFAULT_MODELS
    }


@pytest.mark.asyncio
async def test_runs_three_members_in_parallel_then_judges() -> None:
    fake = FakeOpenAIClient(
        successful_members(),
        [FakeOutcome(judge(confidence=0.92))],
        member_delay=0.03,
    )
    orchestrator = ConsortiumOrchestrator(client=fake)

    result = await orchestrator.orchestrate("Compare these answers")

    assert len(result["model_responses"]) == 3
    assert all(item["status"] == "completed" for item in result["model_responses"])
    assert result["synthesis"]["synthesis"] == "Synthesized answer"
    assert result["metadata"] == {
        **result["metadata"],
        "models_used": list(DEFAULT_MODELS),
        "judge_model": DEFAULT_JUDGE_MODEL,
        "iteration_count": 1,
        "confidence_threshold": 0.8,
        "stop_reason": "confidence_threshold_met",
        "failed_models": [],
        "api_calls_attempted": 4,
        "api_calls_succeeded": 4,
        "usage": {
            "input_tokens": 40,
            "cached_tokens": 8,
            "output_tokens": 20,
            "reasoning_tokens": 4,
            "total_tokens": 60,
        },
    }
    assert result["metadata"]["timestamp"].endswith("+00:00")
    assert result["metadata"]["elapsed_ms"] >= 0

    calls = fake.responses.calls
    assert len(calls) == 4
    assert all(call["store"] is False for call in calls)
    assert all(call["reasoning"] == {"effort": "low"} for call in calls[:3])
    assert all(call["text"] == {"verbosity": "low"} for call in calls[:3])
    assert calls[3]["reasoning"] == {"effort": "medium"}
    assert calls[3]["text"] == {"verbosity": "medium"}
    assert max(fake.responses.member_start_times) - min(
        fake.responses.member_start_times
    ) < 0.02


@pytest.mark.asyncio
async def test_allows_one_failed_member_and_reports_partial_result(
    caplog: pytest.LogCaptureFixture,
) -> None:
    members: dict[str, FakeOutcome | Exception] = successful_members()
    members[DEFAULT_MODELS[2]] = RuntimeError("provider detail must stay internal")
    fake = FakeOpenAIClient(members, [FakeOutcome(judge())])

    result = await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert result["model_responses"][2]["status"] == "failed"
    assert result["model_responses"][2]["error"] == (
        "This model did not return a usable response."
    )
    assert "provider detail" not in str(result)
    assert "provider detail" not in caplog.text
    assert result["metadata"]["failed_models"] == [DEFAULT_MODELS[2]]
    assert result["metadata"]["api_calls_succeeded"] == 3


@pytest.mark.asyncio
async def test_rejects_a_result_without_two_member_quorum() -> None:
    members: dict[str, FakeOutcome | Exception] = {
        DEFAULT_MODELS[0]: FakeOutcome(candidate()),
        DEFAULT_MODELS[1]: RuntimeError("failed"),
        DEFAULT_MODELS[2]: RuntimeError("failed"),
    }
    fake = FakeOpenAIClient(members, [FakeOutcome(judge())])

    with pytest.raises(ConsortiumProviderError, match="quorum"):
        await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert len(fake.responses.calls) == 3


@pytest.mark.asyncio
async def test_runs_refinement_iteration_only_when_judge_requests_it() -> None:
    fake = FakeOpenAIClient(
        successful_members(),
        [
            FakeOutcome(
                judge(
                    confidence=0.4,
                    needs_iteration=True,
                    refinement_areas=["Address the edge case"],
                )
            ),
            FakeOutcome(judge(confidence=0.91)),
        ],
    )

    result = await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert result["metadata"]["iteration_count"] == 2
    assert result["metadata"]["api_calls_attempted"] == 8
    assert result["metadata"]["stop_reason"] == "confidence_threshold_met"
    assert len(result["iterations"]) == 2
    second_round_inputs = [call["input"] for call in fake.responses.calls[4:7]]
    assert all("Address the edge case" in prompt for prompt in second_round_inputs)


@pytest.mark.asyncio
async def test_stops_when_judge_does_not_request_iteration() -> None:
    fake = FakeOpenAIClient(
        successful_members(),
        [FakeOutcome(judge(confidence=0.4, needs_iteration=False))],
    )

    result = await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert result["metadata"]["iteration_count"] == 1
    assert result["metadata"]["stop_reason"] == "judge_complete"


@pytest.mark.asyncio
async def test_reports_max_iteration_stop() -> None:
    refinement = ["Add another perspective"]
    fake = FakeOpenAIClient(
        successful_members(),
        [
            FakeOutcome(
                judge(
                    confidence=0.4,
                    needs_iteration=True,
                    refinement_areas=refinement,
                )
            ),
            FakeOutcome(
                judge(
                    confidence=0.5,
                    needs_iteration=True,
                    refinement_areas=refinement,
                )
            ),
        ],
    )

    result = await ConsortiumOrchestrator(
        client=fake,
        max_iterations=2,
    ).orchestrate("Prompt")

    assert result["metadata"]["iteration_count"] == 2
    assert result["metadata"]["stop_reason"] == "max_iterations_reached"


@pytest.mark.asyncio
async def test_rejects_refusal_and_incomplete_outputs() -> None:
    members = successful_members()
    members[DEFAULT_MODELS[1]] = FakeOutcome(candidate(), refusal=True)
    fake = FakeOpenAIClient(members, [FakeOutcome(judge())])

    result = await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert result["model_responses"][1]["status"] == "refused"


@pytest.mark.asyncio
async def test_surfaces_judge_failure_as_provider_error() -> None:
    fake = FakeOpenAIClient(
        successful_members(),
        [RuntimeError("raw upstream detail")],
    )

    with pytest.raises(ConsortiumProviderError) as raised:
        await ConsortiumOrchestrator(client=fake).orchestrate("Prompt")

    assert "raw upstream detail" not in str(raised.value)


def test_validates_configuration_and_structured_contracts() -> None:
    with pytest.raises(ValueError, match="At least two"):
        ConsortiumOrchestrator(models=["gpt-5.6-sol"], client=object())
    with pytest.raises(ValueError, match="confidence_threshold"):
        ConsortiumOrchestrator(confidence_threshold=1.1, client=object())
    with pytest.raises(ValueError, match="max_iterations"):
        ConsortiumOrchestrator(max_iterations=0, client=object())

    with pytest.raises(ValidationError):
        CandidateAnswer(
            answer="",
            key_points=[],
            assumptions=[],
            uncertainties=[],
            confidence=2,
        )
    with pytest.raises(ValidationError, match="refinement_areas"):
        JudgeAnswer(
            synthesis="Answer",
            analysis=["Analysis"],
            dissent=[],
            confidence=0.4,
            needs_iteration=True,
            refinement_areas=[],
        )

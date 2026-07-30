from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from llm_consortium import CandidateAnswer, JudgeAnswer


@dataclass
class FakeOutcome:
    parsed: CandidateAnswer | JudgeAnswer | None
    status: str = "completed"
    refusal: bool = False


class FakeResponse:
    def __init__(
        self,
        model: str,
        outcome: FakeOutcome,
        call_number: int,
    ) -> None:
        self.id = f"resp_test_{call_number}"
        self.model = model
        self.status = outcome.status
        self.output_parsed = outcome.parsed
        self.output = []
        if outcome.refusal:
            refusal = SimpleNamespace(type="refusal", refusal="No")
            self.output = [SimpleNamespace(content=[refusal])]

        self.usage = SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            input_tokens_details=SimpleNamespace(cached_tokens=2),
            output_tokens_details=SimpleNamespace(reasoning_tokens=1),
        )


class FakeResponses:
    def __init__(
        self,
        member_outcomes: dict[str, FakeOutcome | Exception],
        judge_outcomes: list[FakeOutcome | Exception],
        *,
        member_delay: float = 0,
    ) -> None:
        self.member_outcomes = member_outcomes
        self.judge_outcomes = list(judge_outcomes)
        self.member_delay = member_delay
        self.calls: list[dict[str, Any]] = []
        self.member_start_times: list[float] = []

    async def parse(self, **kwargs: Any) -> FakeResponse:
        self.calls.append(kwargs)
        model = str(kwargs["model"])
        text_format = kwargs["text_format"]

        if text_format is CandidateAnswer:
            self.member_start_times.append(asyncio.get_running_loop().time())
            if self.member_delay:
                await asyncio.sleep(self.member_delay)
            outcome = self.member_outcomes[model]
        elif text_format is JudgeAnswer:
            outcome = self.judge_outcomes.pop(0)
        else:
            raise AssertionError(f"Unexpected text format: {text_format}")

        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(model, outcome, len(self.calls))


class FakeOpenAIClient:
    def __init__(
        self,
        member_outcomes: dict[str, FakeOutcome | Exception],
        judge_outcomes: list[FakeOutcome | Exception],
        *,
        member_delay: float = 0,
    ) -> None:
        self.responses = FakeResponses(
            member_outcomes,
            judge_outcomes,
            member_delay=member_delay,
        )


def candidate(
    answer: str = "Candidate answer",
    confidence: float = 0.75,
) -> CandidateAnswer:
    return CandidateAnswer(
        answer=answer,
        key_points=["Key point"],
        assumptions=[],
        uncertainties=[],
        confidence=confidence,
    )


def judge(
    *,
    confidence: float = 0.9,
    needs_iteration: bool = False,
    refinement_areas: list[str] | None = None,
) -> JudgeAnswer:
    return JudgeAnswer(
        synthesis="Synthesized answer",
        analysis=["Compared all successful candidates"],
        dissent=[],
        confidence=confidence,
        needs_iteration=needs_iteration,
        refinement_areas=refinement_areas or [],
    )

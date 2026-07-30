from __future__ import annotations

from typing import Any

import pytest

import main
from llm_consortium import ConsortiumProviderError


def successful_result() -> dict[str, Any]:
    return {
        "original_prompt": "Prompt",
        "model_responses": [],
        "synthesis": {
            "status": "completed",
            "synthesis": "Answer",
            "analysis": ["Analysis"],
            "dissent": [],
            "confidence": 0.9,
            "needs_iteration": False,
            "refinement_areas": [],
        },
        "iterations": [],
        "metadata": {
            "models_used": list(main.DEFAULT_MODELS),
            "judge_model": main.DEFAULT_JUDGE_MODEL,
            "iteration_count": 1,
            "stop_reason": "confidence_threshold_met",
            "api_calls_attempted": 4,
            "api_calls_succeeded": 4,
            "failed_models": [],
            "elapsed_ms": 10,
            "usage": {"total_tokens": 20},
        },
    }


class StubOrchestrator:
    def __init__(
        self,
        result: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error

    async def orchestrate(self, _prompt: str) -> dict[str, Any]:
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result


@pytest.fixture
def client() -> Any:
    main.app.config.update(TESTING=True)
    return main.app.test_client()


def test_homepage_renders_current_openai_configuration(client: Any) -> None:
    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert all(model in html for model in main.DEFAULT_MODELS)
    assert main.DEFAULT_JUDGE_MODEL in html
    assert "Anthropic" not in html
    assert "Thought process" not in html
    assert html.count("<h1>") == 1
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]


@pytest.mark.parametrize(
    ("kwargs", "expected_status"),
    [
        ({}, 400),
        ({"data": "not json", "content_type": "text/plain"}, 400),
        ({"json": {}}, 400),
        ({"json": {"prompt": None}}, 400),
        ({"json": {"prompt": "   "}}, 400),
        ({"json": {"prompt": "x" * (main.MAX_PROMPT_CHARS + 1)}}, 413),
    ],
)
def test_rejects_invalid_prompts(
    client: Any,
    kwargs: dict[str, Any],
    expected_status: int,
) -> None:
    response = client.post("/process", **kwargs)
    assert response.status_code == expected_status
    assert response.get_json()["success"] is False


def test_requires_only_openai_key(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    response = client.post("/process", json={"prompt": "Hello"})

    assert response.status_code == 503
    assert response.get_json() == {
        "success": False,
        "error": "OPENAI_API_KEY is not configured on this local server.",
    }


def test_success_does_not_log_prompt_content(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_prompt = "private user prompt that must not enter logs"
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(
        main,
        "build_orchestrator",
        lambda: StubOrchestrator(successful_result()),
    )

    with caplog.at_level("INFO"):
        response = client.post("/process", json={"prompt": secret_prompt})

    assert response.status_code == 200
    assert response.get_json()["success"] is True
    assert secret_prompt not in caplog.text
    assert "Anthropic" not in caplog.text


def test_provider_error_is_sanitized(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(
        main,
        "build_orchestrator",
        lambda: StubOrchestrator(
            error=ConsortiumProviderError("raw provider response and identifiers")
        ),
    )

    response = client.post("/process", json={"prompt": "Hello"})
    body = response.get_data(as_text=True)

    assert response.status_code == 502
    assert "raw provider" not in body
    assert response.get_json()["error"] == (
        "The model consortium could not complete this request. Try again."
    )


def test_request_body_limit_returns_json(client: Any) -> None:
    response = client.post(
        "/process",
        data="x" * (main.app.config["MAX_CONTENT_LENGTH"] + 1),
        content_type="application/json",
    )

    assert response.status_code == 413
    assert response.get_json() == {
        "success": False,
        "error": "The request is too large.",
    }


def test_environment_overrides_are_rendered(
    client: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONSORTIUM_MODELS", "model-a,model-b,model-c")
    monkeypatch.setenv("CONSORTIUM_JUDGE_MODEL", "judge-a")
    monkeypatch.setenv("CONSORTIUM_MAX_ITERATIONS", "2")
    monkeypatch.setenv("CONSORTIUM_CONFIDENCE_THRESHOLD", "0.7")

    html = client.get("/").get_data(as_text=True)

    assert all(value in html for value in ("model-a", "model-b", "model-c"))
    assert "judge-a" in html
    assert "02 max" in html
    assert "70% confidence" in html

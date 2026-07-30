from __future__ import annotations

import logging
import os
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from llm_consortium import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_MODELS,
    ConsortiumConfigurationError,
    ConsortiumOrchestrator,
    ConsortiumProviderError,
)

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
for noisy_logger in ("openai", "httpx", "httpcore"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

MAX_PROMPT_CHARS = 6_000


def _configured_models() -> tuple[str, ...]:
    configured = os.environ.get("CONSORTIUM_MODELS", "")
    if not configured.strip():
        return DEFAULT_MODELS
    models = tuple(model.strip() for model in configured.split(",") if model.strip())
    return models or DEFAULT_MODELS


def _configured_judge() -> str:
    return os.environ.get("CONSORTIUM_JUDGE_MODEL", DEFAULT_JUDGE_MODEL).strip()


def _configured_max_iterations() -> int:
    try:
        return max(1, min(3, int(os.environ.get("CONSORTIUM_MAX_ITERATIONS", "3"))))
    except ValueError:
        return 3


def _configured_confidence_threshold() -> float:
    try:
        threshold = float(os.environ.get("CONSORTIUM_CONFIDENCE_THRESHOLD", "0.8"))
    except ValueError:
        return 0.8
    return min(1, max(0, threshold))


def build_orchestrator() -> ConsortiumOrchestrator:
    """Build a request-scoped orchestrator from local environment settings."""
    return ConsortiumOrchestrator(
        models=_configured_models(),
        arbiter=_configured_judge(),
        confidence_threshold=_configured_confidence_threshold(),
        max_iterations=_configured_max_iterations(),
    )


@app.after_request
def add_security_headers(response: Any) -> Any:
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "base-uri 'none'; "
        "connect-src 'self'; "
        "font-src 'self' https://fonts.gstatic.com; "
        "form-action 'self'; "
        "frame-ancestors 'none'; "
        "img-src 'self' data:; "
        "script-src 'self' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net "
        "https://fonts.googleapis.com"
    )
    response.headers["Permissions-Policy"] = (
        "camera=(), geolocation=(), microphone=(), payment=()"
    )
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error: RequestEntityTooLarge) -> tuple[Any, int]:
    return jsonify({"success": False, "error": "The request is too large."}), 413


@app.get("/")
def index() -> str:
    """Render the local consortium interface."""
    return render_template(
        "index.html",
        models=_configured_models(),
        judge_model=_configured_judge(),
        max_iterations=_configured_max_iterations(),
        confidence_threshold=_configured_confidence_threshold(),
    )


@app.post("/process")
async def process_prompt() -> tuple[Any, int] | Any:
    """Run one prompt through the complete OpenAI-only consortium."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "error": "A JSON prompt is required."}), 400

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return jsonify({"success": False, "error": "Enter a prompt to continue."}), 400

    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_CHARS:
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        f"Prompts must be {MAX_PROMPT_CHARS:,} characters or less."
                    ),
                }
            ),
            413,
        )

    if not os.environ.get("OPENAI_API_KEY"):
        return (
            jsonify(
                {
                    "success": False,
                    "error": "OPENAI_API_KEY is not configured on this local server.",
                }
            ),
            503,
        )

    logger.info("Processing consortium prompt (%s characters)", len(prompt))

    try:
        result = await build_orchestrator().orchestrate(prompt)
    except ConsortiumConfigurationError:
        logger.warning("The consortium is not configured")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "The local consortium is not configured correctly.",
                }
            ),
            503,
        )
    except ConsortiumProviderError:
        logger.warning("The consortium could not produce a valid synthesis")
        return (
            jsonify(
                {
                    "success": False,
                    "error": (
                        "The model consortium could not complete this request. "
                        "Try again."
                    ),
                }
            ),
            502,
        )
    except Exception:
        logger.error("Unexpected consortium failure")
        return (
            jsonify(
                {
                    "success": False,
                    "error": "An unexpected local server error occurred.",
                }
            ),
            500,
        )

    logger.info(
        "Consortium completed after %s iteration(s)",
        result["metadata"]["iteration_count"],
    )
    return jsonify({"success": True, "result": result})


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
        use_reloader=False,
    )

# LLM Consortium

LLM Consortium is a local Flask application that sends one prompt to three
OpenAI models in parallel and asks a separate OpenAI judge call to synthesize
the strongest answer. The interface is plain HTML, CSS, and JavaScript; API
credentials and model orchestration remain on the Python server.

> **Project status:** The Replit deployment has been retired. This repository
> is public source code and is not currently hosted as a live application.

The interface follows the neo-brutalist design language used by
[CompareVoiceAI](https://comparevoiceai.com): a solid gray canvas, square white
panels, heavy black borders, hard offset shadows, mono headings, and purple,
yellow, and teal accents.

## How the consortium works

The default contributors are:

- `gpt-5.6-sol` — quality-first answer
- `gpt-5.6-terra` — balanced answer
- `gpt-5.6-luna` — efficient alternative answer

`gpt-5.6-sol` then judges the successful candidates. The app uses OpenAI's
Responses API with Structured Outputs, explicit reasoning effort, a 90-second
provider timeout, and `store=false`. At least two contributors must succeed;
otherwise the request fails instead of presenting a false consensus.

The judge can request another round only when its confidence is below the
configured threshold and a concrete refinement area remains. Model confidence
values are self-assessments, not calibrated probabilities or independent
fact-checking.

## Run locally

Requirements:

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key with access to the configured models

```sh
uv sync --frozen
read -s OPENAI_API_KEY
export OPENAI_API_KEY
uv run python main.py
```

Then open <http://127.0.0.1:5000>.

Do not commit API keys, paste them into browser JavaScript, or expose this app
to untrusted users without authentication, rate limits, and spend controls.
The server logs only prompt length and run state—not prompt or response
content—and the application does not persist model output.

### Optional configuration

Copy `.env.example` for the available variables or export them in your shell:

```sh
export CONSORTIUM_MODELS="gpt-5.6-sol,gpt-5.6-terra,gpt-5.6-luna"
export CONSORTIUM_JUDGE_MODEL="gpt-5.6-sol"
export CONSORTIUM_MAX_ITERATIONS="3"
export CONSORTIUM_CONFIDENCE_THRESHOLD="0.8"
```

## Test

```sh
uv sync --group dev
uv run pytest
uv run ruff check .
node --check static/js/app.js
```

The automated suite uses a fake OpenAI client and never spends API credits.
A real end-to-end smoke test should use a temporary, project-scoped key with a
small budget, then rotate that key after testing.

## Architecture and hosting

The application is not a standalone static site:

- `static/js/app.js` submits prompts to `POST /process`.
- `main.py` validates the request and exposes the Flask endpoint.
- `llm_consortium.py` runs the OpenAI contributor and judge calls.

GitHub Pages can host the frontend assets, but it cannot safely run the Python
API or hold server-side credentials. A functional public deployment therefore
needs a secured backend. This repository intentionally has no GitHub Pages
deployment configured.

## License and attribution

Licensed under the [Apache License 2.0](LICENSE).

This web application contains modified code derived from Thomas Hughes'
[`irthomasthomas/llm-consortium`](https://github.com/irthomasthomas/llm-consortium),
also licensed under Apache-2.0. See [NOTICE](NOTICE) for details.

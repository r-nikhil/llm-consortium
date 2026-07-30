# LLM Consortium

LLM Consortium is a Flask application that sends a prompt to OpenAI and
Anthropic models, then asks an Anthropic judge model to synthesize the
responses. The browser UI is plain HTML, CSS, and JavaScript; model
orchestration runs on the Python server.

> **Project status:** The former Replit deployment has been retired. This
> repository is the public source release and the application can still be run
> locally with your own API credentials.

The interface uses the same neo-brutalist design language as
[CompareVoiceAI](https://comparevoiceai.com): a solid gray canvas, square white
panels, heavy black borders, hard offset shadows, mono headings, and purple and
yellow accents.

## Run locally

Requirements:

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- OpenAI and Anthropic API keys

```sh
cp .env.example .env
# Add API keys to your shell or load them from .env with your preferred tool.
uv sync --frozen
uv run python main.py
```

Then open <http://127.0.0.1:5000>.

## Architecture and hosting

The application is not a standalone static site:

- `static/js/app.js` submits prompts to `POST /process`.
- `main.py` exposes that endpoint through Flask.
- `llm_consortium.py` calls paid model APIs with server-side credentials and
  stores response logs in a local SQLite database.

GitHub Pages can host the frontend assets, but it cannot run the Python API,
store server-side secrets, or provide SQLite persistence. A functional public
deployment therefore needs a separate secured backend. Never commit API keys
or place owner API keys in browser JavaScript.

Before exposing the backend publicly, add authentication or abuse controls,
rate and request-size limits, and production-safe error handling. Keep model
output in the current text-only rendering path rather than injecting it as
HTML.

## License and attribution

Licensed under the [Apache License 2.0](LICENSE).

This web application contains modified code derived from Thomas Hughes'
[`irthomasthomas/llm-consortium`](https://github.com/irthomasthomas/llm-consortium),
also licensed under Apache-2.0. See [NOTICE](NOTICE) for details.

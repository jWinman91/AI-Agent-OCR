# AI-Agent-OCR

Getting numbers off a photo and into a chart can still be annoyingly manual: you read a
value off a scale, a lab instrument, or personal documents.
Then you type them into a spreadsheet, and write a script to plot the data.

AI-Agent-OCR automates that loop. You simply upload images or PDFs, say what you want
extracted, and a team of local AI agents reads the values, structures them into a table,
and runs the analysis and draws the plot.

With the right open-weight model it can run **completely on your own
machine** via [Ollama](https://ollama.com). Your images, PDFs, prompts, and the data pulled
from them never leave your computer — which matters for medical readings, financial
statements, or anything else you'd rather keep on your machine. OpenAI and Anthropic
are supported too via your own API key, but is entirely optional.

**Typical uses**: tracking body weight from scale photos, pulling readings from utility
meters, or turning tables buried in PDF reports into an analysis you can actually
look at.

It's the successor to [AI-OCR](https://github.com/jWinman91/AI-OCR). This new version
is built around a multi-agent pipeline: an orchestrator interprets your request, a vision
agent extracts the data, an analyser writes and runs the plotting code, and helper
agents fetch external data or repair malformed output.

## How to use the AI-Agent-OCR

<!-- TODO: replace with the YouTube walkthrough once recorded -->
📺 **Video walkthrough coming soon** — a short tour of the app and how to use it.

<!--
[![Watch the walkthrough](https://img.youtube.com/vi/VIDEO_ID/0.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
-->

## Run with uv
- Install uv (macOS):

```bash
brew install uv
# or
curl -Ls https://astral.sh/uv/install.sh | sh
```

- Setup the environment and lock dependencies:

```bash
uv lock
uv sync
```

- Run the FastAPI backend:

```bash
uv run python backend/app.py
```

Notes:
- This project targets Python 3.11 (see `mypy.ini`).
- Dependencies are declared in `pyproject.toml`; `requirements.txt` remains for reference.

## React frontend

The brandable React/TypeScript frontend lives in [frontend](frontend/README.md).
With the backend running, start the frontend:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. See [frontend/README.md](frontend/README.md) for theme
tokens, API proxy settings, tests, and static deployment requirements.

## Desktop app (macOS)

The project can also be packaged as a standalone macOS desktop application
(Apple Silicon) that bundles the FastAPI backend as a sidecar — no separate
Python or Node setup is needed to run it, only Ollama. The Tauri-based installer,
its build script and full setup/build/install/troubleshooting instructions live
in [tauri_installer/README.md](tauri_installer/README.md).

## Pre-commit checks

Install the development tools and Git hooks once per clone:

```bash
uv sync --extra dev
uv run --extra dev pre-commit install
```

Commits check staged Python files with Ruff. Changes to backend Python code or
typing configuration also run strict mypy checks on all of `backend/src`.
Backend and frontend test suites run on every commit in separate Python processes.
The tests use mocks and temporary files; no running models are required.
The hooks require `uv` on your PATH and do not automatically modify files.
Changes under `frontend/` also run its build, unit tests and lint checks;
run `npm ci` inside that directory first. These hooks require Node.js and npm.

Run all checks across the repository manually:

```bash
uv run --extra dev pre-commit run --all-files
```

## Frontend verification

Run the frontend regression tests (mocked HTTP; no models required):

```bash
npm --prefix frontend test
```

Agent requests have a 30-minute read timeout by default. A frontend timeout does not
cancel backend work; avoid immediately submitting the same request again.
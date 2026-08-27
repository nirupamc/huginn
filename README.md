# Huginn

Huginn is a durable, model-agnostic runtime for AI agents. It owns multi-step execution, tools, MCP, persistent state, human approvals, tracing, evaluation, model routing, and long-term memory through Munin — so you can run a task, have it pause for a human decision, and resume it later in another process without losing state.

It speaks OpenAI-compatible model endpoints and exposes its own structured action contract, so it works with local llama.cpp servers, cloud providers, or anything that implements the same interface.

## Why the name?

Huginn and Muninn are Odin's two ravens in Norse mythology. Huginn is commonly associated with "thought" and Muninn with "memory". That split is deliberate:

- **Huginn** = the agent runtime: reasoning, action, approvals, evaluation.
- **Munin** = the long-term memory service (a separate sister project/service, not embedded in Huginn).

With `HUGINN_MEMORY_PROVIDER=munin`, Huginn retrieves relevant context from Munin before each run and emits a completion event after it finishes. With the default (`none`), it behaves as a plain agent with no external memory dependency.

## What Huginn does

- Durable `Task → Run → Step` execution backed by SQLite.
- Structured model action loop: `tool` or `finish` actions, never free-form text.
- Typed tools with argument validation, retry, and error classification.
- Interruption and resume: a crashed process leaves the Run RUNNING and resumable.
- Human approval gates for side-effecting tools (pause, approve, deny).
- Observability: ordered execution timelines and per-run metrics.
- Evaluation/benchmark framework with deterministic-first scoring.
- MCP tool discovery and execution over stdio and Streamable HTTP.
- Multi-model provider registry with static and benchmark-aware routing.
- Run-pinned model selection: one provider is chosen per Run and never silently rerouted on resume.
- Long-term memory integration through Munin.
- OpenAI-compatible local and cloud model endpoints.

## Architecture

```
User Goal
   ↓
Huginn Runtime
   ↓
Model Router (M8)
   ↓
Model Provider
   ↓
Reason / Action
   ↓
Approval Policy (M4)
   ↓
Tool Executor
   ├── Built-in Tools
   └── MCP Tools (M7)
   ↓
Observation
   ↓
Persistent Run State
   ├── Telemetry (M5)
   ├── Evaluation (M6)
   └── Munin Memory (M3)
   ↓
Continue / Finish
```

## Installation

Python 3.11+.

```bash
git clone <repo-url>
cd huginn

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e .
```

Then run the database migrations:

```bash
alembic upgrade head
```

## Configuration

Copy `.env.example` to `.env` and fill in your values. Never commit `.env`.

```bash
cp .env.example .env
```

Relevant files:

- `config/models.example.json` — multi-model provider registry.
- `config/mcp_servers.example.json` — MCP server configurations.
- `HUGINN_DATABASE_URL` — SQLite file path (defaults to `sqlite:///./data/huginn.db`).
- `HUGINN_MEMORY_PROVIDER` — `none` (default) or `munin`.
- `HUGINN_APPROVALS_ENABLED` — `true` pauses side-effecting tools; `false` executes immediately.

API keys and secrets come from environment variables and are not committed.

## Running a local model

Huginn expects an OpenAI-compatible API endpoint. A verified setup is a local `llama.cpp` server:

```
http://127.0.0.1:8080/v1
```

Point Huginn at it via `HUGINN_MODEL_BASE_URL` and `HUGINN_MODEL_NAME` in `.env`, then check what Huginn sees:

```bash
python -m app.cli models list
python -m app.cli models status
```

## Running Huginn

### Run a task

```bash
python -m app.cli run "Calculate 15 * 3 - 7 using the calculator tool."
```

### Inspect a run

```bash
python -m app.cli inspect <run_id>
```

### Resume an interrupted run

```bash
python -m app.cli resume <run_id>
```

### Approval gates

When a tool requires approval, the Run pauses with `WAITING_FOR_APPROVAL`. Approve or deny it from any process:

```bash
python -m app.cli approve <approval_id>
python -m app.cli deny <approval_id>
```

List pending approvals for a run:

```bash
python -m app.cli approvals <run_id>
```

### Models

```bash
python -m app.cli models list
python -m app.cli models status
python -m app.cli models route "Inspect the files in the workspace."
```

### MCP

```bash
python -m app.cli mcp list
python -m app.cli mcp tools
python -m app.cli mcp refresh
```

### Evaluation

```bash
python -m app.cli eval run <suite_path_or_id> --repetitions 5
python -m app.cli eval show <evaluation_run_id>
python -m app.cli eval list
python -m app.cli eval compare <id_a> <id_b>
```

## API

Huginn also exposes a FastAPI application at `app/main:app`. Major groups:

- tasks / runs
- approvals
- telemetry / metrics
- evaluations
- MCP
- models / routing

Launch it:

```bash
python -m uvicorn app.main:app --reload
```

## Model routing

Multiple providers can be configured in `config/models.json`. A router selects one per Run:

- **StaticRouter** — always picks the configured default.
- **BenchmarkAwareRouter** — ranks candidates by persisted evaluation evidence, falling back to the default when evidence is insufficient.

Selection respects privacy and capability constraints. The chosen provider is pinned to the Run and persisted. On resume, the same provider is restored rather than rerouted — if it is unavailable, the failure is raised explicitly instead of silently switching.

## Evaluation

The evaluation framework runs suites against the runtime and reports:

- task success
- tool use and invalid tool calls
- steps, retries, latency
- token usage
- approvals requested / approved / denied
- model and routing provenance

Results feed `BenchmarkAwareRouter`, so routing improves with real evidence rather than guesswork.

## Testing

```bash
python -m pytest -q
```

378 passed.

## Project status

M0 Core Runtime · M1 Tool System · M2 Durable State · M3 Munin Memory · M4 Human Approval · M5 Observability · M6 Evaluation · M7 MCP · M8 Model Routing — all complete.

## What this project is not

Huginn is not a chat UI, a multi-agent framework, a replacement for Munin, or tied to a single LLM vendor. It is a runtime: you give it a goal and a set of tools, and it executes it durably.
# Huginn

**Huginn** is a durable, model-agnostic AI agent runtime.

It is not a chatbot UI. The core product is a backend runtime that takes a goal, asks a language model what action to take, executes tools, feeds observations back into the model, traces every step, and reliably finishes or fails in a controlled way.

> **Current milestone: M0B — Executable Agent Loop**
>
> The agent loop is fully implemented and tested. Tasks can be created, executed, and inspected end-to-end. No persistent database yet — all state is in-memory.

---

## How it works

```
User Goal
   ↓
Task  (POST /tasks)
   ↓
Run   (POST /tasks/{id}/run)
   ↓
Build context: system prompt + goal + tool schemas
   ↓
ModelProvider.generate()
   ↓
Parse JSON → ToolAction | FinishAction
   ↓
If TOOL:
    resolve tool from registry
    execute tool
    append observation to context
    continue loop
   ↓
If FINISH:
    mark Run COMPLETED
    mark Task COMPLETED
    return result
```

Every iteration produces one inspectable `TraceRecord`. Failures (malformed output, unknown tool resolvable as observation, timeouts, max steps) are handled without crashing.

---

## Architecture

### Task → Run → Step

| Concept | Description |
|---|---|
| **Task** | The user's conceptual goal. Created via `POST /tasks`. Lives until the process restarts. |
| **Run** | One execution attempt of a Task. Created by `POST /tasks/{id}/run`. Transitions: PENDING → RUNNING → COMPLETED \| FAILED. |
| **Step** | One reasoning/action iteration within a Run. 1-based, scoped to the Run. |

### Structured Action Contract

The model must respond with exactly one JSON action per turn:

```json
{ "type": "tool", "tool": "read_file", "arguments": { "path": "alpha.txt" } }
```
```json
{ "type": "finish", "result": "The largest value is 187 in beta.txt." }
```

Pydantic discriminated unions validate all actions at the boundary. Unknown types, empty fields, and non-dict arguments are rejected. Markdown-fenced JSON is automatically unwrapped.

### ModelProvider

A `ModelProvider` protocol abstracts the model backend:

```python
async def generate(messages: list[Message], tools: list[ToolSchema]) -> ModelResponse
```

`OpenAICompatibleProvider` is the first concrete implementation. Works with any OpenAI-compatible server (llama.cpp, Ollama, vLLM, LM Studio). Tool schemas are sent in the prompt context rather than as native function-call objects so the runtime stays model-agnostic.

### Tool Registry

Tools register by name. The registry rejects duplicates and provides clear errors for unknown names. Schemas from the registry are included in the system prompt so the model can select tools.

Unknown tool calls produce an observation message (the loop continues) rather than crashing the run.

### Built-in Tools

| Tool | Description |
|---|---|
| `calculator` | Safe AST-based arithmetic. Rejects code execution. |
| `read_file` | Reads a UTF-8 file from the workspace. Rejects path traversal. |
| `list_files` | Lists files in the workspace. Supports optional recursion. |

### Tracing

Every step produces a `TraceRecord` capturing:

```
task_id, run_id, step_number, timestamp
model_input, model_output, parsed_action
tool_name, tool_arguments, tool_result, tool_error
latency_ms
```

`InMemoryTracer` stores records per run ID and is queryable via `GET /runs/{id}/traces`.

### Runtime Engine

`AgentEngine` orchestrates the full loop. Failure modes:

| Failure | Behaviour |
|---|---|
| Malformed model JSON | Run FAILED, trace captures raw output |
| Unknown tool | Observation sent to model, loop continues |
| Tool failure (`success=false`) | Observation sent to model, loop continues |
| Model provider error | Run FAILED |
| Model timeout | Run FAILED |
| Tool timeout | Run FAILED |
| Max steps exceeded | Run FAILED |

Task and Run status are always consistent on exit — no half-states.

---

## Setup (Windows PowerShell)

```powershell
# 1. Enter the project
cd e:\huginn

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 4. Copy the example environment file
Copy-Item .env.example .env
# Edit .env — set HUGINN_MODEL_BASE_URL, HUGINN_MODEL_NAME, etc.
```

## Running the development server

```powershell
uvicorn app.main:app --reload
```

API docs: http://localhost:8000/docs

## Running tests

```powershell
pytest
```

All 99 tests pass without a live LLM server.

---

## API reference

### Tasks

| Method | Path | Description |
|---|---|---|
| `POST` | `/tasks` | Create a task from a goal |
| `GET` | `/tasks/{task_id}` | Retrieve a task |
| `POST` | `/tasks/{task_id}/run` | Execute the agent loop (synchronous) |
| `GET` | `/tasks/{task_id}/runs` | List all runs for a task |

### Runs

| Method | Path | Description |
|---|---|---|
| `GET` | `/runs/{run_id}` | Retrieve a run |
| `GET` | `/runs/{run_id}/steps` | List steps for a run |
| `GET` | `/runs/{run_id}/traces` | List trace records for a run |

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |

### Example: create and run a task

```powershell
# Create
$task = Invoke-RestMethod -Method Post -Uri http://localhost:8000/tasks `
  -ContentType "application/json" `
  -Body '{"goal": "Inspect the workspace files and determine which contains the largest number."}'

# Execute
$result = Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/tasks/$($task.id)/run"

$result | ConvertTo-Json
```

---

## CLI (manual testing)

```powershell
python -m app.cli run "Inspect the files in the demo workspace and determine which contains the largest number."
```

Requires a real OpenAI-compatible model server (set `HUGINN_MODEL_BASE_URL`).

---

## Configuring a local model

Set these in `.env`:

```
HUGINN_MODEL_BASE_URL=http://localhost:8080/v1
HUGINN_MODEL_API_KEY=
HUGINN_MODEL_NAME=your-model-name
HUGINN_MODEL_TIMEOUT_SECONDS=60
```

Compatible servers: llama.cpp, Ollama (OpenAI-compat mode), vLLM, LM Studio.

The model must be capable of returning bare JSON. The system prompt instructs it to output only a JSON action object — no prose, no markdown fences (fences are stripped if present).

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `HUGINN_APP_NAME` | `huginn` | Service name |
| `HUGINN_ENVIRONMENT` | `development` | Runtime environment |
| `HUGINN_WORKSPACE_PATH` | `./demo_workspace` | Sandbox root for file tools |
| `HUGINN_MODEL_BASE_URL` | `http://localhost:8080/v1` | Model endpoint |
| `HUGINN_MODEL_API_KEY` | *(empty)* | Bearer token |
| `HUGINN_MODEL_NAME` | `local-model` | Model identifier |
| `HUGINN_MODEL_TIMEOUT_SECONDS` | `60` | HTTP timeout for model calls |
| `HUGINN_MAX_STEPS` | `25` | Max reasoning steps per Run |
| `HUGINN_TOOL_TIMEOUT_SECONDS` | `30` | Timeout for tool execution |

---

## Project structure

```
huginn/
├── app/
│   ├── main.py                  FastAPI application factory
│   ├── config.py                Settings (pydantic-settings, HUGINN_ prefix)
│   ├── cli.py                   Minimal CLI for manual testing
│   ├── api/routes.py            All HTTP endpoints
│   ├── tasks/                   Task, Run, Step models + TaskService
│   ├── runs/service.py          RunService (in-memory Run/Step lifecycle)
│   ├── actions/schemas.py       Discriminated union: TOOL | FINISH
│   ├── models/                  ModelProvider protocol, OpenAICompatibleProvider
│   ├── tools/                   BaseTool, ToolResult, ToolRegistry
│   │   └── builtin/             calculator, read_file, list_files
│   ├── runtime/
│   │   ├── engine.py            AgentEngine — the execution loop
│   │   ├── errors.py            AgentRuntimeError hierarchy
│   │   ├── limits.py            RuntimeLimits
│   │   ├── prompts.py           System prompt + observation builder
│   │   └── result.py            RunResult
│   └── tracing/                 TraceRecord, InMemoryTracer
├── tests/
│   ├── fakes.py                 MockModelProvider, SlowTool
│   ├── test_actions.py
│   ├── test_builtin_tools.py
│   ├── test_engine.py           Full loop + all failure scenarios
│   ├── test_health.py
│   ├── test_provider.py         OpenAICompatibleProvider (httpx mock)
│   ├── test_run_api.py          Execution + inspection endpoints
│   ├── test_task_models.py
│   └── test_tool_registry.py
├── demo_workspace/              alpha.txt, beta.txt, gamma.txt
├── pyproject.toml
└── .env.example
```

---

## Milestones

| Milestone | Status | Description |
|---|---|---|
| **M0A** | ✅ Complete | Foundation, contracts, skeleton |
| **M0B** | ✅ Complete | Executable agent loop |
| M0C+ | Planned | Persistence, memory, additional tools |

**Not implemented:** database persistence, SQLite, PostgreSQL, Munin integration, long-term memory, MCP, human approvals, retry policies, model routing, multiple providers, browser automation, web search, multi-agent systems, frontend, authentication, OpenTelemetry, embeddings, vector databases, LangChain, LangGraph, CrewAI, AutoGen.

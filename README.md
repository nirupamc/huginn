# Huginn

**Huginn** is a durable, model-agnostic AI agent runtime.

It is not a chatbot UI. The core product is a backend runtime that takes a goal, asks a language model what action to take, executes tools through a production-grade execution subsystem, feeds observations back into the model, traces every step, and reliably finishes or fails in a controlled way.

> **Current milestone: M2 — Durable State and Resumable Execution**
>
> All Task / Run / Step / Trace state now persists to SQLite (via SQLAlchemy 2.x + Alembic). A process interruption leaves the Task/Run **RUNNING** and the run can be resumed on the same Task/Run with reconstructed model context — completed tools are never replayed. Munin integration and MCP remain out of scope. The agent loop has been verified against a local OpenAI-compatible model.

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
    ToolExecutor.execute()
      ├── resolve tool from registry
      ├── validate arguments (Pydantic)
      ├── execute under timeout
      ├── classify errors → ToolErrorCode
      └── retry if policy allows
    → ToolExecutionResult
    → append observation to context
    → continue loop
   ↓
If FINISH:
    mark Run COMPLETED
    mark Task COMPLETED
    return result
```

---

## Persistence (M2)

Huginn survives process restarts. Every meaningful transition (Task create, Run start, Step execution, Trace emission) is persisted to SQLite through a small repository abstraction, so a crashed run can be resumed on the same Task/Run.

```
Create Task → Start Run → Execute Steps → Persist after every transition
   ↓ (process stops)
New process → Load same Task/Run → Reconstruct model context → Continue same Run → FINISH
```

**State semantics**

| Condition | Task | Run |
|---|---|---|
| Handled runtime failure | FAILED | FAILED |
| Process interruption / crash | RUNNING | RUNNING |

A process interruption (`KeyboardInterrupt` / `SystemExit` / `CancelledError`) is **never** swallowed and converted into a FAILED run. `COMPLETED` runs reject resume; `FAILED` runs are not auto-resumed in M2.

**Resume**

```python
await engine.resume(run_id)
```

Resume loads the Run, verifies eligibility, loads the Task and prior Steps/Traces, reconstructs the conversation history from the persisted trace stream (including previous tool observations), and continues from the next step number. Completed tools are never re-executed.

**Schema** (`alembic/versions`)

* `tasks(id, goal, status, created_at, updated_at)`
* `runs(id, task_id FK, status, started_at, finished_at, error)`
* `steps(id, run_id FK, step_number, …, UNIQUE(run_id, step_number))`
* `traces(id, task_id, run_id, step_number, model_input JSON, model_output, parsed_action JSON, tool fields, latency_ms)`

---

## Architecture

### Task → Run → Step

| Concept | Description |
|---|---|
| **Task** | The user's conceptual goal. Created via `POST /tasks`. |
| **Run** | One execution attempt of a Task. Transitions: PENDING → RUNNING → COMPLETED \| FAILED. |
| **Step** | One reasoning/action iteration within a Run (model call → action → tool). |

### Structured Action Contract

The model must respond with exactly one JSON action per turn:

```json
{ "type": "tool", "tool": "read_file", "arguments": { "path": "alpha.txt" } }
```
```json
{ "type": "finish", "result": "The largest value is 187 in beta.txt." }
```

### AgentEngine

Orchestrates the agent loop. Responsible for:
- conversation history management
- model calls (with timeout)
- action parsing
- step and run lifecycle
- FINISH / max_steps termination

Not responsible for: tool argument validation, retry logic, timeout internals, error classification. Those belong to `ToolExecutor`.

### ToolExecutor

The centralized tool execution policy layer (`app/tools/executor.py`). Every tool invocation goes through it:

```
AgentEngine
   ↓
ToolExecutor.execute(tool_name, arguments)
   ├── 1. Resolve tool (UNKNOWN_TOOL on miss)
   ├── 2. Validate arguments via Pydantic args_model (INVALID_ARGUMENTS)
   ├── 3. Execute under per-tool or global timeout (TIMEOUT)
   ├── 4. Catch unexpected exceptions (EXECUTION_ERROR)
   ├── 5. Classify ToolResult failures via error_code metadata
   └── 6. Apply RetryPolicy (retry only retryable codes)
   ↓
ToolExecutionResult
```

### Tool Error Taxonomy

| Code | Description | Retryable by default |
|---|---|---|
| `INVALID_ARGUMENTS` | Arguments failed Pydantic validation | No |
| `NOT_FOUND` | Requested resource does not exist | No |
| `PERMISSION_DENIED` | Security / path traversal rejection | No |
| `TIMEOUT` | Tool exceeded timeout | No (configurable) |
| `TEMPORARY_FAILURE` | Transient error — may succeed on retry | **Yes** |
| `EXECUTION_ERROR` | Deterministic tool error (e.g. div/zero) | No |
| `UNKNOWN_TOOL` | Tool name not in registry | No |

### RetryPolicy

Per-tool retry configuration:

```python
RetryPolicy(
    max_attempts=3,          # total attempts including the first
    initial_delay_seconds=0.5,
    backoff_multiplier=2.0,
    max_delay_seconds=10.0,
    retryable_codes={ToolErrorCode.TEMPORARY_FAILURE},
)
```

Built-in tools default to `max_attempts=1` (no retry). Retry infrastructure is proven through test fakes (`FlakyTool`, `AlwaysFailingTool`).

### Typed Tool Arguments

Every built-in tool exposes a typed Pydantic argument model:

| Tool | Args model | Key fields |
|---|---|---|
| `calculator` | `CalculatorArgs` | `expression: str` |
| `read_file` | `ReadFileArgs` | `path: str` |
| `list_files` | `ListFilesArgs` | `path: str = "."`, `recursive: bool = False` |

The `ToolSchema` sent to the model provider is auto-generated from this model, so schema and validation stay in sync.

Argument validation happens before `execute()` is called — invalid arguments never reach the tool body.

### ToolExecutionResult

The normalized outcome returned by `ToolExecutor.execute()`:

```python
ToolExecutionResult(
    tool_name="read_file",
    validated_arguments={"path": "alpha.txt"},
    success=True,
    output="The experiment generated 187 records.",
    error=None,
    error_code=None,
    attempt_count=1,
    attempts=[ToolAttemptRecord(...)],
    total_latency_ms=2.4,
)
```

On failure:

```json
{
  "tool": "read_file",
  "success": false,
  "output": null,
  "error": "File not found: 'missing.txt'",
  "error_code": "NOT_FOUND",
  "attempt_count": 1
}
```

After a retried success:

```json
{
  "tool": "flaky_tool",
  "success": true,
  "output": "flaky_tool succeeded on attempt 2",
  "error_code": null,
  "attempt_count": 2
}
```

### ModelProvider

A `ModelProvider` protocol abstracts the model backend. `OpenAICompatibleProvider` works with any OpenAI-compatible server. Tool schemas are sent in the system prompt context, keeping Huginn model-agnostic.

### Tool Registry

Tools register by name. The registry rejects duplicates. Schemas generated from `args_model` are forwarded to the model.

### Built-in Tools

| Tool | Security | Error codes |
|---|---|---|
| `calculator` | AST whitelist — rejects all non-arithmetic | `INVALID_ARGUMENTS`, `EXECUTION_ERROR` |
| `read_file` | Path traversal and absolute external path rejected | `PERMISSION_DENIED`, `NOT_FOUND`, `EXECUTION_ERROR` |
| `list_files` | Same containment check | `PERMISSION_DENIED`, `NOT_FOUND`, `EXECUTION_ERROR` |

### Tracing

Every step produces a `TraceRecord`. M1 additions:

| Field | Description |
|---|---|
| `tool_error_code` | Standardised `ToolErrorCode` string |
| `tool_attempt_count` | Number of executor attempts |
| `tool_total_latency_ms` | Total executor latency across all attempts |

### Observation format (model-facing)

```json
{
  "tool": "read_file",
  "success": false,
  "output": null,
  "error": "File not found: 'missing.txt'",
  "error_code": "NOT_FOUND",
  "attempt_count": 1
}
```

---

## Setup (Windows PowerShell)

```powershell
cd e:\huginn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
# Edit .env — set HUGINN_MODEL_BASE_URL, HUGINN_MODEL_NAME, etc.
```

## Running the server

```powershell
uvicorn app.main:app --reload
```

API docs: http://localhost:8000/docs

## Running tests

```powershell
pytest
```

164 tests pass without a live LLM server (142 M0/M1 + 22 M2 persistence/resume/migration).

---

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `POST` | `/tasks` | Create a task |
| `GET` | `/tasks/{id}` | Retrieve a task |
| `POST` | `/tasks/{id}/run` | Execute the agent loop (synchronous) |
| `GET` | `/tasks/{id}/runs` | List runs for a task |
| `GET` | `/runs/{id}` | Retrieve a run |
| `GET` | `/runs/{id}/steps` | List steps |
| `GET` | `/runs/{id}/traces` | List trace records |
| `POST` | `/runs/{id}/resume` | Resume an interrupted (RUNNING) run |

---

## CLI

```powershell
python -m app.cli run "Inspect the workspace files and determine which contains the largest number."
python -m app.cli run "Inspect the workspace files." --stop-after 3   # dev: simulate a crash
python -m app.cli resume <run_id>                                    # continue an interrupted run
```

Requires a real OpenAI-compatible model server.

---

## Configuring a local model

```
HUGINN_MODEL_BASE_URL=http://localhost:8080/v1
HUGINN_MODEL_API_KEY=
HUGINN_MODEL_NAME=your-model-name
HUGINN_MODEL_TIMEOUT_SECONDS=60
```

Compatible servers: llama.cpp, Ollama (OpenAI-compat mode), vLLM, LM Studio.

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
| `HUGINN_TOOL_TIMEOUT_SECONDS` | `30` | Default tool execution timeout |
| `HUGINN_DATABASE_URL` | `sqlite:///./data/huginn.db` | SQLAlchemy DB URL (SQLite file or `sqlite:///:memory:`) |

---

## Project structure

```
huginn/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── cli.py
│   ├── api/routes.py
│   ├── tasks/              Task, Run, Step models + TaskService
│   ├── runs/service.py     RunService
│   ├── actions/schemas.py  TOOL | FINISH discriminated union
│   ├── models/             ModelProvider protocol, OpenAICompatibleProvider
│   ├── tools/
│   │   ├── base.py         BaseTool, ToolResult, schema_from_args
│   │   ├── registry.py     ToolRegistry
│   │   ├── errors.py       ToolErrorCode enum + retryability defaults
│   │   ├── retry.py        RetryPolicy model + backoff
│   │   ├── result.py       ToolExecutionResult, ToolAttemptRecord
│   │   ├── executor.py     ToolExecutor (validation/timeout/retry/classify)
│   │   └── builtin/        calculator, read_file, list_files
│   ├── runtime/
│   │   ├── engine.py       AgentEngine (run + resume)
│   │   ├── errors.py       AgentRuntimeError hierarchy + ResumeNotAllowedError
│   │   ├── limits.py       RuntimeLimits (+ dev stop_after_steps)
│   │   ├── prompts.py      System prompt + observation builders
│   │   ├── context.py      Resume context reconstruction
│   │   ├── wiring.py       Standard tool registry/executor builder
│   │   └── result.py       RunResult
│   ├── tracing/            TraceRecord, InMemoryTracer, SqliteTracer
│   └── persistence/        SQLite engine, ORM models, repositories,
│                           app context, Alembic migration
├── alembic/                Migration environment + versions
├── tests/
│   ├── fakes.py            MockModelProvider, FlakyTool, AlwaysFailingTool,
│   │                       CrashingTool, SlowTool
│   ├── test_actions.py
│   ├── test_builtin_tools.py
│   ├── test_engine.py      M0B engine tests (all preserved)
│   ├── test_engine_m1.py   M1 engine integration tests
│   ├── test_executor.py    ToolExecutor unit tests
│   ├── test_health.py
│   ├── test_provider.py
│   ├── test_run_api.py
│   ├── test_task_models.py
│   ├── test_tool_registry.py
│   ├── test_persistence.py M2 repository / round-trip tests
│   ├── test_resume.py      M2 restart → resume → complete tests
│   └── test_migration.py   M2 Alembic migration verification
├── demo_workspace/
├── pyproject.toml
├── alembic.ini
└── .env.example
```

---

## Milestones

| Milestone | Status | Description |
|---|---|---|
| **M0A** | ✅ Complete | Foundation, contracts, skeleton |
| **M0B** | ✅ Complete | Executable agent loop |
| **M1** | ✅ Complete | Production tool system |
| **M2** | ✅ Complete | Durable state + resumable execution (SQLite/Alembic) |
| M3 | Planned | Munin memory integration |

**Not implemented:** PostgreSQL, Munin, MCP, human approvals, retry strategies beyond bounded backoff, multiple model providers, model routing, browser automation, web search, multi-agent, frontend, authentication, OpenTelemetry, embeddings, vector databases, LangChain, LangGraph, CrewAI, AutoGen.

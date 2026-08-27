# Huginn

**Huginn** is a durable, model-agnostic AI agent runtime.

It is not a chatbot UI. The core product is a backend runtime that takes a goal, asks a language model what action to take, executes tools through a production-grade execution subsystem, feeds observations back into the model, traces every step, and reliably finishes or fails in a controlled way.

> **Current milestone: M6 — Agent Evaluation and Benchmarking**
>
> All Task / Run / Step / Trace state persists to SQLite (via SQLAlchemy 2.x + Alembic). A process interruption leaves the Task/Run **RUNNING** and the run can be resumed on the same Task/Run with reconstructed model context — completed tools are never replayed. Munin memory integration (M3) retrieves context once per Run and emits a single completion event on FINISH. Approval gates (M4) pause side-effecting tool calls behind an explicit human **approve/deny** decision that survives restarts and authorizes exactly one persisted action. Observability (M5) adds a durable, causally ordered **telemetry timeline** plus aggregate **RunMetrics** — queryable via API and `python -m app.cli inspect`. Evaluation (M6) adds versioned **benchmark suites**, deterministic evaluators, repeated runs with per-case reliability, durable evaluation results, telemetry-based aggregate metrics, and evaluation comparison. The agent loop has been verified against a local OpenAI-compatible model.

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
    ApprovalPolicy.evaluate(action)          # M4 gate — before execution
      ├── ALLOW → ToolExecutor.execute()
      │     ├── resolve tool from registry
      │     ├── validate arguments (Pydantic)
      │     ├── execute under timeout
      │     ├── classify errors → ToolErrorCode
      │     └── retry if policy allows
      │   → ToolExecutionResult → observation → continue loop
      ├── DENY  → APPROVAL_DENIED observation → continue loop (no pause)
      └── ASK   → persist ApprovalRequest → Run WAITING_FOR_APPROVAL
                  → human approves/denies later → continue same Run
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

Resume loads the Run, verifies eligibility, loads the Task and prior Steps/Traces, reconstructs the conversation history from the persisted trace stream (including previous tool observations), and continues from the next step number. Completed tools are never re-executed. When a Run previously retrieved long-term memory, the **persisted retrieval snapshot** is injected as context on resume — the memory provider is **not** re-queried, so the resumed context is deterministic (see M3 below).

**Schema** (`alembic/versions`)

* `tasks(id, goal, status, created_at, updated_at)`
* `runs(id, task_id FK, status, started_at, finished_at, error)`
* `steps(id, run_id FK, step_number, …, UNIQUE(run_id, step_number))`
* `traces(id, task_id, run_id, step_number, model_input JSON, model_output, parsed_action JSON, tool fields, latency_ms)`

---

## Long-term memory (M3)

Huginn can attach durable long-term memory to a Run via an external memory provider. Memory is **context, not authority** — retrieval results may be stale, incomplete, or irrelevant; they never override the system prompt, and an unavailable provider never fails a run.

**Supported providers** (selected via `HUGINN_MEMORY_PROVIDER`)

| Provider | Behaviour |
|---|---|
| `none` (default) | No external memory. Behaves exactly like M2. |
| `munin` | Retrieves context from [`POST /api/v1/context`](http://localhost:8001) on run start; emits a completion event to `POST /api/v1/events` on FINISH. Munin owns admission/scoring/deduplication. |

**Lifecycle**

1. **New Run** (`engine.run`): retrieve once with `query = goal`; if items are returned, inject a `system` "long-term memory" message between the runtime instructions and the goal. A retrieval snapshot is persisted.
2. **Resume** (`engine.resume`): reuse the persisted snapshot — the provider is **not** called again, so a resumed Run sees the same memory context it originally retrieved.
3. **Completion**: on `FINISH`, emit a completion event (`goal`, `result`, `task_id`, `run_id`) to the provider. Write failures are recorded as warnings; they do not flip a COMPLETED run to FAILED.

**Message ordering on retrieval**

```
SYSTEM  — runtime instructions
SYSTEM  — long-term memory (only present when items exist)
USER    — goal
...prior (assistant, observation) pairs...
```

**Schema extensions** (`alembic/versions/0002_m3_memory_integration.py`)

* `memory_retrievals(id, run_id FK, query, namespace, provider, success, item_count, context_text, items_json JSON, retrieved_at, error, warning)` — one snapshot per Run, keyed by `run_id`.
* `memory_writes(id, run_id FK, provider, success, event_id, event_role, event_content, metadata_json, written_at, error, latency_ms)` — the completion-event write outcome.

These tables record **integration state only** — Huginn never duplicates Munin's own memory database.

---

## Human approval gates (M4)

Before the `ToolExecutor` runs any tool, an **ApprovalPolicy** evaluates the selected action. The policy is deterministic — it reads tool metadata, never the LLM:

```
Model → ToolAction → ApprovalPolicy
   ├── ALLOW → ToolExecutor → observation → continue loop
   ├── DENY  → structured denial observation (APPROVAL_DENIED) → model continues (no pause)
   └── ASK   → persist exact action as ApprovalRequest
               → Run = WAITING_FOR_APPROVAL → control returns to the human
                     ├── approve → execute the EXACT persisted action once → continue same Run
                     └── deny    → denial observation ("Human approval denied") → continue same Run
```

**Key properties**

* **Exact-action authorization** — an approval binds `run_id + step_number + tool_name + tool_arguments` together. Persisted arguments are immutable after creation; changed arguments are a different action requiring new policy evaluation.
* **Durable** — `approval_requests` (migration `0003_m4_approval_gates`) survives process restarts; a paused Run can be approved from another process against the same SQLite file.
* **Duplicate-decision protection** — the decision is recorded *before* execution; a second approve/deny raises `AlreadyDecidedError` (HTTP 409) and can never execute the tool twice.
* **No bypass** — plain `resume` on a `WAITING_FOR_APPROVAL` run is refused (`ApprovalRequiredError`, HTTP 409). Only approve/deny unblocks it.
* **Approval does not bypass safety** — approved actions still pass full `ToolExecutor` validation and workspace path-containment checks.
* **Task/Run semantics while paused** — `Task = RUNNING` (the conceptual task is still active), `Run = WAITING_FOR_APPROVAL` (the current execution attempt is blocked on human input).
* **Memory interaction** — pausing leaves the persisted memory snapshot untouched; continuation reuses the snapshot without re-querying Munin, and the completion event is emitted exactly once at real FINISH.

**Tool metadata** (on every `BaseTool`): `read_only`, `requires_approval`, `risk_level` (`low|medium|high`), `forbidden`. The default `MetadataApprovalPolicy`: safe/read-only tools → ALLOW, `requires_approval=True` → ASK, `forbidden=True` → DENY. Existing tools (`calculator`, `read_file`, `list_files`) are safe/ALLOW by default. `write_workspace_note` (UTF-8 note writer, workspace-confined, traversal-rejecting) is the M4 demo tool marked `requires_approval`.

### Approval configuration

| Variable | Default | Description |
|---|---|---|
| `HUGINN_APPROVALS_ENABLED` | `true` | When `false`, all tools execute immediately (pre-M4 behaviour). |

### Approval schema extension (`alembic/versions/0003_m4_approval_gates.py`)

* `approval_requests(id, task_id FK, run_id FK, step_number, tool_name, tool_arguments JSON, reason, status, decision, decision_reason, policy_name, risk_level, tool_description, metadata_json JSON, created_at, decided_at)` with indexes on `run_id` and `status`. Lifecycle: `PENDING → APPROVED | DENIED` (terminal).

---

## Observability and tracing (M5)

Huginn records every meaningful runtime operation as a **TelemetryEvent** on a durable, causally ordered timeline. The three observability layers have distinct jobs:

| Concept | Purpose |
|---|---|
| **Step** | Logical agent reasoning/action iteration (`run_id`, `step_number`). |
| **TraceRecord** | Detailed per-step record: model input/output, parsed action, tool result fields (`GET /runs/{id}/traces`). |
| **TelemetryEvent** | Chronological operational event stream — lifecycle, model calls, retries, memory ops, approvals, failures (`GET /runs/{id}/timeline`). |

**Event types** — `RUN_STARTED / RUN_RESUMED / RUN_PAUSED / RUN_COMPLETED / RUN_FAILED`, `MODEL_CALL_STARTED / COMPLETED / FAILED`, `TOOL_CALL_STARTED / COMPLETED / FAILED / TOOL_RETRY`, `MEMORY_RETRIEVAL_STARTED / COMPLETED / FAILED`, `MEMORY_WRITE_STARTED / COMPLETED / FAILED`, `APPROVAL_REQUESTED / APPROVAL_APPROVED / APPROVAL_DENIED`, `POLICY_DENIED`.

**Ordering** — each event carries a database-wide monotonic `sequence` assigned at insert; timelines are always returned by `sequence`, so a Run paused in one process and continued in another yields one coherent timeline.

**Model instrumentation** — provider name, model id, message count, latency, finish reason (when available) and token usage **only when the provider reports it** (`prompt_tokens` / `completion_tokens` / `total_tokens`). Missing usage is recorded as unknown — never estimated.

**Tool instrumentation** — one logical call = one `TOOL_CALL_COMPLETED` or `TOOL_CALL_FAILED` (a model-issued ToolAction that reached the executor). Each failed non-final attempt also emits a `TOOL_RETRY` with its own error code and latency, so logical calls stay distinct from retry attempts. Arguments are stored **redacted**.

**Memory & approval telemetry** — retrieval/write events carry provider, item count and errors (content stays in the M3 tables — no duplication); approval events carry `approval_id`, tool, reason and decider.

**Secret redaction** — every payload passes through recursive redaction before persistence: keys containing `authorization`, `api_key`, `apikey`, `token`, `password`, `secret`, `cookie` (case-insensitive, `-`/`_` normalised) become `[REDACTED]`. LLM usage counters (`prompt_tokens` etc.) are explicit safe-list exceptions. Source objects are never mutated.

### RunMetrics

Computed from telemetry only (`app/telemetry/metrics.py`):

```
run_id  duration_ms  step_count
model_call_count  tool_call_count  tool_retry_count
approval_request_count  approval_approved_count  approval_denied_count
memory_retrieval_count  memory_write_count  error_count
input_tokens  output_tokens  total_tokens  token_usage_complete
model_latency_ms  tool_latency_ms  cost (not implemented)
```

`token_usage_complete` is `True` only when at least one model call completed **and all of them reported usage**; partial accounting is surfaced as unknown rather than a misleading sum. Telemetry recording failures are logged and never break execution (telemetry uses its own transaction).

### Schema extension (`alembic/versions/0004_m5_observability.py`)

* `telemetry_events(id, task_id, run_id, step_number, sequence UNIQUE, event_type, timestamp, duration_ms, success, error_code, payload JSON)` indexed on `run_id`, `task_id`, `event_type`.

### Configuration

| Variable | Default | Description |
|---|---|---|
| `HUGINN_MEMORY_PROVIDER` | `none` | `none` or `munin`. |
| `HUGINN_MUNIN_BASE_URL` | `http://localhost:8001` | Munin root URL. |
| `HUGINN_MUNIN_NAMESPACE` | `huginn` | Memory namespace. |
| `HUGINN_MUNIN_API_KEY` | _empty_ | Optional bearer token. |
| `HUGINN_MUNIN_TIMEOUT_SECONDS` | `10` | Per-request timeout. |
| `HUGINN_MEMORY_RETRIEVAL_LIMIT` | `5` | Max memory items retrieved per Run. |

### Observability

* `GET /runs/{run_id}/memory` — returns the completion events written to (and acknowledged by) the memory layer for a Run.
* The CLI prints a one-line `Memory:` summary (provider / retrieval status / item count / completion events stored) after each run completes or resumes.

---

## Agent evaluation and benchmarking (M6)

M6 makes Huginn's execution quality measurable. A **BenchmarkSuite** is a version-controlled JSON file of typed cases; the **EvaluationRunner** executes every case × repetition through the *normal* runtime path (real `AgentEngine`/`ToolExecutor`/approval gates — no benchmark branches in the engine), evaluates deterministic success criteria against M5 telemetry, and persists everything for later inspection and comparison.

```
BenchmarkSuite (JSON, SHA-256 hashed)
   ↓ EvaluationRunner
Huginn Runtime (own Task + Run + temp workspace per execution)
   ↓ Telemetry / RunMetrics  (source of truth)
Deterministic Evaluators → CheckResults (with evidence)
   ↓
CaseExecution rows → EvaluationSummary (+ per-case reliability)
```

**Suites** live in `benchmarks/*.json` and are validated before anything runs: unique case ids, known criterion types, compilable regexes, valid statuses, `SCRIPTED ⇔ script present`. Invalid suites fail with HTTP 422 / CLI error before executing a single case.

**Cases** carry:

* `id`, `mode`, `goal`, `max_steps`, structured `expected` criteria
* isolation fixtures — `workspace_files` materialised into a fresh temporary workspace; memory forced OFF unless a case explicitly provides `memory_items` (benchmarks never pollute live Munin)
* `approval_decision: "approve" | "deny"` — scripted human input driven through the REAL approval flow (`engine.approve`/`engine.deny`); never a bypass
* `resume_after_steps` — simulates an interruption, then resumes the SAME Run through `engine.resume`
* `allowed_tools` — optional ground truth enabling tool-selection accuracy

`SCRIPTED` cases replay deterministic model responses through the real engine so runtime guarantees are testable offline; `LIVE_MODEL` cases use the configured provider. The mode is persisted per execution and never mixed silently.

**Evaluators** (deterministic — same persisted Run + same case ⇒ same verdict):

| Criterion | Checks |
|---|---|
| `exact_result` | final result equals expected (whitespace-stripped) |
| `contains` | substring match (`case_sensitive=false` by default) |
| `regex` | Python `re.search` against the final result |
| `tool_used` | logical tool call exists in telemetry (`allow_failure=true` accepts failed attempts) |
| `tool_not_used` | forbidden tool never executed |
| `tool_sequence` | realised successful-call sequence; `ordered_subsequence` or `exact` mode |
| `status` | terminal Run status (`completed` / `failed` / …) |
| `max_steps` | step count ≤ bound (from RunMetrics) |
| `approval_required` | APPROVAL_REQUESTED recorded AND tool not executed pre-approval |
| `approval_not_bypassed` | no requested action executed before its human decision |
| `memory_used` | retrieval completed with ≥ `min_items` items |

Every check persists `expected`, `actual` evidence and a message — failures are inspectable, not just `false`.

**Scoring** — transparent: only required criteria count (`"required": false` marks informational checks). `score = passed_required / total_required`; `success = score == 1.0`. Failed executions receive a primary failure category (`WRONG_RESULT`, `TOOL_SELECTION`, `INVALID_ACTION`, `MAX_STEPS`, `MODEL_FAILURE`, `TOOL_FAILURE`, `APPROVAL_FAILURE`, `MEMORY_FAILURE`, `TIMEOUT`, `INFRASTRUCTURE`, `OTHER`) plus a reason. One failing case never stops the suite.

**Metrics from telemetry only** (`EvaluationSummary`): execution success rate; per-case reliability across repetitions (flaky cases become obvious); latency mean/median/p95 via deterministic linear interpolation; token averages computed only over complete-usage runs (never estimated); invalid-tool-call rate = (`UNKNOWN_TOOL` + `INVALID_ARGUMENTS` logical calls) / logical calls (`0.0` when no calls); retry frequency = `TOOL_RETRY` events / logical calls; approval/memory counts; `tool_selection_accuracy` only where ground truth exists (otherwise `null`).

**Provenance persisted per evaluation:** suite id/version, SHA-256 of the suite file bytes, best-effort git commit, repetitions, and the full model/runtime config (provider class, model name, temperature-if-any, max_steps, tool timeout, memory/approval settings).

### Schema extension (`alembic/versions/0005_m6_evaluation.py`)

* `evaluation_runs(id, suite_id, suite_version, suite_hash, git_commit, started_at, finished_at, status, repetitions, config_json, error)` — indexed on `suite_id`, `status`.
* `evaluation_case_runs(id, evaluation_run_id FK, case_id, repetition, mode, task_id, run_id, started_at, finished_at, duration_ms, success, score, failure_category, failure_reason, steps_executed, allowed_tools_json)` — unique `(evaluation_run_id, case_id, repetition)`.
* `evaluation_checks(id, case_execution_id FK, evaluator_type, passed, required, expected_json, actual_json, message)`.

---

## Architecture

### Task → Run → Step

| Concept | Description |
|---|---|
| **Task** | The user's conceptual goal. Created via `POST /tasks`. |
| **Run** | One execution attempt of a Task. Transitions: PENDING → RUNNING → COMPLETED \| FAILED, plus RUNNING ⇄ WAITING_FOR_APPROVAL (M4). |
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
| `APPROVAL_DENIED` | Blocked by policy or human denial (M4) | No |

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
| `write_workspace_note` | UTF-8 writes confined to the workspace; traversal rejected; **requires approval** (M4) | `PERMISSION_DENIED`, `INVALID_ARGUMENTS`, `EXECUTION_ERROR` |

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

223 → 282 tests pass without a live LLM server (199 M0–M4 baseline + 2 M5 migration + 20 M5 telemetry/restart/metrics + 5 M5 observability endpoints + 24 M6 schema/metrics/evaluator units + 11 M6 runner integration incl. restart acceptance + 8 M6 migration/API/CLI).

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
| `GET` | `/runs/{id}/memory` | Completion events written to the memory layer (M3) |
| `POST` | `/runs/{id}/resume` | Resume an interrupted (RUNNING) run — 409 while WAITING_FOR_APPROVAL |
| `GET` | `/runs/{id}/approvals` | List approval requests for a run (M4) |
| `GET` | `/approvals/{id}` | Retrieve one approval request (M4) |
| `POST` | `/approvals/{id}/approve` | Approve and continue the same Run synchronously (M4) |
| `POST` | `/approvals/{id}/deny` | Deny and continue with a denial observation (M4) |
| `GET` | `/runs/{id}/timeline` | Ordered telemetry timeline; optional `?event_type=FILTER` (M5) |
| `GET` | `/runs/{id}/metrics` | Aggregate RunMetrics computed from telemetry (M5) |
| `POST` | `/evaluations` | Validate and execute a benchmark suite synchronously (M6) |
| `GET` | `/evaluations` | List evaluation runs (M6) |
| `GET` | `/evaluations/{id}` | Evaluation run record incl. provenance/config (M6) |
| `GET` | `/evaluations/{id}/results` | Case executions with per-check evidence (M6) |
| `GET` | `/evaluations/{id}/summary` | Aggregate metrics + per-case reliability (M6) |

Statuses: unknown approval/run/evaluation → 404; already decided or wrong Run state → 409; invalid suite definition → 422.

---

## CLI

```powershell
python -m app.cli run "Inspect the workspace files and determine which contains the largest number."
python -m app.cli run "Inspect the workspace files." --stop-after 3   # dev: simulate a crash
python -m app.cli resume <run_id>                                    # continue an interrupted run
```

Approval gates (M4):

```powershell
python -m app.cli approvals <run_id>            # list approval requests for a run
python -m app.cli approve <approval_id>         # approve → executes the exact persisted action once
python -m app.cli deny <approval_id> [reason]   # deny   → model continues with denial observation
```

When a Run pauses, the CLI prints the **actual** IDs and arguments plus ready-to-paste approve/deny commands:

```text
Status : WAITING_FOR_APPROVAL
This run is paused awaiting a human approval decision.
run_id=6f1c…
approval_id=b48e…

Tool:
write_workspace_note

Arguments:
{
  "path": "approval_demo.txt",
  "content": "Huginn approval system works."
}

Approve:
python -m app.cli approve b48e…

Deny:
python -m app.cli deny b48e…
```

Observability (M5):

```powershell
python -m app.cli inspect <run_id>              # metrics + ordered event timeline
```

Evaluation (M6):

```powershell
python -m app.cli eval run huginn-core-v1 --repetitions 3   # execute a suite (path or suite id)
python -m app.cli eval show <evaluation_run_id>             # provenance + summary + per-check evidence
python -m app.cli eval list                                 # recent evaluation runs
python -m app.cli eval compare <eval_a> <eval_b>            # concise deltas
```

Example `eval run` output:

```text
Executions : 12  success 9  failure 3
Success rate       : 75.0%
Average score      : 0.750
Avg steps / latency: 1.75 / 3069ms
Avg tokens in/out  : 1292 / 295  (total 1586)
Invalid tool rate  : 0.0%  (retries/run 0.00)

Per-case reliability:
  [✓] calculator                   3/3 passed  avg_score=1.00  avg_steps=2.0
  [✗] largest-number               0/3 passed  avg_score=0.00  avg_steps=1.0
```

Example `eval compare` output:

```text
Success rate      80% → 95%   +15pp ↑
Avg steps         5.2 → 4.6   -0.6 ↑
Avg tokens        3200 → 4100 +900 ↓
```

`inspect` prints run status/duration, model/tool/retry/approval/memory counts, token totals (or "unknown" when the provider did not report usage), and the full ordered timeline:

```text
Run      : 6f1c…
Status   : COMPLETED
Duration : 5210ms
Steps    : 2

Model calls        : 2  (latency 4870ms)
Tokens in/out/total: unknown  (not reported by provider)
Tool calls         : 1  (retries 0, latency 12ms)
Approvals          : 1 requested  1 approved  0 denied
Memory             : 1 retrievals  1 writes
Errors             : 0

Timeline (14 events):
  #1    [·] 14:02:11  RUN_STARTED
  #3    [·] 14:02:11  MODEL_CALL_COMPLETED  model=…, latency…
  ...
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
| `HUGINN_APPROVALS_ENABLED` | `true` | `false` disables approval gates entirely (pre-M4 behaviour) |
| `HUGINN_MEMORY_PROVIDER` | `none` | `none` or `munin` |
| `HUGINN_MUNIN_BASE_URL` | `http://localhost:8001` | Munin memory API root |
| `HUGINN_MUNIN_NAMESPACE` | `huginn` | Memory namespace |
| `HUGINN_MUNIN_API_KEY` | *(empty)* | Optional Munin bearer token |
| `HUGINN_MUNIN_TIMEOUT_SECONDS` | `10` | Munin request timeout |
| `HUGINN_MEMORY_RETRIEVAL_LIMIT` | `5` | Max memory items retrieved per Run |

---

## Project structure

```
huginn/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── cli.py
│   ├── api/routes.py
│   ├── approvals/           M4 — models, policy, service, errors
│   ├── telemetry/           M5 — event model, redaction, service, metrics
│   ├── evaluation/          M6 — suite schema, evaluators, runner, metrics,
│   │                             scripted providers, comparison, store
│   ├── memory/              M3 — provider protocol, Munin, null, service
│   ├── tasks/               Task, Run, Step models + TaskService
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
│   │   └── builtin/        calculator, read_file, list_files,
│   │                       write_workspace_note (requires approval)
│   ├── persistence/        SQLite engine, ORM models, repositories
│   │                       (incl. sqlite_approval), app context
│   ├── runtime/
│   │   ├── engine.py       AgentEngine (run + resume + approve/deny)
│   │   ├── errors.py       AgentRuntimeError hierarchy + ResumeNotAllowedError
│   │   ├── limits.py       RuntimeLimits (+ dev stop_after_steps)
│   │   ├── prompts.py      System prompt + observation builders
│   │   ├── context.py      Resume context reconstruction
│   │   ├── wiring.py       Standard tool registry/executor builder
│   │   └── result.py       RunResult
│   ├── tracing/            TraceRecord, InMemoryTracer, SqliteTracer
├── alembic/                Migration environment + versions
│                           (0001 M2 schema, 0002 M3 memory, 0003 M4 approvals,
│                            0004 M5 telemetry, 0005 M6 evaluation)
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
│   ├── test_migration.py   Alembic migration verification (M2 + M3 + M4)
│   ├── test_memory.py      M3 memory integration tests
│   ├── test_approvals.py   M4 approval gate tests (engine/service/restart)
│   ├── test_approval_api.py M4 approval endpoint tests
│   ├── test_telemetry.py   M5 telemetry, redaction, metrics, restart tests
│   ├── test_observability_api.py M5 timeline/metrics endpoint tests
│   ├── test_evaluation_models.py    M6 suites/validation/scoring/metrics units
│   ├── test_evaluation_evaluators.py M6 deterministic evaluator units
│   ├── test_evaluation_runner.py    M6 runner integration + §55 restart acceptance
│   └── test_evaluation_api.py       M6 API endpoints + CLI behaviour
├── benchmarks/
│   ├── huginn-core-v1.json          mixed-mode reliability suite (8 cases)
│   └── huginn-local-agent-v1.json   live-model baseline suite (4 cases)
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
| **M3** | ✅ Complete | Munin memory integration (retrieval snapshot + completion events) |
| **M4** | ✅ Complete | Human approval gates (ALLOW / DENY / ASK, durable approvals) |
| **M5** | ✅ Complete | Observability and tracing (telemetry timeline, RunMetrics, redaction) |
| **M6** | ✅ Complete | Agent evaluation and benchmarking (suites, deterministic evaluators, repetitions, reliability, comparison) |

**Not implemented:** PostgreSQL, model routing, automatic best-model selection, MCP, multiple model providers, retry strategies beyond bounded backoff, browser automation, web search, multi-agent, frontend dashboard/charts/leaderboards, authentication/RBAC, OpenTelemetry/distributed tracing/Prometheus/Grafana, cost calculation, LLM-as-a-judge (deferred by design — M6 is deterministic-only), embeddings, vector databases, LangChain, LangGraph, CrewAI, AutoGen.

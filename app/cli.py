"""Minimal CLI entry point for manual Huginn testing (M5).

Usage::

    python -m app.cli run "Inspect the files in the demo workspace and determine which contains the largest number."
    python -m app.cli run "..." --stop-after 3      # simulate a crash after 3 steps
    python -m app.cli resume <run_id>               # continue an interrupted run

Approval gates (M4)::

    python -m app.cli approvals <run_id>            # list approval requests
    python -m app.cli approve <approval_id>         # approve and continue
    python -m app.cli deny <approval_id>            # deny and continue

Observability (M5)::

    python -m app.cli inspect <run_id>              # metrics + ordered timeline

The CLI talks to the same durable SQLite database as the API (default
``sqlite:///./data/huginn.db``), so a run started in one process can be
resumed or approved in another.

Requires a real OpenAI-compatible model server (see HUGINN_MODEL_BASE_URL).
When HUGINN_MEMORY_PROVIDER=munin (and HUGINN_MUNIN_BASE_URL is set), runs
also retrieve relevant long-term memory and persist a completion event to
Munin.  With the default provider ("none"), Huginn behaves as a plain M2
agent with no external memory dependency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys


def _build_context_and_engine():
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS

    ctx = build_app_context()
    engine = ctx.build_engine(limits=DEFAULT_LIMITS)
    return ctx, engine


async def _run_goal(goal: str, stop_after: int | None) -> None:
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS, RuntimeLimits
    from app.tasks.models import RunStatus

    ctx = build_app_context()
    task = ctx.task_service.create(goal=goal)

    limits = DEFAULT_LIMITS
    if stop_after is not None:
        limits = RuntimeLimits(
            max_steps=DEFAULT_LIMITS.max_steps,
            model_timeout_seconds=DEFAULT_LIMITS.model_timeout_seconds,
            tool_timeout_seconds=DEFAULT_LIMITS.tool_timeout_seconds,
            stop_after_steps=stop_after,
        )

    engine = await ctx.abuild_engine(limits=limits)

    print(f"\nHuginn starting  task_id={task.id}")
    print(f"Goal: {goal}\n")

    try:
        result = await engine.run(task_id=task.id, goal=goal)
    except KeyboardInterrupt:
        # The engine created exactly one Run for this Task before the
        # simulated interruption and persisted it as RUNNING — recover its
        # actual ID from durable storage so the resume command is usable.
        runs = ctx.run_service.list_runs_for_task(task.id)
        run_id = runs[-1].id if runs else None

        print(f"\n{'─' * 60}")
        print("PROCESS INTERRUPTION (simulated) — Run left RUNNING.")
        print(f"task_id={task.id}")
        if run_id is not None:
            print(f"run_id={run_id}")
            print()
            print("Resume with:")
            print(f"python -m app.cli resume {run_id}")
        else:
            print("Resume with:")
            print("python -m app.cli resume <run_id>")
        print(f"{'─' * 60}")
        return

    _print_result(result, ctx)


async def _resume_run(run_id: str) -> None:
    from app.approvals.errors import ApprovalRequiredError
    from app.models.openai_compatible import OpenAICompatibleProvider
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS

    ctx = build_app_context()
    engine = await ctx.abuild_engine(OpenAICompatibleProvider(), limits=DEFAULT_LIMITS)

    print(f"\nHuginn resuming  run_id={run_id}\n")

    try:
        result = await engine.resume(run_id)
    except ApprovalRequiredError as exc:
        # Plain resume must NEVER bypass an approval gate (M4).
        print(f"{'─' * 60}")
        print("Run is waiting for human approval.")
        if exc.approval_id:
            print(f"approval_id={exc.approval_id}")
            print()
            print("Approve with:")
            print(f"python -m app.cli approve {exc.approval_id}")
            print()
            print("Deny with:")
            print(f"python -m app.cli deny {exc.approval_id}")
        print(f"{'─' * 60}")
        sys.exit(1)
    except Exception as exc:  # surface resume-eligibility errors clearly
        print(f"Resume failed: {exc}")
        sys.exit(1)

    _print_result(result, ctx)


def _print_result(result, ctx) -> None:
    from app.tasks.models import RunStatus

    print(f"\n{'─' * 60}")
    print(f"Status : {result.status.value.upper()}")
    print(f"Steps  : {result.steps_executed}")

    if result.status == RunStatus.COMPLETED:
        print(f"Result : {result.result}")
        if result.error:
            print(f"Error  : {result.error}")
    elif result.status == RunStatus.WAITING_FOR_APPROVAL:
        _print_paused_for_approval(result, ctx)
    else:
        print(f"Error  : {result.error}")

    print(f"{'─' * 60}")

    _print_memory_summary(ctx, result.run_id)

    traces = ctx.tracer.get_by_run(result.run_id)
    if traces:
        print(f"\nTrace ({len(traces)} steps):")
        for t in traces:
            action = t.parsed_action or {}
            action_type = action.get("type", "")
            lat = f"{t.latency_ms:.0f}ms" if t.latency_ms is not None else "?ms"
            if action_type == "tool":
                status_sym = "✓" if t.tool_success else ("✗" if t.tool_success is not None else "…")
                extra = f"tool={t.tool_name}"
                if t.tool_attempt_count and t.tool_attempt_count > 1:
                    extra += f"  attempts={t.tool_attempt_count}"
                print(f"  Step {t.step_number:2d} [{status_sym}] {extra}  latency={lat}")
            elif action_type == "finish":
                print(f"  Step {t.step_number:2d} [→] finish  latency={lat}")
            else:
                code = t.tool_error_code or "error"
                print(f"  Step {t.step_number:2d} [{t.tool_error_code or '…'}]  latency={lat}")


def _print_paused_for_approval(result, ctx) -> None:
    """Print the paused-run banner using the ACTUAL persisted IDs/values."""
    approval_id = result.approval_request_id
    approval = None
    try:
        if approval_id:
            approval = ctx.approval_service.get(approval_id)
    except Exception:  # noqa: BLE001 — printing only
        approval = None

    print("This run is paused awaiting a human approval decision.")
    print(f"run_id={result.run_id}")
    if approval_id:
        print(f"approval_id={approval_id}")
    print()
    print("Tool:")
    if approval is not None:
        print(approval.tool_name)
        print()
        print("Arguments:")
        print(json.dumps(approval.tool_arguments, indent=2))
    else:
        print("(approval details unavailable)")

    if approval_id:
        print()
        print("Approve:")
        print(f"python -m app.cli approve {approval_id}")
        print()
        print("Deny:")
        print(f"python -m app.cli deny {approval_id}")


def _print_approvals(run_id: str, ctx) -> None:
    approvals = ctx.approval_service.list_by_run(run_id)
    if not approvals:
        print(f"No approval requests for run {run_id}")
        return
    for a in approvals:
        print(f"\napproval_id={a.id}")
        print(f"status   ={a.status.value.upper()}")
        print(f"tool     ={a.tool_name}")
        print(f"arguments={json.dumps(a.tool_arguments)}")
        print(f"step     ={a.step_number}")
        print(f"reason   ={a.reason}")
        if a.decided_at is not None:
            print(f"decided_at={a.decided_at.isoformat()}  decision_reason={a.decision_reason}")


# ---------------------------------------------------------------------------
# MCP (M7)
# ---------------------------------------------------------------------------


def _mcp_manager_or_exit():
    from app.mcp.errors import MCPConfigError
    from app.persistence.context import build_app_context

    ctx = build_app_context()
    manager = getattr(ctx, "mcp_manager", None)
    if manager is None:
        print("MCP is not configured (no config/mcp_servers.json found).")
        sys.exit(1)
    return ctx, manager


def _mcp_list_command() -> None:
    import asyncio

    ctx, manager = _mcp_manager_or_exit()

    async def run():
        statuses = await manager.discover_all()

        print(f"\n{len(statuses)} configured MCP server(s):\n")
        for s in statuses:
            mark = {"connected": "✓", "degraded": "~", "failed": "✗", "disabled": "·"}[s.status]
            print(f"  [{mark}] {s.name}  ({s.transport.value})")
            print(f"      status={s.status}  tools={s.tool_count}  required={s.required}")
            if s.protocol_version:
                print(f"      protocol={s.protocol_version}  server={s.server_info or '?'}")
            if s.last_discovered_at:
                line = f"      discovered={s.last_discovered_at.isoformat()}"
                if s.discovery_latency_ms is not None:
                    line += f"  latency={s.discovery_latency_ms:.0f}ms"
                print(line)
            if s.last_error:
                print(f"      last_error={s.last_error[:120]}")
        await manager.shutdown()

    asyncio.run(run())


async def _mcp_tools_run(manager, server_filter: str | None) -> None:
    await manager.discover_all()
    tools = manager.all_tools()
    if server_filter:
        tools = [t for t in tools if t.server_name == server_filter]
    if not tools:
        print("No MCP tools discovered.")
        return
    print(f"\n{len(tools)} MCP tool(s):\n")
    for t in sorted(tools, key=lambda x: x.registry_name):
        print(f"  {t.registry_name}")
        desc = (t.description.strip()[:110] + "…") if len(t.description.strip()) > 110 \
            else t.description.strip()
        if desc:
            print(f"      {desc}")
    cfg_names = {
        n: manager.get_config(n).tool_policies for n in manager.server_names
    }
    governed = sum(
        1 for n, policies in cfg_names.items() for _ in policies
    )
    print(f"\nLocal policy overrides configured: {governed}")
    await manager.shutdown()


def _mcp_tools_command(server_filter: str | None) -> None:
    import asyncio

    ctx, manager = _mcp_manager_or_exit()
    asyncio.run(_mcp_tools_run(manager, server_filter))


async def _mcp_refresh_run(manager, server: str | None) -> None:
    statuses = await manager.refresh(server)
    for s in statuses:
        print(f"  {s.name}: status={s.status} tools={s.tool_count} "
              f"(discovered {s.last_discovered_at.isoformat() if s.last_discovered_at else '-'})")
    await manager.shutdown()


def _mcp_refresh_command(server: str | None) -> None:
    import asyncio

    ctx, manager = _mcp_manager_or_exit()
    try:
        asyncio.run(_mcp_refresh_run(manager, server))
    except Exception as exc:
        print(f"Refresh failed: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Evaluation (M6)
# ---------------------------------------------------------------------------


def _build_eval_runner():
    from app.evaluation.runner import EvaluationRunner
    from app.persistence.context import build_app_context
    from app.persistence.repositories.sqlite_evaluation import SqliteEvaluationRepository

    ctx = build_app_context()

    def factory():
        return ctx

    repository = SqliteEvaluationRepository(ctx.database)
    return repository, EvaluationRunner(repository, context_factory=factory)


async def _eval_run_command(suite_ref: str, repetitions: int) -> None:
    from app.api.routes import _evaluation_summary_dict

    _, runner = _build_eval_runner()

    print(f"\nHuginn evaluation  suite={suite_ref}  repetitions={repetitions}\n")
    try:
        evaluation_run_id = await runner.run_suite_file(suite_ref, repetitions=repetitions)
    except Exception as exc:
        print(f"Evaluation failed: {exc}")
        sys.exit(1)

    record = runner.get_record(evaluation_run_id)
    summary = _evaluation_summary_dict(runner.get_summary(evaluation_run_id))

    print(f"{'─' * 60}")
    print(f"Evaluation : {evaluation_run_id}")
    print(f"Suite      : {record.suite_id} v{record.suite_version}  (hash {record.suite_hash[:12]}…)")
    print(f"Status     : {record.status.value}")
    print()
    print(f"Executions : {summary['execution_count']}  "
          f"success {summary['success_count']}  failure {summary['failure_count']}")
    print(f"Success rate       : {summary['success_rate'] * 100:.1f}%")
    print(f"Average score      : {summary['average_score']:.3f}")
    print(f"Avg steps / latency: {summary['average_steps']:.2f} / {summary['average_latency_ms']:.0f}ms")
    if summary["average_total_tokens"] is not None:
        print(f"Avg tokens in/out  : {summary['average_input_tokens']} / "
              f"{summary['average_output_tokens']}  (total {summary['average_total_tokens']})")
    else:
        print("Avg tokens         : unknown (provider did not report usage)")
    print(f"Invalid tool rate  : {summary['invalid_tool_call_rate'] * 100:.1f}%  "
          f"(retries/run {summary['retry_frequency']:.2f})")
    print(f"{'─' * 60}")

    print("\nPer-case reliability:")
    for rel in summary["case_reliability"]:
        mark = "✓" if rel["success_rate"] == 1.0 else ("✗" if rel["success_rate"] == 0.0 else "~")
        print(f"  [{mark}] {rel['case_id']:<28} {rel['successes']}/{rel['runs']} passed  "
              f"avg_score={rel['average_score']:.2f}  avg_steps={rel['average_steps']:.1f}")

    failures = [
        e for e in runner.get_results(evaluation_run_id) if not e.success
    ]
    if failures:
        print("\nFailed executions:")
        for e in failures:
            reason = (e.failure_reason or "").split("; ")[0]
            print(f"  {e.case_id} rep={e.repetition}  category={e.failure_category.value if e.failure_category else '?'}  {reason[:90]}")

    print(f"\nInspect with: python -m app.cli eval show {evaluation_run_id}")


def _eval_show_command(evaluation_run_id: str) -> None:
    from app.api.routes import _evaluation_summary_dict

    repository, runner = _build_eval_runner()
    try:
        record = runner.get_record(evaluation_run_id)
    except Exception:
        print(f"Evaluation run not found: {evaluation_run_id}")
        sys.exit(1)

    summary = _evaluation_summary_dict(runner.get_summary(evaluation_run_id))
    executions = runner.get_results(evaluation_run_id)

    print(f"\n{'─' * 60}")
    print(f"Evaluation : {record.id}")
    print(f"Suite      : {record.suite_id} v{record.suite_version}")
    print(f"Suite hash : {record.suite_hash}")
    print(f"Commit     : {record.git_commit or '(unavailable)'}")
    print(f"Started    : {record.started_at.isoformat()}")
    print(f"Finished   : {record.finished_at.isoformat() if record.finished_at else '-'}")
    print(f"Status     : {record.status.value}")
    cfg = record.config or {}
    print(f"Model      : {cfg.get('model_provider_class', '?')} / {cfg.get('model_name', '?')}"
          f"  temperature={cfg.get('temperature')}")
    print(f"Approvals  : {'enabled' if cfg.get('approvals_enabled') else 'disabled'}  "
          f"memory={cfg.get('memory_provider_used_in_eval', '?')}")
    print(f"{'─' * 60}")

    print(f"\nSummary:")
    print(f"  Executions           : {summary['execution_count']} "
          f"({summary['success_count']} passed, {summary['failure_count']} failed)")
    print(f"  Execution success    : {summary['success_rate'] * 100:.1f}%")
    print(f"  Average score        : {summary['average_score']:.3f}")
    print(f"  Avg steps            : {summary['average_steps']:.2f}")
    lat = summary["average_latency_ms"]
    med = summary["median_latency_ms"]
    p95 = summary["p95_latency_ms"]
    print(f"  Latency avg/med/p95  : {lat:.0f}ms / "
          f"{med:.0f}ms / {p95:.0f}ms" if med is not None and p95 is not None else "")
    if summary["average_total_tokens"] is not None:
        print(f"  Tokens in/out/total  : {summary['average_input_tokens']} / "
              f"{summary['output_tokens'] if False else summary['average_output_tokens']} / "
              f"{summary['average_total_tokens']}  "
              f"(over {summary['token_reporting_executions']} complete-usage runs)")
    else:
        print("  Tokens               : unknown (no complete usage reported)")
    print(f"  Tool calls           : {summary['tool_call_count']}  "
          f"invalid {summary['invalid_tool_call_count']} "
          f"({summary['invalid_tool_call_rate'] * 100:.1f}%)  "
          f"retries {summary['tool_retry_count']}")
    print(f"  Approvals requested  : {summary['approval_request_count']}")
    print(f"  Memory retrievals ok : {summary['memory_retrieval_count']}")

    print("\nCase reliability:")
    for rel in summary["case_reliability"]:
        mark = "✓" if rel["success_rate"] == 1.0 else ("✗" if rel["success_rate"] == 0.0 else "~")
        print(f"  [{mark}] {rel['case_id']:<28} {rel['successes']}/{rel['runs']}  "
              f"rate={rel['success_rate'] * 100:.0f}%  score={rel['average_score']:.2f}  "
              f"steps={rel['average_steps']:.1f}  latency={rel['average_latency_ms']:.0f}ms")

    print("\nExecutions:")
    for e in executions:
        status_mark = "PASS" if e.success else "FAIL"
        print(f"  [{status_mark}] {e.case_id} rep={e.repetition} mode={e.mode.value} "
              f"score={e.score:.2f} steps={e.steps_executed} run={e.run_id or '-'}")
        for c in e.checks:
            mark = "✓" if c.passed else "✗"
            req = "" if c.required else " (informational)"
            print(f"       {mark} {c.evaluator_type.value}{req}: {c.message}")


def _eval_list_command() -> None:
    _, runner = _build_eval_runner()
    records = runner.list_runs()
    if not records:
        print("No evaluation runs recorded.")
        return
    print(f"\n{len(records)} evaluation run(s):")
    for r in reversed(records[-10:]):
        print(f"  {r.id}  {r.suite_id:<24} v{r.suite_version}  {r.status.value:<9} "
              f"reps={r.repetitions}  started={r.started_at.isoformat()}")
    print()


def _eval_compare_command(id_a: str, id_b: str) -> None:
    from app.evaluation.comparison import compare_evaluations

    _, runner = _build_eval_runner()
    try:
        summary_a = runner.get_summary(id_a)
        summary_b = runner.get_summary(id_b)
    except Exception:
        print("One or both evaluation ids were not found.")
        sys.exit(1)

    report = compare_evaluations(summary_a, summary_b)

    print(f"\nA: {report['a']['suite_id']} ({report['a']['evaluation_run_id']})")
    print(f"B: {report['b']['suite_id']} ({report['b']['evaluation_run_id']})\n")
    label_width = max(len(k) for k in report["deltas"])
    for metric, entry in report["deltas"].items():
        a_val, b_val, delta = entry["a"], entry["b"], entry["delta"]
        if a_val is None and b_val is None:
            print(f"  {metric:<{label_width}}  n/a → n/a")
            continue

        def fmt(v):
            return "n/a" if v is None else (
                f"{v * 100:.1f}%" if metric.endswith("_rate") or metric == "success_rate"
                else f"{v:.2f}" if isinstance(v, float) else str(v)
            )

        arrow = {"better": "↑", "worse": "↓", "same": "="}.get(entry["direction"], "")
        delta_txt = "n/a" if delta is None else (
            f"{delta * 100:+.1f}pp" if metric == "success_rate" and abs(delta) <= 1
            and abs(a_val) <= 1 and abs(b_val) <= 1 and metric != "retry_frequency"
            else f"{delta:+.2f}"
        )
        print(f"  {metric:<{label_width}}  {fmt(a_val)} → {fmt(b_val)}  {delta_txt} {arrow}".rstrip())
    print()


def _mcp_command(argv: list[str]) -> None:
    # argv is full sys.argv; argv[1] == "mcp".
    if len(argv) < 3:
        print("Usage: python -m app.cli mcp <list|tools|refresh> [server]")
        print("  mcp list                — configured servers + status")
        print("  mcp tools [server]      — discovered namespaced tools")
        print("  mcp refresh [server]    — re-discover one/all servers")
        sys.exit(1)

    sub, rest = argv[2], argv[3:]
    if sub == "list":
        _mcp_list_command()
    elif sub == "tools":
        _mcp_tools_command(rest[0] if rest else None)
    elif sub == "refresh":
        _mcp_refresh_command(rest[0] if rest else None)
    else:
        print(f"Unknown mcp subcommand: {sub}")
        sys.exit(1)


def _eval_command(argv: list[str]) -> None:
    # argv is the full sys.argv; argv[1] == "eval".
    if len(argv) < 3:
        print("Usage: python -m app.cli eval <run|show|list|compare> [args]")
        print('  eval run <suite_path_or_id> [--repetitions N]')
        print("  eval show <evaluation_run_id>")
        print("  eval list")
        print("  eval compare <evaluation_id_a> <evaluation_id_b>")
        sys.exit(1)

    sub, rest = argv[2], argv[3:]
    if sub == "run":
        repetitions = 1
        if "--repetitions" in rest:
            idx = rest.index("--repetitions")
            if idx + 1 >= len(rest):
                print("Error: --repetitions requires a number.")
                sys.exit(1)
            repetitions = int(rest[idx + 1])
            rest = rest[:idx] + rest[idx + 2:]
        if repetitions < 1:
            print("Error: --repetitions must be >= 1.")
            sys.exit(1)
        suite_ref = " ".join(rest).strip()
        if not suite_ref:
            print("Error: please provide a suite path or id (e.g. huginn-core-v1).")
            sys.exit(1)
        asyncio.run(_eval_run_command(suite_ref, repetitions))
    elif sub == "show":
        if len(rest) < 1:
            print("Error: please provide an evaluation_run_id.")
            sys.exit(1)
        _eval_show_command(rest[0])
    elif sub == "list":
        _eval_list_command()
    elif sub == "compare":
        if len(rest) < 2:
            print("Error: please provide two evaluation_run_ids.")
            sys.exit(1)
        _eval_compare_command(rest[0], rest[1])
    else:
        print(f"Unknown eval subcommand: {sub}")
        sys.exit(1)


def _print_memory_summary(ctx, run_id: str) -> None:
    """M3 — concise, one-line summary of memory integration for a Run."""
    retrieval = ctx.memory_service.get_retrieval(run_id)
    writes = ctx.memory_service.list_writes(run_id)
    if retrieval is None and not writes:
        return
    if retrieval is not None:
        status = "ok" if retrieval.success else "unavailable"
        print(f"Memory : {retrieval.provider} retrieval={status} items={retrieval.item_count}")
    if writes:
        ok = sum(1 for w in writes if w.success)
        print(f"Memory : {ok}/{len(writes)} completion event(s) stored")


def _inspect_command(run_id: str) -> None:
    from app.persistence.context import build_app_context
    from app.telemetry.metrics import compute_run_metrics

    ctx = build_app_context()
    try:
        run = ctx.run_service.get_run(run_id)
    except Exception:
        print(f"Run not found: {run_id}")
        sys.exit(1)

    events = ctx.telemetry_service.list_by_run(run_id)
    if events:
        metrics = compute_run_metrics(events)
    else:
        from app.telemetry.metrics import RunMetrics

        metrics = RunMetrics(run_id=run.id, task_id=run.task_id)

    print(f"\n{'─' * 60}")
    print(f"Run      : {run.id}")
    print(f"Task     : {run.task_id}")
    print(f"Status   : {run.status.value.upper()}")
    print(f"Duration : {metrics.duration_ms:.0f}ms")
    print(f"Steps    : {metrics.step_count}")
    print()
    print(f"Model calls        : {metrics.model_call_count}  "
          f"(latency {metrics.model_latency_ms:.0f}ms)")
    if metrics.total_tokens is not None:
        tok = f"{metrics.input_tokens}/{metrics.output_tokens}/{metrics.total_tokens}"
    else:
        tok = "unknown"
    complete = "complete" if metrics.token_usage_complete else "not reported by provider"
    print(f"Tokens in/out/total: {tok}  ({complete})")
    print(f"Tool calls         : {metrics.tool_call_count}  "
          f"(retries {metrics.tool_retry_count}, latency {metrics.tool_latency_ms:.0f}ms)")
    print(f"Approvals          : {metrics.approval_request_count} requested  "
          f"{metrics.approval_approved_count} approved  "
          f"{metrics.approval_denied_count} denied")
    print(f"Memory             : {metrics.memory_retrieval_count} retrievals  "
          f"{metrics.memory_write_count} writes")
    print(f"Errors             : {metrics.error_count}")
    print(f"{'─' * 60}")

    if not events:
        print("No telemetry events recorded for this run.")
        return

    print(f"\nTimeline ({len(events)} events):")
    for e in events:
        ts = e.timestamp.strftime("%H:%M:%S") if e.timestamp else "??:??:??"
        dur = f" {e.duration_ms:.0f}ms" if e.duration_ms is not None else ""
        step = f" step={e.step_number}" if e.step_number else ""
        mark = "✗" if e.success is False else "·"
        detail_parts = []
        p = e.payload or {}
        for key in ("tool_name", "memory_provider", "model", "approval_id", "reason"):
            if p.get(key):
                value = str(p[key])
                detail_parts.append(f"{key.replace('_name', '')}={value[:60]}")
        if e.error_code:
            detail_parts.append(f"error={e.error_code}")
        detail = ("  " + ", ".join(detail_parts)) if detail_parts else ""
        print(f"  #{e.sequence:<4} [{mark}] {ts}  {e.event_type.value}{dur}{step}{detail}")
    print(f"{'─' * 60}")


def main() -> None:
    """CLI entry point."""
    # Windows consoles may default to a legacy codepage (e.g. cp1252) that
    # cannot encode the CLI's box-drawing characters.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # pragma: no cover - exotic streams
                pass

    if len(sys.argv) < 2:
        print('Usage: python -m app.cli run "<goal>" [--stop-after N]')
        print("       python -m app.cli resume <run_id>")
        print("       python -m app.cli approvals <run_id>")
        print("       python -m app.cli inspect <run_id>")
        print("       python -m app.cli approve <approval_id> [reason...]")
        print("       python -m app.cli deny <approval_id> [reason...]")
        print("       python -m app.cli eval <run|show|list|compare> [args]")
        sys.exit(1)

    command = sys.argv[1]

    if command == "eval":
        _eval_command(sys.argv)
        return

    if command == "mcp":
        _mcp_command(sys.argv)
        return

    if command == "models":
        _models_command(sys.argv)
        return

    if command == "run":
        args = sys.argv[2:]
        stop_after: int | None = None
        if "--stop-after" in args:
            idx = args.index("--stop-after")
            if idx + 1 >= len(args):
                print("Error: --stop-after requires a number.")
                sys.exit(1)
            stop_after = int(args[idx + 1])
            args = args[:idx] + args[idx + 2 :]
        goal = " ".join(args)
        if not goal:
            print('Error: please provide a goal string.')
            sys.exit(1)
        asyncio.run(_run_goal(goal, stop_after))
    elif command == "inspect":
        if len(sys.argv) < 3:
            print("Error: please provide a run_id.")
            print("Example: python -m app.cli inspect <run_id>")
            sys.exit(1)
        _inspect_command(sys.argv[2])
    elif command == "resume":
        if len(sys.argv) < 3:
            print("Error: please provide a run_id.")
            print("Example: python -m app.cli resume <run_id>")
            sys.exit(1)
        asyncio.run(_resume_run(sys.argv[2]))
    elif command == "approvals":
        if len(sys.argv) < 3:
            print("Error: please provide a run_id.")
            print("Example: python -m app.cli approvals <run_id>")
            sys.exit(1)
        _approvals_command(sys.argv[2])
    elif command in ("approve", "deny"):
        if len(sys.argv) < 3:
            print(f"Error: please provide an approval_id.")
            print(f"Example: python -m app.cli {command} <approval_id>")
            sys.exit(1)
        approval_id = sys.argv[2]
        reason = " ".join(sys.argv[3:])
        asyncio.run(_decide_command(command, approval_id, reason))
    else:
        print(f"Unknown command: {command}")
        print('Usage: python -m app.cli run "<goal>" [--stop-after N]')
        print("       python -m app.cli resume <run_id>")
        print("       python -m app.cli approvals <run_id>")
        print("       python -m app.cli inspect <run_id>")
        print("       python -m app.cli approve <approval_id> [reason...]")
        print("       python -m app.cli deny <approval_id> [reason...]")
        print("       python -m app.cli eval <run|show|list|compare> [args]")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Models (M8)
# ---------------------------------------------------------------------------


def _build_routing_context(goal: str, *, privacy_requirement: str = "any",
                           tags: list[str] | None = None,
                           category: str | None = None) -> Any:
    from app.routing.models import RoutingContext

    return RoutingContext(
        goal=goal,
        task_tags=tags or [],
        requires_tools=True,
        requires_mcp=False,
        memory_enabled=False,
        approval_sensitive=False,
        estimated_complexity="medium",
        privacy_requirement=privacy_requirement,
        preferred_low_latency=False,
        task_category=category,
    )


def _models_list_command() -> None:
    from app.persistence.context import build_app_context

    ctx = build_app_context()
    registry = ctx.routed_provider._registry  # type: ignore[attr-access]
    default = registry.get_default()
    print(f"\n{len(registry.names())} configured model provider(s):\n")
    for name in registry.names():
        cfg = registry.get_config(name)
        mark = "★" if name == default else " "
        print(f"  {mark} {name:<28} {cfg.provider}  model={cfg.model}")
        print(f"      enabled={cfg.enabled}  privacy={cfg.privacy.value}  "
              f"tags={cfg.tags or '-'}")
        print(f"      base_url={cfg.base_url or '-'}  "
              f"api_key_env={cfg.api_key_env or '-'}")
        if cfg.capabilities.supports_structured_actions is False:
            print(f"      NOTE: does not support structured actions")


def _models_status_command() -> None:
    from app.persistence.context import build_app_context

    ctx = build_app_context()
    registry = ctx.routed_provider._registry  # type: ignore[attr-access]
    health = registry.refresh_health()
    print(f"\nProvider availability ({len(health)} checked):\n")
    for name in registry.names():
        h = health.get(name, registry.health(name))
        mark = "✓" if h.available else "✗"
        err = f"  ({h.error[:120]})" if h.error else ""
        print(f"  [{mark}] {name:<28} available={h.available}{err}")


async def _models_route_command(goal: str, *, privacy: str = "any",
                                tags: list[str] | None = None,
                                category: str | None = None) -> None:
    from app.persistence.context import build_app_context

    ctx = build_app_context()
    provider = ctx.routed_provider
    context = _build_routing_context(
        goal, privacy_requirement=privacy, tags=tags, category=category,
    )
    decision = await provider.preview(context)
    print(f"\nRouting preview  policy={decision.policy}\n")
    print(f"  selected_provider = {decision.provider_name}")
    print(f"  selected_model    = {decision.model_name}")
    print(f"  reason           = {decision.reason}")
    if decision.candidate_scores:
        print(f"\n  Candidates ({len(decision.candidate_scores)}):")
        for c in decision.candidate_scores:
            excl = f"  — {c.excluded_reason}" if c.excluded_reason else ""
            print(f"    {c.provider_name:<28} score={c.score:.3f}{excl}")


def _models_command(argv: list[str]) -> None:
    # argv is full sys.argv; argv[1] == "models".
    if len(argv) < 3:
        print("Usage: python -m app.cli models <list|status|route> [args]")
        print("  models list                  — configured providers + config")
        print("  models status                — live availability (/models)")
        print('  models route "<goal>" [--privacy local_only] [--tag fast] '
              "[--category <cat>]")
        sys.exit(1)

    sub, rest = argv[2], argv[3:]
    if sub == "list":
        _models_list_command()
    elif sub == "status":
        _models_status_command()
    elif sub == "route":
        goal = " ".join(rest)
        if not goal:
            print("Error: please provide a goal string.")
            sys.exit(1)
        privacy = "any"
        tags: list[str] = []
        category = None
        i = 0
        while i < len(rest):
            if rest[i] == "--privacy" and i + 1 < len(rest):
                privacy = rest[i + 1]
                i += 2
            elif rest[i] == "--tag" and i + 1 < len(rest):
                tags.append(rest[i + 1])
                i += 2
            elif rest[i] == "--category" and i + 1 < len(rest):
                category = rest[i + 1]
                i += 2
            else:
                i += 1
        asyncio.run(_models_route_command(goal, privacy=privacy, tags=tags, category=category))
    else:
        print(f"Unknown models subcommand: {sub}")
        sys.exit(1)


def _approvals_command(run_id: str) -> None:
    from app.persistence.context import build_app_context

    ctx = build_app_context()
    try:
        ctx.run_service.get_run(run_id)
    except Exception as exc:
        print(f"Run not found: {run_id}")
        sys.exit(1)
    _print_approvals(run_id, ctx)


async def _decide_command(command: str, approval_id: str, reason: str) -> None:
    from app.approvals.errors import (
        AlreadyDecidedError,
        ApprovalNotFoundError,
        RunNotWaitingForApprovalError,
    )
    from app.persistence.context import build_app_context
    from app.runtime.limits import DEFAULT_LIMITS

    ctx = build_app_context()
    engine = await ctx.abuild_engine(limits=DEFAULT_LIMITS)

    print(f"\nHuginn {command}  approval_id={approval_id}\n")

    try:
        if command == "approve":
            result = await engine.approve(approval_id, decided_by="cli", reason=reason)
        else:
            result = await engine.deny(approval_id, decided_by="cli", reason=reason)
    except ApprovalNotFoundError as exc:
        print(f"Decision failed: {exc}")
        sys.exit(1)
    except AlreadyDecidedError as exc:
        print(f"Decision failed: {exc}")
        sys.exit(1)
    except RunNotWaitingForApprovalError as exc:
        print(f"Decision failed: {exc}")
        sys.exit(1)

    _print_result(result, ctx)


if __name__ == "__main__":
    main()

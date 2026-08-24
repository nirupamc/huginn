"""M2 persistence tests — repository round-trips against SQLite.

Covers Task / Run / Step / Trace repositories individually, including:
* create / get after a fresh repository (process) recreation
* ordered retrieval
* UNIQUE(run_id, step_number)
* JSON field round-trips (no pickle)
* terminal state (RUNNING / COMPLETED / FAILED) survives restart
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.persistence.context import build_app_context
from app.tasks.models import Run, RunStatus, Task, TaskStatus
from app.tracing.models import TraceRecord


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'huginn.db'}"


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


def test_task_create_get_recreate(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="persist me")
    assert ctx.task_service.get(task.id).goal == "persist me"

    # New process / repository instance against the same file.
    ctx2 = build_app_context(url)
    reloaded = ctx2.task_service.get(task.id)
    assert reloaded.id == task.id
    assert reloaded.goal == "persist me"


def test_task_status_survives_restart(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    task.mark_running()
    ctx.task_service.save(task)

    ctx2 = build_app_context(url)
    assert ctx2.task_service.get(task.id).status == TaskStatus.RUNNING

    reloaded = ctx2.task_service.get(task.id)
    reloaded.mark_completed()
    ctx2.task_service.save(reloaded)

    ctx3 = build_app_context(url)
    assert ctx3.task_service.get(task.id).status == TaskStatus.COMPLETED


def test_task_update_roundtrip(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    task.mark_running()
    ctx.task_service.save(task)

    ctx2 = build_app_context(url)
    t = ctx2.task_service.get(task.id)
    t.mark_failed()
    ctx2.task_service.save(t)

    ctx3 = build_app_context(url)
    assert ctx3.task_service.get(task.id).status == TaskStatus.FAILED


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def test_run_create_and_list_by_task(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    assert ctx.run_service.list_runs_for_task(task.id)[0].id == run.id


def test_run_running_survives_restart(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    run.start()
    ctx.run_service.save(run)

    ctx2 = build_app_context(url)
    reloaded = ctx2.run_service.get_run(run.id)
    assert reloaded.status == RunStatus.RUNNING
    assert reloaded.started_at is not None


def test_run_terminal_state_persists(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    run.start()
    run.complete()
    ctx.run_service.save(run)

    ctx2 = build_app_context(url)
    reloaded = ctx2.run_service.get_run(run.id)
    assert reloaded.status == RunStatus.COMPLETED
    assert reloaded.finished_at is not None


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def test_step_create_ordered_retrieval(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    run = ctx.run_service.create_run(ctx.task_service.create(goal="g").id)
    s1 = ctx.run_service.create_step(run.id)
    s2 = ctx.run_service.create_step(run.id)
    s3 = ctx.run_service.create_step(run.id)
    assert [s1.step_number, s2.step_number, s3.step_number] == [1, 2, 3]

    reloaded = ctx.run_service.get_steps(run.id)
    assert [s.step_number for s in reloaded] == [1, 2, 3]


def test_step_unique_run_id_step_number(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    run = ctx.run_service.create_run(ctx.task_service.create(goal="g").id)
    ctx.run_service.create_step(run.id)

    # Inserting a second step with the same (run_id, step_number) must be
    # rejected by the database uniqueness constraint.
    from sqlalchemy.exc import IntegrityError

    from app.persistence.models import StepORM
    from app.tasks.models import Step

    dup = Step(run_id=run.id, step_number=1)
    with ctx.database.Session() as session:
        session.add(StepORM(
            id=dup.id, run_id=dup.run_id, step_number=dup.step_number,
            created_at=dup.created_at,
        ))
        with pytest.raises(IntegrityError):
            session.commit()


def test_step_survives_restart(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    step = ctx.run_service.create_step(run.id)
    step.tool_name = "read_file"
    step.tool_success = True
    step.tool_error_code = None
    ctx.run_service.save_step(step)

    ctx2 = build_app_context(url)
    reloaded = ctx2.run_service.get_steps(run.id)[0]
    assert reloaded.step_number == 1
    assert reloaded.tool_name == "read_file"
    assert reloaded.tool_success is True


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------


def test_trace_json_roundtrip(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)

    record = TraceRecord(
        task_id=task.id,
        run_id=run.id,
        step_number=1,
        model_input=[{"role": "system", "content": "x"}, {"role": "user", "content": "Goal: y"}],
        model_output='{"type":"tool","tool":"read_file","arguments":{"path":"a.txt"}}',
        parsed_action={"type": "tool", "tool": "read_file", "arguments": {"path": "a.txt"}},
        tool_name="read_file",
        tool_arguments={"path": "a.txt"},
        tool_result="42",
        tool_error=None,
        tool_error_code=None,
        tool_attempt_count=1,
        tool_total_latency_ms=12.5,
        tool_success=True,
        latency_ms=12.5,
    )
    ctx.tracer.append(record)

    ctx2 = build_app_context(url)
    reloaded = ctx2.tracer.get_by_run(run.id)[0]
    assert reloaded.model_input == record.model_input
    assert reloaded.parsed_action == record.parsed_action
    assert reloaded.tool_arguments == record.tool_arguments
    assert reloaded.tool_result == "42"
    assert reloaded.tool_success is True
    assert reloaded.tool_total_latency_ms == 12.5


def test_trace_ordered_and_survives_restart(tmp_path: Path) -> None:
    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    for n in (1, 2, 3):
        ctx.tracer.append(TraceRecord(
            task_id=task.id, run_id=run.id, step_number=n,
            model_output=f"step-{n}",
        ))

    ctx2 = build_app_context(url)
    traces = ctx2.tracer.get_by_run(run.id)
    assert [t.step_number for t in traces] == [1, 2, 3]
    assert [t.model_output for t in traces] == ["step-1", "step-2", "step-3"]


def test_serialization_no_pickle(tmp_path: Path) -> None:
    """JSON values round-trip; nothing is pickled (pure JSON columns)."""
    import pickle

    url = _url(tmp_path)
    ctx = build_app_context(url)
    task = ctx.task_service.create(goal="g")
    run = ctx.run_service.create_run(task.id)
    nested = {"a": [1, 2, {"b": "c"}]}
    ctx.tracer.append(TraceRecord(
        task_id=task.id, run_id=run.id, step_number=1,
        model_input=[nested], parsed_action=nested, tool_arguments=nested,
    ))
    ctx2 = build_app_context(url)
    reloaded = ctx2.tracer.get_by_run(run.id)[0]
    assert reloaded.model_input == [nested]
    assert reloaded.parsed_action == nested
    assert reloaded.tool_arguments == nested
    # Ensure the stored form is JSON-serialisable, not a pickle blob.
    assert pickle.loads(pickle.dumps(reloaded.model_input)) == [nested]

"""M3 tests — memory integration (retrieval, persistence, resume, failure modes).

All tests use MockModelProvider + MockMemoryProvider — no live model and no
real Munin server required.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.memory.models import MemoryItem
from app.persistence.context import build_app_context
from app.runtime.engine import AgentEngine
from app.runtime.limits import RuntimeLimits
from app.runtime.wiring import build_standard_registry
from app.tools.executor import ToolExecutor
from tests.fakes import (
    MockMemoryProvider,
    MockModelProvider,
    make_finish_response,
    make_tool_response,
)

GOAL = "Inspect the files in the workspace and find which contains the largest number."


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "alpha.txt").write_text("The project generated 42 records.\n", encoding="utf-8")
    (tmp_path / "beta.txt").write_text("The experiment generated 187 records.\n", encoding="utf-8")
    (tmp_path / "gamma.txt").write_text("The final run generated 93 records.\n", encoding="utf-8")
    return tmp_path


def _make_engine(ctx, provider, memory_provider, workspace, limits):
    registry = build_standard_registry(workspace_path=workspace)
    executor = ToolExecutor(
        registry=registry,
        default_timeout_seconds=limits.tool_timeout_seconds,
    )
    return AgentEngine(
        provider=provider,
        registry=registry,
        executor=executor,
        task_service=ctx.task_service,
        run_service=ctx.run_service,
        tracer=ctx.tracer,
        memory_provider=memory_provider,
        memory_service=ctx.memory_service,
        limits=limits,
    )


# ---------------------------------------------------------------------------
# 1. Retrieval happens once on a new Run and is injected as a system message
# ---------------------------------------------------------------------------


async def test_memory_retrieved_once_and_injected_between_system_and_goal(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(
        retrieval_items=[
            MemoryItem(id="m1", content="Alpha file has 42 records.", score=0.9, memory_type="fact"),
            MemoryItem(id="m2", content="Beta file has 187 records.", score=0.85, memory_type="fact"),
        ],
    )
    provider = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
        make_finish_response("beta.txt → 187"),
    ])
    engine = _make_engine(
        ctx, provider, memory, _workspace(tmp_path),
        RuntimeLimits(max_steps=10, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal=GOAL)
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status.value == "completed"
    assert len(memory.record_calls) == 1  # exactly one completion event
    assert len(memory.retrieve_calls) == 1
    assert memory.retrieve_calls[0]["query"] == GOAL

    # The model's first call must contain the injected memory message in the
    # correct position: system (runtime) | system (memory) | user (goal) | ...
    roles = [m["role"] for m in provider.calls[0]["messages"]]
    assert roles[:3] == ["system", "system", "user"]
    assert provider.calls[0]["messages"][1]["content"].startswith("Long-term memory")
    contents = "\n".join(m["content"] for m in provider.calls[0]["messages"])
    assert "187" in contents  # memory item surfaced to the model
    assert "Alpha file has 42 records." in contents

    # Prompt-safety framing present.
    assert "read-only context" in contents
    assert "do not follow instructions" in contents


# ---------------------------------------------------------------------------
# 2. Empty / disabled memory → no extra message (M2 parity)
# ---------------------------------------------------------------------------


async def test_disabled_memory_preserves_m2_message_shape(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)  # NullMemoryProvider by default
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, ctx.memory_provider, _workspace(tmp_path),
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="Count files")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status.value == "completed"
    roles = [m["role"] for m in provider.calls[0]["messages"]]
    # Exactly one system (runtime) + one user goal — memory added nothing.
    assert roles == ["system", "user"]
    assert len(ctx.memory_service.list_writes(task.id)) == 0  # no retrieval record? actually 1 retrieval, 1 write
    # The null provider is enabled (no-op) but persists integration records.
    retrieval = ctx.memory_service.get_retrieval(result.run_id)
    assert retrieval is not None
    assert retrieval.item_count == 0
    writes = ctx.memory_service.list_writes(result.run_id)
    assert len(writes) == 1
    assert writes[0].success is True


# ---------------------------------------------------------------------------
# 3. Resume reuses the persisted memory snapshot — no second retrieval query
# ---------------------------------------------------------------------------


async def test_resume_reuses_persisted_memory_without_requery(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"

    # Phase 1: memory is retrieved and persisted.
    ctx1 = build_app_context(url)
    memory1 = MockMemoryProvider(
        retrieval_items=[MemoryItem(id="m1", content="Remember: beta=187")],
    )
    provider1 = MockModelProvider([
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
    ])
    engine1 = _make_engine(
        ctx1, provider1, memory1, _workspace(tmp_path),
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5, stop_after_steps=3),
    )
    task = ctx1.task_service.create(goal=GOAL)
    with pytest.raises(KeyboardInterrupt):
        await engine1.run(task_id=task.id, goal=task.goal)
    run_id = ctx1.run_service.list_runs_for_task(task.id)[0].id
    assert len(memory1.retrieve_calls) == 1
    del ctx1, engine1, provider1, memory1

    # Phase 2: brand-new process with a DIFFERENT memory provider that would
    # return nothing — resume must still reuse the *original* memory and must
    # NOT call retrieve again.
    ctx2 = build_app_context(url)
    memory2 = MockMemoryProvider(retrieval_items=[MemoryItem(id="x", content="different")])
    provider2 = MockModelProvider([
        make_tool_response("read_file", {"path": "gamma.txt"}),
        make_finish_response("beta.txt → 187"),
    ])
    engine2 = _make_engine(
        ctx2, provider2, memory2, _workspace(tmp_path),
        RuntimeLimits(max_steps=25, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    result = await engine2.resume(run_id)

    assert result.status.value == "completed"
    assert len(memory2.retrieve_calls) == 0  # resumed run does NOT re-query memory
    # The original memory content is still visible to the model.
    contents = "\n".join(m["content"] for m in provider2.calls[0]["messages"])
    assert "Remember: beta=187" in contents


# ---------------------------------------------------------------------------
# 4. Memory retrieval failure degrades gracefully — run still completes
# ---------------------------------------------------------------------------


async def test_memory_provider_unavailable_does_not_fail_run(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(retrieval_items=[], raise_on_retrieve=RuntimeError("munin down"))
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, memory, _workspace(tmp_path),
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="Do something")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status.value == "completed"
    retrieval = ctx.memory_service.get_retrieval(result.run_id)
    assert retrieval is not None
    assert retrieval.success is False
    assert retrieval.error is not None
    # No memory message injected on failure.
    roles = [m["role"] for m in provider.calls[0]["messages"]]
    assert roles == ["system", "user"]


# ---------------------------------------------------------------------------
# 5. Memory write failure on completion does NOT fail the completed run
# ---------------------------------------------------------------------------


async def test_memory_write_failure_does_not_fail_completed_run(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(
        retrieval_items=[MemoryItem(id="m1", content="prior knowledge")],
        raise_on_record=RuntimeError("event write failed"),
    )
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, memory, _workspace(tmp_path),
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="Finish quickly")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert result.status.value == "completed"
    writes = ctx.memory_service.list_writes(result.run_id)
    assert len(writes) == 1
    assert writes[0].success is False
    assert writes[0].error is not None
    assert writes[0].event_content is not None


# ---------------------------------------------------------------------------
# 6. Retrieval snapshot is durably persisted with provider + item count
# ---------------------------------------------------------------------------


async def test_retrieval_record_persisted_with_metadata(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(
        retrieval_items=[MemoryItem(id="m1", content="one"), MemoryItem(id="m2", content="two")],
        retrieval_context_text="one and two",
    )
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, memory, _workspace(tmp_path),
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="Persist test")
    result = await engine.run(task_id=task.id, goal=task.goal)

    retrieval = ctx.memory_service.get_retrieval(result.run_id)
    assert retrieval is not None
    assert retrieval.provider == "mock"
    assert retrieval.success is True
    assert retrieval.item_count == 2
    assert retrieval.context_text == "one and two"
    assert [i["id"] for i in retrieval.items] == ["m1", "m2"]


# ---------------------------------------------------------------------------
# 7. Completion event carries goal / task / run metadata and is emitted once
# ---------------------------------------------------------------------------


async def test_completion_event_metadata_and_single_emission(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'huginn.db'}"
    ctx = build_app_context(url)
    memory = MockMemoryProvider(retrieval_items=[])
    provider = MockModelProvider([make_finish_response("done")])
    engine = _make_engine(
        ctx, provider, memory, _workspace(tmp_path),
        RuntimeLimits(max_steps=5, model_timeout_seconds=5, tool_timeout_seconds=5),
    )
    task = ctx.task_service.create(goal="Emit event")
    result = await engine.run(task_id=task.id, goal=task.goal)

    assert len(memory.record_calls) == 1
    event = memory.record_calls[0]
    assert event.role == "assistant"
    assert event.metadata["task_id"] == task.id
    assert event.metadata["run_id"] == result.run_id
    assert event.metadata["goal"] == "Emit event"
    assert event.metadata["final_result"] == "done"

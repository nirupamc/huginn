"""Regression test: CLI ``--stop-after`` interruption output must include the
actual persisted ``run_id`` so the manual resume demo works.

Reproduces the manual scenario:

    python -m app.cli run "<goal>" --stop-after 3

and asserts the interruption banner prints the real ``run_id`` and a
``python -m app.cli resume <run_id>`` command referencing that same ID.
"""

from __future__ import annotations

import re

from app.config import settings


async def test_stop_after_interrupt_prints_actual_run_id(monkeypatch, tmp_path, capsys) -> None:
    import app.cli as cli
    import app.models.openai_compatible as provider_module
    from app.persistence.context import build_app_context
    from tests.fakes import MockModelProvider, make_tool_response

    # Disable MCP for this test — it's not testing MCP and the orphaned
    # manager pollutes subsequent tests on Windows (fd capture + stdio).
    from app.config import settings
    monkeypatch.setattr(settings, "mcp_config_path", "", raising=False)

    # Isolate durable storage to a temp file so we can cross-check it.
    db_url = f"sqlite:///{tmp_path / 'huginn.db'}"
    monkeypatch.setattr(settings, "database_url", db_url)
    monkeypatch.setattr(settings, "workspace_path", tmp_path)

    responses = [
        make_tool_response("list_files"),
        make_tool_response("read_file", {"path": "alpha.txt"}),
        make_tool_response("read_file", {"path": "beta.txt"}),
    ]
    # M8 centralises provider construction in app.routing.factory.build_provider,
    # so the mock must be installed on the factory's reference (the module-level
    # import binding), not merely on the models module.
    import app.routing.factory as factory_module

    def _mock_provider(*args, **kwargs):
        return MockModelProvider(responses)

    monkeypatch.setattr(provider_module, "OpenAICompatibleProvider", _mock_provider)
    monkeypatch.setattr(factory_module, "OpenAICompatibleProvider", _mock_provider)

    await cli._run_goal("Inspect the files.", stop_after=3)
    out = capsys.readouterr().out

    # The printed task_id.
    m_task = re.search(r"task_id=([0-9a-fA-F-]+)", out)
    assert m_task is not None, out
    task_id = m_task.group(1)

    # The printed run_id — this is the regression: it must be real, not a placeholder.
    m_run = re.search(r"run_id=([0-9a-fA-F-]+)", out)
    assert m_run is not None, f"interruption output must contain run_id=<id>\n{out}"
    printed_run_id = m_run.group(1)

    # The printed resume command must reference that same ID.
    assert f"python -m app.cli resume {printed_run_id}" in out

    # Cross-check against durable storage: exactly one Run, still RUNNING,
    # not a second Run, and belonging to the printed task.
    ctx = build_app_context(db_url)
    runs = ctx.run_service.list_runs_for_task(task_id)
    assert len(runs) == 1, "a second Run must not be created"
    assert runs[0].id == printed_run_id
    assert runs[0].status.value == "running"
    assert ctx.task_service.get(task_id).status.value == "running"

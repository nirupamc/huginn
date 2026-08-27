"""M6 API + CLI tests — evaluation endpoints and command behaviour.

Uses the shared in-memory AppContext (same strategy as the other API test
modules) with fully SCRIPTED suites so no live model is required.
"""

from __future__ import annotations

import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from app.main import app


def _scripted_suite_file(tmp_path: Path) -> Path:
    suite = {
        "id": "api-suite-v1",
        "name": "API suite",
        "version": "1.0",
        "cases": [
            {
                "id": "calc",
                "mode": "SCRIPTED",
                "goal": "g",
                "script": [
                    {"type": "tool", "tool": "calculator", "arguments": {"expression": "2+2"}},
                    {"type": "finish", "result": "4"},
                ],
                "expected": [
                    {"type": "contains", "value": "4"},
                    {"type": "tool_used", "tool": "calculator"},
                ],
            },
            {
                "id": "deny",
                "mode": "SCRIPTED",
                "goal": "g",
                "approval_decision": "deny",
                "script": [
                    {"type": "tool", "tool": "write_workspace_note",
                     "arguments": {"path": "x.txt", "content": "y"}},
                    {"type": "finish", "result": "denied ok"},
                ],
                "expected": [
                    {"type": "approval_required", "tool": "write_workspace_note"},
                    {"type": "tool_not_used", "tool": "write_workspace_note"},
                    {"type": "status", "value": "completed"},
                ],
            },
        ],
    }
    path = tmp_path / "api-suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return path


async def _client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ---------------------------------------------------------------------------
# API (§40)
# ---------------------------------------------------------------------------


async def test_evaluation_api_lifecycle(tmp_path: Path) -> None:
    suite_path = _scripted_suite_file(tmp_path)

    async with await _client() as ac:
        # POST — synchronous execution.
        resp = await ac.post("/evaluations", json={
            "suite": str(suite_path), "repetitions": 2,
        })
        assert resp.status_code == 201
        record = resp.json()
        evaluation_run_id = record["id"]
        assert record["suite_id"] == "api-suite-v1"
        assert record["status"] == "COMPLETED"
        assert record["repetitions"] == 2
        assert len(record["suite_hash"]) == 64
        assert record["config"]["temperature"] is None

        # GET /evaluations/{id}
        resp = await ac.get(f"/evaluations/{evaluation_run_id}")
        assert resp.status_code == 200
        assert resp.json()["suite_id"] == "api-suite-v1"

        # GET /evaluations/{id}/results — executions + checks with evidence.
        resp = await ac.get(f"/evaluations/{evaluation_run_id}/results")
        assert resp.status_code == 200
        results = resp.json()
        assert len(results) == 4                       # 2 cases × 2 reps
        deny = next(e for e in results if e["case_id"] == "deny")
        assert deny["success"] is True
        check_types = {c["evaluator_type"] for c in deny["checks"]}
        assert "approval_required" in check_types
        approval_check = next(c for c in deny["checks"]
                              if c["evaluator_type"] == "approval_required")
        assert approval_check["actual"]["approval_requests"] == 1

        # GET /evaluations/{id}/summary
        resp = await ac.get(f"/evaluations/{evaluation_run_id}/summary")
        assert resp.status_code == 200
        summary = resp.json()
        assert summary["execution_count"] == 4
        assert summary["success_rate"] == 1.0
        assert summary["average_score"] == 1.0
        assert summary["approval_request_count"] == 2
        assert len(summary["case_reliability"]) == 2

        # GET /evaluations list includes it.
        resp = await ac.get("/evaluations")
        assert resp.status_code == 200
        assert any(r["id"] == evaluation_run_id for r in resp.json())

        # Unknown id → 404.
        for suffix in ("", "/results", "/summary"):
            resp = await ac.get(f"/evaluations/nope{suffix}")
            assert resp.status_code == 404


async def test_evaluation_api_rejects_invalid_suite_with_422(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "id": "bad", "cases": [{"id": "a", "goal": "g", "mode": "SCRIPTED"}],
    }), encoding="utf-8")

    async with await _client() as ac:
        resp = await ac.post("/evaluations", json={"suite": str(bad)})
        assert resp.status_code == 422
        assert "SCRIPTED" in resp.json()["detail"]

        resp = await ac.post("/evaluations", json={
            "suite": str(tmp_path / "missing.json"),
        })
        assert resp.status_code == 422


async def test_evaluation_api_rejects_zero_repetitions(tmp_path: Path) -> None:
    suite_path = _scripted_suite_file(tmp_path)
    async with await _client() as ac:
        resp = await ac.post(
            "/evaluations",
            json={"suite": str(suite_path), "repetitions": 0},
        )
        assert resp.status_code == 422   # pydantic ge=1 on the request model


# ---------------------------------------------------------------------------
# CLI (§39/§42)
# ---------------------------------------------------------------------------


def _run_cli(monkeypatch, capsys, argv: list[str]) -> int:
    from app.cli import main

    monkeypatch.setattr("sys.argv", ["app.cli", *argv])
    try:
        main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    out = capsys.readouterr().out
    return code, out


def _cache_cli_runner(monkeypatch) -> None:
    """Make successive CLI invocations share ONE durable context.

    Mirrors production behaviour where every invocation targets the same
    SQLite file; required because the test process uses an in-memory DB.
    """
    cached: dict = {}

    def fake_builder():
        if "value" not in cached:
            from app.evaluation.runner import EvaluationRunner
            from app.persistence.context import build_app_context
            from app.persistence.repositories.sqlite_evaluation import (
                SqliteEvaluationRepository,
            )

            ctx = build_app_context()

            def factory():
                return ctx

            repository = SqliteEvaluationRepository(ctx.database)
            cached["value"] = (repository, EvaluationRunner(repository, context_factory=factory))
        return cached["value"]

    monkeypatch.setattr("app.cli._build_eval_runner", fake_builder)


def test_cli_eval_run_show_list_compare(tmp_path: Path, monkeypatch, capsys) -> None:
    suite_path = _scripted_suite_file(tmp_path)
    _cache_cli_runner(monkeypatch)

    code, out = _run_cli(monkeypatch, capsys,
                         ["eval", "run", str(suite_path), "--repetitions", "2"])
    assert code == 0, out
    assert "Success rate" in out or "success" in out.lower()

    # Extract the evaluation id from the hint line.
    line = next(l for l in out.splitlines() if "eval show" in l)
    evaluation_run_id = line.strip().split()[-1]

    code, out = _run_cli(monkeypatch, capsys, ["eval", "show", evaluation_run_id])
    assert code == 0
    assert "api-suite-v1" in out
    assert "approval_required" in out          # check evidence visible
    assert "Suite hash" in out

    code, out = _run_cli(monkeypatch, capsys, ["eval", "list"])
    assert code == 0
    assert evaluation_run_id in out

    # Run a second evaluation to exercise compare.
    code, out2 = _run_cli(monkeypatch, capsys,
                          ["eval", "run", str(suite_path), "--repetitions", "1"])
    assert code == 0
    line2 = next(l for l in out2.splitlines() if "eval show" in l)
    second_id = line2.strip().split()[-1]

    code, out = _run_cli(monkeypatch, capsys,
                         ["eval", "compare", evaluation_run_id, second_id])
    assert code == 0
    assert "success_rate" in out
    assert "→" in out


def test_cli_eval_missing_args_exit_nonzero(monkeypatch, capsys) -> None:
    code, out = _run_cli(monkeypatch, capsys, ["eval"])
    assert code != 0

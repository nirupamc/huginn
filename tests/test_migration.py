"""M2 migration verification.

Builds a fresh SQLite database from the Alembic migration (the same path the
application uses for file-based URLs) and asserts the four tables and key
columns exist.  Also confirms the migration is idempotent across process
restarts (re-running ``upgrade head`` must not error).
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, inspect


def test_migration_creates_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"

    from app.persistence.db import Database

    db = Database(url)  # runs `alembic upgrade head` on a fresh file

    engine = create_engine(url, connect_args={"check_same_thread": False})
    inspector = inspect(engine)

    tables = set(inspector.get_table_names())
    assert {"tasks", "runs", "steps", "traces"}.issubset(tables)

    # Spot-check key columns that the engine depends on.
    runs_cols = {c["name"] for c in inspector.get_columns("runs")}
    assert {"id", "task_id", "status", "started_at", "finished_at", "error"}.issubset(runs_cols)

    steps_cols = {c["name"] for c in inspector.get_columns("steps")}
    for expected in (
        "id", "run_id", "step_number", "model_output", "parsed_action",
        "tool_name", "tool_arguments", "observation", "tool_success",
        "tool_error", "tool_error_code",
    ):
        assert expected in steps_cols

    traces_cols = {c["name"] for c in inspector.get_columns("traces")}
    for expected in (
        "id", "task_id", "run_id", "step_number", "model_input",
        "model_output", "parsed_action", "tool_result", "tool_error_code",
        "tool_attempt_count", "tool_success", "latency_ms",
    ):
        assert expected in traces_cols

    # Indexes / unique constraints present.
    unique = inspector.get_unique_constraints("steps")
    assert any(
        set(c["column_names"]) == {"run_id", "step_number"} for c in unique
    )


def test_migration_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"

    from sqlalchemy import text

    from app.persistence.db import Database

    # First "process": create schema.
    Database(url)
    # Second "process": re-open the same file; migration must be a no-op.
    db2 = Database(url)
    with db2.Session() as session:
        # A trivial query proves the tables exist and are queryable.
        result = session.execute(text("SELECT COUNT(*) FROM tasks"))
        assert result.scalar() == 0

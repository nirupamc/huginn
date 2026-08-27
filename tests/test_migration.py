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


# ---------------------------------------------------------------------------
# M4 — approval_requests table
# ---------------------------------------------------------------------------


def test_m4_migration_creates_approval_table(tmp_path: Path) -> None:
    """Fresh DB: 0001 → 0002 → 0003 must produce the approval_requests table."""
    db_path = tmp_path / "huginn.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect, text

    base_dir = Path(__file__).resolve().parent.parent
    cfg = Config(str(base_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(base_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)

    # Step through each revision explicitly to prove the chain works.
    command.upgrade(cfg, "0001_m2_initial")
    command.upgrade(cfg, "0002_m3_memory_integration")
    command.upgrade(cfg, "0003_m4_approval_gates")

    engine = create_engine(url)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert "approval_requests" in tables

    cols = {c["name"] for c in inspector.get_columns("approval_requests")}
    for expected in (
        "id", "task_id", "run_id", "step_number", "tool_name",
        "tool_arguments", "reason", "status", "decision_reason",
        "policy_name", "risk_level", "tool_description",
        "created_at", "decided_at",
    ):
        assert expected in cols

    # Required indexes exist.
    idx = {i["name"] for i in inspector.get_indexes("approval_requests")}
    assert "ix_approval_requests_run_id" in idx
    assert "ix_approval_requests_status" in idx

    # Foreign keys declared.
    fks = {fk["referred_table"] for fk in inspector.get_foreign_keys("approval_requests")}
    assert {"tasks", "runs"}.issubset(fks)

    # Alembic reports head exactly.
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert version == "0003_m4_approval_gates"


def test_existing_m3_db_upgrades_to_m4(tmp_path: Path) -> None:
    """An existing M3 database (stopped at 0002) upgrades cleanly to M4."""
    db_path = tmp_path / "m3.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect, text

    base_dir = Path(__file__).resolve().parent.parent
    cfg = Config(str(base_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(base_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)

    # Simulate an M3-era database: migrate only up to 0002 and write a row.
    command.upgrade(cfg, "0002_m3_memory_integration")
    m3_engine = create_engine(url)
    with m3_engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO tasks (id, goal, status, created_at, updated_at) "
            "VALUES ('t1', 'legacy goal', 'pending', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))

    # Upgrade the SAME file to M4 head — legacy data must survive.
    command.upgrade(cfg, "0003_m4_approval_gates")

    inspector = inspect(create_engine(url))
    assert "approval_requests" in set(inspector.get_table_names())

    with create_engine(url).connect() as conn:
        goal = conn.execute(text("SELECT goal FROM tasks WHERE id='t1'")).scalar()
    assert goal == "legacy goal"


def test_existing_m4_db_upgrades_to_m5(tmp_path: Path) -> None:
    """An existing M4 database (stopped at 0003) upgrades cleanly to M5."""
    db_path = tmp_path / "m4.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect, text

    base_dir = Path(__file__).resolve().parent.parent
    cfg = Config(str(base_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(base_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)

    # Simulate an M4-era database: migrate only to 0003 and write a row.
    command.upgrade(cfg, "0003_m4_approval_gates")
    m4_engine = create_engine(url)
    with m4_engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO tasks (id, goal, status, created_at, updated_at) "
            "VALUES ('t-m4', 'm4 goal', 'pending', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))

    # Upgrade the SAME file to the M5 revision — legacy data must survive.
    command.upgrade(cfg, "0004_m5_observability")

    inspector = inspect(create_engine(url))
    assert "telemetry_events" in set(inspector.get_table_names())

    with create_engine(url).connect() as conn:
        goal = conn.execute(text("SELECT goal FROM tasks WHERE id='t-m4'")).scalar()
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert goal == "m4 goal"
    assert version == "0004_m5_observability"


def test_m5_migration_creates_telemetry_table(tmp_path: Path) -> None:
    """Fresh DB: full chain through 0004 produces telemetry_events."""
    db_path = tmp_path / "m5.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine, inspect, text

    base_dir = Path(__file__).resolve().parent.parent
    cfg = Config(str(base_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(base_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)

    command.upgrade(cfg, "0004_m5_observability")  # runs the 0001..0004 chain

    engine = create_engine(url)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"approval_requests", "telemetry_events"}.issubset(tables)

    cols = {c["name"] for c in inspector.get_columns("telemetry_events")}
    for expected in (
        "id", "task_id", "run_id", "step_number", "sequence",
        "event_type", "timestamp", "duration_ms", "success",
        "error_code", "payload",
    ):
        assert expected in cols

    idx = {i["name"] for i in inspector.get_indexes("telemetry_events")}
    assert {"ix_telemetry_run_id", "ix_telemetry_task_id", "ix_telemetry_event_type"}.issubset(idx)

    unique = {c["name"] for c in inspector.get_unique_constraints("telemetry_events")}
    assert "uq_telemetry_sequence" in unique

    with engine.connect() as conn:
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert version == "0004_m5_observability"


# ---------------------------------------------------------------------------
# M6 — evaluation tables
# ---------------------------------------------------------------------------


def _alembic_cfg(tmp_path: Path, url: str):
    from alembic.config import Config

    base_dir = Path(__file__).resolve().parent.parent
    cfg = Config(str(base_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(base_dir / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def test_m6_migration_creates_evaluation_tables(tmp_path: Path) -> None:
    """Fresh DB: full chain through 0005 produces evaluation tables."""
    db_path = tmp_path / "m6.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from sqlalchemy import create_engine, inspect, text

    cfg = _alembic_cfg(tmp_path, url)

    # Step through each revision explicitly.
    command.upgrade(cfg, "0001_m2_initial")
    command.upgrade(cfg, "0002_m3_memory_integration")
    command.upgrade(cfg, "0003_m4_approval_gates")
    command.upgrade(cfg, "0004_m5_observability")
    command.upgrade(cfg, "0005_m6_evaluation")

    engine = create_engine(url)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {
        "evaluation_runs", "evaluation_case_runs", "evaluation_checks",
    }.issubset(tables)

    run_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    for expected in (
        "id", "suite_id", "suite_version", "suite_hash", "git_commit",
        "started_at", "finished_at", "status", "repetitions", "config_json",
        "error",
    ):
        assert expected in run_cols

    case_cols = {c["name"] for c in inspector.get_columns("evaluation_case_runs")}
    for expected in (
        "id", "evaluation_run_id", "case_id", "repetition", "mode",
        "task_id", "run_id", "success", "score", "failure_category",
        "failure_reason", "steps_executed", "allowed_tools_json",
    ):
        assert expected in case_cols

    check_cols = {c["name"] for c in inspector.get_columns("evaluation_checks")}
    for expected in (
        "id", "case_execution_id", "evaluator_type", "passed",
        "required", "expected_json", "actual_json", "message",
    ):
        assert expected in check_cols

    idx = {i["name"] for i in inspector.get_indexes("evaluation_case_runs")}
    assert "ix_evaluation_case_runs_evaluation_run_id" in idx

    unique = {
        c["name"] for c in inspector.get_unique_constraints("evaluation_case_runs")
    }
    assert "uq_eval_case_repetition" in unique

    with engine.connect() as conn:
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert version == "0005_m6_evaluation"


def test_existing_m5_db_upgrades_to_m6(tmp_path: Path) -> None:
    """An existing M5 database (stopped at 0004) upgrades cleanly to M6."""
    db_path = tmp_path / "m5.db"
    url = f"sqlite:///{db_path}"

    from alembic import command
    from sqlalchemy import create_engine, inspect, text

    cfg = _alembic_cfg(tmp_path, url)

    command.upgrade(cfg, "0004_m5_observability")
    m5_engine = create_engine(url)
    with m5_engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO tasks (id, goal, status, created_at, updated_at) "
            "VALUES ('t-m5', 'm5 goal', 'pending', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ))

    # Upgrade the SAME file to M6 head — legacy data must survive.
    command.upgrade(cfg, "head")

    inspector = inspect(create_engine(url))
    assert "evaluation_case_runs" in set(inspector.get_table_names())

    with create_engine(url).connect() as conn:
        goal = conn.execute(text("SELECT goal FROM tasks WHERE id='t-m5'")).scalar()
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert goal == "m5 goal"
    # An existing M5 DB upgraded to head must land on the current head revision
    # (M6 evaluation, then M8 routing on top).  Asserting the literal M6
    # revision would break the moment a later migration lands — assert the
    # property (head reached, M6 tables present) instead.
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    cfg2 = _alembic_cfg(tmp_path, url)
    script_dir = ScriptDirectory.from_config(cfg2)
    assert version == script_dir.get_current_head()
    assert "evaluation_case_runs" in set(inspector.get_table_names())
    assert "selected_provider" in {
        c["name"] for c in inspector.get_columns("runs")
    }

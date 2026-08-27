"""M5 — observability and tracing.

Adds the ``telemetry_events`` table: a durable, causally ordered event
timeline per Run (lifecycle, model calls, tool attempts/retries, memory
operations, approval decisions, failures) plus the basis for aggregate
``RunMetrics``.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0004_m5_observability"
down_revision = "0003_m4_approval_gates"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "telemetry_events",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("task_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("step_number", sa.Integer(), nullable=True),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(length=48), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=True),
        sa.Column("error_code", sa.String(length=48), nullable=True),
        sa.Column("payload", sa.JSON(), nullable=True),
        sa.UniqueConstraint("sequence", name="uq_telemetry_sequence"),
    )
    op.create_index("ix_telemetry_run_id", "telemetry_events", ["run_id"])
    op.create_index("ix_telemetry_task_id", "telemetry_events", ["task_id"])
    op.create_index("ix_telemetry_event_type", "telemetry_events", ["event_type"])


def downgrade() -> None:
    op.drop_index("ix_telemetry_event_type", table_name="telemetry_events")
    op.drop_index("ix_telemetry_task_id", table_name="telemetry_events")
    op.drop_index("ix_telemetry_run_id", table_name="telemetry_events")
    op.drop_table("telemetry_events")

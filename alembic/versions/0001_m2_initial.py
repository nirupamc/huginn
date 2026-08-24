"""Initial M2 schema: tasks, runs, steps, traces.

Creates the four durable tables used by Huginn's resumable execution.  Column
definitions mirror ``app.persistence.models`` so the ORM and the migration
never diverge.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "0001_m2_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tasks",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("goal", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "runs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("task_id", sa.String(length=36), sa.ForeignKey("tasks.id"), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
    )
    op.create_index("ix_runs_task_id", "runs", ["task_id"])

    op.create_table(
        "steps",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("run_id", sa.String(length=36), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("step_number", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_output", sa.Text(), nullable=True),
        sa.Column("parsed_action", sa.JSON(), nullable=True),
        sa.Column("tool_name", sa.String(length=64), nullable=True),
        sa.Column("tool_arguments", sa.JSON(), nullable=True),
        sa.Column("observation", sa.Text(), nullable=True),
        sa.Column("tool_success", sa.Boolean(), nullable=True),
        sa.Column("tool_error", sa.Text(), nullable=True),
        sa.Column("tool_error_code", sa.String(length=32), nullable=True),
        sa.UniqueConstraint("run_id", "step_number", name="uq_step_run_number"),
    )
    op.create_index("ix_steps_run_id", "steps", ["run_id"])

    op.create_table(
        "traces",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("task_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("step_number", sa.Integer(), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_input", sa.JSON(), nullable=True),
        sa.Column("model_output", sa.Text(), nullable=True),
        sa.Column("parsed_action", sa.JSON(), nullable=True),
        sa.Column("tool_name", sa.String(length=64), nullable=True),
        sa.Column("tool_arguments", sa.JSON(), nullable=True),
        sa.Column("tool_result", sa.Text(), nullable=True),
        sa.Column("tool_error", sa.Text(), nullable=True),
        sa.Column("tool_error_code", sa.String(length=32), nullable=True),
        sa.Column("tool_attempt_count", sa.Integer(), nullable=True),
        sa.Column("tool_total_latency_ms", sa.Float(), nullable=True),
        sa.Column("tool_success", sa.Boolean(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
    )
    op.create_index("ix_trace_task_id", "traces", ["task_id"])
    op.create_index("ix_trace_run_id", "traces", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_trace_run_id", table_name="traces")
    op.drop_index("ix_trace_task_id", table_name="traces")
    op.drop_table("traces")
    op.drop_index("ix_steps_run_id", table_name="steps")
    op.drop_table("steps")
    op.drop_index("ix_runs_task_id", table_name="runs")
    op.drop_table("runs")
    op.drop_table("tasks")

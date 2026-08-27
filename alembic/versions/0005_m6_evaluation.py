"""M6 — evaluation & benchmarking tables.

Adds ``evaluation_runs`` (suite provenance + status), ``evaluation_case_runs``
(one case × repetition, bound to its own Task/Run) and ``evaluation_checks``
(per-criterion verdicts with evidence).
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0005_m6_evaluation"
down_revision = "0004_m5_observability"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("suite_id", sa.String(length=128), nullable=False),
        sa.Column("suite_version", sa.String(length=32), nullable=False, server_default="1.0"),
        sa.Column("suite_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("git_commit", sa.String(length=64), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="PENDING"),
        sa.Column("repetitions", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("config_json", sa.JSON(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
    )
    op.create_index("ix_evaluation_runs_suite_id", "evaluation_runs", ["suite_id"])
    op.create_index("ix_evaluation_runs_status", "evaluation_runs", ["status"])

    op.create_table(
        "evaluation_case_runs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "evaluation_run_id", sa.String(length=36),
            sa.ForeignKey("evaluation_runs.id"), nullable=False,
        ),
        sa.Column("case_id", sa.String(length=128), nullable=False),
        sa.Column("repetition", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(length=16), nullable=False),
        sa.Column("task_id", sa.String(length=36), nullable=True),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("failure_category", sa.String(length=24), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("steps_executed", sa.Integer(), nullable=True),
        sa.Column("allowed_tools_json", sa.JSON(), nullable=True),
        sa.UniqueConstraint(
            "evaluation_run_id", "case_id", "repetition",
            name="uq_eval_case_repetition",
        ),
    )
    op.create_index(
        "ix_evaluation_case_runs_evaluation_run_id",
        "evaluation_case_runs",
        ["evaluation_run_id"],
    )

    op.create_table(
        "evaluation_checks",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "case_execution_id", sa.String(length=36),
            sa.ForeignKey("evaluation_case_runs.id"), nullable=False,
        ),
        sa.Column("position", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("evaluator_type", sa.String(length=40), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("required", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("expected_json", sa.JSON(), nullable=True),
        sa.Column("actual_json", sa.JSON(), nullable=True),
        sa.Column("message", sa.Text(), nullable=True),
    )
    op.create_index(
        "ix_evaluation_checks_case_execution_id",
        "evaluation_checks",
        ["case_execution_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_evaluation_checks_case_execution_id", table_name="evaluation_checks"
    )
    op.drop_table("evaluation_checks")
    op.drop_index(
        "ix_evaluation_case_runs_evaluation_run_id", table_name="evaluation_case_runs"
    )
    op.drop_table("evaluation_case_runs")
    op.drop_index("ix_evaluation_runs_status", table_name="evaluation_runs")
    op.drop_index("ix_evaluation_runs_suite_id", table_name="evaluation_runs")
    op.drop_table("evaluation_runs")

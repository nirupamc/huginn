"""M3 — memory integration tables.

Adds ``memory_retrievals`` and ``memory_writes`` so the engine can persist
the durable state of its memory interactions (retrieval snapshots used to
make resume deterministic, and write outcomes for observability).
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "0002_m3_memory_integration"
down_revision = "0001_m2_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "memory_retrievals",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("run_id", sa.String(length=36), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("namespace", sa.String(length=64), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False, server_default="none"),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("item_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("context_text", sa.Text(), nullable=True),
        sa.Column("items_json", sa.JSON(), nullable=True),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("warning", sa.Text(), nullable=True),
    )
    op.create_index("ix_memory_retrievals_run_id", "memory_retrievals", ["run_id"])

    op.create_table(
        "memory_writes",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("run_id", sa.String(length=36), sa.ForeignKey("runs.id"), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False, server_default="none"),
        sa.Column("success", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("event_id", sa.String(length=36), nullable=True),
        sa.Column("event_role", sa.String(length=32), nullable=True),
        sa.Column("event_content", sa.Text(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=True),
        sa.Column("written_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
    )
    op.create_index("ix_memory_writes_run_id", "memory_writes", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_memory_writes_run_id", table_name="memory_writes")
    op.drop_table("memory_writes")
    op.drop_index("ix_memory_retrievals_run_id", table_name="memory_retrievals")
    op.drop_table("memory_retrievals")

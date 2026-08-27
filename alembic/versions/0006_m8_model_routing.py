"""M8 — model routing decision persistence.

Adds the routing decision columns to the ``runs`` table so a Run's selected
provider/model/policy/reason/metadata are durable and survive restart.  Resume
reuses these columns instead of rerouting (§11/§13).
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0006_m8_model_routing"
down_revision = "0005_m6_evaluation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("selected_provider", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("selected_model", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("routing_policy", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("routing_reason", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("routing_metadata", sa.JSON(), nullable=True))

    # M8 — routing provenance on evaluation_case_runs so benchmark evidence is
    # attributable to a specific provider/model/policy (§37).
    with op.batch_alter_table("evaluation_case_runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("routing_policy", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("selected_provider", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("selected_model", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("routing_reason", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("routing_category", sa.String(length=64), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.drop_column("routing_metadata")
        batch_op.drop_column("routing_reason")
        batch_op.drop_column("routing_policy")
        batch_op.drop_column("selected_model")
        batch_op.drop_column("selected_provider")

"""Persist editable golden evaluation cases."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261230_0003"
down_revision = "20261229_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "eval_cases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_key", sa.String(100), nullable=False, server_default="assessment"),
        sa.Column("case_key", sa.String(120), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("expected_answer", sa.Text(), nullable=False),
        sa.Column("required_facts", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("forbidden_facts", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("expected_abstained", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("documents.id", ondelete="SET NULL")),
        sa.Column("expected_document_slug", sa.String(120)),
        sa.Column("expected_relevant_chunk_ids", postgresql.ARRAY(sa.String()), nullable=False, server_default="{}"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("tenant_key", "case_key", name="uq_eval_cases_tenant_key"),
    )
    op.create_index("ix_eval_cases_tenant_key", "eval_cases", ["tenant_key"])
    op.create_index("ix_eval_cases_document_id", "eval_cases", ["document_id"])


def downgrade() -> None:
    op.drop_index("ix_eval_cases_document_id", table_name="eval_cases")
    op.drop_index("ix_eval_cases_tenant_key", table_name="eval_cases")
    op.drop_table("eval_cases")

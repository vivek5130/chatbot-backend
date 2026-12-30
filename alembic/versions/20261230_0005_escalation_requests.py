"""Persist requests for human review after policy abstentions."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261230_0005"
down_revision = "20261230_0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "escalation_requests",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("tenant_key", sa.String(100), nullable=False, server_default="assessment"),
        sa.Column("request_id", sa.String(80), nullable=False, unique=True),
        sa.Column("conversation_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("status", sa.String(30), nullable=False, server_default="pending_review"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_escalation_requests_tenant_key", "escalation_requests", ["tenant_key"])
    op.create_index("ix_escalation_requests_conversation_id", "escalation_requests", ["conversation_id"])
    op.create_index("ix_escalation_requests_status", "escalation_requests", ["status"])
    op.create_index("ix_escalation_requests_request_id", "escalation_requests", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_escalation_requests_request_id", table_name="escalation_requests")
    op.drop_index("ix_escalation_requests_status", table_name="escalation_requests")
    op.drop_index("ix_escalation_requests_conversation_id", table_name="escalation_requests")
    op.drop_index("ix_escalation_requests_tenant_key", table_name="escalation_requests")
    op.drop_table("escalation_requests")

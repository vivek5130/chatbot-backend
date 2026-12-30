"""Persist request and citation identifiers for direct eval debugging."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261229_0002"
down_revision = "20261229_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add request/citation identifiers to call and evaluation records."""
    op.add_column(
        "llm_runs",
        sa.Column(
            "cited_chunk_ids",
            postgresql.ARRAY(sa.String()),
            nullable=False,
            server_default="{}",
        ),
    )
    op.add_column("eval_runs", sa.Column("request_id", sa.String(80), nullable=True))
    op.create_index("ix_eval_runs_request_id", "eval_runs", ["request_id"])
    op.add_column(
        "eval_runs",
        sa.Column(
            "actual_citation_chunk_ids",
            postgresql.ARRAY(sa.String()),
            nullable=False,
            server_default="{}",
        ),
    )


def downgrade() -> None:
    """Remove the diagnostic identifiers added by this revision."""
    op.drop_column("eval_runs", "actual_citation_chunk_ids")
    op.drop_index("ix_eval_runs_request_id", table_name="eval_runs")
    op.drop_column("eval_runs", "request_id")
    op.drop_column("llm_runs", "cited_chunk_ids")

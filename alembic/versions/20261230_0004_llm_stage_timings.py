"""Persist per-stage pipeline timings in model run traces."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261230_0004"
down_revision = "20261230_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("llm_runs", sa.Column("stage_timings_ms", postgresql.JSONB(), nullable=False, server_default="{}"))


def downgrade() -> None:
    op.drop_column("llm_runs", "stage_timings_ms")

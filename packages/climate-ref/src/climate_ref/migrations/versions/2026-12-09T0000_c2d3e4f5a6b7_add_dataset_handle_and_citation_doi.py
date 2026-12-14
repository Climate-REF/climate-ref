"""add dataset.handle and dataset_citation.doi

Adds the nullable columns ``dataset.handle`` and ``dataset_citation.doi``.

Revision ID: c2d3e4f5a6b7
Revises: bfb3d25a5078
Create Date: 2026-12-09 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c2d3e4f5a6b7"
down_revision: str | None = "bfb3d25a5078"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add ``dataset.handle`` and ``dataset_citation.doi``."""
    op.add_column("dataset", sa.Column("handle", sa.String(), nullable=True))
    op.add_column("dataset_citation", sa.Column("doi", sa.String(), nullable=True))


def downgrade() -> None:
    """Drop ``dataset_citation.doi`` and ``dataset.handle``."""
    with op.batch_alter_table("dataset_citation", schema=None) as batch_op:
        batch_op.drop_column("doi")
    with op.batch_alter_table("dataset", schema=None) as batch_op:
        batch_op.drop_column("handle")

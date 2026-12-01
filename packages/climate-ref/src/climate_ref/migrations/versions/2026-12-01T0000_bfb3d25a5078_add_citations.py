"""add citations

Adds ``citation``, which stores each work to credit once,
and ``dataset_citation`` and ``execution_citation``, which link datasets and executions to them.

Datasets that are already ingested get their citation keys, computed from their metadata
as the dataset adapters do at ingest (see ``climate_ref.citations.keys``),
so ``ref citations resolve`` can look them up.
The keys are computed here rather than imported, so this migration stays as it is if the keys change.

Revision ID: bfb3d25a5078
Revises: 42598155c23b
Create Date: 2026-12-01 00:00:00.000000

"""

from collections.abc import Iterable, Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "bfb3d25a5078"
down_revision: str | None = "42598155c23b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_MODEL_TABLES = {"cmip6_dataset": "cmip6:", "cmip7_dataset": "cmip7:"}
_OBS_TABLES = ("obs4mips_dataset", "obs4ref_dataset", "pmp_climatology_dataset")


def _text(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _model_keys(prefix: str, row: sa.Row) -> list[str]:
    rest = [_text(row.institution_id), _text(row.source_id), _text(row.experiment_id)]
    if any(part is None for part in rest):
        return []
    activities = dict.fromkeys((_text(row.activity_id) or "").split())
    return [f"{prefix}{'.'.join([activity, *rest])}" for activity in activities]  # type: ignore[list-item]


def _dataset_keys(connection: sa.Connection) -> Iterable[tuple[int, str, str]]:
    """Yield ``(dataset_id, key, kind)`` for every ingested dataset that has a citation key."""
    for table_name, prefix in _MODEL_TABLES.items():
        table = sa.table(
            table_name,
            sa.column("id"),
            sa.column("activity_id"),
            sa.column("institution_id"),
            sa.column("source_id"),
            sa.column("experiment_id"),
        )
        for row in connection.execute(sa.select(table)):
            for key in _model_keys(prefix, row):
                yield row.id, key, "model-data"
    for table_name in _OBS_TABLES:
        table = sa.table(table_name, sa.column("id"), sa.column("source_id"))
        for row in connection.execute(sa.select(table)):
            source = _text(row.source_id)
            if source:
                yield row.id, f"obs:{source}", "reference-data"
    table = sa.table(
        "esmvaltool_reference_dataset", sa.column("id"), sa.column("project"), sa.column("source_id")
    )
    for row in connection.execute(sa.select(table)):
        project, source = _text(row.project), _text(row.source_id)
        if project and source:
            yield row.id, f"esmvaltool-obs:{project}.{source}", "reference-data"


def upgrade() -> None:
    """Create the citation tables and add the citation keys of the ingested datasets."""
    citation = op.create_table(
        "citation",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("key", sa.String(), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("doi", sa.String(), nullable=True),
        sa.Column("url", sa.String(), nullable=True),
        sa.Column("title", sa.String(), nullable=True),
        sa.Column("version", sa.String(), nullable=True),
        sa.Column("csl", sa.JSON(), nullable=True),
        sa.Column("bibtex", sa.String(), nullable=True),
        sa.Column("resolved_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("(CURRENT_TIMESTAMP)"), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("(CURRENT_TIMESTAMP)"), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_citation")),
        sa.UniqueConstraint("key", name=op.f("uq_citation_key")),
    )
    with op.batch_alter_table("citation", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_citation_kind"), ["kind"], unique=False)
        batch_op.create_index(batch_op.f("ix_citation_doi"), ["doi"], unique=False)
        batch_op.create_index(batch_op.f("ix_citation_updated_at"), ["updated_at"], unique=False)

    dataset_citation = op.create_table(
        "dataset_citation",
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("citation_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["dataset.id"],
            name=op.f("fk_dataset_citation_dataset_id_dataset"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["citation_id"],
            ["citation.id"],
            name=op.f("fk_dataset_citation_citation_id_citation"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("dataset_id", "citation_id", name=op.f("pk_dataset_citation")),
    )
    with op.batch_alter_table("dataset_citation", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_dataset_citation_citation_id"), ["citation_id"], unique=False)

    op.create_table(
        "execution_citation",
        sa.Column("execution_id", sa.Integer(), nullable=False),
        sa.Column("citation_id", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["execution_id"],
            ["execution.id"],
            name=op.f("fk_execution_citation_execution_id_execution"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["citation_id"],
            ["citation.id"],
            name=op.f("fk_execution_citation_citation_id_citation"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("execution_id", "citation_id", name=op.f("pk_execution_citation")),
    )
    with op.batch_alter_table("execution_citation", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_execution_citation_citation_id"), ["citation_id"], unique=False)

    connection = op.get_bind()
    links = list(dict.fromkeys(_dataset_keys(connection)))
    if not links:
        return
    kinds = {key: kind for _, key, kind in links}
    op.bulk_insert(citation, [{"key": key, "kind": kind} for key, kind in kinds.items()])
    ids = dict(connection.execute(sa.select(citation.c.key, citation.c.id)).tuples().all())
    op.bulk_insert(
        dataset_citation,
        [{"dataset_id": dataset_id, "citation_id": ids[key]} for dataset_id, key, _ in links],
    )


def downgrade() -> None:
    """Drop the citation tables."""
    op.drop_table("execution_citation")
    op.drop_table("dataset_citation")
    op.drop_table("citation")

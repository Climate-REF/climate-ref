"""Tests for the migration that adds ``dataset.handle`` and ``dataset_citation.doi``."""

import pytest
import sqlalchemy as sa
from alembic import command

from climate_ref.database import Database

_PREVIOUS_REVISION = "bfb3d25a5078"
_THIS_REVISION = "c2d3e4f5a6b7"
_COLUMNS = (("dataset", "handle"), ("dataset_citation", "doi"))


def _columns(db: Database, table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(db._engine).get_columns(table)}


@pytest.mark.parametrize("table, column", _COLUMNS)
def test_upgrade_adds_and_downgrade_drops_the_column(db: Database, config, table, column) -> None:
    alembic_cfg = db.alembic_config(config)

    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)
    assert column not in _columns(db, table)

    command.upgrade(alembic_cfg, _THIS_REVISION)
    assert column in _columns(db, table)

    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)
    assert column not in _columns(db, table)

    command.upgrade(alembic_cfg, "head")


def test_existing_rows_keep_their_links(db: Database, config) -> None:
    """Rows from before the migration have no handle and no DOI from their files, and keep their links."""
    alembic_cfg = db.alembic_config(config)
    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)
    with db._engine.begin() as conn:
        dataset_id = conn.execute(
            sa.text("INSERT INTO dataset (slug, dataset_type, finalised) VALUES ('x', 'CMIP6', 1)")
        ).lastrowid
        citation_id = conn.execute(
            sa.text("INSERT INTO citation (key, kind) VALUES ('obs:X', 'reference-data')")
        ).lastrowid
        conn.execute(
            sa.text("INSERT INTO dataset_citation (dataset_id, citation_id) VALUES (:d, :c)"),
            {"d": dataset_id, "c": citation_id},
        )

    command.upgrade(alembic_cfg, "head")

    with db._engine.connect() as conn:
        assert conn.execute(sa.text("SELECT handle FROM dataset")).all() == [(None,)]
        assert conn.execute(sa.text("SELECT dataset_id, citation_id, doi FROM dataset_citation")).all() == [
            (dataset_id, citation_id, None)
        ]

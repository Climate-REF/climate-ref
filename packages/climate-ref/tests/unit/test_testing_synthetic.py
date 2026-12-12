import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import text

from climate_ref.database import Database
from climate_ref.results import DiagnosticFilter, MetricValueFilter, Reader
from climate_ref.testing.synthetic import (
    DEFAULT_SHAPE,
    Shape,
    build_synthetic_database,
    cached_synthetic_database,
    captured_statements,
    large_table_scans,
)

SCALE = 0.001


@pytest.fixture(scope="module")
def shape():
    return Shape.from_json(DEFAULT_SHAPE)


@pytest.fixture(scope="module")
def synthetic_db(tmp_path_factory, shape) -> Path:
    """The reader and query-plan tests only read this database."""
    path = tmp_path_factory.mktemp("reader") / "synthetic.db"
    build_synthetic_database(path, shape, scale=SCALE)
    return path


def test_row_counts_follow_the_shape(synthetic_db, shape):
    con = sqlite3.connect(synthetic_db)
    counts = dict(con.execute("SELECT type, count(*) FROM metric_value GROUP BY type").fetchall())
    (groups,) = con.execute("SELECT count(*) FROM execution_group").fetchone()
    (diagnostics,) = con.execute("SELECT count(*) FROM diagnostic").fetchone()
    indexes = {name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    con.close()

    assert counts["SCALAR"] == pytest.approx(shape.scalar_values * SCALE, rel=0.05)
    assert counts["SERIES"] == pytest.approx(shape.series_values * SCALE, rel=0.05)
    assert groups == max(shape.diagnostics, round(shape.execution_groups * SCALE))
    assert diagnostics == shape.diagnostics
    assert "ix_metric_value_execution_id_type" in indexes


def test_reader_reads_the_database(synthetic_db, config):
    config.db.database_url = f"sqlite:///{synthetic_db}"
    with Database.from_config(config, read_only=True) as db:
        reader = Reader(db)
        values = reader.values.scalar_values(MetricValueFilter(include_retracted=True), limit=10)
        diagnostics = reader.diagnostics.list()

    assert len(values) == 10
    assert sum(d.groups.total for d in diagnostics) > 0


def test_groups_record_their_source_types(synthetic_db, config):
    con = sqlite3.connect(synthetic_db)
    (missing,) = con.execute(
        "SELECT count(*) FROM execution_group WHERE id NOT IN "
        "(SELECT execution_group_id FROM execution_group_source_type)"
    ).fetchone()
    (mismatched,) = con.execute(
        "SELECT count(*) FROM execution e JOIN execution_dataset ed ON ed.execution_id = e.id "
        "JOIN dataset d ON d.id = ed.dataset_id LEFT JOIN execution_group_source_type t "
        "ON t.execution_group_id = e.execution_group_id AND t.source_type = d.dataset_type "
        "WHERE t.source_type IS NULL"
    ).fetchone()
    (mixed,) = con.execute(
        "SELECT count(*) FROM (SELECT execution_group_id FROM execution_group_source_type "
        "WHERE source_type IN ('CMIP6', 'CMIP7') GROUP BY execution_group_id HAVING count(*) > 1)"
    ).fetchone()
    con.close()
    assert missing == 0
    assert mismatched == 0
    assert mixed == 0

    config.db.database_url = f"sqlite:///{synthetic_db}"
    with Database.from_config(config, read_only=True) as db:
        cmip6 = Reader(db).diagnostics.list(DiagnosticFilter(source_types="cmip6"))
    assert sum(d.groups.total for d in cmip6) > 0


def test_refuses_to_overwrite(synthetic_db, shape):
    with pytest.raises(FileExistsError):
        build_synthetic_database(synthetic_db, shape, scale=SCALE)


def test_cached_database_is_built_once(tmp_path: Path):
    path = cached_synthetic_database(tmp_path, scale=SCALE)
    built = path.stat().st_mtime_ns

    assert cached_synthetic_database(tmp_path, scale=SCALE) == path
    assert path.stat().st_mtime_ns == built
    assert cached_synthetic_database(tmp_path, scale=SCALE * 2) != path


def test_large_table_scans_accepts_multiline_cte(synthetic_db):
    # SQLAlchemy puts a line break between ``AS`` and the CTE body.
    sql = (
        "WITH busiest AS\n(SELECT execution_id, count(*) AS n FROM metric_value"
        " WHERE id = 1 GROUP BY execution_id)"
        "\nSELECT * FROM busiest JOIN execution ON execution.id = busiest.execution_id"
    )
    assert large_table_scans(synthetic_db, [(sql, ())]) == frozenset()


def test_large_table_scans_finds_a_full_scan(synthetic_db, config):
    config.db.database_url = f"sqlite:///{synthetic_db}"
    with Database.from_config(config, read_only=True) as db:
        with captured_statements(db) as statements, db.session_scope() as session:
            session.execute(text("SELECT value FROM metric_value WHERE value > 0")).all()
            session.execute(text("SELECT * FROM execution WHERE id = 1")).all()

    assert len(statements) == 2
    assert large_table_scans(synthetic_db, statements) == {"metric_value"}


def test_large_table_scans_refuses_an_unknown_alias(synthetic_db):
    with pytest.raises(ValueError, match="cannot map scanned names"):
        large_table_scans(synthetic_db, [("SELECT value FROM metric_value AS mv WHERE value > 0", ())])

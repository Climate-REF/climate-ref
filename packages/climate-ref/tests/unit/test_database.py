import errno
import fcntl
import os
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import alembic.command
import numpy as np
import pandas as pd
import pytest
import sqlalchemy
from loguru import logger
from sqlalchemy import insert, inspect
from sqlalchemy.exc import DatabaseError

from climate_ref.database import (
    REDACTED,
    Database,
    MigrationState,
    ModelState,
    _create_backup,
    _get_sqlite_path,
    _get_writable_uri_path,
    _make_readonly_sqlite_url,
    _refresh_nfs_cache,
    _values_differ,
    foreign_keys_disabled,
    redact_url,
    validate_database_url,
)
from climate_ref.models import MetricValue
from climate_ref.models.dataset import CMIP6Dataset, Dataset, DatasetFile, Obs4MIPsDataset
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.provider import Provider
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.pycmec.controlled_vocabulary import CV


class TestRedactUrl:
    """
    A database URL reaches logs and doctor reports, so a password in one must not survive.
    """

    def test_a_password_is_removed(self):
        redacted = redact_url("postgresql+psycopg2://ref_user:hunter2@db.example.org:5432/ref")

        # Everything a maintainer needs in order to read the report survives, and nothing else.
        assert redacted == "postgresql+psycopg2://ref_user:***@db.example.org:5432/ref"

    def test_a_percent_escaped_password_is_removed(self):
        # A password holding a URL-significant character is escaped, and must still be found.
        redacted = redact_url("postgresql://ref_user:p%40ss%2Fword@db.example.org/ref")

        assert redacted == "postgresql://ref_user:***@db.example.org/ref"

    def test_an_unparseable_url_is_redacted_entirely(self):
        assert redact_url("not a url at all") == REDACTED

    def test_a_url_without_a_password_is_left_alone(self):
        url = "sqlite:///home/user/.ref/db/climate_ref.db"

        assert redact_url(url) == url

    def test_the_connection_log_carries_no_password(self, mocker):
        # The engine is never built, so this holds for a backend whose driver is not installed.
        mocker.patch.object(sqlalchemy, "create_engine")
        mocker.patch("climate_ref.database.Session")
        logged = []
        handler = logger.add(logged.append, level="INFO")

        try:
            Database("postgresql+psycopg2://ref_user:hunter2@db.example.org:5432/ref")
        finally:
            logger.remove(handler)

        assert any("Connecting to database" in message for message in logged)
        assert not any("hunter2" in message for message in logged)


class TestGetSqlitePath:
    """Tests for _get_sqlite_path helper that extracts file paths from SQLite URLs."""

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("sqlite:///climate_ref.db", Path("climate_ref.db")),
            ("sqlite:////tmp/climate_ref.db", Path("/tmp/climate_ref.db")),  # noqa: S108
            ("sqlite:///path%20with%20spaces/db.sqlite", Path("path with spaces/db.sqlite")),
        ],
    )
    def test_returns_path_for_file_databases(self, url, expected):
        assert _get_sqlite_path(url) == expected

    @pytest.mark.parametrize(
        "url",
        [
            "sqlite://",  # SQLAlchemy documented in-memory format
            "sqlite:///:memory:",
            "sqlite://:memory:",
        ],
    )
    def test_returns_none_for_in_memory(self, url):
        assert _get_sqlite_path(url) is None

    @pytest.mark.parametrize(
        "url",
        [
            "postgresql://localhost/db",
            "mysql://localhost/db",
        ],
    )
    def test_returns_none_for_non_sqlite(self, url):
        assert _get_sqlite_path(url) is None


@pytest.mark.parametrize(
    "database_url",
    [
        "sqlite:///:memory:",
        "sqlite:///{tmp_path}/climate_ref.db",
        "postgresql://localhost:5432/climate_ref",
    ],
)
def test_validate_database_url(config, database_url, tmp_path):
    validate_database_url(database_url.format(tmp_path=str(tmp_path)))


@pytest.mark.parametrize("database_url", ["mysql:///:memory:", "no_scheme/test"])
def test_invalid_urls(config, database_url, tmp_path):
    with pytest.raises(ValueError):
        validate_database_url(database_url.format(tmp_path=str(tmp_path)))


def test_database(db):
    assert db._engine
    assert db.session.is_active


def test_optimize_gathers_sqlite_statistics(db):
    db.session.add(Provider(slug="p", name="P", version="1"))
    db.session.commit()

    db.optimize()

    with db._engine.connect() as connection:
        tables = connection.exec_driver_sql("SELECT DISTINCT tbl FROM sqlite_stat1").scalars().all()
    assert "provider" in tables


@pytest.mark.parametrize(
    "version",
    [
        # Patching the version only picks the branch; the linked SQLite must understand the 0x10000 flag.
        pytest.param(
            (3, 46, 0),
            marks=pytest.mark.skipif(
                sqlite3.sqlite_version_info < (3, 46), reason="PRAGMA optimize=0x10002 needs SQLite 3.46"
            ),
        ),
        (3, 45, 0),
    ],
)
def test_optimize_refreshes_stale_statistics(tmp_path, config, mocker, version):
    # Each CLI command opens a fresh connection, so a grown table must be re-analysed without query history.
    mocker.patch("climate_ref.database.sqlite3.sqlite_version_info", version)
    path = tmp_path / "stale.db"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE t (a INTEGER)")
        con.execute("CREATE INDEX ix_t_a ON t (a)")
        con.executemany("INSERT INTO t VALUES (?)", ((i,) for i in range(100)))
        con.execute("ANALYZE")
        con.executemany("INSERT INTO t VALUES (?)", ((i,) for i in range(100_000)))
    con.close()

    database = Database(f"sqlite:///{path}")
    database.optimize()
    database.close()

    with sqlite3.connect(path) as con:
        (stat,) = con.execute("SELECT stat FROM sqlite_stat1 WHERE idx = 'ix_t_a'").fetchone()
    con.close()
    # SQLite before 3.46 estimates the row count under analysis_limit (54627 on 3.45.1),
    # so only require that the stale count of 100 was replaced.
    assert int(stat.split()[0]) > 10_000


def test_optimize_skips_other_backends(db, mocker):
    mocker.patch.object(db._engine.dialect, "name", "postgresql")
    begin = mocker.spy(db._engine, "begin")

    db.optimize()

    begin.assert_not_called()


def test_optimize_logs_instead_of_raising(db, mocker):
    mocker.patch.object(
        db._engine, "begin", side_effect=DatabaseError("PRAGMA optimize", {}, Exception("malformed"))
    )
    warning = mocker.patch("climate_ref.database.logger.warning")

    db.optimize()

    warning.assert_called_once()


def test_database_migrate_with_old_revision(db, mocker, config):
    # New migrations are fine
    db.migrate(config)

    # Old migrations should raise a useful error message
    mocker.patch("climate_ref.database._get_database_revision", return_value="ea2aa1134cb3")
    with pytest.raises(ValueError, match="Please delete your database and start again"):
        db.migrate(config)


def test_dataset_polymorphic(db):
    db.session.add(
        CMIP6Dataset(
            activity_id="",
            branch_method="",
            branch_time_in_child=12,
            branch_time_in_parent=21,
            experiment="",
            experiment_id="",
            frequency="",
            grid="",
            grid_label="",
            institution_id="",
            long_name="",
            member_id="",
            nominal_resolution="",
            parent_activity_id="",
            parent_experiment_id="",
            parent_source_id="",
            parent_time_units="",
            parent_variant_label="",
            realm="",
            product="",
            source_id="",
            standard_name="",
            source_type="",
            sub_experiment="",
            sub_experiment_id="",
            table_id="",
            units="",
            variable_id="",
            variant_label="",
            vertical_levels=2,
            version="v12",
            instance_id="test",
            slug="test",
        )
    )
    assert db.session.query(CMIP6Dataset).count() == 1
    assert db.session.query(Dataset).first().slug == "test"
    assert db.session.query(Dataset).first().dataset_type == SourceDatasetType.CMIP6

    db.session.add(
        Obs4MIPsDataset(
            activity_id="obs4MIPs",
            frequency="",
            grid="",
            grid_label="",
            institution_id="",
            long_name="",
            nominal_resolution="",
            realm="",
            product="",
            source_id="",
            source_type="",
            source_version_number="",
            units="",
            variable_id="",
            variant_label="",
            version="v12",
            vertical_levels=2,
            instance_id="test_obs",
            slug="test_obs",
        )
    )
    assert db.session.query(Obs4MIPsDataset).count() == 1
    assert db.session.query(Obs4MIPsDataset).first().slug == "test_obs"
    assert db.session.query(Obs4MIPsDataset).first().dataset_type == SourceDatasetType.obs4MIPs


def test_transaction_cleanup(db):
    with pytest.raises(sqlalchemy.exc.IntegrityError):
        with db.session.begin():
            db.session.add(CMIP6Dataset(slug="test"))
            db.session.add(CMIP6Dataset(slug="test"))
            db.session.add(Obs4MIPsDataset(slug="test_obs"))
            db.session.add(Obs4MIPsDataset(slug="test_obs"))
    assert db.session.query(CMIP6Dataset).count() == 0
    assert db.session.query(Obs4MIPsDataset).count() == 0


def _pragma(database: Database, name: str) -> int:
    with database._engine.connect() as connection:
        return connection.exec_driver_sql(f"PRAGMA {name}").scalar_one()


class TestSqliteSettings:
    def test_a_row_without_its_parent_is_refused(self, db):
        with pytest.raises(sqlalchemy.exc.IntegrityError, match="FOREIGN KEY"):
            with db.session.begin():
                db.session.add(Diagnostic(slug="orphan", name="orphan", provider_id=999))

    def test_a_savepoint_is_undone_with_its_transaction(self, db):
        with pytest.raises(RuntimeError, match="later step"):
            with db.session.begin():
                db.get_or_create(Provider, slug="partial", defaults={"name": "partial", "version": "1"})
                raise RuntimeError("later step")

        assert db.session.query(Provider).filter_by(slug="partial").count() == 0

    def test_a_savepoint_can_fail_without_its_transaction(self, db):
        with db.session.begin():
            db.get_or_create(Provider, slug="kept", defaults={"name": "kept", "version": "1"})
            with pytest.raises(RuntimeError, match="inner step"):
                with db.session.begin_nested():
                    db.session.add(Provider(slug="undone", name="undone", version="1"))
                    db.session.flush()
                    raise RuntimeError("inner step")

        assert [provider.slug for provider in db.session.query(Provider)] == ["kept"]

    @pytest.mark.parametrize("read_only", [False, True], ids=["writer", "reader"])
    def test_lock_wait(self, db, config, monkeypatch, read_only):
        def lock_wait():
            with Database.from_config(config, run_migrations=False, read_only=read_only) as database:
                return _pragma(database, "busy_timeout") / 1000

        monkeypatch.delenv("REF_SQLITE_LOCK_TIMEOUT", raising=False)
        assert lock_wait() == 300

        monkeypatch.setenv("REF_SQLITE_LOCK_TIMEOUT", "60")
        assert lock_wait() == 60

        config.db.database_url += "?timeout=7"
        assert lock_wait() == 7

    def test_lock_wait_without_a_config(self, db, monkeypatch):
        monkeypatch.setenv("REF_SQLITE_LOCK_TIMEOUT", "60")

        with Database(db.url) as database:
            assert _pragma(database, "busy_timeout") == 60_000

    def test_lock_wait_of_a_backup(self, db, monkeypatch, mocker):
        monkeypatch.setenv("REF_SQLITE_LOCK_TIMEOUT", "60")
        connect = mocker.spy(sqlite3, "connect")
        path = _get_sqlite_path(db.url)

        _create_backup(path, max_backups=1)

        assert mocker.call(path, timeout=60) in connect.call_args_list

    def test_a_large_write_does_not_lock_readers_out_before_it_commits(self, db, config):
        with Database.from_config(config, read_only=True) as reader, db.session.begin():
            # Larger than SQLite's default cache of 2 MB
            db.session.add_all(Provider(slug=f"{i}", name="x" * 4000, version="1") for i in range(1000))
            db.session.flush()

            assert reader.session.query(Provider).count() == 0

    def test_migrating_keeps_child_rows(self, db, config):
        """Rebuilding a table while foreign keys are on deletes the rows that cascade from it."""
        with db.session.begin():
            parent = insert(Dataset.__table__).values(slug="parent", dataset_type=SourceDatasetType.CMIP6)
            (dataset_id,) = db.session.execute(parent).inserted_primary_key
            db.session.add(DatasetFile(dataset_id=dataset_id, path="child.nc"))

        # f6a7b8c9d0e1 drops a dataset column on the way down, which rebuilds the table.
        alembic.command.downgrade(db.alembic_config(config), "e5f6a7b8c9d0")
        db.migrate(config, skip_backup=True)

        with db._engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT path FROM dataset_file").scalars().all() == ["child.nc"]
        assert _pragma(db, "foreign_keys") == 1

    def test_foreign_keys_return_after_a_failed_commit(self, db):
        with (
            Database(f"{db.url}?timeout=0") as writer,
            closing(sqlite3.connect(_get_sqlite_path(db.url))) as reader,
        ):
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM provider").fetchall()

            with pytest.raises(sqlalchemy.exc.OperationalError, match="locked"):
                with writer._engine.connect() as connection, foreign_keys_disabled(connection):
                    connection.execute(insert(Provider).values(slug="p", name="p", version="1"))
                    connection.commit()

            assert _pragma(writer, "foreign_keys") == 1


def test_database_invalid_url(config, monkeypatch):
    monkeypatch.setenv("REF_DATABASE_URL", "postgresql:///localhost:12323/climate_ref")
    config = config.refresh()

    with pytest.raises(sqlalchemy.exc.OperationalError):
        Database.from_config(config, run_migrations=True)


def test_database_cvs(config, mocker):
    cv = CV.load(config.paths.dimensions_cv_resource)

    mock_register_cv = mocker.patch.object(MetricValue, "register_cv_dimensions")
    mock_cv = mocker.patch.object(CV, "load", return_value=cv)

    with Database.from_config(config, run_migrations=True) as db:
        # CV is loaded once during a migration and once with each call to _add_dimension_columns
        assert mock_cv.call_count == 3
        mock_cv.assert_called_with(config.paths.dimensions_cv_resource)
        mock_register_cv.assert_called_once_with(mock_cv.return_value)

        # Verify that the dimensions have automatically been created
        inspector = inspect(db._engine)
        existing_columns = [c["name"] for c in inspector.get_columns("metric_value")]
        for dimension in cv.dimensions:
            assert dimension.name in existing_columns


def _write_sqlite(db_path: Path, value: str) -> None:
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE item (value TEXT)")
        connection.execute("INSERT INTO item VALUES (?)", (value,))
    connection.close()


def _read_sqlite(db_path: Path) -> list[str]:
    with sqlite3.connect(db_path) as connection:
        values = [row[0] for row in connection.execute("SELECT value FROM item")]
    connection.close()
    return values


def test_create_backup(tmp_path):
    # Create a test database file
    db_path = tmp_path / "test.db"
    _write_sqlite(db_path, "test data")

    # Create a backup
    backup_path = _create_backup(db_path, max_backups=3)

    # Verify backup was created
    assert backup_path.exists()
    assert _read_sqlite(backup_path) == ["test data"]
    assert not list(backup_path.parent.glob("*.tmp"))

    # Verify backup is in backups directory
    assert backup_path.parent == db_path.parent / "backups"

    # Verify backup filename format
    assert re.fullmatch(r"test_\d{8}_\d{6}_\d{6}_[0-9a-f]{32}\.db", backup_path.name)


def test_backup_rotation_isolates_databases_and_identical_timestamps(tmp_path, mocker):
    fixed = datetime(2026, 1, 1)
    mocker.patch("climate_ref.database.datetime").now.return_value = fixed
    first = tmp_path / "ref.db"
    other = tmp_path / "ref_archive.db"
    _write_sqlite(first, "first")
    _write_sqlite(other, "other")
    other_backup = _create_backup(other, max_backups=1)
    old_backup = _create_backup(first, max_backups=2)
    new_backup = _create_backup(first, max_backups=2)

    assert old_backup != new_backup
    assert _read_sqlite(old_backup) == _read_sqlite(new_backup) == ["first"]

    latest = _create_backup(first, max_backups=1)
    assert _read_sqlite(other_backup) == ["other"]
    assert _read_sqlite(latest) == ["first"]
    assert not old_backup.exists()
    assert not new_backup.exists()


class TestRefreshNfsCache:
    """An NFS client can hide a killed writer's journal, so a writer looks again before SQLite does."""

    def test_changes_the_folder_and_leaves_nothing_behind(self, tmp_path):
        db_path = tmp_path / "ref.db"
        db_path.touch()
        os.utime(tmp_path, (0, 0))

        _refresh_nfs_cache(db_path)

        assert tmp_path.stat().st_mtime > 0
        assert [p.name for p in tmp_path.iterdir()] == ["ref.db"]

    def test_opens_a_leftover_journal(self, tmp_path, mocker):
        journal = tmp_path / "ref.db-journal"
        journal.touch()
        opened = mocker.spy(Path, "open")

        _refresh_nfs_cache(tmp_path / "ref.db")

        assert journal in [call.args[0] for call in opened.call_args_list]
        assert journal.exists()

    def test_reports_a_journal_that_cannot_be_read(self, tmp_path, mocker):
        mocker.patch.object(Path, "open", side_effect=OSError(errno.EIO, "Input/output error"))

        with pytest.raises(OSError, match="Input/output error"):
            _refresh_nfs_cache(tmp_path / "ref.db")

    def test_follows_a_symlinked_database(self, tmp_path):
        real, link = tmp_path / "real", tmp_path / "link"
        real.mkdir()
        link.mkdir()
        (real / "ref.db").touch()
        (link / "ref.db").symlink_to(real / "ref.db")
        os.utime(real, (0, 0))

        _refresh_nfs_cache(link / "ref.db")

        assert real.stat().st_mtime > 0

    @pytest.mark.parametrize("step", ["touch", "unlink"])
    def test_carries_on_when_the_folder_refuses_the_marker(self, tmp_path, mocker, caplog, step):
        (tmp_path / "ref.db-journal").touch()
        mocker.patch.object(Path, step, side_effect=OSError(errno.ENOSPC, "No space left on device"))
        opened = mocker.spy(Path, "open")

        _refresh_nfs_cache(tmp_path / "ref.db")

        assert "No space left on device" in caplog.text
        assert tmp_path / "ref.db-journal" in [call.args[0] for call in opened.call_args_list]

    def test_runs_before_a_writer_connects(self, config, mocker):
        events = mocker.Mock()
        events.attach_mock(mocker.patch("climate_ref.database._refresh_nfs_cache"), "refresh")
        connect = mocker.patch(
            "climate_ref.database.sqlalchemy.create_engine", wraps=sqlalchemy.create_engine
        )
        events.attach_mock(connect, "connect")

        Database.from_config(config, run_migrations=False).close()

        assert [call[0] for call in events.mock_calls[:2]] == ["refresh", "connect"]
        assert events.refresh.call_args.args == (_get_sqlite_path(config.db.database_url),)

    def test_runs_for_a_writable_uri(self, config, tmp_path, mocker):
        refresh = mocker.patch("climate_ref.database._refresh_nfs_cache")
        config.db.database_url = f"sqlite:///file:{tmp_path}/ref.db?mode=rwc&uri=true"

        Database.from_config(config, run_migrations=False).close()

        refresh.assert_called_once_with(tmp_path / "ref.db")

    def test_skips_a_reader(self, config, db, mocker):
        refresh = mocker.patch("climate_ref.database._refresh_nfs_cache")

        Database.from_config(config, read_only=True).close()

        refresh.assert_not_called()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("sqlite:///file:/shared/ref.db?mode=rw&uri=true", Path("/shared/ref.db")),
        ("sqlite:///file:///shared/ref.db?uri=true", Path("/shared/ref.db")),
        ("sqlite:///file:/shared/run%25201/ref.db?uri=true", Path("/shared/run 1/ref.db")),
        ("sqlite:///file:/shared/ref.db?mode=ro&uri=true", None),
        ("sqlite:///file:/shared/ref.db?immutable=1&uri=true", None),
        ("sqlite:///file:/shared/ref.db?immutable=0&uri=true", Path("/shared/ref.db")),
        ("sqlite:///file:/shared/ref.db", None),
        ("sqlite:///file:shared?mode=memory&cache=shared&uri=true", None),
        ("sqlite:///file::memory:?uri=true", None),
        ("sqlite:////shared/ref.db", None),
        ("postgresql://localhost/ref", None),
    ],
)
def test_get_writable_uri_path(url, expected):
    assert _get_writable_uri_path(url) == expected


@pytest.mark.parametrize(
    ("target", "error"),
    [
        ("climate_ref.database.Database.migrate", KeyboardInterrupt),
        ("climate_ref.database.ExecutionOutput.register_cv_dimensions", ValueError),
    ],
)
def test_from_config_closes_the_database_when_interrupted(config, mocker, target, error):
    mocker.patch(target, side_effect=error)
    close = mocker.spy(Database, "close")

    with pytest.raises(error):
        Database.from_config(config)

    close.assert_called_once()


def test_concurrent_backups_respect_retention(tmp_path, mocker):
    db_path = tmp_path / "ref.db"
    _write_sqlite(db_path, "data")
    barrier = threading.Barrier(2, timeout=10)
    connect = sqlite3.connect

    def start_together(_):
        barrier.wait()
        return _create_backup(db_path, max_backups=1)

    def connect_under_lock(path, **kwargs):
        # Serialising only publication could let an older copy evict a newer snapshot.
        if path == db_path:
            with (tmp_path / "backups" / ".ref.db.lock").open("a") as lock:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return connect(path, **kwargs)

    mocker.patch("sqlite3.connect", side_effect=connect_under_lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        backups = list(pool.map(start_together, range(2)))

    remaining = [path for path in backups if path.exists()]
    assert len(remaining) == 1
    assert _read_sqlite(remaining[0]) == ["data"]


def test_create_backup_removes_partial_file_on_failure(tmp_path):
    db_path = tmp_path / "test.db"
    db_path.write_bytes(b"not a sqlite database")

    with pytest.raises(sqlite3.DatabaseError):
        _create_backup(db_path, max_backups=3)

    assert [p.name for p in (tmp_path / "backups").iterdir()] == [".test.db.lock"]


def test_create_backup_includes_committed_wal_pages(tmp_path):
    db_path = tmp_path / "test.db"
    writer = sqlite3.connect(db_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE item (value TEXT)")
    writer.execute("INSERT INTO item VALUES ('committed')")
    writer.commit()

    # The open writer keeps the committed rows in the -wal file, which a plain file copy misses.
    try:
        backup_path = _create_backup(db_path, max_backups=3)
    finally:
        writer.close()

    assert _read_sqlite(backup_path) == ["committed"]


def test_create_backup_nonexistent_file(tmp_path):
    # Try to backup a non-existent file
    db_path = tmp_path / "nonexistent.db"
    backup_path = _create_backup(db_path, max_backups=3)

    # Should return the original path and not create any backups
    assert backup_path == db_path
    assert not (tmp_path / "backups").exists()


def test_create_backup_cleanup_old_backups(tmp_path):
    # Create a test database file
    db_path = tmp_path / "test.db"
    _write_sqlite(db_path, "test data")

    # Create some old backups
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    # Create 5 old backups with timestamps
    old_backups = []
    for i in range(5):
        timestamp = (datetime.now() - timedelta(hours=i)).strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"test_{timestamp}.db"
        backup_path.write_text(f"old data {i}")
        old_backups.append(backup_path)

    # Create a new backup with max_backups=3
    new_backup = _create_backup(db_path, max_backups=3)

    # Verify only the 3 most recent backups exist
    remaining_backups = sorted(backup_dir.glob("test_*.db"), reverse=True)
    assert len(remaining_backups) == 3
    assert new_backup in remaining_backups

    # Verify the oldest backups were removed
    for old_backup in old_backups[3:]:
        assert not old_backup.exists()


def test_migrate_creates_backup(tmp_path, config):
    # Create a test database
    db_path = tmp_path / "climate_ref.db"

    # Configure the database URL to point to our test database
    config.db.database_url = f"sqlite:///{db_path}"
    config.db.max_backups = 2

    # Create database instance and run migrations
    db = Database.from_config(config, run_migrations=True)
    db.close()

    # Verify backup was created
    backup_dir = db_path.parent / "backups"
    assert backup_dir.exists()
    backups = list(backup_dir.glob("climate_ref_*.db"))
    assert len(backups) == 1


def test_current_database_backs_up_by_default_without_upgrade(db, config, mocker):
    backup = mocker.patch("climate_ref.database._create_backup")
    upgrade = mocker.patch("alembic.command.upgrade")

    Database.from_config(config).close()

    backup.assert_called_once_with(_get_sqlite_path(db.url), config.db.max_backups)
    upgrade.assert_not_called()


def test_current_database_skips_backup_and_upgrade_with_migration_policy(db, config, mocker):
    config.db.backup_policy = "migration"
    backup = mocker.patch("climate_ref.database._create_backup")
    upgrade = mocker.patch("alembic.command.upgrade")

    db.migrate(config)

    backup.assert_not_called()
    upgrade.assert_not_called()


def test_migrate_no_backup_for_memory_db(config):
    # Configure in-memory database
    config.db.database_url = "sqlite:///:memory:"

    # Create database instance and run migrations
    db = Database.from_config(config, run_migrations=True)
    db.close()

    # Verify no backup directory was created
    assert not (Path("backups")).exists()


def test_migrate_no_backup_for_postgres(config):
    # Configure PostgreSQL database
    config.db.database_url = "postgresql://localhost:5432/climate_ref"

    # Create database instance and run migrations
    # This will fail to connect, but that's okay - we just want to verify no backup is attempted
    with pytest.raises(sqlalchemy.exc.OperationalError):
        Database.from_config(config, run_migrations=True)

    # Verify no backup directory was created
    assert not (Path("backups")).exists()


def test_migrate_skip_backup(tmp_path, config):
    """Test that skip_backup=True prevents backup creation."""
    # Create a test database
    db_path = tmp_path / "climate_ref.db"

    # Configure the database URL to point to our test database
    config.db.database_url = f"sqlite:///{db_path}"
    config.db.max_backups = 2

    # Create database instance with skip_backup=True
    db = Database.from_config(config, run_migrations=True, skip_backup=True)
    db.close()

    # Verify no backup was created
    backup_dir = db_path.parent / "backups"
    assert not backup_dir.exists() or len(list(backup_dir.glob("climate_ref_*.db"))) == 0


def test_from_config_skip_backup_parameter(tmp_path, config, mocker):
    """Test that from_config passes skip_backup to migrate."""
    db_path = tmp_path / "climate_ref.db"
    config.db.database_url = f"sqlite:///{db_path}"

    # Mock _create_backup to verify it's not called
    mock_backup = mocker.patch("climate_ref.database._create_backup")

    db = Database.from_config(config, run_migrations=True, skip_backup=True)
    db.close()

    # Backup should not have been called
    mock_backup.assert_not_called()


def test_from_config_creates_backup_by_default(tmp_path, config, mocker):
    """Test that from_config creates backup by default (skip_backup=False)."""
    db_path = tmp_path / "climate_ref.db"
    config.db.database_url = f"sqlite:///{db_path}"

    # Mock _create_backup to verify it is called
    mock_backup = mocker.patch("climate_ref.database._create_backup")

    db = Database.from_config(config, run_migrations=True, skip_backup=False)
    db.close()

    # Backup should have been called
    mock_backup.assert_called_once()


class TestValuesDiffer:
    """Tests for _values_differ helper that handles pd.NA safely."""

    def test_equal_strings(self):
        assert not _values_differ("atmos", "atmos")

    def test_different_strings(self):
        assert _values_differ("atmos", "ocean")

    def test_equal_numbers(self):
        assert not _values_differ(42, 42)

    def test_different_numbers(self):
        assert _values_differ(42, 99)

    def test_both_none(self):
        assert not _values_differ(None, None)

    def test_both_pd_na(self):
        assert not _values_differ(pd.NA, pd.NA)

    def test_both_np_nan(self):
        assert not _values_differ(np.nan, np.nan)

    def test_none_vs_pd_na(self):
        """Both are NA-like, so they should be treated as equal."""
        assert not _values_differ(None, pd.NA)
        assert not _values_differ(pd.NA, None)

    def test_none_vs_np_nan(self):
        assert not _values_differ(None, np.nan)
        assert not _values_differ(np.nan, None)

    def test_string_vs_pd_na(self):
        """Real value vs pd.NA should be detected as different without crashing."""
        assert _values_differ("atmos", pd.NA)
        assert _values_differ(pd.NA, "atmos")

    def test_string_vs_none(self):
        assert _values_differ("atmos", None)
        assert _values_differ(None, "atmos")

    def test_bool_values(self):
        assert not _values_differ(True, True)
        assert not _values_differ(False, False)
        assert _values_differ(True, False)

    def test_bool_vs_pd_na(self):
        """Bool vs pd.NA should not raise TypeError."""
        assert _values_differ(True, pd.NA)
        assert _values_differ(False, pd.NA)
        assert _values_differ(pd.NA, True)


class TestConcurrentCreate:
    """
    Regression for the solver race exposed by celery fan-out: two writers both
    SELECT (see nothing), both INSERT, second hits UNIQUE.  ``get_or_create``
    must recover by re-fetching the winner's row.

    Reproduced deterministically: the initial SELECT inside ``get_or_create``
    is patched to miss (simulating a stale snapshot), with the conflicting row
    pre-inserted via a separate connection so the SAVEPOINT INSERT fails with
    ``IntegrityError`` exactly once per call.  No threads, no SQLite locking
    timing dependencies.
    """

    @staticmethod
    def _commit_conflict_row(url: str, **fields) -> None:
        """Commit a ``Provider`` row on an independent connection."""
        with Database(url) as other, other.session.begin():
            other.session.add(Provider(**fields))

    @staticmethod
    def _make_initial_select_miss(mocker, db, model) -> None:
        """Force the next ``session.query(model).filter_by(...).first()`` to return None.

        Subsequent queries (including the recovery SELECT inside the
        ``IntegrityError`` handler) run normally and see committed rows.
        """
        original_query = db.session.query
        consumed: list = []

        def patched_query(*args, **kwargs):
            q = original_query(*args, **kwargs)
            if args == (model,) and not consumed:
                consumed.append(True)
                original_filter_by = q.filter_by

                def filter_by_miss(**kw):
                    chained = original_filter_by(**kw)
                    chained.first = lambda: None
                    return chained

                q.filter_by = filter_by_miss
            return q

        mocker.patch.object(db.session, "query", side_effect=patched_query)

    def test_get_or_create_recovers_from_unique_conflict(self, db, mocker):
        # Racing winner is already committed by the time our INSERT runs.
        self._commit_conflict_row(db.url, slug="example", name="winner", version="1.0")
        self._make_initial_select_miss(mocker, db, Provider)

        with db.session.begin():
            instance, state = db.get_or_create(
                Provider,
                defaults={"name": "loser", "version": "2.0"},
                slug="example",
            )

        # IntegrityError handler ran; loser fetched the winner's row instead of crashing.
        assert state is None
        assert instance.name == "winner"
        assert instance.version == "1.0"
        # And the row count stayed at one — no duplicate slipped in.
        assert db.session.query(Provider).filter_by(slug="example").count() == 1

    def test_update_or_create_recovers_from_unique_conflict(self, db, mocker):
        self._commit_conflict_row(db.url, slug="example", name="winner", version="1.0")
        self._make_initial_select_miss(mocker, db, Provider)

        with db.session.begin():
            instance, state = db.update_or_create(
                Provider,
                defaults={"name": "loser", "version": "2.0"},
                slug="example",
            )

        # Loser found the racing row via the IntegrityError recovery path, then
        # applied its own defaults on top (last-writer-wins update semantics).
        assert state is ModelState.UPDATED
        assert instance.name == "loser"
        assert instance.version == "2.0"
        assert db.session.query(Provider).filter_by(slug="example").count() == 1

    def test_get_or_create_reraises_unrelated_integrity_errors(self, db, mocker):
        """Non-race integrity violations (NOT NULL, etc.) must surface, not be swallowed."""
        self._make_initial_select_miss(mocker, db, Provider)

        # ``version`` is NOT NULL; passing None triggers an IntegrityError that has
        # nothing to do with a racing writer.  The recovery SELECT still misses, so
        # the original error must be re-raised.
        with pytest.raises(sqlalchemy.exc.IntegrityError):
            with db.session.begin():
                db.get_or_create(
                    Provider,
                    defaults={"name": "broken", "version": None},
                    slug="broken-row",
                )


class TestReadOnlyDatabase:
    """Tests for the read-only mode of ``Database.from_config``."""

    def test_make_readonly_sqlite_url_rewrites_file_url(self):
        url, connect_args = _make_readonly_sqlite_url("sqlite:////tmp/foo.db")
        assert url == "sqlite:///file:/tmp/foo.db?mode=ro&uri=true"
        assert connect_args == {"uri": True}

    def test_make_readonly_sqlite_url_preserves_percent_encoding(self):
        """Percent-encoded characters must survive the rewrite unchanged."""
        original = "sqlite:///path%20with%20spaces/db.sqlite"
        url, connect_args = _make_readonly_sqlite_url(original)
        assert url == "sqlite:///file:path%20with%20spaces/db.sqlite?mode=ro&uri=true"
        assert connect_args == {"uri": True}

    def test_make_readonly_sqlite_url_preserves_uri_form(self):
        original = "sqlite:///file:/tmp/foo.db?mode=ro&uri=true"
        url, connect_args = _make_readonly_sqlite_url(original)
        assert url == original
        assert connect_args == {"uri": True}

    def test_make_readonly_sqlite_url_passthrough_for_memory(self):
        url, connect_args = _make_readonly_sqlite_url("sqlite:///:memory:")
        assert url == "sqlite:///:memory:"
        assert connect_args == {}

    def test_make_readonly_sqlite_url_passthrough_for_non_sqlite(self):
        url, connect_args = _make_readonly_sqlite_url("postgresql://localhost/db")
        assert url == "postgresql://localhost/db"
        assert connect_args == {}

    def test_get_sqlite_path_returns_none_for_uri_form(self):
        """URI-form URLs must not be interpreted as plain file paths."""
        assert _get_sqlite_path("sqlite:///file:/tmp/foo.db?mode=ro&uri=true") is None

    def test_validate_accepts_uri_form_without_mkdir(self, tmp_path):
        """URI-form URLs are accepted verbatim and do not trigger parent mkdir."""
        missing = tmp_path / "does-not-exist" / "foo.db"
        url = f"sqlite:///file:{missing}?mode=ro&uri=true"

        # Should not create the parent directory
        assert validate_database_url(url) == url
        assert not missing.parent.exists()

    def test_validate_uri_form_does_not_log_as_in_memory(self, tmp_path, mocker):
        """URI-form on-disk URLs must not emit the 'Using an in-memory database' warning."""
        warning = mocker.patch("climate_ref.database.logger.warning")
        url = f"sqlite:///file:{tmp_path}/foo.db?mode=ro&uri=true"

        validate_database_url(url)

        for call in warning.call_args_list:
            assert "in-memory" not in call.args[0]

    def test_from_config_read_only_on_existing_db(self, tmp_path, config):
        """A read-only Database can read but not write to a migrated SQLite file."""
        db_path = tmp_path / "climate_ref.db"
        config.db.database_url = f"sqlite:///{db_path}"

        # First, create and migrate the database normally
        Database.from_config(config, run_migrations=True).close()
        assert db_path.exists()

        ro_db = Database.from_config(config, read_only=True)
        try:
            # Reads work
            with ro_db._engine.connect() as connection:
                connection.execute(sqlalchemy.text("SELECT 1"))

            # Writes must fail
            with pytest.raises(sqlalchemy.exc.OperationalError):
                with ro_db._engine.connect() as connection:
                    connection.execute(sqlalchemy.text("CREATE TABLE _rw_probe (id INTEGER)"))
                    connection.commit()
        finally:
            ro_db.close()

    def test_from_config_read_only_skips_migrations(self, tmp_path, config, mocker):
        db_path = tmp_path / "climate_ref.db"
        config.db.database_url = f"sqlite:///{db_path}"
        # Seed the file so the read-only open can connect
        Database.from_config(config, run_migrations=True).close()

        migrate = mocker.patch.object(Database, "migrate")
        Database.from_config(config, read_only=True).close()
        migrate.assert_not_called()


class TestMigrationStatus:
    """Tests for ``Database.migration_status``."""

    def test_up_to_date_after_migrate(self, db, config):
        db.migrate(config)
        status = db.migration_status(config)
        assert status["state"] is MigrationState.UP_TO_DATE
        assert status["current"] == status["head"]
        assert status["head"] is not None

    def test_unmanaged_before_migrate(self, config, tmp_path):
        config.db.database_url = f"sqlite:///{tmp_path}/fresh.db"
        db = Database(config.db.database_url)
        try:
            status = db.migration_status(config)
            assert status["state"] is MigrationState.UNMANAGED
            assert status["current"] is None
            assert status["head"] is not None
        finally:
            db.close()

    def test_removed_revision(self, db, config, mocker):
        mocker.patch(
            "climate_ref.database._get_database_revision",
            return_value="ea2aa1134cb3",
        )
        status = db.migration_status(config)
        assert status["state"] is MigrationState.REMOVED
        assert status["current"] == "ea2aa1134cb3"

    def test_behind(self, db, config, mocker):
        mocker.patch(
            "climate_ref.database._get_database_revision",
            return_value="not_the_head_rev",
        )
        status = db.migration_status(config)
        assert status["state"] is MigrationState.BEHIND
        assert status["current"] == "not_the_head_rev"
        assert status["head"] != "not_the_head_rev"


class _Cancelled(BaseException):
    """Stands in for the cancellation error a dropped request raises."""


class TestSessionScope:
    """Tests for ``Database.session_scope``."""

    def test_overlapping_scopes_get_different_sessions(self, db):
        with db.session_scope() as first, db.session_scope() as second:
            assert first is not second
            assert first is not db.session
            assert second is not db.session

    def test_scopes_opened_from_separate_threads_get_different_sessions(self, db):
        started = threading.Barrier(2, timeout=10)
        sessions = []
        failures = []
        lock = threading.Lock()

        def open_scope():
            # A thread swallows its own exceptions, so anything that goes wrong here has to be
            # carried back out and asserted on by the test body.
            try:
                with db.session_scope() as session:
                    with lock:
                        sessions.append(session)
                    # Hold the scope open until the other thread has one too,
                    # so the two are genuinely live at the same moment.
                    started.wait()
                    assert session.execute(sqlalchemy.text("SELECT 1")).scalar() == 1
            except BaseException as exc:
                with lock:
                    failures.append(exc)

        threads = [threading.Thread(target=open_scope) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()

        assert failures == []
        assert len(sessions) == 2
        assert sessions[0] is not sessions[1]
        assert db.session not in sessions

    def test_closing_one_scope_leaves_the_other_usable(self, db):
        with db.session_scope() as outer:
            with db.session_scope() as inner:
                inner.execute(sqlalchemy.text("SELECT 1"))
            assert outer.execute(sqlalchemy.text("SELECT 1")).scalar() == 1
            assert db.session.execute(sqlalchemy.text("SELECT 1")).scalar() == 1

    def test_engine_is_not_disposed_on_exit(self, db):
        pool = db._engine.pool
        with db.session_scope() as session:
            session.execute(sqlalchemy.text("SELECT 1"))
        assert db._engine.pool is pool
        assert db.session.execute(sqlalchemy.text("SELECT 1")).scalar() == 1

    def test_connection_returns_to_the_pool_on_exit(self, db):
        before = db._engine.pool.checkedout()
        with db.session_scope() as session:
            session.execute(sqlalchemy.text("SELECT 1"))
            assert db._engine.pool.checkedout() == before + 1
        assert db._engine.pool.checkedout() == before

    @pytest.mark.parametrize("raised", [RuntimeError, _Cancelled])
    def test_exception_rolls_back_and_closes(self, db, mocker, raised):
        # _Cancelled derives from BaseException, as a cancelled request's error does,
        # so narrowing the catch back to Exception fails this.
        rollback = mocker.spy(sqlalchemy.orm.Session, "rollback")
        db.session.add(Provider(slug="committed", name="Committed", version="v1"))
        db.session.commit()

        escaped = None
        with pytest.raises(raised):
            with db.session_scope() as session:
                escaped = session
                session.add(Provider(slug="rolled-back", name="Rolled back", version="v1"))
                session.flush()
                raise raised("boom")

        assert escaped is not None
        assert rollback.call_args_list[0].args[0] is escaped
        assert not escaped.in_transaction()
        assert db.session.query(Provider).filter_by(slug="rolled-back").first() is None
        assert db.session.query(Provider).filter_by(slug="committed").first() is not None

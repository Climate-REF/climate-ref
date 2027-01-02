"""Database adapter layer

This module provides a database adapter layer that abstracts the database connection and migrations.
This allows us to easily switch between different database backends,
and to run migrations when the database is loaded.

The `Database` class is the main entry point for interacting with the database.
It provides a session object that can be used to interact with the database and run queries.
"""

import enum
import importlib.resources
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any
from urllib import parse as urlparse
from uuid import uuid4

import alembic.command
import pandas as pd
import sqlalchemy
from alembic.config import Config as AlembicConfig
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from loguru import logger
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from climate_ref.models import MetricValue, Table
from climate_ref.models.execution import ExecutionOutput
from climate_ref_core.env import env
from climate_ref_core.pycmec.controlled_vocabulary import CV

if TYPE_CHECKING:
    from climate_ref.config import Config

_REMOVED_REVISIONS = [
    "ea2aa1134cb3",
    "4b95a617184e",
    "4a447fbf6d65",
    "c1818a18d87f",
    "6634396f139a",
    "1f5969a92b85",
    "c5de99c14533",
    "e1cdda7dcf1d",
    "904f2f2db24a",
    "6bc6ad5fc5e1",
    "4fc26a7d2d28",
    "4ac252ba38ed",
]
"""
List of revisions that have been deleted

If a user's database contains these revisions then they need to delete their database and start again.
"""


def _sqlite_lock_timeout() -> float:
    """Get how long to wait for other processes to release a SQLite database, in seconds."""
    return env.float("REF_SQLITE_LOCK_TIMEOUT", 300.0)


def _get_sqlite_path(database_url: str) -> Path | None:
    """
    Extract the file path from a SQLite database URL.

    Returns ``None`` for in-memory databases, URI-form URLs (``sqlite:///file:...``),
    or non-SQLite URLs.
    """
    split_url = urlparse.urlsplit(database_url)
    if split_url.scheme != "sqlite":
        return None
    path = urlparse.unquote(split_url.path[1:])
    if not path or path == ":memory:":
        return None
    if path.startswith("file:"):
        # URI-form SQLite URL — the path is opaque (may contain query params
        # of its own for mode=ro etc.) and we shouldn't try to interpret it.
        return None
    return Path(path)


def _get_writable_uri_path(database_url: str) -> Path | None:
    """Extract the file path from a URI-form SQLite URL, unless it is read-only or in memory."""
    split_url = urlparse.urlsplit(database_url)
    uri = urlparse.urlsplit(urlparse.unquote(split_url.path[1:]))
    options = dict(urlparse.parse_qsl(split_url.query))
    if split_url.scheme != "sqlite" or uri.scheme != "file" or "uri" not in options:
        return None
    immutable = options.get("immutable", "").lower() in ("1", "true", "yes", "on")
    if immutable or options.get("mode") in ("ro", "memory") or uri.path in ("", ":memory:"):
        return None
    # SQLite decodes the path again, after SQLAlchemy has decoded the URL.
    return Path(urlparse.unquote(uri.path))


def _get_writable_path(database_url: str) -> Path | None:
    """Get the file of a SQLite database that this URL can write to, if it has one."""
    return _get_sqlite_path(database_url) or _get_writable_uri_path(database_url)


def _get_journal_path(db_path: Path) -> Path:
    """Get the journal, which SQLite keeps beside the real file and not beside a symlink to it."""
    db_path = db_path.resolve()
    return db_path.with_name(f"{db_path.name}-journal")


def _refresh_nfs_cache(db_path: Path) -> None:
    """
    Make this node look again for a journal left by a killed writer

    An NFS client can remember for about 30 seconds that a journal is absent or empty.
    SQLite then skips recovery and builds on half-written data.
    Taking a lock does not clear this, so a writer that shares a lock must call this after taking it.
    """
    db_path = db_path.resolve()
    # Creating a file drops what the client remembers about the folder.
    marker = db_path.with_name(f".{db_path.name}.{uuid4().hex}.refresh")
    try:
        marker.touch(exist_ok=False)
        marker.unlink()
    except OSError as error:
        logger.warning(f"Could not check {db_path.parent} for an unfinished write: {error}")
    # Opening the journal fetches its current size.
    with suppress(FileNotFoundError):
        _get_journal_path(db_path).open("rb").close()


def _begin_read_only(connection: sqlalchemy.Connection) -> None:
    connection.exec_driver_sql("SET TRANSACTION READ ONLY")


def _make_readonly_sqlite_url(database_url: str) -> tuple[str, dict[str, Any]]:
    """
    Rewrite a file-based SQLite URL to read-only URI form.

    Returns the rewritten URL and connect_args to pass to SQLAlchemy.
    For non-SQLite URLs, or URLs that can't be rewritten, the URL is returned unchanged
    with empty connect_args.
    """
    split_url = urlparse.urlsplit(database_url)
    if split_url.scheme != "sqlite":
        return database_url, {}

    # Preserve the original URL encoding — the rewritten URL also needs to be
    # parseable as a URI, so percent-encoded characters (e.g. spaces as ``%20``)
    # must not be decoded back into raw characters here.
    encoded_path = split_url.path[1:]
    if not encoded_path or encoded_path == ":memory:":
        return database_url, {}

    if not encoded_path.startswith("file:"):
        encoded_path = f"file:{encoded_path}"
    query = dict(urlparse.parse_qsl(split_url.query))
    query.update(mode="ro", uri="true")
    return f"sqlite:///{encoded_path}?{urlparse.urlencode(query)}", {"uri": True}


def _enforce_foreign_keys(connection: sqlite3.Connection, _record: object) -> None:
    connection.execute("PRAGMA foreign_keys=ON")


def _wait_for_lock(_dialect: object, _record: object, _args: object, params: dict[str, Any]) -> None:
    params.setdefault("timeout", _sqlite_lock_timeout())


def _delay_spill(connection: sqlite3.Connection, _record: object) -> None:
    # In KiB. Holds 64 MB of any page size, because a write that spills locks readers out until it commits.
    connection.execute("PRAGMA cache_spill=-80000")


def _begin_before_savepoint(connection: sqlalchemy.Connection, _name: str) -> None:
    """
    Open the transaction that a savepoint belongs to

    Python's sqlite3 does not do this itself.
    A savepoint that comes first would then commit when it is released.
    """
    if not connection.connection.in_transaction:
        connection.exec_driver_sql("BEGIN")


@contextmanager
def foreign_keys_disabled(connection: sqlalchemy.Connection) -> Iterator[None]:
    """
    Turn off SQLite foreign keys while migrations rebuild tables

    Alembic changes a SQLite table by dropping and recreating it.
    With foreign keys on, that deletes the rows that cascade from it, or fails.
    Enter this outside a transaction, because SQLite ignores the setting inside one.
    """
    if connection.dialect.name != "sqlite":
        yield
        return

    # Not through SQLAlchemy, which would open a transaction that Alembic then leaves to its caller.
    connection.connection.execute("PRAGMA foreign_keys=OFF")
    try:
        yield
    finally:
        # On the driver, because SQLAlchemy skips the rollback after a failed commit.
        connection.connection.rollback()
        connection.connection.execute("PRAGMA foreign_keys=ON")


def _get_database_revision(connection: sqlalchemy.engine.Connection) -> str | None:
    context = MigrationContext.configure(connection)
    current_rev = context.get_current_revision()
    return current_rev


def _create_backup(db_path: Path, max_backups: int) -> Path:
    """
    Create a backup of the database file

    Parameters
    ----------
    db_path
        Path to the database file
    max_backups
        Maximum number of backups to keep

    Returns
    -------
    :
        Path to the backup file
    """
    if not db_path.exists():
        logger.warning(f"Database file {db_path} does not exist, skipping backup")
        return db_path

    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(exist_ok=True)

    import fcntl  # noqa: PLC0415 - only local SQLite backups require POSIX locking

    # Serialise capture as well as rotation. A slow older copy must never replace a
    # newer snapshot. Closing the file releases the lock even when copying fails.
    with (backup_dir / f".{db_path.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _copy_and_rotate(db_path, backup_dir, max_backups)


def _copy_and_rotate(db_path: Path, backup_dir: Path, max_backups: int) -> Path:
    """Copy and publish a SQLite snapshot while holding the database's backup lock."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = backup_dir / f"{db_path.stem}_{timestamp}_{uuid4().hex}{db_path.suffix}"

    logger.info(f"Creating backup of database at {backup_path}")
    # A partial file must never look like a backup to the rotation below.
    partial_fd, partial_name = tempfile.mkstemp(dir=backup_dir, prefix=f"{backup_path.name}.", suffix=".tmp")
    os.close(partial_fd)
    partial_path = Path(partial_name)
    try:
        with (
            closing(sqlite3.connect(db_path, timeout=_sqlite_lock_timeout())) as source,
            closing(sqlite3.connect(partial_path)) as target,
        ):
            # The backup API copies a consistent snapshot while other processes write.
            source.backup(target)
        partial_path.replace(backup_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise

    # Include legacy timestamped snapshots but exclude other databases sharing the prefix.
    pattern = re.compile(
        rf"{re.escape(db_path.stem)}_\d{{8}}_\d{{6}}(?:_\d{{6}}_[0-9a-f]{{32}})?{re.escape(db_path.suffix)}"
    )
    previous = sorted(
        (p for p in backup_dir.iterdir() if p != backup_path and pattern.fullmatch(p.name) and p.is_file()),
        reverse=True,
    )
    for old_backup in [backup_path, *previous][max_backups:]:
        logger.info(f"Removing old backup {old_backup}")
        old_backup.unlink(missing_ok=True)

    return backup_path


def validate_database_url(database_url: str) -> str:
    """
    Validate a database URL

    We support SQLite and PostgreSQL databases.
    The directory of a SQLite database is created if it doesn't exist.

    Parameters
    ----------
    database_url
        The database URL to validate

        See [climate_ref.config.DbConfig.database_url][climate_ref.config.DbConfig.database_url]
        for more information on the format of the URL.

    Raises
    ------
    ValueError
        If the database scheme is not supported

    Returns
    -------
    :
        The validated database URL
    """
    split_url = urlparse.urlsplit(database_url)

    if split_url.scheme == "sqlite":
        # URI-form SQLite URLs (``sqlite:///file:...``) are passed through
        # verbatim — the caller has supplied an explicit URI, possibly for a
        # read-only on-disk file, and we should neither treat it as in-memory
        # nor try to mkdir its (opaque) parent directory.
        if split_url.path[1:].startswith("file:"):
            logger.debug("Using URI-form SQLite URL; skipping parent directory creation")
        else:
            sqlite_path = _get_sqlite_path(database_url)
            if sqlite_path is None:
                logger.warning("Using an in-memory database")
            else:
                sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    elif split_url.scheme != "postgresql":
        raise ValueError(f"Unsupported database scheme: {split_url.scheme}")

    return database_url


def _values_differ(current: Any, new: Any) -> bool:
    """
    Safely compare two values for inequality, handling ``pd.NA`` and ``np.nan``.

    Direct ``!=`` comparison with ``pd.NA`` raises ``TypeError`` because
    ``bool(pd.NA)`` is ambiguous.  This helper avoids that by checking
    for NA on both sides first.
    """
    try:
        current_is_na = pd.isna(current)
        new_is_na = pd.isna(new)
    except (TypeError, ValueError):
        current_is_na = False
        new_is_na = False

    if current_is_na and new_is_na:
        return False
    if current_is_na or new_is_na:
        return True

    try:
        return bool(current != new)
    except (TypeError, ValueError):
        # Fallback for types whose __ne__ returns an ambiguous result
        return True


class ModelState(enum.Enum):
    """
    State of a model instance
    """

    CREATED = "created"
    UPDATED = "updated"
    DELETED = "deleted"


class SchemaError(ValueError):
    """A managed command needs an existing, current schema."""


class MigrationState(enum.Enum):
    """
    State of the database schema relative to the expected Alembic head.
    """

    UP_TO_DATE = "up_to_date"
    BEHIND = "behind"
    UNMANAGED = "unmanaged"
    REMOVED = "removed"


REDACTED = "<redacted>"
"""Stands in for a value that may be a credential."""


def redact_url(url: str) -> str:
    """
    Remove any password from a database URL, keeping the rest legible.

    A URL is printed in logs, in a doctor report, and in anything either is pasted into,
    so a password in one must never survive to any of them.

    Parameters
    ----------
    url
        The database URL to redact.

    Returns
    -------
    :
        The URL with its password replaced, or a placeholder if it could not be parsed.
    """
    try:
        # SQLAlchemy parses this URL to build the engine, so it is what parses it here too:
        # a driver-qualified scheme or a percent-escaped password is then hidden the same way
        # it is understood.
        return make_url(url).render_as_string(hide_password=True)
    except ArgumentError:
        # An unparseable URL is a finding for another check to make, not a reason to print
        # something that might hold a credential.
        return REDACTED


class Database:
    """
    Manage the database connection and migrations

    The database migrations are optionally run after the connection to the database is established.
    """

    def __init__(self, url: str, *, connect_args: dict[str, Any] | None = None) -> None:
        logger.info(f"Connecting to database at {redact_url(url)}")
        self.url = url
        engine_kwargs: dict[str, Any] = {}
        if connect_args:
            engine_kwargs["connect_args"] = connect_args
        self._engine = sqlalchemy.create_engine(self.url, **engine_kwargs)
        if self._engine.dialect.name == "sqlite":
            sqlalchemy.event.listen(self._engine, "connect", _enforce_foreign_keys)
            sqlalchemy.event.listen(self._engine, "savepoint", _begin_before_savepoint)
            sqlalchemy.event.listen(self._engine, "do_connect", _wait_for_lock)
            if self._engine.url.query.get("mode") != "ro":
                sqlalchemy.event.listen(self._engine, "connect", _delay_spill)
        self._session_factory = sessionmaker(bind=self._engine)
        # TODO: Set autobegin=False
        self.session = Session(self._engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """
        Open a short-lived session for the duration of a block

        A concurrent reader, such as a web request or a thread,
        should use this rather than the long-lived `session` attribute, which is not safe to share.
        The engine and its connection pool stay shared, so only the session is private to the caller.

        The session is rolled back if the block raises,
        and is always closed so its connection returns to the pool.
        Nothing is committed on the caller's behalf,
        so a block that writes has to commit before it ends or the close discards the work.

        Returns
        -------
        :
            A context manager yielding a fresh session.
        """
        session = self._session_factory()
        try:
            yield session
        except BaseException:
            # BaseException rather than Exception, because a cancelled request raises
            # CancelledError and its writes must not survive either.
            session.rollback()
            raise
        finally:
            session.close()

    @contextmanager
    def write_transaction(self) -> Iterator[Session]:
        """
        Run a block in a new transaction on `session`, for a change that depends on what it reads first

        On SQLite this waits for the write lock, so nothing can change between the read and the commit.
        PostgreSQL locks rows rather than the database, so read them there `with_for_update`.
        Changes that are not committed yet are discarded.
        """
        self.session.rollback()
        with self.session.begin():
            if self._engine.dialect.name == "sqlite":
                self.session.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield self.session

    def __enter__(self) -> "Database":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """
        Close the database connection

        This closes the session and disposes of the engine, releasing all connections.
        """
        try:
            self.session.close()
        finally:
            self._engine.dispose()

    def optimize(self) -> None:
        """
        Refresh the query planner's table statistics

        SQLite gathers statistics only when asked,
        so call this after a bulk write such as an ingest or a solve.
        It is cheap when the statistics are still current.
        Other backends keep their own statistics, so this does nothing there.
        A failure is logged rather than raised, because stale statistics only slow queries down.
        """
        if self._engine.dialect.name != "sqlite":
            return
        # 0x10002 checks every table, not only those this connection has queried, and needs SQLite 3.46.
        if sqlite3.sqlite_version_info >= (3, 46):
            statements = ["PRAGMA optimize=0x10002"]
        else:
            statements = ["PRAGMA analysis_limit=1000", "ANALYZE"]
        try:
            with self._engine.begin() as connection:
                for statement in statements:
                    connection.exec_driver_sql(statement)
        except SQLAlchemyError as exc:
            logger.warning(f"Could not refresh SQLite statistics: {exc}")

    def alembic_config(self, config: "Config") -> AlembicConfig:
        """
        Get the Alembic configuration object for the database

        This includes an open connection with the database engine and the REF configuration.

        Returns
        -------
        :
            The Alembic configuration object that can be used with alembic commands
        """
        alembic_config_filename = importlib.resources.files("climate_ref") / "alembic.ini"
        if not alembic_config_filename.is_file():  # pragma: no cover
            raise FileNotFoundError(f"{alembic_config_filename} not found")

        alembic_config = AlembicConfig(str(alembic_config_filename))
        alembic_config.attributes["connection"] = self._engine
        alembic_config.attributes["ref_config"] = config

        return alembic_config

    def require_current_schema(self, config: "Config") -> None:
        """Refuse missing or incompatible schemas without attempting a migration."""
        path = _get_sqlite_path(config.db.database_url)
        if path is not None and not path.exists():
            raise SchemaError("Database does not exist. Run 'ref db migrate' before retrying.")
        state = self.migration_status(config)["state"]
        if state is MigrationState.REMOVED:
            raise SchemaError(
                "This database revision is no longer supported and cannot be migrated. "
                "Preserve the old database and start with a new one."
            )
        if state is not MigrationState.UP_TO_DATE:
            raise SchemaError("Database schema is incompatible. Run 'ref db migrate' before retrying.")

    def _has_dimension_columns(self, config: "Config") -> bool:
        """Check the extra columns installed by migrations/env.py outside Alembic revisions."""
        expected = {dimension.name for dimension in CV.load(config.paths.dimensions_cv_resource).dimensions}
        inspector = sqlalchemy.inspect(self._engine)
        return all(
            expected.issubset(column["name"] for column in inspector.get_columns(table))
            for table in ("metric_value", "execution_output")
        )

    def migration_status(self, config: "Config") -> dict[str, Any]:
        """
        Report the current migration state of the database.

        Returns a dict with ``current`` (the current revision or ``None``),
        ``head`` (the latest available revision), and ``state`` (a
        :class:`MigrationState`).

        This is the canonical way for consumers of the library to check whether
        the database schema matches what the installed ``climate_ref`` expects.
        Prefer it over re-deriving Alembic plumbing in downstream code.

        Parameters
        ----------
        config
            REF Configuration, used to build the Alembic config.

        Returns
        -------
        :
            A dict with keys ``current``, ``head``, and ``state``.
        """
        alembic_cfg = self.alembic_config(config)
        script = ScriptDirectory.from_config(alembic_cfg)
        head_rev = script.get_current_head()

        with self._engine.connect() as connection:
            current_rev = _get_database_revision(connection)

        if current_rev in _REMOVED_REVISIONS:
            state = MigrationState.REMOVED
        elif current_rev is None:
            state = MigrationState.UNMANAGED
        elif current_rev == head_rev and self._has_dimension_columns(config):
            state = MigrationState.UP_TO_DATE
        else:
            state = MigrationState.BEHIND

        return {"current": current_rev, "head": head_rev, "state": state}

    def _backup_before_write(self, config: "Config", *, needs_upgrade: bool) -> None:
        path = _get_sqlite_path(self.url)
        if path is not None and (needs_upgrade or config.db.backup_policy == "auto"):
            _create_backup(path, config.db.max_backups)

    def migrate(self, config: "Config", skip_backup: bool = False) -> None:
        """
        Apply the SQLite backup policy and migrate the database to the latest revision.

        Parameters
        ----------
        config
            REF Configuration

            This is passed to alembic
        skip_backup
            If True, skip creating a backup before running migrations.
            Only use for disposable databases or when a backup already exists.
        """
        status = self.migration_status(config)
        if status["state"] is MigrationState.REMOVED:
            raise ValueError(
                f"Database revision {status['current']!r} has been removed in "
                f"https://github.com/Climate-REF/climate-ref/pull/271. "
                "Please delete your database and start again."
            )

        needs_upgrade = status["state"] is not MigrationState.UP_TO_DATE
        if not skip_backup:
            self._backup_before_write(config, needs_upgrade=needs_upgrade)

        if needs_upgrade:
            alembic.command.upgrade(self.alembic_config(config), "heads")

    @staticmethod
    def from_config(
        config: "Config",
        run_migrations: bool = True,
        skip_backup: bool = False,
        *,
        read_only: bool = False,
    ) -> "Database":
        """
        Create a Database instance from a Config instance

        The `REF_DATABASE_URL` environment variable will take preference,
         and override the database URL specified in the config.

        Parameters
        ----------
        config
            The Config instance that includes information about where the database is located
        run_migrations
            If True, apply the configured migration and backup policies.
            Forced to False when ``read_only=True``.
        skip_backup
            If True, skip creating a backup before running migrations.
            Only use for disposable databases or when a backup already exists.
        read_only
            If True, open the database in read-only mode and skip migrations.

            SQLite URLs are rewritten to URI form with ``mode=ro``.
            PostgreSQL transactions start read-only. Use database permissions
            when access must be restricted independently of the client.

        Returns
        -------
        :
            A new Database instance
        """
        database_url: str = config.db.database_url
        connect_args: dict[str, Any] = {}

        if read_only:
            database_url, connect_args = _make_readonly_sqlite_url(database_url)
            run_migrations = False

        database_url = validate_database_url(database_url)
        sqlite_path = _get_writable_path(database_url)
        if not read_only and sqlite_path is not None:
            _refresh_nfs_cache(sqlite_path)

        cv = CV.load(config.paths.dimensions_cv_resource)
        db = Database(database_url, connect_args=connect_args or None)

        try:
            if read_only and db._engine.dialect.name == "postgresql":
                sqlalchemy.event.listen(db._engine, "begin", _begin_read_only)
            if run_migrations:
                if config.db.migration_policy == "explicit":
                    db.require_current_schema(config)
                    if not skip_backup:
                        db._backup_before_write(config, needs_upgrade=False)
                else:
                    db.migrate(config, skip_backup=skip_backup)
            # Register the CV dimensions with the MetricValue model
            # This will add new columns to the db if the CVs have changed
            MetricValue.register_cv_dimensions(cv)

            # Register the CV dimensions with the ExecutionOutput model
            # This enables dimension-based filtering of outputs
            ExecutionOutput.register_cv_dimensions(cv)
        except BaseException:
            # Includes Ctrl-C, because the caller may release its lock next
            db.close()
            raise

        return db

    def update_or_create(
        self, model: type[Table], defaults: dict[str, Any] | None = None, **kwargs: Any
    ) -> tuple[Table, ModelState | None]:
        """
        Update an existing instance or create a new one

        Safe under concurrent writers: creation goes through :meth:`get_or_create`,
        which wraps the INSERT in a SAVEPOINT so a racing writer's UNIQUE conflict
        resolves to fetching the winner's row. Field updates are then applied on top.

        Note: last-writer-wins for the update step. If two callers update the same
        pre-existing row concurrently, the later-committing transaction's values win.
        This race is inherent to update semantics and is not addressed here.

        This doesn't commit the outer transaction,
        so you will need to call `session.commit()` after this method
        or use a transaction context manager.

        Parameters
        ----------
        model
            The model to update or create
        defaults
            Default values to use when creating a new instance, or values to update on existing instance
        kwargs
            The filter parameters to use when querying for an instance

        Returns
        -------
        :
            A tuple containing the instance and a state enum indicating if the instance was created or updated
        """
        instance, state = self.get_or_create(model, defaults=defaults, **kwargs)
        if state is ModelState.CREATED:
            return instance, state

        # Row pre-existed (or a racing writer's row was fetched).
        # Apply caller-provided defaults as updates on top.
        if defaults:
            for key, value in defaults.items():
                if _values_differ(getattr(instance, key), value):
                    logger.debug(f"Updating {model.__name__} {key} to {value}")
                    setattr(instance, key, value)
                    state = ModelState.UPDATED
        return instance, state

    def get_or_create(
        self, model: type[Table], defaults: dict[str, Any] | None = None, **kwargs: Any
    ) -> tuple[Table, ModelState | None]:
        """
        Get or create an instance of a model

        To support concurrent writers, a SAVEPOINT is wrapped around the INSERT operation.
        This allows for a UNIQUE-constraint violation from a racing transaction to be caught
        and the row inserted by the winner to be re-fetched instead of crashing.
        The surrounding transaction (if any) is left intact.

        This doesn't commit the outer transaction,
        so you will need to call `session.commit()` after this method
        or use a transaction context manager.

        Parameters
        ----------
        model
            The model to get or create
        defaults
            Default values to use when creating a new instance
        kwargs
            The filter parameters to use when querying for an instance

        Returns
        -------
        :
            A tuple containing the instance and enum indicating if the instance was created
        """
        instance = self.session.query(model).filter_by(**kwargs).first()
        if instance:
            return instance, None

        params = {**kwargs, **(defaults or {})}
        try:
            # Avoiding dialect-specific on_conflict_do_nothing syntax to maintain compatibility
            with self.session.begin_nested():
                instance = model(**params)
                self.session.add(instance)
            return instance, ModelState.CREATED
        except IntegrityError:
            # Could be a racing INSERT on the same unique key, OR a genuine integrity
            # bug (NOT NULL violation, missing FK, failed CHECK).  Distinguish by
            # re-running the lookup: a racing winner will now be visible; a real bug
            # leaves the SELECT empty, in which case we re-raise the original error.
            instance = self.session.query(model).filter_by(**kwargs).first()
            if instance is None:
                raise
            return instance, None

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import typer
from rich.console import Console

from climate_ref import __version__
from climate_ref.cli import _SUBCOMMANDS, CLIContext, app, available_subcommands
from climate_ref.cli.access import Access
from climate_ref_core import __version__ as __core_version__


def escape_ansi(line):
    ansi_escape = re.compile(r"(?:\x1B[@-_]|[\x80-\x9F])[0-?]*[ -/]*[@-~]")
    return ansi_escape.sub("", line)


def test_without_subcommand(invoke_cli):
    result = invoke_cli([], expected_exit_code=2)
    assert "Usage:" in result.stdout
    assert "ref [OPTIONS] COMMAND [ARGS]" in result.stdout
    assert "A CLI for the Assessment Fast Track Rapid Evaluation Framework" in result.stdout


def test_version(invoke_cli):
    result = invoke_cli(["--version"])
    assert f"climate_ref: {__version__}\nclimate_ref-core: {__core_version__}" in result.stdout


def test_verbose(invoke_cli):
    exp_log = r"\| DEBUG    \| climate_ref\.cli - Configuration loaded from"
    result = invoke_cli(
        ["--verbose", "config", "list"],
    )
    assert re.search(exp_log, escape_ansi(result.stderr))

    result = invoke_cli(
        ["config", "list"],
    )
    # Only info and higher messages logged
    assert not re.search(exp_log, escape_ansi(result.stderr))


@pytest.mark.parametrize(
    "cmds, expected_log_level",
    [
        [["--log-level", "DEBUG"], "DEBUG"],
        [["--log-level", "INFO"], "INFO"],
        [["--log-level", "WARNING"], "WARNING"],
        [["--log-level", "ERROR"], "ERROR"],
        [["-v"], "DEBUG"],
        [["-q"], "WARNING"],
        # Verbose wins
        [["-v", "-q"], "DEBUG"],
        [["-q", "-v"], "DEBUG"],
        # -q/-v wins over --log-level
        [["-v", "--log-level", "ERROR"], "DEBUG"],
        [["-q", "--log-level", "INFO"], "WARNING"],
    ],
)
def test_log_level(invoke_cli, cmds, expected_log_level):
    result = invoke_cli(
        [*cmds, "config", "list"],
    )
    assert f'log_level = "{expected_log_level}"' in result.stdout


def test_config_directory_custom(config, invoke_cli):
    config.paths.scratch = "test-value"
    config.save()

    # The loaded value is converted into an absolute path
    expected_value = Path("test-value").resolve()

    result = invoke_cli(
        [
            "--configuration-directory",
            str(config._config_file.parent),
            "config",
            "list",
        ],
    )
    assert f'scratch = "{expected_value}"\n' in result.output


def test_config_directory_append(config, invoke_cli):
    # configuration directory must be passed before command
    invoke_cli(
        [
            "config",
            "list",
            "--configuration-directory",
            str(config._config_file.parent),
        ],
        expected_exit_code=2,
    )


@pytest.fixture()
def expected_commands() -> list[str]:
    return [
        "solve",
        "doctor",
        "config",
        "datasets",
        "db",
        "diagnostics",
        "executions",
        "providers",
        "test-cases",
        "celery",
    ]


def _root_command_names() -> list[str]:
    group = typer.main.get_command(app)
    return group.list_commands(typer.Context(group))


def test_root_commands(expected_commands):
    assert _root_command_names() == expected_commands


def test_root_commands_without_celery(mocker, expected_commands):
    mocker.patch("climate_ref.cli.importlib.util.find_spec", return_value=None)
    available_subcommands.cache_clear()
    try:
        assert _root_command_names() == [name for name in expected_commands if name != "celery"]
    finally:
        available_subcommands.cache_clear()


@pytest.mark.parametrize("name", list(_SUBCOMMANDS))
def test_subcommand_help_matches_command(name):
    """The listing help is duplicated so ``ref --help`` needs no import, so it must not drift."""
    if _SUBCOMMANDS[name].requires:
        pytest.importorskip(_SUBCOMMANDS[name].requires)
    command = _SUBCOMMANDS[name].load(name)

    assert command.name == name
    assert command.get_short_help_str(limit=1000) == _SUBCOMMANDS[name].help


def test_import_skips_subcommands():
    """Importing the CLI must not import the subcommands or their heavy dependencies, or emit logs."""
    import subprocess
    import sys

    script = (
        "import sys\n"
        "import climate_ref.cli\n"
        "heavy = ['climate_ref.cli.test_cases', 'climate_ref.cli.doctor', 'climate_ref.database', 'pandas']\n"
        "print([name for name in heavy if name in sys.modules])\n"
    )
    # Fixed args, trusted interpreter -- safe subprocess use.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"
    assert "DEBUG" not in result.stderr


def test_cli_context_lazy_database(config, mocker):
    """Test that CLIContext creates database lazily on first access."""
    # Mock Database.from_config to verify it's called lazily
    mock_from_config = mocker.patch("climate_ref.database.Database.from_config")
    mock_db = mocker.MagicMock()
    mock_from_config.return_value = mock_db

    # Create context - database should NOT be created yet
    ctx = CLIContext(config=config, console=Console(), access=Access.READ_WRITE)
    mock_from_config.assert_not_called()

    # Access database - NOW it should be created
    db = ctx.database
    mock_from_config.assert_called_once_with(config, run_migrations=True, read_only=False)
    assert db is mock_db

    # Second access should return same instance, not create new one
    db2 = ctx.database
    assert db2 is mock_db
    mock_from_config.assert_called_once()  # Still only called once


@pytest.mark.parametrize(
    "command",
    [
        ["datasets", "stats"],
        ["datasets", "--", "stats"],
        ["--log-level", "info", "doctor"],
        ["executions", "stats"],
        ["diagnostics", "list"],
    ],
)
def test_inspection_refuses_pending_migrations(db, invoke_cli_unmigrated, command, mocker):
    with db._engine.begin() as conn:
        conn.exec_driver_sql("UPDATE alembic_version SET version_num = 'fake_old_rev'")
    upgrade = mocker.patch("alembic.command.upgrade")

    result = invoke_cli_unmigrated(command, expected_exit_code=1)

    assert "ref db migrate" in result.stderr
    upgrade.assert_not_called()


def test_inspection_does_not_suggest_migrating_removed_revision(db, invoke_cli_unmigrated):
    with db._engine.begin() as conn:
        conn.exec_driver_sql("UPDATE alembic_version SET version_num = 'ea2aa1134cb3'")

    result = invoke_cli_unmigrated(["datasets", "stats"], expected_exit_code=1)

    assert "cannot be migrated" in result.stderr
    assert "ref db migrate" not in result.stderr


def test_backup_policy_on_current_database(invoke_cli_unmigrated, db, mocker):
    backup = mocker.patch("climate_ref.database._create_backup")
    invoke_cli_unmigrated(["datasets", "stats"])
    backup.assert_not_called()
    invoke_cli_unmigrated(["executions", "fail-running"])
    backup.assert_called_once()

    invoke_cli_unmigrated(["config", "set", "db.backup_policy", "migration"])
    invoke_cli_unmigrated(["executions", "fail-running"])
    backup.assert_called_once()


@pytest.mark.parametrize("empty_file", [True, False])
@pytest.mark.parametrize("command", [["datasets", "stats"], ["executions", "fail-running"]])
def test_explicit_requires_initialisation(config, invoke_cli_unmigrated, monkeypatch, command, empty_file):
    from climate_ref.database import _get_sqlite_path

    monkeypatch.setenv("REF_MIGRATION_POLICY", "explicit")
    path = _get_sqlite_path(config.db.database_url)
    if empty_file:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    result = invoke_cli_unmigrated(command, expected_exit_code=1)
    assert "ref db migrate" in result.stderr
    assert path.exists() == empty_file
    assert not empty_file or path.stat().st_size == 0
    assert not (path.parent / "backups").exists()
    invoke_cli_unmigrated(["db", "migrate"])
    invoke_cli_unmigrated(command)


@pytest.mark.parametrize("policy", ["auto", "migration"])
def test_inspection_preserves_last_backup_when_database_is_missing(
    config, tmp_path, invoke_cli_unmigrated, policy
):
    config.db.database_url = f"sqlite:///{tmp_path}/ref.db"
    config.db.max_backups = 1
    config.db.backup_policy = policy
    config.save()

    snapshot = tmp_path / "backups" / "ref_20250101_120000.db"
    snapshot.parent.mkdir()
    with closing(sqlite3.connect(snapshot)) as connection:
        connection.execute("CREATE TABLE recovery AS SELECT 42 AS value")
        connection.commit()
    original = snapshot.read_bytes()

    result = invoke_cli_unmigrated(["datasets", "stats"], expected_exit_code=1)
    assert "ref db migrate" in result.stderr
    assert not (tmp_path / "ref.db").exists()

    assert list(snapshot.parent.glob("*.db")) == [snapshot]
    assert snapshot.read_bytes() == original


@pytest.mark.parametrize("policy", ["auto", "migration"])
def test_pending_dimension_at_head_requires_protected_migration(
    db, config, invoke_cli_unmigrated, mocker, policy
):
    from climate_ref_core.pycmec.controlled_vocabulary import CV

    config.db.backup_policy = policy
    config.save()
    dimension = CV.load(config.paths.dimensions_cv_resource).dimensions[0].name
    with db._engine.begin() as connection:
        connection.exec_driver_sql(f'DROP INDEX "ix_execution_output_{dimension}"')
        connection.exec_driver_sql(f'ALTER TABLE execution_output RENAME COLUMN "{dimension}" TO missing')
    backup = mocker.patch("climate_ref.database._create_backup")

    result = invoke_cli_unmigrated(["datasets", "stats"], expected_exit_code=1)
    assert "ref db migrate" in result.stderr
    backup.assert_not_called()

    config.db.migration_policy = "explicit"
    config.save()
    result = invoke_cli_unmigrated(["executions", "fail-running"], expected_exit_code=1)
    assert "ref db migrate" in result.stderr
    backup.assert_not_called()

    invoke_cli_unmigrated(["db", "migrate"])
    backup.assert_called_once()
    invoke_cli_unmigrated(["datasets", "stats"])
    backup.assert_called_once()


@pytest.mark.parametrize("policy", ["auto", "migration"])
def test_explicit_on_current_schema(db, invoke_cli_unmigrated, monkeypatch, mocker, policy):
    monkeypatch.setenv("REF_MIGRATION_POLICY", "explicit")
    monkeypatch.setenv("REF_BACKUP_POLICY", policy)
    backup = mocker.patch("climate_ref.database._create_backup")
    migrate = mocker.spy(type(db), "migrate")
    invoke_cli_unmigrated(["db", "sql", "--read-write", "SELECT 1"])
    migrate.assert_not_called()
    assert backup.call_count == int(policy == "auto")


@pytest.mark.parametrize("command", [["providers", "list"], ["test-cases", "list"]])
def test_provider_discovery_without_database(invoke_cli_unmigrated, command, mocker):
    opened = mocker.patch("climate_ref.database.Database.from_config")
    invoke_cli_unmigrated(command)
    opened.assert_not_called()


def test_undeclared_access_fails(config):
    with pytest.raises(RuntimeError, match="declare"):
        CLIContext(config=config, console=Console()).database


def test_cli_context_close_without_database(config):
    """Test that CLIContext.close() works when database was never accessed."""
    ctx = CLIContext(config=config, console=Console())
    # Should not raise even though database was never created
    ctx.close()


def test_config_list_skips_database(invoke_cli, mocker):
    """Test that 'config list' doesn't access the database."""
    mock_from_config = mocker.patch("climate_ref.database.Database.from_config")

    result = invoke_cli(["config", "list"])
    assert result.exit_code == 0

    # Database should not have been created for config list
    mock_from_config.assert_not_called()


def test_read_only_rejects_fresh_database(invoke_cli_unmigrated):
    result = invoke_cli_unmigrated(["datasets", "list"], expected_exit_code=1)
    assert "ref db migrate" in result.stderr


def test_uncaught_exception_is_logged_to_file(invoke_cli, config, mocker):
    mocker.patch("climate_ref.solver.solve_required_executions", side_effect=RuntimeError("solve blew up"))

    invoke_cli(["solve"], expected_exit_code=1)

    log_text = "".join(path.read_text() for path in Path(config.paths.log).glob("climate-ref_*.log"))
    assert "RuntimeError: solve blew up" in log_text
    assert "Traceback" in log_text

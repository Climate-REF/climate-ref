"""Exercise the CLI against the published database access table."""

from pathlib import Path

import pytest
import typer

from climate_ref.cli import CLIContext, available_subcommands
from climate_ref.database import Database, _get_sqlite_path

# Include every registered command, even those that never open the database.
TABLE = Path(__file__).with_name("database_access.md")
ROWS = [
    tuple(cell.strip(" `") for cell in line.strip("|").split("|"))
    for line in TABLE.read_text().splitlines()[2:]
]
ARGS = {
    "config init": ("--force",),
    "config get": ("log_level",),
    "config set": ("log_level", "INFO"),
    "config unset": ("log_level",),
    "datasets fetch-data": ("--registry", "example"),
    "datasets ingest": ("--source-type", "cmip6", "."),
    "datasets retract": ("example",),
    "datasets unretract": ("example",),
    "db sql": ("SELECT 1",),
    "executions flag-dirty": ("1",),
    "executions inspect": ("1",),
    "executions values": ("1",),
    "providers show": ("--provider", "example"),
    "test-cases diff": ("--html-dir", "report", "--no-fetch"),
    "test-cases mint": ("--provider", "example"),
    "test-cases replay": ("--provider", "example"),
    "test-cases run": ("--provider", "example"),
}


def test_every_command_has_one_database_policy():
    groups = available_subcommands()
    actual = set()
    for name, spec in groups.items():
        children = getattr(spec.load(name), "commands", {})
        if children:
            actual.update(f"{name} {child}" for child in children)
        else:
            actual.add(name)
    expected = [row[0] for row in ROWS if not row[0].startswith("celery ") or "celery" in groups]
    assert sorted(expected) == sorted(actual)


@pytest.fixture
def observe_access(db, mocker, monkeypatch):
    """Stop at the first managed database open, after the real migration and backup decisions."""
    opened = mocker.spy(Database, "from_config")
    status = mocker.spy(Database, "migration_status")
    get_database = CLIContext.database.fget
    managed = False

    def stop_after_open(ctx):
        nonlocal managed
        get_database(ctx)
        managed = True
        raise typer.Exit()

    monkeypatch.setattr(CLIContext, "database", property(stop_after_open))
    directory = _get_sqlite_path(db.url).parent / "backups"

    def observed():
        backups = list(directory.glob("*.db"))
        assert len(backups) <= 1
        snapshot = "Yes" if backups else "No"
        if not opened.called:
            return ("Snapshot" if backups else "None", "—", snapshot)
        opened.assert_called_once()
        options = opened.call_args.kwargs
        if managed:
            assert status.called
            mode = "Auto" if options.get("run_migrations", True) else "Inspect"
        else:
            assert not options["run_migrations"]
            mode = "Direct"
        return mode, "Yes" if options.get("read_only") else "No", snapshot

    return observed


@pytest.mark.parametrize("policy", ["always", "migration"])
@pytest.mark.parametrize("command,access,readonly,always,migration", ROWS, ids=[row[0] for row in ROWS])
def test_database_access(
    command,
    access,
    readonly,
    always,
    migration,
    policy,
    observe_access,
    invoke_cli_unmigrated,
    mocker,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("REF_BACKUP_POLICY", policy)
    monkeypatch.chdir(tmp_path)
    if command.startswith("celery "):
        pytest.importorskip("climate_ref_celery")
        mocker.patch("climate_ref_celery.cli.create_celery_app")
    elif command == "config edit":
        mocker.patch("click.edit")
    elif command == "datasets fetch-sample-data":
        mocker.patch("climate_ref.testing.fetch_sample_data")
    elif command == "test-cases ci-gate":
        repo = mocker.patch("climate_ref.cli.test_cases.ci_gate.get_repo_for_path").return_value
        repo.working_dir = str(tmp_path)
        repo.git.diff.return_value = ""
    elif command == "test-cases diff":
        from climate_ref.baseline_report.collect import Report

        mocker.patch("climate_ref.cli.test_cases.diff.get_repo_for_path")
        mocker.patch("climate_ref.baseline_report.collect.collect", return_value=Report("main", "abc", ()))

    invoke_cli_unmigrated([*command.split(), *ARGS.get(command, ())])
    expected = always if policy == "always" else migration
    assert observe_access() == (access, readonly, expected)

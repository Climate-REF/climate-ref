"""Exercise the CLI against the published database access table."""

from pathlib import Path

import pytest
import typer

from climate_ref.cli import CLIContext, available_subcommands
from climate_ref.cli.access import Access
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
    "db sql --read-write": ("SELECT 1",),
    "executions flag-dirty": ("1",),
    "executions inspect": ("1",),
    "executions values": ("1",),
    "providers show": ("--provider", "example"),
    "test-cases diff": ("--html-dir", "report", "--no-fetch"),
    "test-cases mint": ("--provider", "example"),
    "test-cases replay": ("--provider", "example"),
    "test-cases run": ("--provider", "example"),
}


def render_table():
    """Build the checked-in reference from the resolved Typer callbacks."""
    lines = [
        "| Command | Access | Read-only connection | Backup (auto) | Backup (migration) |",
        "| --- | --- | --- | --- | --- |",
    ]
    commands = {}
    for name, spec in available_subcommands().items():
        root = spec.load(name)
        children = getattr(root, "commands", {})
        if children:
            commands.update({f"{name} {child}": cmd for child, cmd in children.items()})
        else:
            commands[name] = root

    modes = {name: getattr(command.callback, "database_access", None) for name, command in commands.items()}
    # SQL explicitly opts into the write policy via a flag, regardless of the statement.
    modes["db sql --read-write"] = Access.READ_WRITE
    for name, mode in sorted(modes.items()):
        if name == "db backup":
            flags = "— | Yes | Yes"
        elif mode is Access.READ_WRITE:
            flags = "No | Yes | No"
        elif mode is Access.READ_ONLY:
            flags = "Yes | No | No"
        elif mode is Access.MAINTENANCE:
            flags = "No | No | No"
        else:
            flags = "— | No | No"
        lines.append(f"| `{name}` | {mode} | {flags} |")
    return "\n".join(lines) + "\n"


def test_every_command_has_one_database_policy():
    expected = TABLE.read_text()
    if "celery" not in available_subcommands():
        expected = "".join(
            line for line in expected.splitlines(keepends=True) if not line.startswith("| `celery ")
        )
    assert render_table() == expected


if __name__ == "__main__":
    if "celery" not in available_subcommands():
        raise SystemExit("Install climate-ref-celery to include all commands")
    TABLE.write_text(render_table())


@pytest.fixture
def observe_access(db, mocker, monkeypatch):
    """Stop at the first managed database open, after the real migration and backup decisions."""
    opened = mocker.spy(Database, "from_config")
    status = mocker.spy(Database, "migration_status")
    get_database = CLIContext.database.fget

    def stop_after_open(ctx):
        get_database(ctx)
        raise typer.Exit()

    monkeypatch.setattr(CLIContext, "database", property(stop_after_open))
    directory = _get_sqlite_path(db.url).parent / "backups"

    def observed():
        backups = list(directory.glob("*.db"))
        assert len(backups) <= 1
        snapshot = "Yes" if backups else "No"
        if not opened.called:
            return (Access.MAINTENANCE if backups else "None", "—", snapshot)
        opened.assert_called_once()
        options = opened.call_args.kwargs
        if options.get("read_only"):
            assert status.called
            assert not options["run_migrations"]
            mode = Access.READ_ONLY
        elif options["run_migrations"]:
            assert status.called
            mode = Access.READ_WRITE
        else:
            mode = Access.MAINTENANCE
        return mode, "Yes" if options.get("read_only") else "No", snapshot

    return observed


@pytest.mark.parametrize("policy", ["auto", "migration"])
@pytest.mark.parametrize("command,access,readonly,auto,migration", ROWS, ids=[row[0] for row in ROWS])
def test_database_access(
    command,
    access,
    readonly,
    auto,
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
    if (
        access == "None"
        and command.startswith(("providers ", "test-cases "))
        and command != "test-cases diff"
    ):
        # Stop before provider setup, downloads, or external tools.
        mocker.patch(
            "climate_ref.provider_registry.ProviderRegistry.build_from_config", side_effect=typer.Exit
        )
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
    expected = auto if policy == "auto" else migration
    assert observe_access() == (access, readonly, expected)

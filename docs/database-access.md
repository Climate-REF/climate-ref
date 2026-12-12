# Database access by command

The table shows what happens when a command starts with an existing, up-to-date SQLite database.
It covers the CLI process, including optional Celery commands, and excludes work done later by workers.

* **Auto** checks the schema and applies pending upgrades. The backup decision happens at open,
  even if the command later finds nothing to change or runs with `--dry-run`.
* **Inspect** checks the schema and asks you to run `ref db migrate` if an upgrade is needed.
  It can initialise an empty database. Inspection uses a writable connection,
  so commands such as `ref providers list` can still register provider metadata.
* **Direct** bypasses automatic migrations. `ref db migrate` backs up before applying a pending upgrade
  under either policy. **`ref db sql` can write without a backup.**
* **Snapshot** copies the SQLite database directly. **None** uses no REF database.

The read-only column records whether REF requests a read-only connection.
The two backup columns show whether REF creates a snapshot under each policy.

--8<-- "packages/climate-ref/tests/unit/cli/database_access.md"

See [SQLite backups](configuration.md#sqlite-backups) to configure the backup policy.

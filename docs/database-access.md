# Database access by command

The table shows what happens when a command starts with an existing, up-to-date SQLite database.
It covers the CLI process, including optional Celery commands, and excludes work done later by workers.

* **Read-only** checks the schema and fails if the database is missing or needs an upgrade.
  It never changes the schema or creates backups.
* **Read-write** applies the [migration policy](configuration.md#schema-migrations) and SQLite backup policy
  on open, even when a command later finds nothing to change.
* **Maintenance** allows database administration on any schema. `ref db migrate` takes a snapshot before
  applying a pending upgrade under either backup policy. `ref db backup` takes a manual snapshot.
* **None** uses no REF database. Provider discovery and test-case commands use the configured providers
  without registering metadata. Run `ref providers setup` to register them.

`ref db sql` defaults to `--read-only`. Supply `--read-write` for writes, including statements that return rows.
The flag selects the mode regardless of the SQL text. PostgreSQL starts read-only transactions using
the configured credentials. Use database permissions for access control.

The read-only column records whether REF requests a read-only connection.
The two backup columns show whether REF creates a snapshot under each policy.

--8<-- "packages/climate-ref/tests/unit/cli/database_access.md"

See [SQLite backups](configuration.md#sqlite-backups) to configure the backup policy.

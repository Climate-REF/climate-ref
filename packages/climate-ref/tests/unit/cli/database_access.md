| Command | Access | Read-only connection | Backup (auto) | Backup (migration) |
| --- | --- | --- | --- | --- |
| `celery list-config` | None | — | No | No |
| `celery start-worker` | None | — | No | No |
| `config edit` | None | — | No | No |
| `config get` | None | — | No | No |
| `config init` | None | — | No | No |
| `config list` | None | — | No | No |
| `config set` | None | — | No | No |
| `config unset` | None | — | No | No |
| `config validate` | None | — | No | No |
| `datasets fetch-data` | Read-write | No | Yes | No |
| `datasets fetch-sample-data` | None | — | No | No |
| `datasets ingest` | Read-write | No | Yes | No |
| `datasets list` | Read-only | Yes | No | No |
| `datasets list-columns` | Read-only | Yes | No | No |
| `datasets retract` | Read-write | No | Yes | No |
| `datasets stats` | Read-only | Yes | No | No |
| `datasets unretract` | Read-write | No | Yes | No |
| `db backup` | Maintenance | — | Yes | Yes |
| `db heads` | Maintenance | No | No | No |
| `db history` | Maintenance | No | No | No |
| `db migrate` | Maintenance | No | No | No |
| `db sql` | Read-only | Yes | No | No |
| `db sql --read-write` | Read-write | No | Yes | No |
| `db status` | Maintenance | No | No | No |
| `db tables` | Maintenance | No | No | No |
| `diagnostics list` | Read-only | Yes | No | No |
| `doctor` | Read-only | Yes | No | No |
| `executions delete-groups` | Read-write | No | Yes | No |
| `executions fail-running` | Read-write | No | Yes | No |
| `executions flag-dirty` | Read-write | No | Yes | No |
| `executions inspect` | Read-only | Yes | No | No |
| `executions list-groups` | Read-only | Yes | No | No |
| `executions reingest` | Read-write | No | Yes | No |
| `executions requeue` | Read-write | No | Yes | No |
| `executions resources` | Read-only | Yes | No | No |
| `executions stats` | Read-only | Yes | No | No |
| `executions values` | Read-only | Yes | No | No |
| `providers check-health` | None | — | No | No |
| `providers create-env` | Read-write | No | Yes | No |
| `providers list` | None | — | No | No |
| `providers setup` | Read-write | No | Yes | No |
| `providers show` | None | — | No | No |
| `solve` | Read-write | No | Yes | No |
| `test-cases ci-gate` | None | — | No | No |
| `test-cases diff` | None | — | No | No |
| `test-cases fetch` | None | — | No | No |
| `test-cases list` | None | — | No | No |
| `test-cases mint` | None | — | No | No |
| `test-cases replay` | None | — | No | No |
| `test-cases run` | None | — | No | No |

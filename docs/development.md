[](){#development-reference}

# Development

Notes for developers. If you want to get involved, please do!
We welcome all kinds of contributions, for example:

- docs fixes/clarifications
- bug reports
- bug fixes
- feature requests
- pull requests
- tutorials

## Development Installation

For development, we rely on [uv](https://docs.astral.sh/uv) for all our
dependency management. To get started, you will need to make sure that uv
is installed
([instructions here](https://docs.astral.sh/uv/getting-started/installation/)).

We use our `Makefile` to provide an easy way to run common developer commands.
You can read the instructions out and run the commands by hand if you wish,
but we generally discourage this because it can be error prone.

The following steps are required to set up a development environment.
This will install the required dependencies and fetch some test data,
as well as set up the configuration for the REF.

```bash
# Create a virtual environment containing the REF and its dependencies.
make virtual-environment

# Configure the REF.
export REF_CONFIGURATION=$PWD/.ref
uv run ref config init
```

`uv` will create a virtual Python environment in the directory `.venv` containing
the REF and its (development) dependencies.
To use the software installed in this environment without starting every command
with `uv run`, activate it by calling `. .venv/bin/activate`.
It can be deactivated with the command `deactivate`.

The local `ref.toml` configuration file will make it easier to play around with settings.
By default, the database will be stored in your home directory,
this can be modified by changing the `db.database_url` setting in the `ref.toml` file.

If there are any issues, the messages from the `Makefile` should guide you
through. If not, please raise an issue in the
[issue tracker](https://github.com/Climate-REF/climate-ref/issues).

### Ingesting the sample data

The REF requires datasets, both reference and model, to be ingested into the database
before it can solve for which executions are required.
The [Ingest tutorial](getting-started/03-ingest.md) covers this in general.

For development, we use a consistent set of decimated sample data.
`make fetch-test-data` downloads it into `tests/test-data/sample-data`:

```bash
make fetch-test-data
uv run ref datasets ingest --source-type cmip6 $PWD/tests/test-data/sample-data/CMIP6/
uv run ref datasets ingest --source-type obs4ref $PWD/tests/test-data/sample-data/obs4REF/
```

This is enough to run a `solve` against.
The full reference archive is only needed for a real assessment,
see [Download Required Datasets](getting-started/02-download-datasets.md).

### Setting up providers and running a `solve`

Providers may need conda environments and reference data before they can run.
Set them up with `uv run ref providers setup`,
described in full under [Setting up diagnostic providers](installation.md#provider-dependencies).

Then run your first solve with `uv run ref solve`,
described in the [Solve tutorial](getting-started/04-solve.md).
Don't worry too much if some executions fail, things are still in active development.

If you want the shortest possible end-to-end loop,
the [Five-minute Quick Start](getting-started/quickstart.md) uses the pure-Python example provider
and needs no conda environments at all.

### Pip editable installation

If you would like to install the REF into an existing (conda) environment
without using `uv`, run the command

```bash
for package in packages/climate-ref*; do
     pip install -e $package;
done
```

### Updating conda-lock files

To update a conda-lock file for a provider, run for example:

```bash
uvx conda-lock -p linux-64 -p osx-64 -p osx-arm64 -f packages/climate-ref-esmvaltool/src/climate_ref_esmvaltool/requirements/environment.yml
mv conda-lock.yml packages/climate-ref-esmvaltool/src/climate_ref_esmvaltool/requirements/conda-lock.yml
```

## Tests and code quality

The test suite can then be run using `make test`.
This will run the test suites for each package and finally the integration test suite.

We make use of [`ruff`](https://docs.astral.sh/ruff/) (code formatting and
linting) and [`mypy`](https://mypy.readthedocs.io/en/stable/) (type checking)
and [`pre-commit`](https://pre-commit.com/) (checks before committing) to
maintain good code quality.

These tools can be run as usual after activating the virtual environment or
using the makefile:

```bash
make pre-commit
make mypy
make test
```

If you require executing a specific diagnostic, you manually invoke `pytest` as follows for `ilamb's`gpp-fluxnet2015` diagnostic:

```bash
pytest --slow -k gpp-fluxnet2015
```

Some diagnostics may require additional filtering to limit the pytest's scope to a directory or test name.
Adding `--collect-only` to this will describe which tests will be executed which is useful as some of these test may take 30s to minutes to run.

When adding a new diagnostic to a provider, you also need to record its regression baseline.
See [Regression baselines](how-to-guides/testing-diagnostics.md#regression-baselines).

### Sample data

We use sample data  from [ref-sample-data](https://github.com/Climate-REF/ref-sample-data)
to provide a consistent set of data for testing.
These data are fetched automatically by the test suite.

As we support more metrics,
we should expand the sample data to include additional datasets to be able to adequately test the REF.
If you wish to use a particular dataset for testing,
please open a pull request to add it to the sample data repository.

The sample data is versioned and periodically we need to update the targeted version in the REF.
Updating the sample data can be done by running the following command:

```bash
# Fetch the latest registry from the sample data repository
make update-sample-data-registry

# Manually edit `SAMPLE_DATA_VERSION` in `packages/climate-ref/src/climate_ref/__init__.py`

# Regenerate any failing regression tests that depend on the sample data catalog
export PYTEST_ADDOPTS="--force-regen"
make test
```

Some other manual tweaks may be required to get the test suite to pass,
but we should try and write tests that don't change when new data becomes available,
or to use [pytest-regressions](https://pytest-regressions.readthedocs.io/en/latest/api.html) to be able to
regenerate the expected output files.

### ESGF parquet catalogs

Pre-generated parquet catalogs in `tests/test-data/esgf-catalog/` contain dataset metadata
from a real ESGF archive without requiring actual data files on disk.
These are used by tests that only need DataFrames for solver logic,
avoiding the need to download sample data.

```
tests/test-data/esgf-catalog/
├── cmip6_catalog.parquet             # ~96k CMIP6 entries
├── cmip7_catalog.parquet             # CMIP7 entries read from ESGF
├── obs4mips_catalog.parquet          # ~176 obs4MIPs entries
└── pmp_climatology_catalog.parquet   # ~25 PMP climatology entries
```

Two test fixtures are available for tests that need data catalogs:

| Fixture             | Source                    | Requires sample data download? |
| ------------------- | ------------------------- | ------------------------------ |
| `data_catalog`      | Scans sample data on disk | Yes                            |
| `esgf_data_catalog` | Reads parquet catalogs    | No                             |

Use `esgf_data_catalog` for tests that only need DataFrames (solver logic, constraint testing, formatting).
Use `data_catalog` for tests that need actual files on disk (integration tests, diagnostic execution).

To regenerate or extend the catalogs from a local ESGF archive:

```bash
python scripts/generate_esgf_catalog.py \
    --cmip6-dir /path/to/CMIP6 \
    --obs4mips-dir /path/to/obs4MIPs \
    --pmp-climatology-dir /path/to/PMP_obs4MIPsClims \
    --output-dir tests/test-data/esgf-catalog/ \
    --strip-prefix /path/to/data/root
```

The CMIP7 catalog is generated from the CMIP7 data published on ESGF instead,
without downloading it: the files are listed by ESGF's search index
and only their headers are read over HTTP.
See the script's docstring for which datasets it selects.

```bash
uv run --with h5netcdf --with h5py --with aiohttp python scripts/generate_cmip7_catalog.py
```

### Solver regression tests

Solver regression tests in `packages/climate-ref/tests/unit/test_solve_regression.py`
run the solver against the full ESGF parquet catalogs for each provider
and compare the output against YAML baselines.
They run in the slow test suite after merges to `main`.
Any change to solver logic, constraints, or data requirements
will produce a diff in these baseline files.

To regenerate baselines after an intentional change:

```bash
uv run pytest packages/climate-ref/tests/unit/test_solve_regression.py --slow --force-regen
```

## Documentation

Our documentation is written in Markdown and built using
[`mkdocs`](https://www.mkdocs.org/).
It can be viewed while editing by running `make docs-serve`.

It is hosted by
[Read the Docs (RtD)](https://www.readthedocs.org/),
a service for which we are very grateful.
The RtD configuration can be found in the `.readthedocs.yaml` file
in the root of this repository.
The docs are automatically deployed at
[climate-ref.readthedocs.io](https://climate-ref.readthedocs.io/en/latest/).

## Workflows

We don't mind whether you use a branching or forking workflow.
However, please only push to your own branches,
pushing to other people's branches is often a recipe for disaster,
is never required in our experience
so is best avoided.

Try and keep your pull requests as small as possible
(focus on one thing if you can).
This makes life much easier for reviewers
which allows contributions to be accepted at a faster rate.

## Language

We use British English for our development.
We do this for consistency with the broader work context of our lead developers.

## Versioning

This package follows the version format
described in [PEP440](https://peps.python.org/pep-0440/)
and [Semantic Versioning](https://semver.org/)
to describe how the version should change
depending on the updates to the code base.

Our changelog entries and compiled [changelog](./changelog.md)
allow us to identify where key changes were made.

## Changelog

We use [towncrier](https://towncrier.readthedocs.io/en/stable/)
to manage our changelog which involves writing a news fragment
for each Merge Request that will be added to the [changelog](./changelog.md) on the next release.
See the [changelog](https://github.com/Climate-REF/climate-ref/tree/main/changelog) directory
for more information about the format of the changelog entries.

## Dependency management

We manage our dependencies using [uv](https://docs.astral.sh/uv/).
This allows the ability to author multiple packages in a single repository,
and provides a consistent way to manage dependencies across all of our packages.
This mono-repo approach might change once the packages become more mature,
but since we are in the early stages of development,
there will be a lot of refactoring of the interfaces to find the best approach.

We follow [SPEC-0000](https://scientific-python.org/specs/spec-0000/)
which defines a 2-year support window for key scientific-computing libraries
and 3-year window for Python versions.
The aim of this specification is to reduce the maintenance burden of older packages and Python versions.

Our test suite does not currently test the oldest versions of these dependencies
([#205](https://github.com/Climate-REF/climate-ref/issues/205)).
Please raise an issue if you find that the REF doesn't comply with SPEC-0000.

## Database management

The REF uses a local Sqlite database to store state information.
We use [alembic](https://alembic.sqlalchemy.org/en/latest/) to manage our database migrations
as the schema of this database changes.

When making changes to the database models (`climate_ref.models`),
a migration must also be added (see below).

The migration definitions (and the alembic configuration file)
are included in the `climate_ref` package (`packages/climate-ref/src/climate_ref/migrations`)
to enable users to apply these migrations transparently.
By default, read-write commands apply pending migrations automatically.
Read-only commands such as `ref datasets list` require a current schema, as do read-write commands
when `db.migration_policy` is `"explicit"`.
If an existing database needs an upgrade, run `ref db status` to check it and `ref db migrate` to apply the changes.
This includes new controlled vocabulary dimensions even if the Alembic revision has not changed.

By default, write commands back up local SQLite databases even when the schema is up to date.
Set [`db.backup_policy`](configuration.md#sqlite-backups) to `"migration"` to back up only before schema changes.
To take a snapshot at another time, run `ref db backup`.
The `db.max_backups` setting controls how many snapshots REF keeps for each database.

Declare database access below `@app.command()` with `@database.read_only`,
`@database.read_write` or `@database.maintenance` from `climate_ref.cli.access` (imported as `database`).
Omit the decorator for commands that never access the database.
Regenerate the checked-in table with
`uv run python packages/climate-ref/tests/unit/cli/test_database_access.py` from the repository root.
This table appears in [Database access by command](database-access.md).
`test_database_access.py` checks it against the registered commands and exercises each command under both policies.
Add any required arguments or stubs for external services in that test.

/// admonition | Note

We support both PostgreSQL and SQLite as target databases.
This leads to some subtle differences in the migrations to provide support for both database dialects.

The most notable difference occurs when modifying an existing table,
which isn't a concept that SQLite supports.
The alembic docs on [batch mode](https://alembic.sqlalchemy.org/en/latest/batch.html) is useful reading if you encounter any errors.

It may be useful to add postgres/sqlite specific blocks to the autogenerated revisions.
```python
if batch_op.get_context().dialect.name == "postgresql":
    # Postgresql specific code
    ...
```

A PostgreSQL-specific test is part of the integration test suite.
This test checks that any migrations work on the three newest major versions of PostgreSQL.
When a new major version is released,
update `POSTGRES_VERSIONS` in `tests/integration/test_postgres.py`,
the image and volume name in `docker-compose.yaml`,
and the versions in the [installation](installation.md)
and [Docker](how-to-guides/docker_deployment.md#upgrading-postgresql) guides.

///

### Adding a database migration

If you have made changes to the database models,
you will need to create a new migration to apply these changes.
Alembic can autogenerate these migrations for you,
but they will need to be reviewed to ensure they are correct.

```
uv run alembic -c packages/climate-ref/src/climate_ref/alembic.ini \
   revision --autogenerate --message "your_migration_message"
```

[](){#releasing-reference}

## Releasing

Releasing is semi-automated via a CI job.
The CI job requires the type of version bump
that will be performed to be manually specified.
The supported bump types are:

- `major`
- `minor`
- `patch`

We don't yet support pre-release versions,
but this is something that we will consider in the future.

### Standard process

The steps required are the following:

1. Bump the version: manually trigger the "bump" workflow from the main branch
   (see here: [bump workflow](https://github.com/Climate-REF/climate-ref/actions/workflows/bump.yaml)).
   A valid "bump_rule" will need to be specified.
   By default the workflow waits until CI, the integration tests and packaging have passed
   on the current HEAD of main, so it can be triggered straight after the last merge.
   The bump starts the integration suite if this commit has no scheduled or manual run.
   If the latest integration run failed or was cancelled, rerun it before retrying the bump.
   If another commit is pushed to main while it waits, the bump is aborted and must be triggered again.
   Tick "skip_ci_gate" to bump immediately without waiting.
   The bump then triggers a draft release.

1. Edit the draft release which has been created
   (see here: [project releases](https://github.com/Climate-REF/climate-ref/releases)).
   The release notes come from the changelog, led by its `highlights` fragment.
   Once you are happy with the release, hit 'Publish release'.
   This triggers the [deploy workflow](https://github.com/Climate-REF/climate-ref/actions/workflows/deploy.yaml).
   This workflow deploys the built wheels and source distributions from the release to PyPI.

1. That's it, release done, make noise on social media of choice, do whatever
   else

1. Enjoy the newly available version

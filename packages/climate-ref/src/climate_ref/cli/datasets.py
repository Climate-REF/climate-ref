"""
View and ingest input datasets

The metadata from these datasets are stored in the database so that they can be used to determine
which executions are required for a given diagnostic without having to re-parse the datasets.

"""

import datetime
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger

from climate_ref.cli import access as database
from climate_ref.cli._utils import (
    LockFileOption,
    LockOption,
    OutputFormat,
    database_lock,
    parse_facet_filters,
    pretty_print_df,
    render_dataframe,
)
from climate_ref.datasets import get_dataset_adapter, skip_ingested
from climate_ref.datasets.base import SkipFunction
from climate_ref.models import Dataset
from climate_ref.results import DatasetFilter, Reader
from climate_ref.results.datasets import DatasetCollection
from climate_ref_core.dataset_registry import dataset_registry_manager, fetch_all_files
from climate_ref_core.source_types import SourceDatasetType

app = typer.Typer(help=__doc__)


_BASE_ONLY_COLUMNS = ["id", "slug", "dataset_type", "finalised", "created_at", "updated_at"]
_FILE_COLUMNS = ["path", "start_time", "end_time"]


def _collection_to_dataframe(collection: DatasetCollection, *, include_files: bool) -> pd.DataFrame:
    """
    Build the ``datasets list`` DataFrame from a dataset collection.

    Without ``include_files`` this is ``collection.to_pandas()``, one row per dataset.
    With ``include_files`` each dataset row is exploded to one row per file,
    with the file columns (``path``, ``start_time``, ``end_time``) added.
    Either way the base columns (``id``, ``slug``, ``retracted_at`` and so on) are present, even when empty.
    """
    datasets = collection.to_pandas()
    if not include_files:
        return datasets

    records = [
        {**row, "path": f.path, "start_time": f.start_time, "end_time": f.end_time}
        for row, ds in zip(datasets.to_dict("records"), collection)
        for f in ds.files
    ]
    return pd.DataFrame.from_records(
        records, columns=None if records else [*datasets.columns, *_FILE_COLUMNS]
    )


@app.command(name="list")
@database.read_only
def list_(  # noqa: PLR0913
    ctx: typer.Context,
    source_type: Annotated[
        SourceDatasetType, typer.Option(help="Type of source dataset")
    ] = SourceDatasetType.CMIP6.value,  # type: ignore
    column: Annotated[list[str] | None, typer.Option()] = None,
    include_files: bool = typer.Option(False, help="Include files in the output"),
    include_retracted: bool = typer.Option(
        False,
        help=(
            "Include retracted datasets in the output. Off by default, so the listing "
            "matches solve-time eligibility, and a retracted dataset is never shown masking "
            "the live version that replaced it. Passing this flag also disables latest-only "
            "deduplication, so every version of every dataset is listed. Keeping the "
            "deduplication on would let a retracted newer version outrank and hide a live "
            "older one."
        ),
    ),
    limit: int = typer.Option(
        100,
        min=0,
        help=(
            "Limit the number of datasets (or files when using --include-files) to display to this number."
        ),
    ),
    dataset_filter: Annotated[
        list[str] | None,
        typer.Option(
            help="Filter datasets by facet values using key=value syntax. "
            "For example, --dataset-filter source_id=ACCESS-CM2 --dataset-filter variable_id=tas. "
            "Multiple values for the same facet are ORed (include any match), "
            "different facets are ANDed (must match all). "
            "Multiple values can be provided"
        ),
    ] = None,
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: 'table' (default) or machine-readable 'json'."),
    ] = OutputFormat.table,
) -> None:
    """
    List the datasets that have been ingested

    The data catalog is sorted by slug.

    By default only the latest, non-retracted version of each dataset is listed, matching what
    the solver would select. Pass ``--include-retracted`` to also see retracted datasets (see
    the ``retracted_at`` column). This also disables latest-only deduplication so every version is
    listed, since otherwise a retracted newer version could outrank and hide a live older one.
    """
    console = ctx.obj.console
    reader = Reader(ctx.obj.database)

    parsed_filters: dict[str, list[str]] = {}
    if dataset_filter:
        try:
            parsed_filters = parse_facet_filters(dataset_filter)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="--dataset-filter")

    try:
        # ``--include-files`` bounds *files* (not datasets),
        # so the SQL row limit is only pushed down in the dataset-per-row case.
        # Files are limited in Python after exploding, below.
        collection = reader.datasets.list(
            DatasetFilter(
                source_type=source_type,
                facets=parsed_filters or None,
                include_retracted=include_retracted,
                latest_only=not include_retracted,
            ),
            limit=None if include_files else limit,
            include_files=include_files,
        )
    except ValueError as e:
        # Unknown facet on the target entity: mirror the previous exit-1 behaviour.
        logger.error(str(e))
        raise typer.Exit(code=1)

    full = _collection_to_dataframe(collection, include_files=include_files)
    n_files = len(full)
    if include_files:
        full = full.head(limit)

    if column:
        missing = set(column) - set(full.columns)
        if missing:

            def format_(columns: Iterable[str]) -> str:
                return ", ".join(f"'{c}'" for c in sorted(columns))

            logger.error(
                f"Column{'s' if len(missing) > 1 else ''} "
                f"{format_(missing)} not found in data catalog. "
                f"Choose from: {format_(full.columns)}"
            )
            raise typer.Exit(code=1)
        data_catalog = full[column].sort_values(by=column)
    else:
        data_catalog = full.drop(columns=_BASE_ONLY_COLUMNS)

    render_dataframe(data_catalog, console=console, output_format=output_format)

    if include_files and n_files > limit:
        logger.warning(f"Displaying {limit} of {n_files} files. Use the `--limit` option to display more.")
    elif not include_files and (collection.total_count or 0) > limit:
        logger.warning(
            f"Displaying {limit} of {collection.total_count} filtered results. "
            f"Use the `--limit` option to display more."
        )


@app.command()
@database.read_only
def list_columns(
    ctx: typer.Context,
    source_type: Annotated[
        SourceDatasetType, typer.Option(help="Type of source dataset")
    ] = SourceDatasetType.CMIP6.value,  # type: ignore
    include_files: bool = typer.Option(False, help="Include files in the output"),
) -> None:
    """
    List the available columns in the data catalog for the given source type.
    """
    database = ctx.obj.database

    adapter = get_dataset_adapter(source_type.value)
    data_catalog = adapter.load_catalog(database, include_files=include_files)

    for column in sorted(data_catalog.columns.to_list()):
        print(column)


@app.command()
@database.read_write
def retract(ctx: typer.Context, slug: str) -> None:
    """
    Retract a dataset so it is excluded from future solve-time selection.

    The dataset's row and files are left intact for provenance and historical execution
    inspection. Only its eligibility to satisfy a diagnostic's data requirements changes.
    There is no hard-delete path (a dataset that has ever run cannot be removed without either
    violating a foreign key or destroying execution provenance), so this is the only way to stop
    a superseded dataset (e.g. an old obs4MIPs row re-ingested under obs4REF) from continuing to
    match diagnostics.

    Retracting an already-retracted dataset is a no-op.
    """
    console = ctx.obj.console
    db = ctx.obj.database

    with db.session.begin():
        dataset = db.session.query(Dataset).filter_by(slug=slug).one_or_none()
        if dataset is None:
            logger.error(f"No dataset found with slug {slug!r}")
            raise typer.Exit(code=1)

        if dataset.retracted_at is not None:
            console.print(f"Dataset {slug!r} is already retracted (since {dataset.retracted_at}). No change.")
            return

        dataset.retracted_at = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)

    console.print(f"Retracted dataset {slug!r}.")


@app.command()
@database.read_write
def unretract(ctx: typer.Context, slug: str) -> None:
    """
    Restore a retracted dataset to solve-eligibility.

    The inverse of ``retract``. Unretracting a dataset that is not currently retracted is a no-op.
    """
    console = ctx.obj.console
    db = ctx.obj.database

    with db.session.begin():
        dataset = db.session.query(Dataset).filter_by(slug=slug).one_or_none()
        if dataset is None:
            logger.error(f"No dataset found with slug {slug!r}")
            raise typer.Exit(code=1)

        if dataset.retracted_at is None:
            console.print(f"Dataset {slug!r} is not retracted. No change.")
            return

        dataset.retracted_at = None

    console.print(f"Unretracted dataset {slug!r}.")


def _log_nothing_to_ingest(directory: Path, skip_existing: bool) -> None:
    if skip_existing:
        logger.info(f"No new valid datasets found in {directory}")
    else:
        logger.warning(f"No valid datasets found in {directory}")


@app.command()
@database.read_write
def ingest(  # noqa
    ctx: typer.Context,
    file_or_directory: list[Path],
    source_type: Annotated[SourceDatasetType, typer.Option(help="Type of source dataset")],
    solve: Annotated[bool, typer.Option(help="Solve for new diagnostic executions after ingestion")] = False,
    dry_run: Annotated[bool, typer.Option(help="Do not ingest datasets into the database")] = False,
    n_jobs: Annotated[
        int | None,
        typer.Option(help="Number of jobs to run in parallel. Defaults to the `n_jobs` configuration value"),
    ] = None,
    skip_invalid: Annotated[
        bool, typer.Option(help="Ignore (but log) any datasets that don't pass validation")
    ] = True,
    chunk_size: Annotated[
        int | None,
        typer.Option(
            help=(
                "Stream the catalog in chunks of this many files instead of loading the whole "
                "directory at once. Bounds peak memory for large archives. Only supported by "
                "adapters that implement iter_local_datasets (all built-in adapters)."
            )
        ),
    ] = None,
    check_health: Annotated[
        bool,
        typer.Option(help="Health check providers before solving, as `ref solve --check-health` does"),
    ] = True,
    skip_existing: Annotated[
        bool,
        typer.Option(
            help=(
                "Skip files that are already in the database without parsing them. "
                "Assumes files are immutable, so run a full ingest periodically to pick up changes."
            )
        ),
    ] = False,
    lock: LockOption = False,
    lock_file: LockFileOption = None,
) -> None:
    """
    Ingest a directory of datasets into the database

    Each dataset will be loaded and validated using the specified dataset adapter.
    This will extract metadata from the datasets and store it in the database.

    A table of the datasets will be printed to the console at the end of the operation.
    """
    from climate_ref.datasets import IngestionStats, ingest_datasets, log_deferred_finalisation

    ctx.with_resource(database_lock(ctx, lock, lock_file))

    config = ctx.obj.config
    db = ctx.obj.database
    console = ctx.obj.console

    # Create a data catalog from the specified file or directory
    adapter = get_dataset_adapter(source_type.value, n_jobs=n_jobs if n_jobs is not None else config.n_jobs)

    failed_dirs: list[Path] = []

    if chunk_size is not None and chunk_size < 1:
        raise typer.BadParameter(f"chunk_size must be >= 1, got {chunk_size}", param_hint="--chunk-size")

    streaming = chunk_size is not None and hasattr(adapter, "iter_local_datasets")
    if chunk_size is not None and not streaming:
        logger.warning(
            f"Adapter for {source_type.value} does not support streaming ingest; "
            "falling back to whole-catalog mode."
        )

    # Only pass `skip` when asked, so adapters without the parameter keep working.
    skip_kwargs: dict[str, SkipFunction] = {"skip": skip_ingested(db, source_type)} if skip_existing else {}

    for _dir in file_or_directory:
        _dir = Path(_dir).expanduser()
        logger.info(f"Ingesting {_dir}")

        if not _dir.exists():
            logger.error(f"File or directory {_dir} does not exist")
            failed_dirs.append(_dir)
            continue

        # TODO: This assumes that all datasets are nc files.
        # This is true for CMIP6 and obs4MIPs but may not be true for other dataset types in the future.
        if next(_dir.rglob("*.nc"), None) is None:
            logger.error(f"No .nc files found in {_dir}")
            failed_dirs.append(_dir)
            continue

        if streaming:
            stats = IngestionStats()
            preview_printed = False
            total_files = 0
            total_datasets = 0
            try:
                for raw_chunk in adapter.iter_local_datasets(  # type: ignore[attr-defined]
                    _dir, chunk_size=chunk_size, **skip_kwargs
                ):
                    validated_chunk = adapter.validate_data_catalog(raw_chunk, skip_invalid=skip_invalid)
                    if validated_chunk.empty:
                        continue
                    if not preview_printed:
                        pretty_print_df(adapter.pretty_subset(validated_chunk), console=console)
                        preview_printed = True
                    total_files += len(validated_chunk)
                    total_datasets += validated_chunk[adapter.slug_column].nunique()

                    if dry_run:
                        for instance_id in validated_chunk[adapter.slug_column].unique():
                            with db.session.begin():
                                dataset = (
                                    db.session.query(Dataset)
                                    .filter_by(slug=instance_id, dataset_type=source_type)
                                    .first()
                                )
                                if not dataset:
                                    logger.info(f"Would save dataset {instance_id} to the database")
                    else:
                        stats += ingest_datasets(adapter, None, db, data_catalog=validated_chunk)
                    del raw_chunk, validated_chunk
            except Exception as e:
                logger.exception(f"Error ingesting datasets from {_dir}: {e}")
                failed_dirs.append(_dir)
                continue

            if total_files == 0:
                _log_nothing_to_ingest(_dir, skip_existing)
                continue

            logger.info(
                f"Streamed {total_files} files across approximately {total_datasets} datasets from {_dir}"
            )
            if not dry_run:
                stats.log_summary()
            continue

        try:
            data_catalog = adapter.find_local_datasets(_dir, **skip_kwargs)
            if data_catalog.empty:
                _log_nothing_to_ingest(_dir, skip_existing)
                continue
            data_catalog = adapter.validate_data_catalog(data_catalog, skip_invalid=skip_invalid)
        except Exception as e:
            logger.exception(f"Error ingesting datasets from {_dir}: {e}")
            failed_dirs.append(_dir)
            continue

        if data_catalog.empty:
            _log_nothing_to_ingest(_dir, skip_existing)
            continue

        logger.info(
            f"Found {len(data_catalog)} files for {len(data_catalog[adapter.slug_column].unique())} datasets"
        )
        pretty_print_df(adapter.pretty_subset(data_catalog), console=console)

        if dry_run:
            # In dry_run mode, just report what would be saved
            for instance_id in data_catalog[adapter.slug_column].unique():
                with db.session.begin():
                    dataset = (
                        db.session.query(Dataset)
                        .filter_by(slug=instance_id, dataset_type=source_type)
                        .first()
                    )
                    if not dataset:
                        logger.info(f"Would save dataset {instance_id} to the database")
        else:
            # Use shared ingestion logic with pre-validated catalog
            stats = ingest_datasets(adapter, None, db, data_catalog=data_catalog, skip_invalid=skip_invalid)
            stats.log_summary()

    if not dry_run:
        log_deferred_finalisation(db, source_type)

    solve_ok = True
    if solve:
        from climate_ref.solver import solve_required_executions

        solve_ok = solve_required_executions(
            config=config,
            db=db,
            dry_run=dry_run,
            check_health=check_health,
        ).ok

    if not dry_run:
        db.optimize()

    if failed_dirs:
        logger.error(
            f"Ingestion failed for {len(failed_dirs)} of {len(file_or_directory)} input(s): "
            f"{', '.join(str(p) for p in failed_dirs)}"
        )
        raise typer.Exit(code=1)
    if not solve_ok:
        raise typer.Exit(code=1)


_ALLOWED_GROUP_BY = ("source_id", "variable_id")


@app.command()
@database.read_only
def stats(
    ctx: typer.Context,
    source_type: Annotated[SourceDatasetType | None, typer.Option(help="Filter by dataset type")] = None,
    group_by: Annotated[
        str | None,
        typer.Option(
            help=f"Group results by a dataset facet. Allowed values: {', '.join(_ALLOWED_GROUP_BY)}. "
            "Requires --source-type to be specified."
        ),
    ] = None,
) -> None:
    """
    Show summary statistics for datasets.

    Displays counts of datasets grouped by dataset type, with finalisation status breakdown
    and file counts. Optionally expand by a facet using --group-by (e.g., --group-by source_id).
    """
    import pandas as pd
    from sqlalchemy import case, func

    from climate_ref.models.dataset import DatasetFile

    session = ctx.obj.database.session
    console = ctx.obj.console

    if group_by and source_type is None:
        logger.error("--group-by requires --source-type to be specified.")
        raise typer.Exit(code=1)

    if group_by is not None and group_by not in _ALLOWED_GROUP_BY:
        logger.error(f"Invalid --group-by value '{group_by}'. Allowed values: {', '.join(_ALLOWED_GROUP_BY)}")
        raise typer.Exit(code=1)

    # When source_type is given, query from the subclass to access its columns
    base: type[Dataset] = Dataset
    group_col = None
    if source_type is not None:
        base = get_dataset_adapter(source_type.value).dataset_cls
        if group_by is not None:
            group_col = getattr(base, group_by)

    group_columns = [base.dataset_type]
    if group_col is not None:
        group_columns.append(group_col)

    query = (
        session.query(
            base.dataset_type.label("dataset_type"),
            *([group_col.label(group_by)] if group_col is not None else []),
            func.count(func.distinct(base.id)).label("datasets"),
            func.count(DatasetFile.id).label("files"),
            func.count(func.distinct(case((base.finalised.is_(True), base.id)))).label("finalised"),
            func.count(func.distinct(case((base.finalised.is_(False), base.id)))).label("unfinalised"),
        )
        .outerjoin(DatasetFile, base.id == DatasetFile.dataset_id)
        .group_by(*group_columns)
    )

    if source_type is not None:
        query = query.filter(base.dataset_type == source_type)

    results = query.all()

    if not results:
        console.print("No datasets found.")
        return

    rows: list[dict[str, object]] = []
    for row in results:
        entry: dict[str, object] = {"dataset_type": row.dataset_type.value}
        if group_by is not None and group_col is not None:
            entry[group_by] = getattr(row, group_by)
        entry["datasets"] = row.datasets
        entry["files"] = row.files
        entry["finalised"] = row.finalised
        entry["unfinalised"] = row.unfinalised
        rows.append(entry)

    results_df = pd.DataFrame(rows)
    pretty_print_df(results_df, console=console)


@app.command(name="fetch-sample-data")
def _fetch_sample_data(
    force_cleanup: Annotated[bool, typer.Option(help="If True, remove any existing files")] = False,
    symlink: Annotated[
        bool, typer.Option(help="If True, symlink files into the output directory, otherwise perform a copy")
    ] = False,
) -> None:
    """
    Fetch the sample data for the given version.

    These data will be written into the test data directory.
    This operation may fail if the test data directory does not exist,
    as is the case for non-source-based installations.
    """
    from climate_ref.testing import fetch_sample_data

    # TODO: Remove
    fetch_sample_data(force_cleanup=force_cleanup, symlink=symlink)


@app.command(name="fetch-data")
@database.read_write
def fetch_data(  # noqa: PLR0913
    ctx: typer.Context,
    registry: Annotated[
        str,
        typer.Option(help="Name of the data registry to use"),
    ],
    output_directory: Annotated[
        Path | None,
        typer.Option(help="Output directory where files will be saved"),
    ] = None,
    force_cleanup: Annotated[
        bool,
        typer.Option(help="If True, remove any existing files"),
    ] = False,
    symlink: Annotated[
        bool,
        typer.Option(help="If True, symlink files into the output directory, otherwise perform a copy"),
    ] = False,
    verify: Annotated[
        bool,
        typer.Option(help="Verify the checksums of the fetched files"),
    ] = True,
) -> None:
    """
    Fetch REF-specific datasets

    These datasets have been verified to have open licenses
    and are in the process of being added to Obs4MIPs.
    """
    from climate_ref.provider_registry import ProviderRegistry

    config = ctx.obj.config
    db = ctx.obj.database

    # Setup the provider registry to register any dataset registries in the configured providers
    ProviderRegistry.build_from_config(config, db)

    if output_directory and force_cleanup and output_directory.exists():
        logger.warning(f"Removing existing directory {output_directory}")
        shutil.rmtree(output_directory)

    try:
        _registry = dataset_registry_manager[registry]
    except KeyError:
        logger.error(f"Registry {registry} not found")
        logger.error(f"Available registries: {', '.join(dataset_registry_manager.keys())}")
        raise typer.Exit(code=1)

    fetch_all_files(
        _registry,
        registry,
        output_directory,
        symlink=symlink,
        verify=verify,
    )

"""
Solver to determine which diagnostics need to be calculated

This module provides a solver to determine which diagnostics need to be calculated.
"""

import datetime
import pathlib
import typing
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import attrs
import pandas as pd
from attrs import define, frozen
from loguru import logger
from sqlalchemy import func

from climate_ref.config import Config, refresh_ignore_datasets_file
from climate_ref.data_catalog import DataCatalog, filter_frame
from climate_ref.database import Database
from climate_ref.datasets import (
    CMIP6DatasetAdapter,
    CMIP7DatasetAdapter,
    ESMValToolReferenceDatasetAdapter,
    Obs4MIPsDatasetAdapter,
    Obs4REFDatasetAdapter,
    PMPClimatologyDatasetAdapter,
)
from climate_ref.executor.fragment import PLACEHOLDER_FRAGMENT, assign_execution_fragment
from climate_ref.executor.result_handling import mark_execution_failed
from climate_ref.models import Diagnostic as DiagnosticModel
from climate_ref.models import ExecutionGroup
from climate_ref.models import Provider as ProviderModel
from climate_ref.models.diagnostic import recompute_promoted_version
from climate_ref.models.execution import Execution, ExecutionFailureReason
from climate_ref.provider_registry import ProviderRegistry
from climate_ref_core.datasets import (
    ExecutionDatasetCollection,
    Selector,
    SourceDatasetType,
)
from climate_ref_core.diagnostics import Diagnostic, ExecutionDefinition
from climate_ref_core.exceptions import InvalidDiagnosticException, InvalidExecutorException
from climate_ref_core.executor import Executor, import_executor_cls
from climate_ref_core.logging import EXECUTION_LOG_FILENAME
from climate_ref_core.output_files import copy_output_file
from climate_ref_core.providers import DiagnosticProvider
from climate_ref_core.solver import Match, NoGroups, Rejection, discover

# Deprecated re-export for providers using the original dataset-selection guide.
from climate_ref_core.solver import (
    extract_covered_datasets as extract_covered_datasets,  # noqa: PLC0414
)


@frozen
class DiagnosticExecution:
    """
    Class to hold information about the execution of a diagnostic

    This is a temporary class used by the solver to hold information about an execution that might
    be required.
    """

    provider: DiagnosticProvider
    diagnostic: Diagnostic
    datasets: ExecutionDatasetCollection

    def execution_slug(self) -> str:
        """
        Get a slug for the execution
        """
        return f"{self.diagnostic.full_slug()}/{self.dataset_key}"

    @property
    def dataset_key(self) -> str:
        """
        Key used to uniquely identify the execution group

        This key is unique to an execution group and uses unique set of metadata (selectors)
         that defines the group.
        This key is combines the selectors from each source dataset type into a single key
        and should be stable if new datasets are added or removed.
        """
        key_values = []

        for source_type in SourceDatasetType.ordered():
            # Ensure the selector is sorted using the dimension names
            # This will ensure a stable key even if the groupby order changes
            if source_type not in self.datasets:
                continue

            selector = self.datasets[source_type].selector
            selector_sorted = sorted(selector, key=lambda item: item[0])

            source_key = f"{source_type.value}_" + "_".join(value for _, value in selector_sorted)
            key_values.append(source_key)

        return "__".join(key_values)

    @property
    def selectors(self) -> dict[str, Selector]:
        """
        Collection of selectors used to identify the datasets

        These are the key, value pairs that were selected during the initial group-by,
        for each data requirement.
        """
        return self.datasets.selectors

    def build_execution_definition(self, output_root: pathlib.Path) -> ExecutionDefinition:
        """
        Build the execution definition for the current diagnostic execution.

        The returned definition uses a placeholder fragment for the output directory.
        ``solve_required_executions`` rewrites ``output_directory`` via
        :func:`attrs.evolve` once the new ``Execution.id`` is known.
        """
        # Ensure that the output root is always an absolute path
        output_root = output_root.resolve()

        fragment = pathlib.Path() / self.provider.slug / self.diagnostic.slug / PLACEHOLDER_FRAGMENT

        return ExecutionDefinition(
            diagnostic=self.diagnostic,
            root_directory=output_root,
            output_directory=output_root / fragment,
            key=self.dataset_key,
            datasets=self.datasets,
        )


def solve_executions(
    data_catalog: Mapping[SourceDatasetType, pd.DataFrame | DataCatalog],
    diagnostic: Diagnostic,
    provider: DiagnosticProvider,
) -> typing.Generator[DiagnosticExecution, None, None]:
    """Turn discovered matches into potential executions, retaining REF's legacy OR skip signal."""
    matched = False
    for outcome in discover(data_catalog, diagnostic):
        if isinstance(outcome, Match):
            matched = True
            yield DiagnosticExecution(provider=provider, diagnostic=diagnostic, datasets=outcome.datasets)
        elif isinstance(outcome, NoGroups):
            logger.debug(
                "No datasets found in the data catalog for {} ({})", outcome.source.value, outcome.code
            )
        elif isinstance(outcome, Rejection):
            logger.debug("{} rejected rows in {}: {}", outcome.constraint, outcome.selector, outcome.reason)
    if not matched and isinstance(diagnostic.data_requirements[0], Sequence):
        available = ", ".join(str(s) for s in data_catalog)
        raise InvalidDiagnosticException(
            diagnostic,
            f"No data catalog matches any of the diagnostic's data requirements. "
            f"Available source types: {available}",
        )


@define
class SolveFilterOptions:
    """
    Options to filter the diagnostics that are solved
    """

    diagnostic: list[str] | None = None
    """
    Check if the diagnostic slug contains any of the provided values
    """
    provider: list[str] | None = None
    """
    Check if the provider slug contains any of the provided values
    """
    dataset: dict[str, list[str]] | None = None
    """
    Filter datasets by facet values before solving.

    Keys are facet names (e.g. ``source_id``, ``variable_id``) and values are
    lists of allowed values.  Different facets are ANDed together; multiple
    values for the same facet are ORed.
    """
    exclude_provider: list[str] | None = None
    """
    Exclude providers by exact, case-insensitive slug.
    """
    exclude_diagnostic: list[str] | None = None
    """
    Exclude diagnostics by slug or ``provider/diagnostic`` pair.

    Matching is exact and case-insensitive, unlike the fuzzy include filters.
    This uses the same token format as the ``REF_TEST_CASES_SKIP``
    environment variable.
    """


def apply_dataset_filters(
    data_catalog: Mapping[SourceDatasetType, DataCatalog | pd.DataFrame],
    dataset_filters: dict[str, list[str]],
) -> dict[SourceDatasetType, DataCatalog | pd.DataFrame]:
    """
    Filter data catalogs by facet values

    Each facet filter is applied independently to each data catalog.
    Different facets are ANDed together; multiple values for the same facet are ORed.
    Facets that do not exist as columns in a given catalog are skipped for that catalog.

    When a DataCatalog is provided, the returned value preserves the DataCatalog
    wrapper (with adapter and database references) so that downstream finalisation
    still works.

    Parameters
    ----------
    data_catalog
        Data catalogs keyed by source dataset type
    dataset_filters
        Mapping of facet names to lists of allowed values

    Returns
    -------
    :
        Filtered data catalogs
    """
    filtered: dict[SourceDatasetType, DataCatalog | pd.DataFrame] = {}
    for source_type, catalog in data_catalog.items():
        if isinstance(catalog, DataCatalog):
            filtered[source_type] = catalog.filtered(dataset_filters)
        else:
            filtered[source_type] = filter_frame(catalog, dataset_filters.items())
    return filtered


def matches_filter(diagnostic: Diagnostic, filters: SolveFilterOptions | None) -> bool:
    """
    Check if a diagnostic matches the provided filters

    Each filter is optional and a diagnostic will match if it satisfies all the provided filters.
    i.e. the filters are ANDed together.

    Parameters
    ----------
    diagnostic
        Diagnostic to check against the filters
    filters
        Collection of filters to apply to the diagnostic

        If no filters are provided, the diagnostic is considered to match

    Returns
    -------
        True if the diagnostic matches the filters, False otherwise
    """
    if filters is None:
        return True

    diagnostic_slug = diagnostic.slug
    provider_slug = diagnostic.provider.slug

    if filters.provider and not any([f.lower() in provider_slug for f in filters.provider]):
        return False

    if filters.exclude_provider and provider_slug.lower() in {f.lower() for f in filters.exclude_provider}:
        return False

    if filters.diagnostic and not any([f.lower() in diagnostic_slug for f in filters.diagnostic]):
        return False

    if filters.exclude_diagnostic:
        excluded = {f.lower() for f in filters.exclude_diagnostic}
        if {diagnostic_slug.lower(), f"{provider_slug}/{diagnostic_slug}".lower()} & excluded:
            return False

    return True


@define
class ExecutionSolver:
    """
    A solver to determine which executions need to be calculated.
    """

    provider_registry: ProviderRegistry
    data_catalog: dict[SourceDatasetType, DataCatalog]

    @staticmethod
    def build_from_db(config: Config, db: Database) -> "ExecutionSolver":
        """
        Initialise the solver using information from the database

        Parameters
        ----------
        db
            Database instance

        Returns
        -------
        :
            A new ExecutionSolver instance
        """
        refresh_ignore_datasets_file(config)

        return ExecutionSolver(
            provider_registry=ProviderRegistry.build_from_config(config, db),
            data_catalog={
                SourceDatasetType.CMIP6: DataCatalog(
                    database=db, adapter=CMIP6DatasetAdapter(n_jobs=config.n_jobs, config=config)
                ),
                SourceDatasetType.CMIP7: DataCatalog(
                    database=db, adapter=CMIP7DatasetAdapter(n_jobs=config.n_jobs, config=config)
                ),
                SourceDatasetType.obs4MIPs: DataCatalog(
                    database=db, adapter=Obs4MIPsDatasetAdapter(n_jobs=config.n_jobs)
                ),
                SourceDatasetType.PMPClimatology: DataCatalog(
                    database=db, adapter=PMPClimatologyDatasetAdapter(n_jobs=config.n_jobs)
                ),
                SourceDatasetType.obs4REF: DataCatalog(
                    database=db, adapter=Obs4REFDatasetAdapter(n_jobs=config.n_jobs)
                ),
                SourceDatasetType.ESMValToolReference: DataCatalog(
                    database=db, adapter=ESMValToolReferenceDatasetAdapter(n_jobs=config.n_jobs)
                ),
            },
        )

    def solve(
        self,
        filters: SolveFilterOptions | None = None,
        *,
        on_error: Callable[[str], None] | None = None,
    ) -> typing.Generator[DiagnosticExecution, None, None]:
        """
        Solve which executions need to be calculated for a dataset

        The solving scheme is iterative,
        for each iteration we find all diagnostics that can be solved and calculate them.
        After each iteration we check if there are any more diagnostics to solve.

        When supplied, ``on_error`` receives the full slug of each diagnostic that failed
        unexpectedly. A diagnostic with no matching data is an expected skip.

        Yields
        ------
        DiagnosticExecution
            A class containing the information related to the execution of a diagnostic
        """
        data_catalog: Mapping[SourceDatasetType, DataCatalog | pd.DataFrame] = self.data_catalog
        if filters and filters.dataset:
            data_catalog = apply_dataset_filters(data_catalog, filters.dataset)

        no_data = errored = 0
        try:
            for provider in self.provider_registry.providers:
                for diagnostic in provider.diagnostics():
                    # Filter the diagnostic based on the provided filters
                    if not matches_filter(diagnostic, filters):
                        logger.debug(f"Skipping {diagnostic.full_slug()} due to filter")
                        continue
                    logger.info(f"Solving {diagnostic.full_slug()}")
                    try:
                        yield from solve_executions(data_catalog, diagnostic, provider)
                    except InvalidDiagnosticException as e:
                        # Skip diagnostics that don't have matching data
                        logger.debug(f"Skipping {diagnostic.full_slug()}: {e}")
                        no_data += 1
                    except Exception:
                        # One broken diagnostic must not abort the solve and orphan work already submitted
                        logger.exception(f"Failed to solve {diagnostic.full_slug()}, skipping it")
                        errored += 1
                        if on_error is not None:
                            on_error(diagnostic.full_slug())
        finally:
            if no_data or errored:
                logger.info(
                    f"Skipped {no_data + errored} diagnostics: "
                    f"{no_data} with no matching data, {errored} errored"
                )


DEFAULT_STALE_EXECUTION_AGE_SECONDS = 6 * 60 * 60


def _stale_execution_cutoff(
    stale_after_seconds: int = DEFAULT_STALE_EXECUTION_AGE_SECONDS,
) -> datetime.datetime:
    """Naive UTC timestamp before which an in-progress execution is considered abandoned."""
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - datetime.timedelta(
        seconds=stale_after_seconds
    )


def fail_stale_in_progress_executions(
    db: Database,
    *,
    stale_after_seconds: int = DEFAULT_STALE_EXECUTION_AGE_SECONDS,
    scratch_root: pathlib.Path | None = None,
    results_root: pathlib.Path | None = None,
) -> int:
    """
    Mark abandoned in-progress executions as failed so the next solve can retry them.

    An execution is considered abandoned when it has ``successful=None`` and was
    created longer ago than ``stale_after_seconds``. This commonly happens when
    a worker is killed (OOM, walltime, segfault) before its result-handling
    callback ran, or when the join loop crashed mid-flight.

    The execution group's ``dirty`` flag is set so the existing retry logic
    (``ExecutionGroup.should_run``) picks the work back up on the next solve.

    Parameters
    ----------
    db
        The database to inspect
    stale_after_seconds
        Minimum age in seconds before an in-progress execution is considered
        abandoned. Defaults to 6 hours, matching the Celery and LocalExecutor
        per-task time limits.
    scratch_root
        Scratch directory the executions wrote to.
        When given, an execution with no scratch output is recorded as never started
        rather than abandoned.
    results_root
        Results directory the API serves logs from.
        When given with ``scratch_root``, the partial log of an abandoned execution is copied there.

    Returns
    -------
    :
        The number of executions that were marked failed.
    """
    cutoff = _stale_execution_cutoff(stale_after_seconds)

    adopt_logs: list[str] = []
    with db.session.begin():
        stale = (
            db.session.query(Execution)
            .filter(Execution.successful.is_(None), Execution.created_at < cutoff)
            .all()
        )
        for execution in stale:
            started = scratch_root is None or (scratch_root / execution.output_fragment).exists()
            reason = ExecutionFailureReason.Abandoned if started else ExecutionFailureReason.NotStarted
            logger.warning(
                f"Marking {reason.value} execution {execution.id} (group "
                f"{execution.execution_group_id}) as failed; created at {execution.created_at}"
            )
            execution.mark_failed(reason)
            if scratch_root is not None and started:
                adopt_logs.append(execution.output_fragment)
            # This reaper only runs from a real solve (never from reingest), so no
            # update_dirty guard is needed here.
            execution.execution_group.dirty = True

    # Copied after the commit so file I/O does not hold the database write lock.
    if scratch_root is not None and results_root is not None:
        for fragment in adopt_logs:
            try:
                copy_output_file(scratch_root, results_root, fragment, EXECUTION_LOG_FILENAME)
            except FileNotFoundError:
                logger.debug(f"No partial log to adopt for abandoned execution at {fragment}")
            except (OSError, ValueError) as e:
                logger.warning(f"Could not adopt the partial log of abandoned execution at {fragment}: {e}")

    if stale:
        logger.info(f"Marked {len(stale)} stale in-progress executions as failed")
    return len(stale)


@frozen
class SolveOutcome:
    """What went wrong in a solve, so the caller can exit non-zero."""

    unhealthy_providers: list[str] = attrs.field(factory=list)
    """Slugs of the providers left out because they failed their health check"""

    failed_executions: int = 0
    """
    Executions submitted by this solve that had failed when it finished.

    Always 0 unless the solve waited, because results are only known after waiting.
    Undercounts when a result is recorded after ``join`` returns, eg. a slow Celery result callback.
    """

    failed_submissions: int = 0
    """Executions rejected by the executor, including when the solve did not wait."""

    failed_diagnostics: list[str] = attrs.field(factory=list)
    """Full slugs of diagnostics that raised unexpected errors during discovery."""

    @property
    def ok(self) -> bool:
        """Whether the solve completed without any known failures."""
        return not (
            self.unhealthy_providers
            or self.failed_diagnostics
            or self.failed_submissions
            or self.failed_executions
        )


def check_provider_health(
    providers: Sequence[DiagnosticProvider],
    config: Config,
    filters: SolveFilterOptions | None = None,
) -> dict[str, list[str]]:
    """
    Health check the providers a solve would use, logging each problem found.

    Parameters
    ----------
    providers
        Configured providers
    config
        The application configuration
    filters
        Solve filters, which limit the providers checked to those with a diagnostic the solve would use

    Returns
    -------
    :
        The problems found for each provider checked, keyed by slug
    """
    results = {}
    for provider in providers:
        if not any(matches_filter(diagnostic, filters) for diagnostic in provider.diagnostics()):
            continue
        results[provider.slug] = provider.check_health(config)
        for problem in results[provider.slug]:
            logger.error(f"Provider {provider.slug} failed its health check: {problem}")
    return results


def _log_submitted_outcomes(db: Database, execution_ids: list[int]) -> int:
    """Log how the executions submitted by a solve ended and return how many failed."""
    if not execution_ids:
        return 0
    with db.session.begin():
        rows = (
            db.session.query(Execution.successful, func.count())
            .filter(Execution.id.in_(execution_ids))
            .group_by(Execution.successful)
            .all()
        )
    outcomes: dict[bool | None, int] = {successful: count for successful, count in rows}
    failed = outcomes.get(False, 0)
    logger.info(
        f"Executions submitted in this solve: {outcomes.get(True, 0)} succeeded, {failed} failed, "
        f"{outcomes.get(None, 0)} still in progress"
    )
    if outcomes.get(None, 0):
        logger.warning(
            "Some executions were still being recorded when the solve finished, "
            "so a failure among them is not reflected in the exit code"
        )
    return failed


def _build_executor(config: Config, db: Database, wait: bool) -> Executor:
    """Reject queue-and-exit when results would be left in scratch."""
    if wait:
        return config.executor.build(config, db)

    def require_independent_collection(executor: type[Executor] | Executor) -> None:
        if getattr(executor, "collects_results_on_join", False) is True:
            raise InvalidExecutorException(
                config.executor.executor,
                "This executor only persists results during join. Re-run without --no-wait.",
            )

    # Check before starting a pool or Parsl, then cover plugins with instance-only flags.
    require_independent_collection(import_executor_cls(config.executor.executor))
    executor = config.executor.build(config, db)
    require_independent_collection(executor)
    return executor


def solve_required_executions(  # noqa: PLR0912, PLR0913, PLR0915
    db: Database,
    dry_run: bool = False,
    execute: bool = True,
    solver: ExecutionSolver | None = None,
    config: Config | None = None,
    timeout: int = 60,
    wait: bool = True,
    one_per_provider: bool = False,
    one_per_diagnostic: bool = False,
    filters: SolveFilterOptions | None = None,
    limit: int | None = None,
    rerun_failed: bool = False,
    check_health: bool = True,
) -> SolveOutcome:
    """
    Solve for executions that require recalculation

    This may trigger a number of additional calculations depending on what data has been ingested
    since the last solve.

    When ``wait`` is True (the default) this blocks until all executions complete,
    copying their outputs to the results directory and ingesting them.
    ``timeout`` bounds that wait; a non-positive ``timeout`` (``<= 0``) waits with no time limit.
    ``wait=False`` queues the executions and returns immediately without collecting their results.

    When ``check_health`` is True and the executor runs diagnostics on this host,
    each provider in scope is health checked first and an unhealthy provider is left out of the solve.

    Returns
    -------
    :
        Provider, diagnostic, submission and execution failures known when the solve returned

    Raises
    ------
    ValueError
        If ``limit`` is less than one
    InvalidExecutorException
        If the executor needs to collect results during ``join`` and ``wait`` is False
    TimeoutError
        If the executions aren't completed within a positive ``timeout``
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    if config is None:
        config = Config.default()
    executor = _build_executor(config, db, wait) if execute and not dry_run else None
    if solver is None:
        solver = ExecutionSolver.build_from_db(config, db)

    logger.info("Solving for diagnostics that require recalculation...")

    # A dry run is a read-only preview: it must not create execution groups,
    # reap stale executions, or build/submit to an executor.
    stale_cutoff = None
    if dry_run:
        stale_cutoff = _stale_execution_cutoff()
    else:
        # Reap any executions that were left in-progress by a previous run that crashed,
        # hit walltime, or otherwise lost its result-handling callback.
        fail_stale_in_progress_executions(
            db, scratch_root=config.paths.scratch, results_root=config.paths.results
        )

    unhealthy: list[str] = []
    # Optional executor attribute, so executors from other packages need not define it.
    if check_health and execute and getattr(executor, "runs_on_solve_host", False):
        health = check_provider_health(solver.provider_registry.providers, config, filters)
        unhealthy = [slug for slug, problems in health.items() if problems]
    if unhealthy:
        logger.error(f"Skipping the diagnostics of unhealthy providers: {', '.join(unhealthy)}")
        filters = filters or SolveFilterOptions()
        filters = attrs.evolve(filters, exclude_provider=[*(filters.exclude_provider or []), *unhealthy])

    diagnostic_count: dict[str, int] = {}
    provider_count: dict[str, int] = {}
    total_count = 0
    skipped: Counter[str] = Counter()
    submitted_ids: list[int] = []
    failed_submissions = 0
    failed_diagnostics: list[str] = []

    # Prefetch all (provider_slug, diagnostic_slug) -> diagnostic_id mappings
    # so the per-iteration loop body avoids an N+1 SELECT against the
    # diagnostic table.
    with db.session.begin():
        diagnostic_id_by_slug: dict[tuple[str, str], int] = {
            (provider_slug, diagnostic_slug): diagnostic_id
            for diagnostic_id, diagnostic_slug, provider_slug in db.session.query(
                DiagnosticModel.id, DiagnosticModel.slug, ProviderModel.slug
            ).join(DiagnosticModel.provider)
        }

    for potential_execution in solver.solve(filters, on_error=failed_diagnostics.append):
        definition = potential_execution.build_execution_definition(output_root=config.paths.scratch)
        provider_slug = potential_execution.provider.slug
        diagnostic_full_slug = potential_execution.diagnostic.full_slug()

        logger.debug(f"Identified candidate execution {definition.key} for {diagnostic_full_slug}")

        provider_count.setdefault(provider_slug, 0)
        diagnostic_count.setdefault(diagnostic_full_slug, 0)

        # Submission to the executor must happen after the DB transaction commits.
        # Holding a transaction across a Redis send_task / process pool submit can
        # block writes from worker callbacks (e.g. handle_result) and create
        # "database is locked" loops on SQLite, leaving Execution rows stuck with
        # successful=None.
        pending: tuple[ExecutionDefinition, Execution] | None = None
        limit_reached = False

        diagnostic_id = diagnostic_id_by_slug[(provider_slug, potential_execution.diagnostic.slug)]
        diagnostic_version = potential_execution.diagnostic.version
        one_of_check_failed = (one_per_provider and provider_count[provider_slug] > 0) or (
            one_per_diagnostic and diagnostic_count[diagnostic_full_slug] > 0
        )

        # Use a transaction to make sure that the models
        # are created correctly before potentially executing out of process
        with db.session.begin():
            if dry_run or one_of_check_failed:
                # Preserve the more specific skip reason for existing groups without creating
                # or promoting a group that will never be run by this solve.
                execution_group = (
                    db.session.query(ExecutionGroup)
                    .filter_by(
                        key=definition.key,
                        diagnostic_id=diagnostic_id,
                        diagnostic_version=diagnostic_version,
                    )
                    .one_or_none()
                )
            else:
                # diagnostic_version is part of the lookup key so bumping
                # ``Diagnostic.version`` produces a fresh v2 group instead of reusing the v1 row.
                execution_group, created = db.get_or_create(
                    ExecutionGroup,
                    key=definition.key,
                    diagnostic_id=diagnostic_id,
                    diagnostic_version=diagnostic_version,
                    defaults={
                        "selectors": potential_execution.selectors,
                        "dirty": True,
                    },
                )

                if created:
                    logger.info(f"Created new execution group: {potential_execution.execution_slug()!r}")
                    db.session.flush()
                    recompute_promoted_version(diagnostic_id, db.session)

            logger.debug(
                f"one_per_provider={one_per_provider}, one_per_diagnostic={one_per_diagnostic}, "
                f"one_of_check_failed={one_of_check_failed}, diagnostic_count={diagnostic_count}, "
                f"provider_count={provider_count}"
            )

            skip_reason = (
                execution_group.skip_reason(
                    definition.datasets.hash, rerun_failed=rerun_failed, stale_cutoff=stale_cutoff
                )
                if execution_group is not None
                else None
            )
            if skip_reason is not None:
                skipped[skip_reason.value] += 1
                continue

            if one_of_check_failed:
                skipped["one-of check"] += 1
                logger.info(
                    f"Skipping execution due to one-of check: {potential_execution.execution_slug()!r}"
                )
                continue

            if dry_run:
                provider_count[provider_slug] += 1
                diagnostic_count[diagnostic_full_slug] += 1
                total_count += 1
                if limit is not None and total_count >= limit:
                    limit_reached = True
            else:
                # Only the dry-run branch leaves the group unresolved
                assert execution_group is not None
                logger.info(
                    f"Running new execution for execution group: {potential_execution.execution_slug()!r}"
                )

                execution = Execution(
                    execution_group=execution_group,
                    dataset_hash=definition.datasets.hash,
                    output_fragment=PLACEHOLDER_FRAGMENT,
                    provider_version=potential_execution.provider.version,
                )
                db.session.add(execution)

                fragment = assign_execution_fragment(
                    db.session,
                    execution,
                    provider_slug=provider_slug,
                    diagnostic_slug=potential_execution.diagnostic.slug,
                    selectors=potential_execution.selectors,
                    group_id=execution_group.id,
                )

                # Rebuild the definition so the executor sees the resolved output path.
                definition = attrs.evolve(
                    definition,
                    output_directory=config.paths.scratch.resolve() / pathlib.Path(fragment),
                )

                # Add links to the datasets used in the execution
                execution.register_datasets(db, definition.datasets)

                if execute:
                    # Detach the row before the surrounding ``with begin()`` commits.
                    # Otherwise expire-on-commit marks ``execution.id`` stale,
                    # and the next attribute access inside ``executor.run`` autobegins a fresh transaction,
                    # which collides with the ``with begin()`` at the top of the next loop iteration.
                    # The detached instance keeps its loaded attributes
                    # and is still mergeable for ``SynchronousExecutor``.
                    db.session.expunge(execution)
                    pending = (definition, execution)

                provider_count[provider_slug] += 1
                diagnostic_count[diagnostic_full_slug] += 1
                total_count += 1
                if limit is not None and total_count >= limit:
                    limit_reached = True

        # Transaction has committed; safe to submit to the executor.
        # ``pending`` is only set on the non-dry-run path, where the executor exists.
        if pending is not None and executor is not None:
            pending_definition, pending_execution = pending
            try:
                executor.run(
                    definition=pending_definition,
                    execution=pending_execution,
                )
            except Exception as exc:
                failed_submissions += 1
                logger.exception(f"Failed to submit {pending_definition.execution_slug()!r}")
                mark_execution_failed(
                    db,
                    config,
                    pending_definition,
                    pending_execution.id,
                    retryable=True,
                    detail=f"submit to the executor failed: {exc!r}",
                )
            else:
                if wait:
                    submitted_ids.append(pending_execution.id)

        if limit_reached:
            logger.info(f"Reached execution limit of {limit}")
            break

    logger.info("Solve complete")
    logger.info(f"Found {sum(diagnostic_count.values())} new executions")
    for diag, count in diagnostic_count.items():
        logger.info(f"  {diag}: {count} new executions")
    for prov, count in provider_count.items():
        logger.info(f"  {prov}: {count} new executions")

    if skipped:
        logger.info(
            f"Skipped {skipped.total()} executions: "
            + ", ".join(f"{count} {reason}" for reason, count in skipped.items())
        )

    # Executors may expose extra end-of-solve reporting, such as per-queue submission counts
    log_submission_summary = getattr(executor, "log_submission_summary", None)
    if log_submission_summary is not None:
        log_submission_summary()

    failed_executions = 0
    if wait and executor is not None:
        executor.join(timeout=timeout)
        failed_executions = _log_submitted_outcomes(db, submitted_ids)
    return SolveOutcome(
        unhealthy_providers=unhealthy,
        failed_diagnostics=failed_diagnostics,
        failed_submissions=failed_submissions,
        failed_executions=failed_executions,
    )

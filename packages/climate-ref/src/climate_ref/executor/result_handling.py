"""
Execute diagnostics in different environments

We support running diagnostics in different environments, such as locally,
in a separate process, or in a container.
These environments are represented by `climate_ref.executor.Executor` classes.

The simplest executor is the `LocalExecutor`, which runs the diagnostic in the same process.
This is useful for local testing and debugging.
"""

import pathlib
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from functools import partial
from typing import TYPE_CHECKING, Any, get_args

from attrs import define
from loguru import logger
from sqlalchemy import insert

from climate_ref.citations.store import ingest_execution_citations
from climate_ref.database import Database
from climate_ref.models import ScalarMetricValue, SeriesIndex, SeriesMetricValue
from climate_ref.models.execution import (
    Execution,
    ExecutionFailureReason,
    ExecutionOutput,
    ResultOutputType,
)
from climate_ref_core.citations import read_citations
from climate_ref_core.diagnostics import ExecutionDefinition, ExecutionResult, ensure_relative_path
from climate_ref_core.exceptions import InvalidProviderException, ResultValidationError
from climate_ref_core.logging import EXECUTION_LOG_FILENAME
from climate_ref_core.metric_values import MetricValueKind
from climate_ref_core.metric_values import ScalarMetricValue as TScalar
from climate_ref_core.metric_values import SeriesMetricValue as TSeries
from climate_ref_core.output_files import copy_execution_outputs, referenced_output_files
from climate_ref_core.providers import resolve_diagnostic
from climate_ref_core.pycmec.controlled_vocabulary import CV
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV, OutputDict
from climate_ref_core.resources import ResourceUsage

if TYPE_CHECKING:
    from climate_ref.config import Config
    from climate_ref_core.providers import DiagnosticProvider

# The role of every metric value must be one of these at ingest. This is enforced
# hard (not warn-only) because ``kind`` is the authoritative role signal: a missing
# or unexpected value cannot be silently defaulted without misclassifying the value.
# Derived from the single source of truth so it cannot drift from the model field.
_VALID_KINDS = frozenset(get_args(MetricValueKind))


def _validated_kind_and_dimensions(value: "TScalar | TSeries") -> tuple[str, dict[str, str]]:
    """
    Return the value's validated ``kind`` and its dimensions with ``kind`` removed.

    ``kind`` is persisted in its own column, so it is dropped from the free dimensions
    in case a producer also carried it there. Rejects an unknown role hard rather than
    silently defaulting it.
    """
    kind = value.kind
    if kind not in _VALID_KINDS:
        raise ResultValidationError(
            f"Invalid metric-value kind {kind!r}; expected one of {sorted(_VALID_KINDS)}"
        )
    dimensions = {k: v for k, v in value.dimensions.items() if k != "kind"}
    return kind, dimensions


@define
class ExecutionFuture:
    """A container linking a submitted future to its execution metadata."""

    future: Future[ExecutionResult]
    """
    The future representing the asynchronous execution of this task.

    This future has a base-class of ``concurrent.futures.Future``,
    but the concrete class of the instance will depend on the executor.
    """

    definition: ExecutionDefinition
    """
    The execution definition associated with this future.
    """

    execution_id: int | None = None
    """
    The ID of the execution associated with this future, or ``None`` if not yet assigned.
    """

    submitted_at: float = 0.0
    """
    Wall-clock time (``time.time()``) at which this future was submitted to the executor.
    """

    started_at: float | None = None
    """
    Wall-clock time (``time.time()``) at which a worker was first observed running this future,
    or ``None`` while it is still queued.

    The per-task timeout is budgeted against this rather than ``submitted_at``
    so that time spent waiting in the pool queue is not counted as execution time.
    """

    def __repr__(self) -> str:
        return f"<ExecutionFuture {self.definition.execution_slug()} execution_id={self.execution_id}>"

    @property
    def queue_seconds(self) -> float | None:
        """
        Time spent waiting between submission and the start of execution, in seconds.

        ``None`` when the start of execution could not be established.
        """
        if self.started_at is None:
            return None
        return max(0.0, self.started_at - self.submitted_at)

    def infer_started_at(self, result: ExecutionResult, observed_at: float) -> None:
        """
        Place ``started_at`` using the worker's own wall time, if a poll never observed the start.

        A task submitted and finished between two polls is never seen running,
        which would leave the queue latency unrecorded for every short execution.
        The worker measured how long it ran,
        so subtracting that from the moment completion was observed puts the start
        within one poll interval of the truth.

        Parameters
        ----------
        result
            The finished result, whose ``resource_usage`` carries the measured wall time.
        observed_at
            Wall-clock time (``time.time()``) at which the future was seen to be done.
        """
        if self.started_at is not None:
            return
        usage = result.resource_usage
        if usage is None:
            return
        self.started_at = max(self.submitted_at, observed_at - usage.wall_seconds)


def process_result(  # noqa: PLR0913
    config: "Config",
    database: Database,
    result: ExecutionResult,
    execution: Execution | None,
    *,
    queue_seconds: float | None = None,
    detail: str | None = None,
) -> None:
    """Process the result of a diagnostic execution, persisting outcome to the DB.

    ``queue_seconds`` is supplied by the submitting executor,
    because only the parent knows when the task was submitted.
    ``detail`` says why a failed execution failed and is written to its results log.
    """
    if not result.successful:
        if execution is not None:  # pragma: no branch
            info_msg = (
                f"\nAdditional information about this execution can be viewed using: "
                f"ref executions inspect {execution.execution_group_id}"
            )
        else:
            info_msg = ""
        logger.error(f"Error running {result.definition.execution_slug()}. {info_msg}")

    if execution:
        handle_execution_result(
            config, database, execution, result, queue_seconds=queue_seconds, detail=detail
        )


def mark_execution_failed(  # noqa: PLR0913
    database: Database,
    config: "Config",
    definition: ExecutionDefinition,
    execution_id: int | None,
    *,
    retryable: bool,
    detail: str | None = None,
) -> None:
    """Persist a failed result for an outstanding execution.

    Used when an executor abandons a future (per-task timeout, overall timeout,
    worker crash) so the corresponding ``Execution`` row never stays stuck in
    ``successful=None`` state.
    ``detail`` is written to the execution's results log.
    """
    try:
        failure_result = ExecutionResult.build_from_failure(definition, retryable=retryable)
        with database.session.begin():
            execution = database.session.get(Execution, execution_id) if execution_id else None
            process_result(config, database, failure_result, execution, detail=detail)
    except Exception:
        logger.exception(f"Failed to record failure for {definition.execution_slug()!r}")
        _force_mark_failed(database, execution_id, retryable=retryable)


def fail_future(database: Database, config: "Config", future: ExecutionFuture, *, detail: str) -> None:
    """Mark the execution behind an abandoned future as failed-retryable."""
    mark_execution_failed(
        database, config, future.definition, future.execution_id, retryable=True, detail=detail
    )


def fail_outstanding(
    database: Database, config: "Config", results: list[ExecutionFuture], progress: Any, *, detail: str
) -> None:
    """Mark every execution an executor is giving up on as failed-retryable and drop it from ``results``."""
    for outstanding in list(results):
        logger.warning(
            f"Execution {outstanding.definition.execution_slug()!r} was not collected. "
            "Marking it failed-retryable"
        )
        fail_future(database, config, outstanding, detail=detail)
        progress.update(n=1)
        results.remove(outstanding)


def _force_mark_failed(database: Database, execution_id: int | None, *, retryable: bool) -> None:
    """Mark the row failed without touching the filesystem, so a broken results path cannot block it."""
    if execution_id is None:
        return
    try:
        with database.session.begin():
            execution = database.session.get(Execution, execution_id)
            if execution is None:
                return
            execution.mark_failed(ExecutionFailureReason.SystemError)
            execution.execution_group.dirty = retryable
    except Exception:
        logger.exception(f"Could not mark execution {execution_id} as failed")


def ingest_scalar_values(
    database: Database,
    result: "ExecutionResult",
    execution: Execution,
    cv: CV,
) -> None:
    """
    Load, validate, and bulk-insert scalar metric values.

    Parameters
    ----------
    database
        The active database session to use
    result
        The execution result containing the metric bundle filename
    execution
        The execution record to associate values with
    cv
        The controlled vocabulary to validate against

    Notes
    -----
    Callers are responsible for transaction boundaries; this function does not
    open a nested transaction or catch exceptions.
    """
    cmec_metric_bundle = CMECMetric.load_from_json(result.to_output_path(result.metric_bundle_filename))

    try:
        cv.validate_metrics(cmec_metric_bundle)
    except (ResultValidationError, AssertionError):
        # TODO: Remove once we have settled on a controlled vocabulary
        logger.opt(exception=True).warning(
            "Diagnostic scalar values do not conform with the controlled vocabulary"
        )

    new_values = []
    for metric_result in cmec_metric_bundle.iter_results():
        kind, dimensions = _validated_kind_and_dimensions(metric_result)
        new_values.append(
            {
                "execution_id": execution.id,
                "value": metric_result.value,
                "attributes": metric_result.attributes,
                "kind": kind,
                **dimensions,
            }
        )

    logger.debug(f"Ingesting {len(new_values)} scalar values for execution {execution.id}")

    if new_values:
        database.session.execute(insert(ScalarMetricValue), new_values)


def ingest_series_values(
    database: Database,
    result: "ExecutionResult",
    execution: Execution,
    cv: CV,
) -> None:
    """
    Load, validate, and bulk-insert series metric values.

    Parameters
    ----------
    database
        The active database session to use
    result
        The execution result containing the series filename
    execution
        The execution record to associate values with
    cv
        The controlled vocabulary to validate against

    Notes
    -----
    Callers are responsible for transaction boundaries; this function does not
    open a nested transaction or catch exceptions.
    """
    assert result.series_filename, "Series filename must be set in the result"

    series_values_path = result.to_output_path(result.series_filename)
    series_values = TSeries.load_from_json(series_values_path)

    try:
        cv.validate_metrics(series_values)
    except (ResultValidationError, AssertionError):
        # TODO: Remove once we have settled on a controlled vocabulary
        logger.opt(exception=True).warning(
            "Diagnostic series values do not conform with the controlled vocabulary"
        )

    # Resolve (deduplicate) the shared index axes for this batch up front,
    # so each distinct index is stored once in ``index_axis``
    # and referenced by id rather than duplicated on every series row.
    digest_by_series = [
        SeriesIndex.compute_hash(series_result.index_name, series_result.index)
        for series_result in series_values
    ]
    axis_payload_by_hash: dict[str, tuple[str | None, Sequence[float | int | str]]] = {}
    for series_result, digest in zip(series_values, digest_by_series, strict=True):
        axis_payload_by_hash.setdefault(digest, (series_result.index_name, series_result.index))

    axis_id_by_hash = SeriesIndex.bulk_get_or_create(database.session, axis_payload_by_hash)

    new_values = []
    for series_result, digest in zip(series_values, digest_by_series, strict=True):
        kind, dimensions = _validated_kind_and_dimensions(series_result)
        row = {
            "execution_id": execution.id,
            "values": series_result.values,
            "attributes": series_result.attributes,
            "index_id": axis_id_by_hash[digest],
            "kind": kind,
            **dimensions,
        }
        if kind == "reference":
            # Stable content hash so an identical observation ingested by different
            # executions deduplicates to the same reference_id.
            row["reference_id"] = SeriesMetricValue.compute_reference_id(
                series_result.values,
                series_result.index,
                dimensions.get("reference_source_id"),
            )
        new_values.append(row)

    logger.debug(f"Ingesting {len(new_values)} series values for execution {execution.id}")

    if new_values:
        database.session.execute(insert(SeriesMetricValue), new_values)


def ingest_execution_result(
    database: Database,
    execution: Execution,
    result: "ExecutionResult",
    cv: CV,
    *,
    output_base_path: pathlib.Path,
) -> None:
    """
    Ingest a successful execution result into the database.

    Registers output entries and citations, and ingests scalar and series metric values.

    Parameters
    ----------
    database
        The active database session to use
    execution
        The execution record to associate results with
    result
        The successful execution result
    cv
        The controlled vocabulary to validate metrics against
    output_base_path
        Primary base directory for resolving output filenames

    Notes
    -----
    Callers are responsible for:

    * File copying (scratch -> results)
    * Transaction boundaries
    * Marking the execution as successful (``execution.mark_successful()``)
    * Setting the dirty flag on the execution group
    """
    if result.output_bundle_filename:
        cmec_output_bundle = CMECOutput.load_from_json(result.to_output_path(result.output_bundle_filename))
        for attr, output_type in [
            ("plots", ResultOutputType.Plot),
            ("data", ResultOutputType.Data),
            ("html", ResultOutputType.HTML),
        ]:
            register_execution_outputs(
                database,
                execution,
                getattr(cmec_output_bundle, attr),
                output_type=output_type,
                base_path=output_base_path,
            )
        ingest_citations(database, execution, result, cmec_output_bundle)

    if result.series_filename:
        ingest_series_values(
            database=database,
            result=result,
            execution=execution,
            cv=cv,
        )

    ingest_scalar_values(
        database=database,
        result=result,
        execution=execution,
        cv=cv,
    )


def ingest_citations(
    database: Database,
    execution: Execution,
    result: "ExecutionResult",
    cmec_output_bundle: CMECOutput,
) -> None:
    """
    Store the citations an execution wrote and link them to it.

    The output bundle names the file under ``citations`` in its provenance block
    (see [climate_ref_core.citations]).
    Results without one, such as those from before citations were recorded, are left without.
    A file that cannot be read is logged, and the execution is ingested without its citations.

    Parameters
    ----------
    database
        The active database session to use
    execution
        The execution record to link the citations to
    result
        The successful execution result
    cmec_output_bundle
        The execution's output bundle

    Notes
    -----
    Callers are responsible for transaction boundaries.
    """
    filename = (cmec_output_bundle.provenance.model_extra or {}).get(OutputCV.CITATIONS.value)
    if not isinstance(filename, str):
        return
    try:
        entries = read_citations(result.to_output_path(filename))
        with database.session.begin_nested():
            ingest_execution_citations(database.session, execution.id, entries)
    except Exception:
        logger.opt(exception=True).warning(f"Could not ingest the citations of execution {execution.id}")


def register_execution_outputs(
    database: Database,
    execution: Execution,
    outputs: "dict[str, OutputDict] | None",
    output_type: ResultOutputType,
    *,
    base_path: pathlib.Path,
) -> None:
    """
    Register output entries in the database.

    Each entry in ``outputs`` is resolved relative to ``base_path``.

    Parameters
    ----------
    database
        The active database session to use
    execution
        The execution record to associate outputs with
    outputs
        Mapping of short name to ``OutputDict`` (may be None)
    output_type
        The type of output being registered
    base_path
        Base directory for resolving relative filenames

    Notes
    -----
    Callers are responsible for transaction boundaries.
    """
    for key, output_info in (outputs or {}).items():
        filename = ensure_relative_path(output_info.filename, base_path)
        database.session.add(
            ExecutionOutput.build(
                execution_id=execution.id,
                output_type=output_type,
                filename=str(filename),
                description=output_info.description,
                short_name=key,
                long_name=output_info.long_name,
                dimensions=output_info.dimensions or {},
            )
        )


def record_resource_usage(
    execution: Execution,
    usage: ResourceUsage | None,
    queue_seconds: float | None,
) -> None:
    """
    Annotate an execution with its resource measurements, swallowing any failure.

    These numbers are diagnostic metadata rather than scientific output,
    so losing a measurement is always preferable to losing a result.

    Parameters
    ----------
    execution
        The execution record to annotate
    usage
        The measurements taken by the worker, or None when nothing was measured
    queue_seconds
        Submit-to-start latency observed by the submitting executor, or None when it is unknown
    """
    try:
        execution.apply_resource_usage(usage, queue_seconds=queue_seconds)
    except Exception:
        logger.opt(exception=True).warning("Could not record resource usage for this execution")


def record_failure(
    config: "Config", execution: Execution, reason: ExecutionFailureReason, detail: str
) -> None:
    """Mark the execution failed and append why to its results log, which is otherwise silent."""
    execution.mark_failed(reason)
    log_path = config.paths.results / execution.output_fragment / EXECUTION_LOG_FILENAME
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a") as fh:
            fh.write(f"\nREF: execution failed ({reason.value}): {detail}\n")
    except OSError:
        logger.warning(f"Could not write the failure reason to {log_path}", exc_info=True)


# Raised when an execution's files cannot be copied to results,
# including when its provider is not installed, so its exclusions are unknown
_COPY_ERRORS = (OSError, ValueError, KeyError, InvalidProviderException)


def copy_execution_files(
    config: "Config", execution: Execution, provider: "Callable[[], DiagnosticProvider]"
) -> None:
    """
    Copy every file an execution wrote from scratch to its results directory, as far as possible

    A failure is logged rather than raised.
    Whether the files a successful execution needs made it is checked separately
    (see `_check_copied_outputs`).

    Parameters
    ----------
    config
        The configuration to use
    execution
        The execution whose files are copied
    provider
        Returns the provider of the execution's diagnostic,
        whose [results_exclude][climate_ref_core.providers.DiagnosticProvider.results_exclude]
        lists the files not to copy.
        Nothing is copied if it cannot be resolved.
    """
    try:
        copy_execution_outputs(
            config.paths.scratch,
            config.paths.results,
            execution.output_fragment,
            exclude=provider().results_exclude,
        )
    except _COPY_ERRORS:
        logger.opt(exception=True).warning(f"Could not copy the files of {execution} to results")


def _check_copied_outputs(config: "Config", execution: Execution, result: "ExecutionResult") -> None:
    """
    Check that every file the bundles name was copied to the results directory

    Raises
    ------
    FileNotFoundError
        If the output bundle or a file it names is missing from the results directory
    """
    scratch_directory = config.paths.scratch / execution.output_fragment
    results_directory = config.paths.results / execution.output_fragment
    missing = [
        relpath
        for relpath in referenced_output_files(scratch_directory, result)
        if not (results_directory / relpath).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing from the results directory: {', '.join(sorted(map(str, missing)))}")


def _execution_provider(execution: Execution) -> "DiagnosticProvider":
    """Resolve the provider of an execution's diagnostic from the installed providers."""
    diagnostic = execution.execution_group.diagnostic
    return resolve_diagnostic(f"{diagnostic.provider.slug}/{diagnostic.slug}").provider


def record_lost_execution(config: "Config", execution: Execution, detail: str) -> None:
    """
    Fail an execution whose worker died before it returned a result

    Whatever it wrote is copied from scratch first, so the results show how far it got.
    The group's dirty flag is left alone.
    """
    copy_execution_files(config, execution, partial(_execution_provider, execution))
    record_failure(config, execution, ExecutionFailureReason.SystemError, detail)


def handle_execution_result(  # noqa: PLR0913
    config: "Config",
    database: Database,
    execution: Execution,
    result: "ExecutionResult",
    *,
    update_dirty: bool = True,
    queue_seconds: float | None = None,
    detail: str | None = None,
) -> None:
    """
    Handle the result of a diagnostic execution

    This will update the diagnostic execution result with the output of the diagnostic execution.
    Every file the execution wrote is copied from the scratch directory to the results directory,
    whether it succeeded or failed.
    Of these, the files named by a successful execution's bundles are ingested into the database.

    Parameters
    ----------
    config
        The configuration to use
    database
        The active database session to use
    execution
        The diagnostic execution result DB object to update
    result
        The result of the diagnostic execution, either successful or failed
    update_dirty
        Whether to update the execution group's dirty flag.
        Set to False for reingest which should not alter pending-work state.
    queue_seconds
        Submit-to-start latency observed by the submitting executor, or None when it is unknown.
    detail
        Why the executor failed the execution, if it did.
        A failed execution has this appended to its results log.
    """
    # Recorded before anything that can return early.
    # A run that ran out of memory or blew up during ingest is exactly the run whose numbers are wanted.
    record_resource_usage(execution, result.resource_usage, queue_seconds)

    # Copy everything the execution wrote, so the results show how far a failed execution got
    copy_execution_files(config, execution, lambda: result.definition.diagnostic.provider)

    if not (config.paths.scratch / execution.output_fragment / EXECUTION_LOG_FILENAME).is_file():
        # An execution abandoned before a worker picked it up has no output directory,
        # so a missing log is expected rather than a sign that something went wrong.
        started = (config.paths.scratch / execution.output_fragment).exists()
        report = logger.error if started else logger.debug
        report(
            f"Could not find log file {EXECUTION_LOG_FILENAME} in scratch directory: {config.paths.scratch}. "
            f"This is likely a system error (will be retried on next solve)."
        )
        record_failure(
            config,
            execution,
            ExecutionFailureReason.SystemError if started else ExecutionFailureReason.NotStarted,
            detail or "no log file was written, the process was likely killed",
        )
        if update_dirty:
            # Missing log file suggests the process was killed before writing output,
            # so set dirty=True for retry rather than assuming it was already set.
            execution.execution_group.dirty = True
        return

    if not result.successful or result.metric_bundle_filename is None:
        record_failure(
            config,
            execution,
            ExecutionFailureReason.SystemError
            if result.retryable
            else ExecutionFailureReason.DiagnosticError,
            detail or "the diagnostic reported failure",
        )
        if result.retryable:
            logger.error(f"{execution} failed due to a system error (will be retried on next solve)")
            if update_dirty:
                # A hash-change rerun starts from dirty=False, so set it explicitly
                # rather than assuming it was already True.
                execution.execution_group.dirty = True
        else:
            logger.error(f"{execution} failed due to a diagnostic error")
            if update_dirty:
                execution.execution_group.dirty = False
        return

    logger.info(f"{execution} successful")

    # Every file the bundles name must have been copied, as only files in results are served by the API
    try:
        _check_copied_outputs(config, execution, result)
    except (OSError, ValueError) as exc:
        # The diagnostic reported success but a file its bundle references was not copied,
        # because it is missing, unreadable or excluded, or the copy failed.
        # Fail this execution rather than aborting the whole result-collection loop.
        logger.exception(f"Could not copy outputs for {execution}")
        record_failure(
            config, execution, ExecutionFailureReason.ResultError, f"could not copy outputs: {exc!r}"
        )
        if update_dirty:
            execution.execution_group.dirty = True
        return

    # Ingest outputs and metrics into the database via the shared ingestion path
    cv = CV.load(config.paths.dimensions_cv_resource)
    try:
        with database.session.begin_nested():
            ingest_execution_result(
                database,
                execution,
                result,
                cv,
                output_base_path=config.paths.scratch / execution.output_fragment,
            )
    except Exception as exc:
        # The diagnostic ran, but persisting its results failed
        # (malformed bundle, CV/schema mismatch, DB error).
        # The savepoint already rolled back the partial inserts.
        # Never report success with no metric values.
        logger.exception("Something went wrong when ingesting execution result")
        record_failure(
            config, execution, ExecutionFailureReason.ResultError, f"could not ingest results: {exc!r}"
        )
        if update_dirty:
            execution.execution_group.dirty = True
        return

    # TODO: This should check if the result is the most recent for the execution,
    # if so then update the dirty fields
    # i.e. if there are outstanding executions don't make as clean
    if update_dirty:
        execution.execution_group.dirty = False

    # Finally, mark the execution as successful
    execution.mark_successful(result.as_relative_path(result.metric_bundle_filename))

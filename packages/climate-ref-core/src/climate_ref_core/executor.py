"""
Executor interface for running diagnostics
"""

import importlib
import shutil
from abc import ABC, abstractmethod
from typing import Any

from attrs import evolve
from loguru import logger

from climate_ref_core.diagnostics import ExecutionDefinition, ExecutionResult
from climate_ref_core.exceptions import CondaCommandError, DiagnosticError, InvalidExecutorException
from climate_ref_core.logging import redirect_logs
from climate_ref_core.resources import measure_resources


def _is_system_error(exc: BaseException) -> bool:
    """
    Check if an exception represents a system-level failure.

    System failures are retryable because running again with the same data
    may succeed (e.g. more memory available, disk space freed).
    Diagnostic logic errors are not retryable.

    Parameters
    ----------
    exc
        The exception to classify

    Returns
    -------
    :
        True if the exception is a system-level failure
    """
    if isinstance(exc, CondaCommandError):
        return exc.launch_failed
    return isinstance(exc, (MemoryError, OSError, SystemExit, KeyboardInterrupt))


def _log_system_error(definition: ExecutionDefinition, detail: str) -> None:
    logger.error(
        f"System error running {definition.execution_slug()!r} (will be retried on next solve): {detail}"
    )


def execute_locally(
    definition: ExecutionDefinition,
    log_level: str,
    raise_error: bool = False,
    measure: bool = True,
    exclusive: bool = False,
) -> ExecutionResult:
    """
    Run a diagnostic execution

    This is the chunk of work that should be executed by an executor.

    Parameters
    ----------
    definition
        A description of the information needed for this execution of the diagnostic
    log_level
        The log level to use for the execution
    measure
        Whether to record what the execution costs in wall time, CPU time and peak memory.

        When False the result carries no resource usage.
    exclusive
        Whether this process has its cgroup to itself for the duration of the execution.

        Only the executor knows its own concurrency.
        When False the peak memory is measured over this process tree rather than the cgroup.
    """
    # Bound so every record from this execution, including the diagnostic's own, can be filtered on it
    with logger.contextualize(execution=definition.execution_slug()):
        return _execute_locally(definition, log_level, raise_error, measure, exclusive)


def _execute_locally(
    definition: ExecutionDefinition,
    log_level: str,
    raise_error: bool,
    measure: bool,
    exclusive: bool,
) -> ExecutionResult:
    logger.info(f"Executing {definition.execution_slug()!r}")

    deferred: Exception | None = None

    with measure_resources(enabled=measure, cgroup_exclusive=exclusive) as recorder:
        try:
            if definition.output_directory.exists():
                logger.warning(
                    f"Output directory {definition.output_directory} already exists. "
                    f"Removing the existing directory."
                )
                shutil.rmtree(definition.output_directory)
            definition.output_directory.mkdir(parents=True, exist_ok=True)

            with redirect_logs(definition, log_level):
                result = definition.diagnostic.run(definition=definition)
                if not result.successful:
                    logger.error("Diagnostic reported failure")

        except CondaCommandError as e:
            # The command output was already logged, so neither it nor the stacktrace is repeated
            retryable = _is_system_error(e)
            if retryable:
                _log_system_error(definition, f"micromamba failed to start: {e.short_message}")
            else:
                logger.error(f"Conda command failed for {definition.execution_slug()}: {e.short_message}")
            result = ExecutionResult.build_from_failure(definition, retryable=retryable)
        except Exception as e:
            # If the diagnostic fails, we want to log the error and return a failure result
            retryable = _is_system_error(e)
            if retryable:
                _log_system_error(definition, repr(e))
            else:
                logger.exception(f"Diagnostic error running {definition.execution_slug()!r}")
            result = ExecutionResult.build_from_failure(definition, retryable=retryable)

            if raise_error:
                deferred = e

    result = evolve(result, resource_usage=recorder.usage)

    if deferred is not None:
        raise DiagnosticError(str(deferred), result) from deferred
    return result


class Executor(ABC):
    """
    Base class for diagnostic execution backends.

    Subclasses implement ``run`` and ``join`` and override the flags and reporting hook
    when their execution model requires it.
    """

    name: str

    collects_results_on_join: bool = False
    """
    Whether execution results are only collected and persisted during ``join``.

    When ``True`` (e.g. the local process pool and HPC executors), the solver rejects
    ``--no-wait`` because ``join`` copies completed outputs from scratch and ingests them.
    When ``False`` (e.g. the synchronous and Celery executors),
    results are persisted elsewhere (inline in ``run`` or by a worker callback),
    so ``join`` only waits for completion.
    """

    runs_on_solve_host: bool = False
    """
    Whether diagnostics run on the host where the solver checks provider health.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Accept configuration and database arguments supplied by the solver."""

    def log_submission_summary(self) -> None:
        """Optionally report submission counts after the solver finishes submitting work."""

    @abstractmethod
    def run(
        self,
        definition: ExecutionDefinition,
        execution: Any = None,
    ) -> None:
        """
        Run a diagnostic or submit it for asynchronous execution.

        Parameters
        ----------
        definition
            The diagnostic, input datasets and output location for this execution.
        execution
            Optional database record to update with the result.
        """

    @abstractmethod
    def join(self, timeout: float) -> None:
        """
        Wait for all executions to finish

        Parameters
        ----------
        timeout
            Maximum time to wait for all executions to finish in seconds

        Raises
        ------
        TimeoutError
            If the timeout is reached
        """


def import_executor_cls(fqn: str) -> type[Executor]:
    """
    Import an executor using a fully qualified module path

    Parameters
    ----------
    fqn
        Full package and attribute name of the executor to import

        For example: `climate_ref_example.executor` will use the `executor` attribute from the
        `climate_ref_example` package.

    Raises
    ------
    InvalidExecutorException
        If the executor cannot be imported

        If the imported object is not an `Executor` subclass.

    Returns
    -------
    :
        Executor class
    """
    module, attribute_name = fqn.rsplit(".", 1)

    try:
        imp = importlib.import_module(module)
        executor: type[Executor] = getattr(imp, attribute_name)

        if isinstance(executor, Exception):
            raise executor

        if not isinstance(executor, type) or not issubclass(executor, Executor):
            raise InvalidExecutorException(fqn, "Expected a subclass of Executor")

        return executor
    except (ModuleNotFoundError, ImportError):
        logger.error(f"Package '{fqn}' not found")
        raise InvalidExecutorException(fqn, f"Module '{module}' not found")
    except AttributeError:
        logger.error(f"Provider '{fqn}' not found")
        raise InvalidExecutorException(fqn, f"Executor '{attribute_name}' not found in {module}")

import concurrent.futures
import multiprocessing
import time
import weakref
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from loguru import logger

from climate_ref.config import Config
from climate_ref.database import Database
from climate_ref.models import Execution
from climate_ref.progress import LoggedProgress
from climate_ref_core.diagnostics import ExecutionDefinition, ExecutionResult
from climate_ref_core.exceptions import ExecutionError
from climate_ref_core.executor import Executor, execute_locally
from climate_ref_core.logging import initialise_logging

from .result_handling import (
    ExecutionFuture,
    fail_future,
    fail_outstanding,
    process_result,
)

__all__ = [
    "ExecutionFuture",
    "LocalExecutor",
    "execute_locally",
    "process_result",
]


def _process_initialiser() -> None:  # pragma: no cover
    # Setup the logging for the process
    # This replaces the loguru default handler
    try:
        logger.remove()
        config = Config.default()
        initialise_logging(
            level=config.log_level,
            format=config.log_format,
            log_directory=config.paths.log,
            serialize=config.log_json,
        )
    except Exception:
        # Don't raise an exception here as that would kill the process pool
        # We want to log the error and continue
        logger.opt(exception=True).error("Failed to add log handler")


def _pool_is_serial(pool: concurrent.futures.Executor) -> bool:
    """
    Whether a pool runs one task at a time, so a worker has the container's memory to itself.

    Every worker in the pool shares one cgroup,
    so a cgroup reading is only attributable to a single execution when the pool has one worker.
    An unrecognised pool is treated as concurrent.
    """
    return getattr(pool, "_max_workers", None) == 1


def _process_run(
    definition: ExecutionDefinition, log_level: str, measure: bool = True, exclusive: bool = False
) -> ExecutionResult:
    # This is a catch-all for any exceptions that occur in the process
    try:
        return execute_locally(
            definition=definition, log_level=log_level, measure=measure, exclusive=exclusive
        )
    except Exception:  # pragma: no cover
        # This isn't expected but if it happens we want to log the error before the process exits
        # Mark as retryable since this is an infrastructure-level failure
        logger.exception(f"Error running execution {definition.execution_slug()}")
        return ExecutionResult.build_from_failure(definition, retryable=True)


class LocalExecutor(Executor):
    """
    Run a diagnostic locally using a process pool.

    This performs the diagnostic executions in parallel using different processes.
    The maximum number of processes is determined by the `n` parameter and default to the number of CPUs.

    This executor is the default executor and is used when no other executor is specified.
    """

    name = "local"

    # Results are copied to the results directory and ingested only during ``join``,
    # so skipping ``join`` (queue-and-exit) would orphan completed work in scratch.
    collects_results_on_join = True

    # Diagnostics run on the solving host, so a health check there reflects where they run.
    runs_on_solve_host = True

    def __init__(
        self,
        *,
        database: Database | None = None,
        config: Config | None = None,
        n: int | None = None,
        pool: concurrent.futures.Executor | None = None,
        task_timeout: float = 6 * 60 * 60,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = Config.default()
        if database is None:
            database = Database.from_config(config, run_migrations=False)
            # A database we opened is ours to close, so it does not outlive this executor.
            weakref.finalize(self, database.close)
        self.n = n

        self.database = database
        self.config = config

        # Per-task wall-clock budget (default 6 hours, matching the Celery task_time_limit).
        # This budgets *execution* time measured from when a worker starts the task (instead of submission),
        # Diagnostics that hang past this while running are considered lost.
        # Set to ``0`` to disable.
        self.task_timeout = task_timeout

        if pool is not None:
            self.pool = pool
            if config.executor.measure_resources and getattr(pool, "_max_tasks_per_child", None) != 1:
                logger.warning(
                    "The supplied pool does not recycle its worker after every task, "
                    "so a recorded peak memory can include the footprint of an earlier execution "
                    "in the same worker"
                )
        else:
            self.pool = ProcessPoolExecutor(
                max_workers=n,
                initializer=_process_initialiser,
                # Explicitly set the context to "spawn" to avoid issues with hanging on MacOS
                mp_context=multiprocessing.get_context("spawn"),
                # rusage reports a process lifetime peak.
                # Only reuse workers when resource measurements are disabled.
                max_tasks_per_child=1 if config.executor.measure_resources else None,
            )

        # Every worker shares this process's cgroup,
        # so only a single-worker pool can attribute a cgroup reading to one execution.
        self._exclusive = _pool_is_serial(self.pool)
        self._results: list[ExecutionFuture] = []

    def run(
        self,
        definition: ExecutionDefinition,
        execution: Execution | None = None,
    ) -> None:
        """
        Run a diagnostic in process

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        execution
            A database model representing the execution of the diagnostic.
            If provided, the result will be updated in the database when completed.
        """
        submitted_at = time.time()
        future = self.pool.submit(
            _process_run,
            definition=definition,
            log_level=self.config.log_level,
            measure=self.config.executor.measure_resources,
            exclusive=self._exclusive,
        )
        self._results.append(
            ExecutionFuture(
                future=future,
                definition=definition,
                execution_id=execution.id if execution else None,
                submitted_at=submitted_at,
            )
        )

    def join(self, timeout: float) -> None:
        """
        Wait for all diagnostics to finish

        This will block until all diagnostics have completed or the timeout is reached.

        Each individual execution is also bounded by ``self.task_timeout``,
        measured from when a worker starts running it,
        so that a hung diagnostic cannot block the pool indefinitely.
        Tasks still waiting in the pool queue are never culled by this budget,
        only the overall ``timeout`` applies to them.

        Outstanding executions are always marked as failed-retryable before this method returns or raises,
        so the next solve can pick them up rather than seeing them stuck with ``successful=None``.

        Parameters
        ----------
        timeout
            Overall wall-clock timeout in seconds for the whole join.
            A non-positive value (``<= 0``) waits indefinitely.

        Raises
        ------
        TimeoutError
            If a positive overall timeout is reached
        """
        start_time = time.time()
        refresh_time = 0.5  # Time to wait between checking for completed tasks in seconds

        results = self._results
        t = LoggedProgress(
            total=len(results),
            desc="Waiting for executions to complete",
            unit="execution",
        )

        try:
            while results:
                now = time.time()

                # Iterate over a copy of the list and remove finished tasks
                for result in results[:]:
                    # Record when a worker first picks the task up.
                    # ``submitted_at`` only marks enqueue time
                    if result.started_at is None and result.future.running():
                        result.started_at = now

                    if result.future.done():
                        try:
                            execution_result = result.future.result(timeout=0)
                        except Exception as e:
                            # Something went wrong when attempting to run the execution
                            # This is likely a failure in the execution itself not the diagnostic
                            fail_future(self.database, self.config, result, detail=f"execution raised {e!r}")
                            results.remove(result)
                            raise ExecutionError(
                                f"Failed to execute {result.definition.execution_slug()!r}"
                            ) from e

                        assert execution_result is not None, "Execution result should not be None"
                        assert isinstance(execution_result, ExecutionResult), (
                            "Execution result should be of type ExecutionResult"
                        )

                        result.infer_started_at(execution_result, now)

                        # Process the result in the main process
                        # The results should be committed after each execution
                        with self.database.session.begin():
                            execution = (
                                self.database.session.get(Execution, result.execution_id)
                                if result.execution_id
                                else None
                            )
                            process_result(
                                self.config,
                                self.database,
                                execution_result,
                                execution,
                                queue_seconds=result.queue_seconds,
                            )
                        logger.debug(f"Execution completed: {result}")
                        t.update(n=1)
                        results.remove(result)
                        continue

                    # Per-task timeout: a runaway *running* diagnostic cannot block the pool forever.
                    # Cancel its future and mark the row failed-retryable.
                    # Tasks still queued (``started_at is None``) are left alone here,
                    # but may be reaped by the overall timeout.
                    if (
                        self.task_timeout > 0
                        and result.started_at is not None
                        and now - result.started_at > self.task_timeout
                    ):
                        logger.error(
                            f"Execution {result.definition.execution_slug()!r} exceeded per-task "
                            f"timeout of {self.task_timeout}s; marking failed-retryable"
                        )
                        result.future.cancel()
                        fail_future(
                            self.database,
                            self.config,
                            result,
                            detail=f"exceeded per-task timeout of {self.task_timeout}s",
                        )
                        t.update(n=1)
                        results.remove(result)

                # Break early to avoid waiting for one more sleep cycle
                if len(results) == 0:
                    break

                elapsed_time = time.time() - start_time

                # ``timeout <= 0`` means wait indefinitely (no overall deadline).
                if timeout > 0 and elapsed_time > timeout:
                    fail_outstanding(
                        self.database,
                        self.config,
                        results,
                        t,
                        detail=f"overall timeout of {timeout}s reached",
                    )
                    self.pool.shutdown(wait=False, cancel_futures=True)
                    raise TimeoutError("Not all tasks completed within the specified timeout")

                # Wait for a short time before checking for completed executions
                time.sleep(refresh_time)
        except BaseException:
            # Handle Ctrl-C and SystemExit exceptions to mark in-flight executions as retryable
            fail_outstanding(
                self.database,
                self.config,
                results,
                t,
                detail="execution was not collected (interrupted or crashed)",
            )
            self.pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            t.close()

        logger.info("All executions finished")

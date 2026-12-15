import weakref
from typing import Any

from loguru import logger

from climate_ref.config import Config
from climate_ref.database import Database
from climate_ref.executor.local import process_result
from climate_ref.models import Execution
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.executor import Executor, execute_locally


class SynchronousExecutor(Executor):
    """
    Run a diagnostic synchronously, in-process.

    This is mainly useful for debugging and testing.
    [climate_ref.executor.LocalExecutor][] is a more general purpose executor.
    """

    name = "synchronous"

    # ``join`` is a no-op, so skipping it (queue-and-exit) does not lose any work.
    collects_results_on_join = False

    # Diagnostics run on the solving host, so a health check there reflects where they run.
    runs_on_solve_host = True

    def __init__(
        self, *, database: Database | None = None, config: Config | None = None, **kwargs: Any
    ) -> None:
        if config is None:
            config = Config.default()
        if database is None:
            database = Database.from_config(config, run_migrations=False)
            # A database we opened is ours to close, so it does not outlive this executor.
            weakref.finalize(self, database.close)

        self.database = database
        self.config = config

        if self.config.executor.measure_resources:
            logger.warning(
                "The synchronous executor runs every execution in this one long-lived process, "
                "so a recorded peak memory can include the footprint of an earlier execution"
            )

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
        result = execute_locally(
            definition,
            log_level=self.config.log_level,
            measure=self.config.executor.measure_resources,
            # One execution at a time in this one process,
            # so nothing else in the cgroup is competing for the memory being measured.
            exclusive=True,
        )

        # Solver now commits the Execution row before submitting to the executor,
        # so the instance handed to ``run`` is detached and DB writes inside
        # ``handle_execution_result`` would not persist on their own. Always own
        # the transaction here for real Execution rows. Test mocks (non-ORM
        # objects) keep the legacy in-process behaviour.
        if isinstance(execution, Execution):
            with self.database.session.begin():
                attached = self.database.session.merge(execution)
                process_result(self.config, self.database, result, attached, queue_seconds=0.0)
            return

        process_result(self.config, self.database, result, execution, queue_seconds=0.0)

    def join(self, timeout: float) -> None:
        """
        Wait for all diagnostics to finish

        This returns immediately because the executor runs diagnostics synchronously.

        Parameters
        ----------
        timeout
            Timeout in seconds (Not used)
        """
        pass

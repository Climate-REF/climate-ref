import json
import pathlib
import shutil
from functools import partial

import pytest
from attrs import evolve
from sqlalchemy import select
from sqlalchemy.orm import Session

from climate_ref.executor.result_handling import (
    ExecutionFuture,
    handle_execution_result,
    ingest_execution_result,
    ingest_scalar_values,
    ingest_series_values,
    record_lost_execution,
    record_resource_usage,
    register_execution_outputs,
)
from climate_ref.models import Citation, ScalarMetricValue, SeriesMetricValue, execution_citation
from climate_ref.models.diagnostic import Diagnostic as DiagnosticModel
from climate_ref.models.execution import (
    Execution,
    ExecutionFailureReason,
    ExecutionGroup,
    ExecutionOutput,
    ResultOutputType,
)
from climate_ref.models.metric_value import MetricValueType
from climate_ref.models.provider import Provider as ProviderModel
from climate_ref_core.citations import (
    CITATIONS_FILE,
    METHOD,
    REFERENCE_DATA,
    SOFTWARE,
    CitationEntry,
    _write_citations,
    merge_citations,
    parse_citations,
)
from climate_ref_core.diagnostics import ExecutionResult
from climate_ref_core.exceptions import InvalidProviderException, ResultValidationError
from climate_ref_core.logging import EXECUTION_LOG_FILENAME
from climate_ref_core.metric_values import ScalarMetricValue as TScalar
from climate_ref_core.metric_values import SeriesMetricValue as TSeries
from climate_ref_core.output_files import copy_output_file
from climate_ref_core.pycmec.controlled_vocabulary import CV
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.resources import ResourceUsage


def test_execution_future_repr(mocker, mock_definition):
    future = ExecutionFuture(mocker.Mock(), definition=mock_definition, execution_id=7032)

    assert repr(future) == f"<ExecutionFuture {mock_definition.execution_slug()} execution_id=7032>"


@pytest.fixture
def mock_execution_result(mocker):
    mock_result = mocker.Mock(spec=Execution)
    mock_result.id = 1
    mock_result.output_fragment = "output_fragment"
    # Bound to the real implementation so the resource columns are actually written.
    # Everything else on the row stays mocked.
    mock_result.apply_resource_usage = partial(Execution.apply_resource_usage, mock_result)
    return mock_result


@pytest.fixture
def mock_definition(mocker, definition_factory):
    definition = definition_factory(
        diagnostic=mocker.Mock(**{"provider.results_exclude": ()}),
    )

    # Ensure that the output directory exists and a log file is available
    definition.output_directory.mkdir(parents=True, exist_ok=True)
    definition.to_output_path(EXECUTION_LOG_FILENAME).touch()

    return definition


@pytest.mark.filterwarnings("ignore:Unknown dimension values.*CalendarMonths.*:UserWarning")
def test_handle_execution_result_successful(
    db, config, mock_execution_result, mocker, mock_definition, test_data_dir
):
    metric_bundle_filename = pathlib.Path("bundle.json")
    result = ExecutionResult(
        definition=mock_definition, successful=True, metric_bundle_filename=metric_bundle_filename
    )

    shutil.copy(
        test_data_dir / "cmec-output" / "pr_v3-LR_0101_1x1_esmf_metrics_default_v20241023_cmec.json",
        mock_definition.to_output_path(metric_bundle_filename),
    )

    handle_execution_result(config, db, mock_execution_result, result)

    # Everything the execution wrote is copied, including the log
    results_directory = config.paths.results / mock_execution_result.output_fragment
    assert (results_directory / metric_bundle_filename).is_file()
    assert (results_directory / EXECUTION_LOG_FILENAME).is_file()
    mock_execution_result.mark_successful.assert_called_once_with(metric_bundle_filename)
    assert not mock_execution_result.execution_group.dirty

    scalars = list(db.session.execute(select(ScalarMetricValue)).scalars())
    assert scalars
    assert scalars[0].type == MetricValueType.SCALAR


@pytest.mark.filterwarnings("ignore:Unknown dimension values.*CalendarMonths.*:UserWarning")
def test_handle_execution_result_with_series(
    db, config, mock_execution_result, mocker, mock_definition, test_data_dir
):
    metric_bundle_filename = pathlib.Path("bundle.json")
    series_filename = pathlib.Path("series.json")
    result = ExecutionResult(
        definition=mock_definition,
        successful=True,
        metric_bundle_filename=metric_bundle_filename,
        series_filename=series_filename,
    )

    shutil.copy(
        test_data_dir / "cmec-output" / "pr_v3-LR_0101_1x1_esmf_metrics_default_v20241023_cmec.json",
        mock_definition.to_output_path(metric_bundle_filename),
    )

    series_data = [
        TSeries(
            dimensions={"source_id": "test1"},
            values=[1.0, 2.0, 3.0],
            index=[0, 1, 2],
            index_name="time",
            attributes={"attr": "value1"},
        )
    ]
    TSeries.dump_to_json(mock_definition.to_output_path(series_filename), series_data)

    handle_execution_result(config, db, mock_execution_result, result)

    results_directory = config.paths.results / mock_execution_result.output_fragment
    assert (results_directory / series_filename).is_file()
    mock_execution_result.mark_successful.assert_called_once_with(metric_bundle_filename)
    assert not mock_execution_result.execution_group.dirty

    scalars = list(db.session.execute(select(ScalarMetricValue)).scalars())
    assert scalars
    assert scalars[0].type == MetricValueType.SCALAR

    series = list(db.session.execute(select(SeriesMetricValue)).scalars())
    assert len(series) == 1
    assert series[0].type == MetricValueType.SERIES
    # ``kind`` is a faceted dimension, so it surfaces here alongside the provider dimensions.
    assert series[0].dimensions == {"source_id": "test1", "kind": "model"}
    assert series[0].values == [1.0, 2.0, 3.0]
    assert series[0].index == [0, 1, 2]
    assert series[0].index_name == "time"
    assert series[0].attributes == {"attr": "value1"}


def test_handle_execution_result_with_files(config, mock_execution_result, mocker, mock_definition):
    db = mocker.MagicMock()
    db.session = mocker.MagicMock(spec=Session)

    cmec_metric = CMECMetric(**CMECMetric.create_template())
    cmec_output = CMECOutput(**CMECOutput.create_template())
    cmec_output.update(
        "plots",
        short_name="example1",
        dict_content={
            "long_name": "awesome figure",
            "filename": "fig_1.jpg",
            "description": "test add plots",
        },
    )
    cmec_output.update(
        "plots",
        short_name="example2",
        dict_content={
            "long_name": "awesome figure",
            "filename": "folder/fig_2.jpg",
            "description": "test add plots",
        },
    )
    cmec_output.update(
        "html",
        short_name="index",
        dict_content={
            "long_name": "",
            "filename": "index.html",
            "description": "Landing page",
        },
    )

    result = ExecutionResult.build_from_output_bundle(
        definition=mock_definition, cmec_output_bundle=cmec_output, cmec_metric_bundle=cmec_metric
    )

    # The outputs must exist
    mock_definition.to_output_path("fig_1.jpg").touch()
    mock_definition.to_output_path("folder").mkdir()
    mock_definition.to_output_path("folder/fig_2.jpg").touch()
    mock_definition.to_output_path("index.html").touch()

    mock_result_output = mocker.patch(
        "climate_ref.executor.result_handling.ExecutionOutput.build", spec=ExecutionOutput
    )

    handle_execution_result(config, db, mock_execution_result, result)

    assert db.session.add.call_count == 3
    mock_result_output.assert_called_with(
        execution_id=mock_execution_result.id,
        output_type=ResultOutputType.HTML,
        filename="index.html",
        short_name="index",
        long_name="",
        description="Landing page",
        dimensions={},
    )
    db.session.add.assert_called_with(mock_result_output.return_value)


def test_handle_execution_result_diagnostic_failure(config, db, mock_execution_result, mock_definition):
    """A diagnostic logic error should clear dirty so the execution is not retried"""
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=False
    )

    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.DiagnosticError)
    assert not mock_execution_result.execution_group.dirty


def test_handle_execution_result_system_failure(config, db, mock_execution_result, mock_definition):
    """A system error (e.g. OOM) should leave dirty=True so the execution is retried"""
    mock_execution_result.execution_group.dirty = True
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=True
    )

    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.SystemError)
    assert mock_execution_result.execution_group.dirty


def test_handle_execution_result_ingestion_failure_leaves_dirty(
    config, db, mock_execution_result, mocker, mock_definition
):
    """A successful diagnostic whose results fail to ingest must be marked failed and retried.

    The ingestion savepoint rolls back the partial inserts,
    so reporting success here would record an execution with zero metric values
    and clear dirty, silently dropping the result.
    Instead the execution is marked failed and the group left dirty for retry.
    """
    mock_execution_result.execution_group.dirty = True
    result = ExecutionResult(
        definition=mock_definition, successful=True, metric_bundle_filename=pathlib.Path("bundle.json")
    )

    mocker.patch("climate_ref.executor.result_handling._check_copied_outputs")
    mocker.patch(
        "climate_ref.executor.result_handling.ingest_execution_result",
        side_effect=RuntimeError("boom"),
    )

    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.ResultError)
    mock_execution_result.mark_successful.assert_not_called()
    assert mock_execution_result.execution_group.dirty


def test_handle_execution_result_system_failure_respects_update_dirty_false(
    config, db, mock_execution_result, mock_definition
):
    """Reingest (update_dirty=False) must not touch the dirty flag on a retryable failure."""
    mock_execution_result.execution_group.dirty = False
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=True
    )

    handle_execution_result(config, db, mock_execution_result, result, update_dirty=False)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.SystemError)
    assert mock_execution_result.execution_group.dirty is False


def test_handle_execution_result_missing_log_file_leaves_dirty(
    config, db, mock_execution_result, mocker, definition_factory
):
    """Missing log file suggests the process was killed, so dirty should remain True"""
    definition = definition_factory(diagnostic=mocker.Mock(**{"provider.results_exclude": ()}))
    # Do NOT create the log file
    definition.output_directory.mkdir(parents=True, exist_ok=True)

    mock_execution_result.execution_group.dirty = True
    result = ExecutionResult(
        definition=definition, successful=True, metric_bundle_filename=pathlib.Path("diagnostic.json")
    )

    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.SystemError)
    assert mock_execution_result.execution_group.dirty


def test_handle_execution_result_missing_output_marks_failed(
    config, db, mock_execution_result, mock_definition
):
    """A successful result whose outputs cannot be copied must fail, not raise.

    Raising here aborts the whole result-collection loop and strands every
    sibling execution in the batch at successful=None, so the missing output is
    treated as a per-execution failure instead.
    """
    result = ExecutionResult(
        definition=mock_definition, successful=True, metric_bundle_filename=pathlib.Path("diagnostic.json")
    )

    # The metric bundle is absent from scratch, so the copy check really
    # raises FileNotFoundError (not mocked).
    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.ResultError)
    mock_execution_result.mark_successful.assert_not_called()


def _results_log(config, execution):
    return config.paths.results / execution.output_fragment / EXECUTION_LOG_FILENAME


def test_failure_appends_trailer_to_results_log(config, db, mock_execution_result, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=False
    )

    handle_execution_result(config, db, mock_execution_result, result)

    trailer = _results_log(config, mock_execution_result).read_text()
    assert "REF: execution failed (diagnostic_error): the diagnostic reported failure" in trailer


def test_failure_trailer_uses_supplied_detail(config, db, mock_execution_result, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=True
    )

    handle_execution_result(config, db, mock_execution_result, result, detail="per-task timeout")

    trailer = _results_log(config, mock_execution_result).read_text()
    assert "REF: execution failed (system_error): per-task timeout" in trailer


def test_failure_trailer_is_written_on_reingest(config, db, mock_execution_result, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=True
    )

    handle_execution_result(config, db, mock_execution_result, result, update_dirty=False)

    assert "REF: execution failed" in _results_log(config, mock_execution_result).read_text()


def test_missing_log_creates_results_log_with_trailer(
    config, db, mock_execution_result, mocker, definition_factory
):
    definition = definition_factory(diagnostic=mocker.Mock(**{"provider.results_exclude": ()}))
    definition.output_directory.mkdir(parents=True, exist_ok=True)
    result = ExecutionResult(
        definition=definition, successful=True, metric_bundle_filename=pathlib.Path("diagnostic.json")
    )

    handle_execution_result(config, db, mock_execution_result, result)

    trailer = _results_log(config, mock_execution_result).read_text()
    assert "REF: execution failed (system_error)" in trailer
    assert "log file" in trailer


def test_output_copy_failure_trailer(config, db, mock_execution_result, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=True, metric_bundle_filename=pathlib.Path("diagnostic.json")
    )

    handle_execution_result(config, db, mock_execution_result, result)

    assert "could not copy outputs" in _results_log(config, mock_execution_result).read_text()


def test_ingest_failure_trailer(config, db, mock_execution_result, mocker, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=True, metric_bundle_filename=pathlib.Path("bundle.json")
    )
    mocker.patch("climate_ref.executor.result_handling._check_copied_outputs")
    mocker.patch(
        "climate_ref.executor.result_handling.ingest_execution_result", side_effect=RuntimeError("boom")
    )

    handle_execution_result(config, db, mock_execution_result, result)

    trailer = _results_log(config, mock_execution_result).read_text()
    assert "could not ingest results" in trailer
    assert "boom" in trailer


def test_failure_trailer_never_raises(config, db, mock_execution_result, mocker, mock_definition):
    result = ExecutionResult(
        definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=False
    )
    # A file where the results directory should be makes the trailer unwritable
    blocker = config.paths.results / mock_execution_result.output_fragment
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("not a directory")

    handle_execution_result(config, db, mock_execution_result, result)

    mock_execution_result.mark_failed.assert_called_once()


class TestCopiedOutputs:
    """Everything an execution wrote is copied to results, but only the bundle outputs are registered"""

    @pytest.fixture
    def scratch_files(self, mock_definition):
        mock_definition.diagnostic.provider.results_exclude = ("preproc/*", "*/resource_usage.txt")
        for name in ("run/log.txt", "run/resource_usage.txt", "preproc/tas.nc", "plots/partial.png"):
            path = mock_definition.to_output_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        return mock_definition

    @staticmethod
    def _results(config, execution):
        directory = config.paths.results / execution.output_fragment
        return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}

    @pytest.mark.parametrize("retryable", [True, False])
    def test_failure_copies_partial_outputs(
        self, config, db, mock_execution_result, scratch_files, retryable
    ):
        result = ExecutionResult(
            definition=scratch_files, successful=False, metric_bundle_filename=None, retryable=retryable
        )

        handle_execution_result(config, db, mock_execution_result, result)

        assert self._results(config, mock_execution_result) == {
            EXECUTION_LOG_FILENAME,
            "run/log.txt",
            "plots/partial.png",
        }
        assert "REF: execution failed" in _results_log(config, mock_execution_result).read_text()

    def test_missing_log_copies_partial_outputs(self, config, db, mock_execution_result, scratch_files):
        scratch_files.to_output_path(EXECUTION_LOG_FILENAME).unlink()
        result = ExecutionResult(definition=scratch_files, successful=False, metric_bundle_filename=None)

        handle_execution_result(config, db, mock_execution_result, result)

        assert self._results(config, mock_execution_result) == {
            EXECUTION_LOG_FILENAME,
            "run/log.txt",
            "plots/partial.png",
        }

    def test_missing_output_copies_partial_outputs(self, config, db, mock_execution_result, scratch_files):
        result = ExecutionResult(
            definition=scratch_files, successful=True, metric_bundle_filename=pathlib.Path("diagnostic.json")
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.ResultError)
        assert "run/log.txt" in self._results(config, mock_execution_result)

    def test_success_copies_unreferenced_files(self, config, mock_execution_result, mocker, scratch_files):
        db = mocker.MagicMock()
        db.session = mocker.MagicMock(spec=Session)
        cmec_output = CMECOutput(**CMECOutput.create_template())
        cmec_output.update(
            "plots",
            short_name="partial",
            dict_content={"long_name": "", "filename": "plots/partial.png", "description": ""},
        )
        result = ExecutionResult.build_from_output_bundle(
            definition=scratch_files,
            cmec_output_bundle=cmec_output,
            cmec_metric_bundle=CMECMetric(**CMECMetric.create_template()),
        )
        mock_result_output = mocker.patch(
            "climate_ref.executor.result_handling.ExecutionOutput.build", spec=ExecutionOutput
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_successful.assert_called_once()
        assert self._results(config, mock_execution_result) == {
            EXECUTION_LOG_FILENAME,
            "diagnostic.json",
            "output.json",
            "series.json",
            "run/log.txt",
            "plots/partial.png",
        }
        # Only the file the output bundle references is registered
        assert mock_result_output.call_count == 1

    @pytest.mark.parametrize("error", [KeyError("gone"), InvalidProviderException("gone", "not installed")])
    def test_unresolved_provider_fails_success(
        self, config, mock_execution_result, mocker, scratch_files, error
    ):
        # Without the provider, its exclusions are unknown, so nothing is copied or ingested
        type(scratch_files.diagnostic).provider = mocker.PropertyMock(side_effect=error)
        db = mocker.MagicMock()
        db.session = mocker.MagicMock(spec=Session)
        result = ExecutionResult.build_from_output_bundle(
            definition=scratch_files,
            cmec_output_bundle=CMECOutput(**CMECOutput.create_template()),
            cmec_metric_bundle=CMECMetric(**CMECMetric.create_template()),
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.ResultError)
        mock_execution_result.mark_successful.assert_not_called()
        assert self._results(config, mock_execution_result) == {EXECUTION_LOG_FILENAME}
        assert "could not copy outputs" in _results_log(config, mock_execution_result).read_text()

    def test_unresolved_provider_still_records_failure(
        self, config, db, mock_execution_result, mocker, scratch_files
    ):
        type(scratch_files.diagnostic).provider = mocker.PropertyMock(side_effect=KeyError("gone"))
        result = ExecutionResult(definition=scratch_files, successful=False, metric_bundle_filename=None)

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.DiagnosticError)
        assert self._results(config, mock_execution_result) == {EXECUTION_LOG_FILENAME}

    def test_lost_execution_with_unresolved_provider_still_fails(
        self, config, mock_execution_result, mocker, scratch_files
    ):
        mocker.patch(
            "climate_ref.executor.result_handling.resolve_diagnostic",
            side_effect=InvalidProviderException("gone", "not installed"),
        )

        record_lost_execution(config, mock_execution_result, "worker lost")

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.SystemError)
        assert self._results(config, mock_execution_result) == {EXECUTION_LOG_FILENAME}

    def test_excluded_referenced_file_fails_execution(
        self, config, mock_execution_result, mocker, scratch_files
    ):
        # The provider excludes a file that the output bundle references
        scratch_files.diagnostic.provider.results_exclude = ("plots/*",)
        db = mocker.MagicMock()
        db.session = mocker.MagicMock(spec=Session)
        cmec_output = CMECOutput(**CMECOutput.create_template())
        cmec_output.update(
            "plots",
            short_name="partial",
            dict_content={"long_name": "", "filename": "plots/partial.png", "description": ""},
        )
        result = ExecutionResult.build_from_output_bundle(
            definition=scratch_files,
            cmec_output_bundle=cmec_output,
            cmec_metric_bundle=CMECMetric(**CMECMetric.create_template()),
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.ResultError)
        mock_execution_result.mark_successful.assert_not_called()
        assert "plots/partial.png" not in self._results(config, mock_execution_result)
        trailer = _results_log(config, mock_execution_result).read_text()
        assert "could not copy outputs" in trailer
        assert "plots/partial.png" in trailer

    def test_symlinks_are_not_copied(self, config, db, mock_execution_result, scratch_files):
        link = scratch_files.to_output_path("run/link.txt")
        link.symlink_to(scratch_files.to_output_path("run/log.txt"))
        result = ExecutionResult(definition=scratch_files, successful=False, metric_bundle_filename=None)

        handle_execution_result(config, db, mock_execution_result, result)

        assert "run/log.txt" in self._results(config, mock_execution_result)
        assert "run/link.txt" not in self._results(config, mock_execution_result)

    def test_lost_execution_copies_partial_outputs(
        self, config, mock_execution_result, mocker, scratch_files
    ):
        mocker.patch(
            "climate_ref.executor.result_handling.resolve_diagnostic", return_value=scratch_files.diagnostic
        )

        record_lost_execution(config, mock_execution_result, "worker lost")

        mock_execution_result.mark_failed.assert_called_once_with(ExecutionFailureReason.SystemError)
        assert self._results(config, mock_execution_result) == {
            EXECUTION_LOG_FILENAME,
            "run/log.txt",
            "plots/partial.png",
        }


@pytest.fixture
def resource_usage():
    return ResourceUsage(
        wall_seconds=12.5,
        cpu_seconds=41.0,
        peak_memory_bytes=8 * 1024**3,
        memory_source="cgroup",
        cgroup_peak_bytes=8 * 1024**3,
        proc_tree_peak_bytes=6 * 1024**3,
        memory_limit_bytes=40 * 1024**3,
        cpu_limit=4.0,
        exclusive=True,
        context={"host": "gus", "cpu_count": 8},
    )


def _assert_usage_persisted(execution, usage):
    assert execution.wall_seconds == usage.wall_seconds
    assert execution.cpu_seconds == usage.cpu_seconds
    assert execution.peak_memory_bytes == usage.peak_memory_bytes
    assert execution.memory_source == usage.memory_source
    assert execution.memory_limit_bytes == usage.memory_limit_bytes
    assert execution.cpu_limit == usage.cpu_limit
    assert execution.resources_exclusive == usage.exclusive
    assert execution.resource_context == usage.context


class TestResourceUsagePersistence:
    """The measurements must survive every path through ``handle_execution_result``."""

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*CalendarMonths.*:UserWarning")
    def test_successful_result_persists_every_field(
        self, db, config, mock_execution_result, mocker, mock_definition, test_data_dir, resource_usage
    ):
        metric_bundle_filename = pathlib.Path("bundle.json")
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=metric_bundle_filename,
            resource_usage=resource_usage,
        )
        shutil.copy(
            test_data_dir / "cmec-output" / "pr_v3-LR_0101_1x1_esmf_metrics_default_v20241023_cmec.json",
            mock_definition.to_output_path(metric_bundle_filename),
        )
        mocker.patch("climate_ref.executor.result_handling._check_copied_outputs")

        handle_execution_result(config, db, mock_execution_result, result, queue_seconds=3.25)

        mock_execution_result.mark_successful.assert_called_once()
        _assert_usage_persisted(mock_execution_result, resource_usage)
        assert mock_execution_result.queue_seconds == 3.25

    @pytest.mark.parametrize("retryable", [True, False])
    def test_failed_result_still_persists_every_field(
        self, config, db, mock_execution_result, mock_definition, resource_usage, retryable
    ):
        """The run that hit the ceiling is the one worth measuring.

        Every failure path returns early,
        so an assignment placed after any of them would drop exactly these rows.
        """
        result = ExecutionResult(
            definition=mock_definition,
            successful=False,
            metric_bundle_filename=None,
            retryable=retryable,
            resource_usage=resource_usage,
        )

        handle_execution_result(config, db, mock_execution_result, result, queue_seconds=1.5)

        mock_execution_result.mark_failed.assert_called_once()
        _assert_usage_persisted(mock_execution_result, resource_usage)
        assert mock_execution_result.queue_seconds == 1.5

    def test_missing_log_file_still_persists_every_field(
        self, config, db, mock_execution_result, mocker, definition_factory, resource_usage
    ):
        """The earliest early return, taken before the log file is even found."""
        definition = definition_factory(diagnostic=mocker.Mock(**{"provider.results_exclude": ()}))
        definition.output_directory.mkdir(parents=True, exist_ok=True)

        result = ExecutionResult(
            definition=definition,
            successful=True,
            metric_bundle_filename=pathlib.Path("diagnostic.json"),
            resource_usage=resource_usage,
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once()
        _assert_usage_persisted(mock_execution_result, resource_usage)

    def test_missing_output_still_persists_every_field(
        self, config, db, mock_execution_result, mock_definition, resource_usage
    ):
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=pathlib.Path("diagnostic.json"),
            resource_usage=resource_usage,
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once()
        _assert_usage_persisted(mock_execution_result, resource_usage)

    def test_ingestion_failure_still_persists_every_field(
        self, config, db, mock_execution_result, mocker, mock_definition, resource_usage
    ):
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=pathlib.Path("bundle.json"),
            resource_usage=resource_usage,
        )
        mocker.patch("climate_ref.executor.result_handling._check_copied_outputs")
        mocker.patch(
            "climate_ref.executor.result_handling.ingest_execution_result",
            side_effect=RuntimeError("boom"),
        )

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_failed.assert_called_once()
        _assert_usage_persisted(mock_execution_result, resource_usage)

    def test_no_measurement_leaves_the_columns_untouched(
        self, config, db, mock_execution_result, mock_definition
    ):
        execution = Execution(execution_group_id=1, dataset_hash="hash", output_fragment="fragment")
        result = ExecutionResult(
            definition=mock_definition, successful=False, metric_bundle_filename=None, retryable=False
        )

        record_resource_usage(execution, result.resource_usage, None)

        assert execution.wall_seconds is None
        assert execution.cpu_seconds is None
        assert execution.peak_memory_bytes is None
        assert execution.memory_source is None
        assert execution.memory_limit_bytes is None
        assert execution.cpu_limit is None
        assert execution.resources_exclusive is None
        assert execution.queue_seconds is None
        assert execution.resource_context is None

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*CalendarMonths.*:UserWarning")
    def test_a_broken_measurement_does_not_fail_ingest(
        self, db, config, mock_execution_result, mocker, mock_definition, test_data_dir
    ):
        """Measurement is diagnostic metadata, so it must never take the pipeline down."""

        class BrokenUsage:
            @property
            def wall_seconds(self):
                raise RuntimeError("boom")

        metric_bundle_filename = pathlib.Path("bundle.json")
        result = evolve(
            ExecutionResult(
                definition=mock_definition,
                successful=True,
                metric_bundle_filename=metric_bundle_filename,
            ),
            resource_usage=BrokenUsage(),
        )
        shutil.copy(
            test_data_dir / "cmec-output" / "pr_v3-LR_0101_1x1_esmf_metrics_default_v20241023_cmec.json",
            mock_definition.to_output_path(metric_bundle_filename),
        )
        mocker.patch("climate_ref.executor.result_handling._check_copied_outputs")

        handle_execution_result(config, db, mock_execution_result, result)

        mock_execution_result.mark_successful.assert_called_once()
        scalars = list(db.session.execute(select(ScalarMetricValue)).scalars())
        assert scalars

    def test_an_unusable_value_writes_none_of_the_fields(self, resource_usage):
        """A value the column cannot store would otherwise only raise at flush."""
        execution = Execution(execution_group_id=1, dataset_hash="hash", output_fragment="fragment")

        record_resource_usage(execution, evolve(resource_usage, peak_memory_bytes="enormous"), 2.0)

        assert execution.wall_seconds is None
        assert execution.peak_memory_bytes is None
        # The latency is written independently of the measurements.
        assert execution.queue_seconds == 2.0


class TestExecutionFutureQueueSeconds:
    def test_none_until_a_start_is_observed(self, mocker):
        future = ExecutionFuture(mocker.Mock(), definition=mocker.Mock(), submitted_at=100.0)

        assert future.queue_seconds is None

    def test_measured_from_submission_to_start(self, mocker):
        future = ExecutionFuture(
            mocker.Mock(), definition=mocker.Mock(), submitted_at=100.0, started_at=104.5
        )

        assert future.queue_seconds == pytest.approx(4.5)


@pytest.mark.parametrize("is_relative", [True, False])
@pytest.mark.parametrize("filename", ("bundle.zip", "nested/bundle.zip"))
def test_copy_file_to_results_success(filename, is_relative, tmp_path):
    scratch_directory = (tmp_path / "scratch").resolve()
    results_directory = (tmp_path / "executions").resolve()
    fragment = "output_fragment"

    scratch_filename = scratch_directory / fragment / filename
    scratch_filename.parent.mkdir(parents=True, exist_ok=True)
    scratch_filename.touch()

    if is_relative:
        copy_output_file(scratch_directory, results_directory, fragment, filename)
    else:
        copy_output_file(
            scratch_directory, results_directory, fragment, scratch_directory / fragment / filename
        )

    assert (results_directory / fragment / filename).exists()


def test_copy_file_to_results_file_not_found(mocker):
    scratch_directory = pathlib.Path("/scratch")
    results_directory = pathlib.Path("/executions")
    fragment = "output_fragment"
    filename = "bundle.zip"

    mocker.patch("pathlib.Path.exists", return_value=False)

    with pytest.raises(
        FileNotFoundError, match=f"Could not find {filename} in {scratch_directory / fragment}"
    ):
        copy_output_file(scratch_directory, results_directory, fragment, filename)


SAMPLE_SERIES = [
    TSeries(
        dimensions={"source_id": "test-model"},
        values=[1.0, 2.0, 3.0],
        index=[0, 1, 2],
        index_name="time",
        attributes={"units": "K"},
    )
]


@pytest.fixture
def _ingestion_db(db, config):
    """Set up a database with an execution group and execution for ingestion tests."""
    with db.session.begin():
        provider_model = ProviderModel(name="mock_provider", slug="mock_provider", version="v0.1.0")
        db.session.add(provider_model)
        db.session.flush()

        diag_model = DiagnosticModel(
            name="mock",
            slug="mock",
            provider_id=provider_model.id,
        )
        db.session.add(diag_model)
        db.session.flush()

        eg = ExecutionGroup(
            key="test-key",
            diagnostic_id=diag_model.id,
            selectors={"cmip6": [["source_id", "ACCESS-ESM1-5"], ["variable_id", "tas"]]},
            dirty=False,
        )
        db.session.add(eg)
        db.session.flush()

        execution = Execution(
            execution_group_id=eg.id,
            successful=True,
            output_fragment="mock_provider/mock/abc123",
            dataset_hash="hash1",
        )
        db.session.add(execution)
        db.session.flush()

    return db


@pytest.fixture
def ingestion_execution(_ingestion_db):
    """Get the execution object from the ingestion DB fixture."""
    return _ingestion_db.session.query(Execution).one()


@pytest.fixture
def scratch_dir_with_data(config, ingestion_execution):
    """Create a scratch directory with CMEC files containing actual metric/output data."""
    scratch_dir = config.paths.scratch / ingestion_execution.output_fragment
    scratch_dir.mkdir(parents=True, exist_ok=True)

    (scratch_dir / "diagnostic.json").write_text(
        json.dumps(
            {
                "DIMENSIONS": {
                    "json_structure": ["source_id", "metric"],
                    "source_id": {"test-model": {}},
                    "metric": {"rmse": {}},
                },
                "RESULTS": {"test-model": {"rmse": 42.0}},
            }
        )
    )

    (scratch_dir / "plot.png").write_bytes(b"fake png")
    (scratch_dir / "output.json").write_text(
        json.dumps(
            {
                "index": "index.html",
                "provenance": {"environment": {}, "modeldata": [], "obsdata": {}, "log": "cmec_output.log"},
                "data": {},
                "plots": {"test_plot": {"filename": "plot.png", "long_name": "Test Plot", "description": ""}},
                "html": {},
                "metrics": None,
                "diagnostics": {},
            }
        )
    )

    TSeries.dump_to_json(scratch_dir / "series.json", SAMPLE_SERIES)
    (scratch_dir / "out.log").write_text("Execution log from original run\n")

    return scratch_dir


@pytest.fixture
def mock_result_factory(mocker):
    """Factory to create mock ExecutionResult objects with sensible defaults."""

    def _create(
        output_dir,
        *,
        output_bundle_filename=pathlib.Path("output.json"),
        series_filename=pathlib.Path("series.json"),
    ):
        mock_result = mocker.Mock(spec=ExecutionResult)
        mock_result.definition.diagnostic.provider.results_exclude = ()
        mock_result.successful = True
        mock_result.metric_bundle_filename = pathlib.Path("diagnostic.json")
        mock_result.output_bundle_filename = output_bundle_filename
        mock_result.series_filename = series_filename
        mock_result.retryable = False
        mock_result.to_output_path = lambda f: output_dir / f if f else output_dir
        mock_result.as_relative_path = pathlib.Path
        return mock_result

    return _create


class TestRegisterExecutionOutputs:
    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_registers_outputs_in_db(self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data):
        """Should register output entries from the bundle into the database."""
        bundle_path = scratch_dir_with_data / "output.json"
        cmec_output_bundle = CMECOutput.load_from_json(bundle_path)

        register_execution_outputs(
            _ingestion_db,
            ingestion_execution,
            cmec_output_bundle.plots,
            output_type=ResultOutputType.Plot,
            base_path=scratch_dir_with_data,
        )
        _ingestion_db.session.commit()

        outputs = (
            _ingestion_db.session.query(ExecutionOutput).filter_by(execution_id=ingestion_execution.id).all()
        )
        assert len(outputs) >= 1
        assert any(o.short_name == "test_plot" for o in outputs)


class TestIngestScalarValues:
    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_scalar_values(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """Should ingest scalar metric values from a real CMEC bundle."""
        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_scalar_values(database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv)
        _ingestion_db.session.commit()

        scalars = (
            _ingestion_db.session.query(ScalarMetricValue)
            .filter_by(execution_id=ingestion_execution.id)
            .all()
        )
        assert len(scalars) >= 1
        assert scalars[0].value == 42.0


class TestIngestSeriesValues:
    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_series_values(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """Should ingest series metric values from a real series file."""
        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_series_values(database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv)
        _ingestion_db.session.commit()

        series = (
            _ingestion_db.session.query(SeriesMetricValue)
            .filter_by(execution_id=ingestion_execution.id)
            .all()
        )
        assert len(series) >= 1


class TestIngestKind:
    """Ingest-time handling of the metric-value ``kind`` role signal."""

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_series_persists_kind(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """A series defaults to kind ``model`` and that role is persisted."""
        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_series_values(database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv)
        _ingestion_db.session.commit()

        series = (
            _ingestion_db.session.query(SeriesMetricValue)
            .filter_by(execution_id=ingestion_execution.id)
            .all()
        )
        assert len(series) == 1
        assert series[0].kind == "model"
        assert series[0].reference_id is None

    def test_ingest_series_rejects_invalid_kind(
        self,
        config,
        _ingestion_db,
        ingestion_execution,
        scratch_dir_with_data,
        mock_result_factory,
        mocker,
    ):
        """A series whose kind is not a known role is rejected hard, not warned."""
        bad = TSeries(dimensions={"source_id": "m"}, values=[1.0], index=[0], index_name="time")
        # Bypass the pydantic Literal to simulate a non-conforming value reaching ingest.
        bad.kind = "bogus"
        mocker.patch.object(TSeries, "load_from_json", return_value=[bad])

        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        with pytest.raises(ResultValidationError, match="Invalid metric-value kind"):
            ingest_series_values(
                database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv
            )

    def test_ingest_scalar_rejects_invalid_kind(
        self,
        config,
        _ingestion_db,
        ingestion_execution,
        scratch_dir_with_data,
        mock_result_factory,
        mocker,
    ):
        """A scalar whose kind is not a known role is rejected hard, not warned."""
        bad = TScalar(dimensions={"source_id": "m"}, value=1.0)
        # Bypass the pydantic Literal to simulate a non-conforming value reaching ingest.
        bad.kind = "bogus"
        bundle = CMECMetric(**CMECMetric.create_template())
        mocker.patch("climate_ref.executor.result_handling.CMECMetric.load_from_json", return_value=bundle)
        mocker.patch.object(CMECMetric, "iter_results", return_value=[bad])

        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        with pytest.raises(ResultValidationError, match="Invalid metric-value kind"):
            ingest_scalar_values(
                database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv
            )

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_series_reference_id_is_deterministic(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """Identical reference payloads share a reference_id; different ones differ; models have none."""
        ref_a1 = TSeries(
            dimensions={"reference_source_id": "HadISST"},
            kind="reference",
            values=[1.0, 2.0],
            index=[0, 1],
            index_name="time",
        )
        ref_a2 = TSeries(
            dimensions={"reference_source_id": "HadISST"},
            kind="reference",
            values=[1.0, 2.0],
            index=[0, 1],
            index_name="time",
        )
        ref_b = TSeries(
            dimensions={"reference_source_id": "HadISST"},
            kind="reference",
            values=[9.0, 9.0],
            index=[0, 1],
            index_name="time",
        )
        model = TSeries(
            dimensions={"source_id": "CanESM5"},
            values=[1.0, 2.0],
            index=[0, 1],
            index_name="time",
        )
        TSeries.dump_to_json(scratch_dir_with_data / "series.json", [ref_a1, ref_a2, ref_b, model])

        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_series_values(database=_ingestion_db, result=mock_result, execution=ingestion_execution, cv=cv)
        _ingestion_db.session.commit()

        series = (
            _ingestion_db.session.query(SeriesMetricValue)
            .filter_by(execution_id=ingestion_execution.id)
            .all()
        )
        a_ids = [s.reference_id for s in series if s.kind == "reference" and s.values == [1.0, 2.0]]
        b_ids = [s.reference_id for s in series if s.kind == "reference" and s.values == [9.0, 9.0]]
        model_rows = [s for s in series if s.kind == "model"]

        assert len(a_ids) == 2
        assert a_ids[0] is not None
        assert a_ids[0] == a_ids[1]
        assert b_ids[0] != a_ids[0]
        assert len(model_rows) == 1
        assert model_rows[0].reference_id is None


class TestIngestExecutionResult:
    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_with_all_outputs(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """Should ingest scalars, series, and register outputs in one call."""
        mock_result = mock_result_factory(scratch_dir_with_data)
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_execution_result(
            _ingestion_db,
            ingestion_execution,
            mock_result,
            cv,
            output_base_path=scratch_dir_with_data,
        )
        _ingestion_db.session.commit()

        execution_id = ingestion_execution.id

        scalars = _ingestion_db.session.query(ScalarMetricValue).filter_by(execution_id=execution_id).all()
        assert len(scalars) >= 1, "Should have ingested scalar values"
        assert scalars[0].value == 42.0

        series = _ingestion_db.session.query(SeriesMetricValue).filter_by(execution_id=execution_id).all()
        assert len(series) >= 1, "Should have ingested series values"

        outputs = _ingestion_db.session.query(ExecutionOutput).filter_by(execution_id=execution_id).all()
        assert len(outputs) >= 1, "Should have registered outputs"
        assert any(o.short_name == "test_plot" for o in outputs)

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingest_without_optional_outputs(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        """Should work with no output_bundle and no series."""
        mock_result = mock_result_factory(
            scratch_dir_with_data, output_bundle_filename=None, series_filename=None
        )
        cv = CV.load(config.paths.dimensions_cv_resource)

        ingest_execution_result(
            _ingestion_db,
            ingestion_execution,
            mock_result,
            cv,
            output_base_path=scratch_dir_with_data,
        )
        _ingestion_db.session.commit()

        execution_id = ingestion_execution.id

        scalars = _ingestion_db.session.query(ScalarMetricValue).filter_by(execution_id=execution_id).all()
        assert len(scalars) >= 1, "Should still ingest scalar values"

        series = _ingestion_db.session.query(SeriesMetricValue).filter_by(execution_id=execution_id).all()
        assert len(series) == 0, "Should have no series values"

        outputs = _ingestion_db.session.query(ExecutionOutput).filter_by(execution_id=execution_id).all()
        assert len(outputs) == 0, "Should have no registered outputs"


class TestInferStartedAt:
    """Back-filling the start of a task that finished between two polls."""

    def _future(self, mocker, submitted_at=1000.0, started_at=None):
        return ExecutionFuture(
            future=mocker.Mock(),
            definition=mocker.Mock(),
            submitted_at=submitted_at,
            started_at=started_at,
        )

    def test_places_the_start_using_the_measured_wall_time(self, mocker, mock_definition, resource_usage):
        # A short task can be submitted and finish without a poll ever seeing it running,
        # which is exactly when the queue latency would otherwise be lost.
        future = self._future(mocker)
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=None,
            resource_usage=resource_usage,
        )

        future.infer_started_at(result, observed_at=1020.0)

        assert future.started_at == 1020.0 - resource_usage.wall_seconds
        assert future.queue_seconds == pytest.approx(1020.0 - resource_usage.wall_seconds - 1000.0)

    def test_leaves_an_observed_start_alone(self, mocker, mock_definition, resource_usage):
        future = self._future(mocker, started_at=1005.0)
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=None,
            resource_usage=resource_usage,
        )

        future.infer_started_at(result, observed_at=1020.0)

        assert future.started_at == 1005.0

    def test_never_places_the_start_before_submission(self, mocker, mock_definition, resource_usage):
        # A worker clock running behind the submitter's would otherwise yield a negative wait.
        future = self._future(mocker)
        result = ExecutionResult(
            definition=mock_definition,
            successful=True,
            metric_bundle_filename=None,
            resource_usage=evolve(resource_usage, wall_seconds=10_000.0),
        )

        future.infer_started_at(result, observed_at=1020.0)

        assert future.started_at == 1000.0
        assert future.queue_seconds == 0.0

    def test_unmeasured_result_leaves_the_start_unknown(self, mocker, mock_definition):
        future = self._future(mocker)
        result = ExecutionResult(definition=mock_definition, successful=False, metric_bundle_filename=None)

        future.infer_started_at(result, observed_at=1020.0)

        assert future.started_at is None
        assert future.queue_seconds is None


_ILAMB_REFERENCES = """@ARTICLE{Harris2014,
  title = {Updated high-resolution grids of monthly climatic observations},
  doi = { https://doi.org/10.1002/joc.3711}
}
@ARTICLE{Wang2021a,
  title = "Global Multi-layer Soil Moisture"
}"""


def _record_citations(scratch_dir):
    """Write a citations.bib as a worker does, and name it in the output bundle."""
    entries = [
        CitationEntry.for_software("climate-ref==0.20.5", doi="10.5281/zenodo.15103441"),
        CitationEntry.for_software("ilamb3==2026.6.15"),
        CitationEntry.from_doi("10.1029/2018MS001354", METHOD),
        *parse_citations(_ILAMB_REFERENCES, REFERENCE_DATA),
    ]
    _write_citations(scratch_dir, merge_citations(entries))
    bundle = json.loads((scratch_dir / "output.json").read_text())
    bundle["provenance"][OutputCV.CITATIONS.value] = CITATIONS_FILE
    (scratch_dir / "output.json").write_text(json.dumps(bundle))


def _execution_citations(session, execution_id):
    return sorted(
        session.execute(
            select(Citation.key, Citation.kind, Citation.version, Citation.url)
            .join(execution_citation, execution_citation.c.citation_id == Citation.id)
            .where(execution_citation.c.execution_id == execution_id)
        ).all()
    )


class TestIngestCitations:
    EXPECTED: tuple[tuple[str, str, str | None, str | None], ...] = (
        ("Wang2021a", REFERENCE_DATA, None, None),
        ("doi:10.1002/joc.3711", REFERENCE_DATA, None, None),
        ("doi:10.1029/2018ms001354", METHOD, None, None),
        # The software's declared DOI is kept as its URL, for ``ref citations resolve``
        ("software:climate-ref==0.20.5", SOFTWARE, "0.20.5", "https://doi.org/10.5281/zenodo.15103441"),
        ("software:ilamb3==2026.6.15", SOFTWARE, "2026.6.15", None),
    )

    def _ingest(self, db, execution, scratch_dir, mock_result_factory, config):
        ingest_execution_result(
            db,
            execution,
            mock_result_factory(scratch_dir),
            CV.load(config.paths.dimensions_cv_resource),
            output_base_path=scratch_dir,
        )
        db.session.commit()

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_entries_are_stored_and_linked(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        _record_citations(scratch_dir_with_data)
        # Already looked up: its details are kept
        _ingestion_db.session.add(
            Citation(key="doi:10.1029/2018ms001354", kind=METHOD, doi="10.1029/2018ms001354", title="ILAMB")
        )
        _ingestion_db.session.commit()

        self._ingest(_ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory, config)

        session = _ingestion_db.session
        assert _execution_citations(session, ingestion_execution.id) == list(self.EXPECTED)
        ilamb = session.execute(
            select(Citation).where(Citation.key == "doi:10.1029/2018ms001354")
        ).scalar_one()
        assert ilamb.title == "ILAMB"
        assert ilamb.resolved_at is None
        software = session.execute(
            select(Citation).where(Citation.key.startswith("software:ilamb3"))
        ).scalar_one()
        assert software.bibtex.startswith("@software{software:ilamb3==2026.6.15,")
        harris = session.execute(select(Citation).where(Citation.key == "doi:10.1002/joc.3711")).scalar_one()
        assert harris.doi == "10.1002/joc.3711"
        assert harris.title == "Updated high-resolution grids of monthly climatic observations"

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_reingest_links_the_new_execution(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        _record_citations(scratch_dir_with_data)
        self._ingest(_ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory, config)
        with _ingestion_db.session.begin():
            reingested = Execution(
                execution_group_id=ingestion_execution.execution_group_id,
                successful=True,
                output_fragment="mock_provider/mock/def456",
                dataset_hash="hash1",
            )
            _ingestion_db.session.add(reingested)

        self._ingest(_ingestion_db, reingested, scratch_dir_with_data, mock_result_factory, config)

        session = _ingestion_db.session
        assert _execution_citations(session, reingested.id) == list(self.EXPECTED)
        assert _execution_citations(session, ingestion_execution.id) == list(self.EXPECTED)
        assert session.query(Citation).count() == len(self.EXPECTED)

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_missing_file_does_not_fail_ingest(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        _record_citations(scratch_dir_with_data)
        (scratch_dir_with_data / CITATIONS_FILE).unlink()

        self._ingest(_ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory, config)

        session = _ingestion_db.session
        assert session.query(ScalarMetricValue).filter_by(execution_id=ingestion_execution.id).count() >= 1
        assert _execution_citations(session, ingestion_execution.id) == []

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_bundle_without_citations(
        self, config, _ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory
    ):
        self._ingest(_ingestion_db, ingestion_execution, scratch_dir_with_data, mock_result_factory, config)

        assert _ingestion_db.session.query(Citation).count() == 0

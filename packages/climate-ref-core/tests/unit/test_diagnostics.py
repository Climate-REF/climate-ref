import json
import re
import uuid
from pathlib import Path

import pandas as pd
import pytest
from attr import evolve

from climate_ref_core.citations import CITATIONS_FILE
from climate_ref_core.datasets import (
    DatasetCollection,
    ExecutionDatasetCollection,
    FacetFilter,
    SourceDatasetType,
)
from climate_ref_core.diagnostics import (
    CommandLineDiagnostic,
    DataRequirement,
    Diagnostic,
    ExecutionDefinition,
    ExecutionResult,
    ensure_relative_path,
)
from climate_ref_core.provenance import STEP_LOG, ProvenanceStep, read_run_uuid, read_step_log
from climate_ref_core.providers import CommandLineDiagnosticProvider, DiagnosticProvider
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.software_environment import SoftwareEnvironment


@pytest.fixture
def cmec_right_output_dict():
    return {
        "provenance": {
            "environment": {
                "OS": "LINUX",
                "Package": "ILAMB",
                "Machine": "Frontier",
                "Variable": "Biomass",
            },
            "modeldata": ["./modeldata", "./othermodels"],
            "obsdata": {
                "GlobalCarbon": {
                    "version": "5.1",
                    "title": "Global forest live biomass carbon",
                },
                "NBCD2000": {
                    "version": "unknown",
                    "name": "National Biomass and Carbon data set for the Year 2000",
                },
            },
            "log": "cmec_output.log",
        },
        "index": "index.html",
        "data": {
            "gpp_bias": {
                "filename": "gpp_bias.nc",
                "long_name": "mean gpp bias",
                "description": "bias",
                "dimensions": {"source_id": "test"},
            },
        },
        "html": None,
        "metrics": None,
        "plots": None,
    }


@pytest.fixture
def cmec_right_metric_dict():
    return {
        "DIMENSIONS": {
            "json_structure": ["model", "metric", "statistic"],
            "model": {
                "E3SM": {"name": "E3SM"},
                "CESM2": {"name": "CESM2"},
                "IPSL-CM5A-LR": {"name": "IPSL-CM5A-LR"},
            },
            "metric": {
                "Ecosystem and Carbon Cycle": {"name": "Ecosystem and Carbon Cycle"},
                "Hydrology Cycle": {"name": "Hydrology Cycle"},
            },
            "statistic": {
                "overall score": {"name": "overall sccore", "units": "-"},
                "bias": {"name": "mean bias", "units": "inherit"},
                "rmse": {"name": "root mean squre error", "units": "inherit"},
            },
        },
        "RESULTS": {
            "E3SM": {
                "Ecosystem and Carbon Cycle": {"overall score": 0.11, "bias": 0.56, "rmse": -999.0},
                "Hydrology Cycle": {"overall score": 0.26, "bias": 0.70, "rmse": -999.0},
            },
            "CESM2": {
                "Ecosystem and Carbon Cycle": {"overall score": 0.05, "bias": 0.72, "rmse": -999.0},
                "Hydrology Cycle": {"overall score": 0.61, "bias": 0.18, "rmse": -999.0},
            },
            "IPSL-CM5A-LR": {
                "Ecosystem and Carbon Cycle": {
                    "overall score": 0.08,
                    "bias": 0.92,
                    "rmse": 0.34,
                },
                "Hydrology Cycle": {"overall score": 0.67, "bias": -999.0, "rmse": 0.68},
            },
        },
        "DISCLAIMER": {},
        "NOTES": {},
        "PROVENANCE": {},
    }


@pytest.fixture(params=["dict", "CMECMetric"])
def cmec_right_metric_data(request, cmec_right_metric_dict):
    if request.param == "dict":
        return cmec_right_metric_dict
    elif request.param == "CMECMetric":
        return CMECMetric(**cmec_right_metric_dict)


@pytest.fixture(params=["dict", "CMECOutput"])
def cmec_right_output_data(request, cmec_right_output_dict):
    if request.param == "dict":
        return cmec_right_output_dict
    elif request.param == "CMECOutput":
        return CMECOutput(**cmec_right_output_dict)


class TestDiagnostic:
    def test_provider(self, provider):
        diagnostic = provider.diagnostics()[0]
        assert isinstance(diagnostic.provider, DiagnosticProvider)

    def test_no_provider(self, mock_diagnostic):
        mock_diagnostic.provider = None
        with pytest.raises(ValueError, match=r"register .* with a DiagnosticProvider before using"):
            mock_diagnostic.provider

    def test_version_default_is_1(self):
        """Diagnostic.version defaults to 1 when not overridden."""

        class DefaultVersionDiag(Diagnostic):
            name = "test-default-version"
            slug = "test-default-version"
            data_requirements = (
                DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),
            )

            def run(self, definition: ExecutionDefinition) -> ExecutionResult:
                return ExecutionResult.build_from_failure(definition)

        assert DefaultVersionDiag.version == 1
        assert DefaultVersionDiag().version == 1

    def test_version_can_be_overridden(self):
        """A subclass can set version = 2."""

        class V2Diagnostic(Diagnostic):
            name = "test-v2"
            slug = "test-v2"
            version = 2
            data_requirements = (
                DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),
            )

            def run(self, definition: ExecutionDefinition) -> ExecutionResult:
                return ExecutionResult.build_from_failure(definition)

        assert V2Diagnostic.version == 2
        assert V2Diagnostic().version == 2


class TestCommandLineDiagnostic:
    def test_run(self, mocker, tmp_path):
        mocker.patch.object(
            CommandLineDiagnosticProvider,
            "run",
            create_autospec=True,
        )

        provider = CommandLineDiagnosticProvider("provider_name", "v0.23")

        diagnostic_result = mocker.sentinel.result
        cmd = ["run-diagnostic", "--input", "a file.nc"]
        datasets = ExecutionDatasetCollection(
            {
                SourceDatasetType.CMIP6: DatasetCollection(
                    pd.DataFrame({"instance_id": ["dataset"], "path": [str(tmp_path / "in" / "tas.nc")]}),
                    "instance_id",
                )
            }
        )

        class TestDiagnostic(CommandLineDiagnostic):
            name = "test-diagnostic"
            slug = "test-diagnostic"
            data_requirements = mocker.Mock()

            def build_cmd(self, definition):
                assert definition == run_definition
                return iter(cmd)

            def build_execution_result(self, definition):
                assert definition == run_definition
                return diagnostic_result

        diagnostic = TestDiagnostic()
        provider.register(diagnostic)
        run_definition = ExecutionDefinition(
            diagnostic=diagnostic,
            key="key",
            datasets=datasets,
            root_directory=tmp_path,
            output_directory=tmp_path / "out",
        )

        result = diagnostic.run(run_definition)

        provider.run.assert_called_with(cmd)
        assert result == diagnostic_result

        # The log starts with the run's UUID, and the command is logged as a step that used every input file
        run, line = (tmp_path / "out" / STEP_LOG).read_text().splitlines()
        assert uuid.UUID(json.loads(run)["run"]).version == 4
        assert json.loads(run)["output_fragment"] == "out"
        assert read_run_uuid(tmp_path / "out") == uuid.UUID(json.loads(run)["run"])
        step = ProvenanceStep.from_record(json.loads(line))
        assert step.name == "run-provider"
        assert step.agent == "climate-ref-provider_name==v0.23"
        assert step.used == [str(tmp_path / "in" / "tas.nc")]
        assert step.parameters == {"command": "run-diagnostic --input 'a file.nc'"}

    def test_describe_run(self, mocker, tmp_path):
        """A diagnostic adds to the run-provider step after the command, and its failure fails nothing."""
        provider = CommandLineDiagnosticProvider("provider_name", "v0.23")
        provider.run = mocker.Mock()
        datasets = ExecutionDatasetCollection({})

        class Described(CommandLineDiagnostic):
            name = "Described"
            slug = "described"
            data_requirements = mocker.Mock()

            def describe_run(self, definition, step):
                step.tools.append("tool==1.0")
                step.commits["tool"] = "abc123"

        class Broken(Described):
            slug = "broken"

            def describe_run(self, definition, step):
                raise RuntimeError("no log")

        for diagnostic, tools in ((Described(), ["tool==1.0"]), (Broken(), [])):
            provider.register(diagnostic)
            definition = ExecutionDefinition(
                diagnostic=diagnostic,
                key="key",
                datasets=datasets,
                root_directory=tmp_path,
                output_directory=tmp_path / diagnostic.slug,
            )

            diagnostic.execute(definition)

            (step,) = read_step_log(definition.output_directory)
            assert step.tools == tools
            assert step.commits.get("tool") == ("abc123" if tools else None)

    def test_tool_activity(self, mocker, tmp_path):
        """A diagnostic that names its tool's run logs it as a tool activity of the run-provider step."""
        provider = CommandLineDiagnosticProvider("provider_name", "v0.23")
        provider.run = mocker.Mock(side_effect=lambda cmd: (tmp_path / "out" / "plot.png").write_text("plot"))
        environment = SoftwareEnvironment(
            reference="software:conda/tool-abc", platform="linux-64", python="3.12", packages={"tool": "2.0"}
        )
        provider.software_environment = mocker.Mock(return_value=environment)
        datasets = ExecutionDatasetCollection(
            {
                SourceDatasetType.CMIP6: DatasetCollection(
                    pd.DataFrame({"instance_id": ["dataset"], "path": [str(tmp_path / "in" / "tas.nc")]}),
                    "instance_id",
                )
            }
        )

        class WithTool(CommandLineDiagnostic):
            name = "With tool"
            slug = "with-tool"
            data_requirements = mocker.Mock()
            tool_packages = ("tool",)

            def build_cmd(self, definition):
                (tmp_path / "out").mkdir(parents=True, exist_ok=True)
                return ["tool", "--run"]

            def tool_activity_name(self, definition, cmd):
                return f"tool/{cmd[1].strip('-')}"

            def describe_run(self, definition, step):
                step.parameters["described"] = "yes"

        diagnostic = WithTool()
        provider.register(diagnostic)
        definition = ExecutionDefinition(
            diagnostic=diagnostic,
            key="key",
            datasets=datasets,
            root_directory=tmp_path,
            output_directory=tmp_path / "out",
        )

        diagnostic.execute(definition)

        provider.software_environment.assert_called_once_with(("tool",))
        (step,) = read_step_log(definition.output_directory)
        assert step.parameters == {"command": "tool --run"}
        assert (step.used, step.generated, step.tools) == ([], [], [])
        (activity,) = step.activities
        assert activity.name == "tool/run"
        assert activity.tools == ["tool==2.0"]
        assert activity.environment == "software:conda/tool-abc"
        assert activity.used == [str(tmp_path / "in" / "tas.nc")]
        assert activity.generated == ["plot.png"]
        assert activity.parameters == {"described": "yes"}

    @pytest.mark.parametrize("named", [True, False])
    def test_run_command(self, mocker, tmp_path, named):
        """A command runs as a named step, which records what the REF wrote for it."""
        output = tmp_path / "out"
        provider = CommandLineDiagnosticProvider("provider_name", "v0.23")
        provider.run = mocker.Mock(side_effect=lambda cmd: (output / "result.nc").write_text("result"))
        provider.software_environment = mocker.Mock(return_value=None)

        class TwoCommands(CommandLineDiagnostic):
            name = "Two commands"
            slug = "two-commands"
            data_requirements = mocker.Mock()

            def tool_activity_name(self, definition, cmd):
                return "tool/run" if named else None

        diagnostic = TwoCommands()
        provider.register(diagnostic)
        definition = ExecutionDefinition(
            diagnostic=diagnostic,
            key="key",
            datasets=ExecutionDatasetCollection({}),
            root_directory=tmp_path,
            output_directory=output,
        )
        output.mkdir()
        (output / "settings.json").write_text("{}")

        record = diagnostic._run_command(
            definition,
            ["tool", str(output / "settings.json")],
            step_name="compute",
            used=["settings.json"],
            generated=["settings.json"],
        )

        (step,) = read_step_log(output)
        assert step.name == "compute"
        assert step.parameters == {"command": "tool settings.json"}
        # The returned record is finished, with paths relative to the output directory
        assert record.used == ["settings.json"]
        if named:
            (activity,) = step.activities
            assert activity == record
            assert step.generated == ["settings.json"]
            assert activity.generated == ["result.nc"]
        else:
            assert step.activities == []
            assert step.generated == record.generated == ["settings.json", "result.nc"]


class TestDiagnosticRun:
    """Tests for ``Diagnostic.run`` and its ``capture_regression`` hook."""

    def _make_diagnostic(self):
        class RunDiagnostic(Diagnostic):
            name = "run-diagnostic"
            slug = "run-diagnostic"
            data_requirements = (
                DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),
            )

            def execute(self, definition):
                """No-op execute."""

            def build_execution_result(self, definition):
                """Unused; patched per-test."""

        return RunDiagnostic()

    def test_run_default_skips_regression_hook(self, mocker, tmp_path):
        """The default ``run`` executes then builds, without the regression hook."""
        diagnostic = self._make_diagnostic()
        execute = mocker.patch.object(diagnostic, "execute")
        prepare = mocker.patch.object(diagnostic, "prepare_regression_output")
        build = mocker.patch.object(diagnostic, "build_execution_result", return_value=mocker.sentinel.result)
        definition = mocker.Mock(output_directory=tmp_path)

        result = diagnostic.run(definition)

        execute.assert_called_once_with(definition)
        prepare.assert_not_called()
        build.assert_called_once_with(definition)
        assert result is mocker.sentinel.result

    def test_run_capture_regression_calls_hook_between_execute_and_build(self, mocker, tmp_path):
        """With ``capture_regression=True`` the hook runs after execute and before build."""
        diagnostic = self._make_diagnostic()
        manager = mocker.Mock()
        manager.attach_mock(mocker.patch.object(diagnostic, "execute"), "execute")
        manager.attach_mock(mocker.patch.object(diagnostic, "prepare_regression_output"), "prepare")
        manager.attach_mock(
            mocker.patch.object(diagnostic, "build_execution_result", return_value=mocker.sentinel.result),
            "build",
        )
        definition = mocker.Mock(output_directory=tmp_path)

        result = diagnostic.run(definition, capture_regression=True)

        assert result is mocker.sentinel.result
        # Ordering matters: normalise the native output only after execute, before build.
        assert [call[0] for call in manager.mock_calls] == ["execute", "prepare", "build"]
        manager.prepare.assert_called_once_with(definition)


class TestExecutionResult:
    def test_build_from_output_bundle(
        self,
        cmec_right_output_data,
        cmec_right_output_dict,
        cmec_right_metric_dict,
        tmp_path,
        mock_diagnostic,
    ):
        definition = ExecutionDefinition(
            diagnostic=mock_diagnostic,
            root_directory=tmp_path,
            output_directory=tmp_path,
            key="mocked-diagnostic-slug",
            datasets=None,
        )

        result = ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=cmec_right_output_data,
            cmec_metric_bundle=cmec_right_metric_dict,
        )

        assert result.successful

        # Convert relative path to absolute path
        output_filename = result.to_output_path(result.output_bundle_filename)

        assert output_filename.exists()
        assert output_filename.is_file()
        with open(output_filename) as f:
            cmec_output = json.load(f)
        # Without datasets there is no provenance document, but the citations are still written
        assert cmec_output["provenance"].pop(OutputCV.CITATIONS.value) == CITATIONS_FILE
        assert cmec_output == cmec_right_output_dict

        assert output_filename.is_relative_to(tmp_path)

    def test_build_from_metric_bundle(
        self,
        mock_diagnostic,
        definition_factory,
        cmec_right_metric_data,
        cmec_right_metric_dict,
        cmec_right_output_dict,
        tmp_path,
    ):
        definition = definition_factory(diagnostic=mock_diagnostic)
        # Setting the output directory generally happens as a side effect of the executor
        definition = evolve(definition, output_directory=tmp_path)

        result = ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=cmec_right_output_dict,
            cmec_metric_bundle=cmec_right_metric_data,
        )

        assert result.successful

        # Convert relative path to absolute path
        output_filename = result.to_output_path(result.metric_bundle_filename)

        assert output_filename.exists()
        assert output_filename.is_file()
        with open(output_filename) as f:
            cmec_metric = json.load(f)

        assert cmec_metric == cmec_right_metric_dict

        assert output_filename.is_relative_to(tmp_path)

    def test_build_from_failure(self, tmp_path, mock_diagnostic):
        definition = ExecutionDefinition(
            diagnostic=mock_diagnostic,
            root_directory=tmp_path,
            output_directory=tmp_path,
            key="mocked-diagnostic-slug",
            datasets=None,
        )
        result = ExecutionResult.build_from_failure(definition)

        assert not result.successful
        assert result.output_bundle_filename is None
        assert result.metric_bundle_filename is None
        assert result.definition == definition

    def test_repr_is_short(self, tmp_path, mock_diagnostic):
        definition = ExecutionDefinition(
            diagnostic=mock_diagnostic,
            root_directory=tmp_path,
            output_directory=tmp_path,
            key="mocked-diagnostic-slug",
            datasets=None,
        )
        result = ExecutionResult.build_from_failure(definition, retryable=True)

        assert repr(result) == (
            f"<ExecutionResult {definition.execution_slug()} successful=False retryable=True>"
        )


@pytest.fixture
def apply_data_catalog():
    return pd.DataFrame(
        {
            "variable": ["tas", "pr", "rsut", "tas", "tas"],
            "source_id": ["CESM2", "CESM2", "CESM2", "ACCESS", "CAS"],
        }
    )


def test_apply_no_filter(apply_data_catalog):
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=tuple(),
        group_by=None,
    )

    filtered = requirement.apply_filters(apply_data_catalog)

    pd.testing.assert_frame_equal(filtered, apply_data_catalog)


@pytest.mark.parametrize(
    "facet_filter, expected_data, expected_index",
    [
        (
            {},
            {
                "variable": ["tas", "pr", "rsut", "tas", "tas"],
                "source_id": ["CESM2", "CESM2", "CESM2", "ACCESS", "CAS"],
            },
            [0, 1, 2, 3, 4],
        ),
        (
            {"variable": "tas"},
            {
                "variable": ["tas", "tas", "tas"],
                "source_id": [
                    "CESM2",
                    "ACCESS",
                    "CAS",
                ],
            },
            [0, 3, 4],
        ),
        (
            {"variable": "tas", "source_id": ["CESM2", "ACCESS"]},
            {
                "variable": ["tas", "tas"],
                "source_id": [
                    "CESM2",
                    "ACCESS",
                ],
            },
            [0, 3],
        ),
    ],
)
def test_apply_filters_single(apply_data_catalog, facet_filter, expected_data, expected_index):
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=(FacetFilter(facet_filter),),
        group_by=None,
    )

    filtered = requirement.apply_filters(apply_data_catalog)

    pd.testing.assert_frame_equal(
        filtered,
        pd.DataFrame(
            expected_data,
            index=expected_index,
        ),
    )


def test_apply_filters_multi(apply_data_catalog):
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=(
            FacetFilter({"variable": "pr"}),
            FacetFilter({"source_id": "ACCESS"}),
        ),
        group_by=None,
    )

    filtered = requirement.apply_filters(apply_data_catalog)

    pd.testing.assert_frame_equal(
        filtered,
        pd.DataFrame(
            {
                "variable": ["pr", "tas"],
                "source_id": ["CESM2", "ACCESS"],
            },
            index=[1, 3],
        ),
    )


def test_apply_filters_missing(apply_data_catalog):
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=(FacetFilter({"missing": "tas"}),),
        group_by=None,
    )

    with pytest.raises(
        KeyError,
        match=re.escape("Facet 'missing' not in data catalog columns: ['variable', 'source_id']"),
    ):
        requirement.apply_filters(apply_data_catalog)


@pytest.mark.parametrize(
    "input_path, expected",
    (
        (Path("/example/test"), Path("test")),
        ("/example/test", Path("test")),
        ("/example/test/other", Path("test/other")),
        ("test/other", Path("test/other")),
        (Path("test/other"), Path("test/other")),
    ),
)
def test_ensure_relative_path(input_path, expected):
    assert ensure_relative_path(input_path, root_directory=Path("/example")) == expected


@pytest.mark.parametrize(
    "input_path, expected",
    (
        (Path("example/test"), Path("test")),
        ("example/test", Path("test")),
        ("example/test/other", Path("test/other")),
        ("test/other", Path("test/other")),
        (Path("test/other"), Path("test/other")),
    ),
)
def test_ensure_relative_path_non_absolute(input_path, expected):
    assert ensure_relative_path(input_path, root_directory=Path("example")) == expected


def test_ensure_relative_path_failed():
    with pytest.raises(ValueError):
        ensure_relative_path("/other", root_directory=Path("/example"))

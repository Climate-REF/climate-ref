"""Unit tests for :mod:`climate_ref_core.provenance`."""

import email
import json
import os
import shutil
import uuid
from pathlib import Path

import attrs
import netCDF4
import pandas as pd
import pytest
from prov.constants import PROV, PROV_ATTR_ACTIVITY, PROV_ATTR_ENTITY, PROV_LABEL, PROV_TYPE
from prov.model import (
    Literal,
    ProvActivity,
    ProvAgent,
    ProvAssociation,
    ProvCommunication,
    ProvDerivation,
    ProvDocument,
    ProvEntity,
    ProvGeneration,
    ProvMembership,
    ProvStart,
    ProvUsage,
)
from rdflib import Graph

from climate_ref_core import providers
from climate_ref_core.citations import CITATIONS_FILE, read_citations
from climate_ref_core.citations import SOFTWARE as SOFTWARE_KIND
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement, Diagnostic, ExecutionDefinition
from climate_ref_core.diagnostics import ExecutionResult as Result
from climate_ref_core.provenance import (
    EXECUTION_URI,
    ActivityName,
    Attribute,
    Datatype,
    ExecutionProvenance,
    Ns,
    OutputFile,
    Parameter,
    Placeholder,
    ProvenanceStep,
    Role,
    ToolActivity,
    Type,
    build_provenance,
    cache_reference,
    callback_activity,
    calling_activity,
    clear_step_log,
    copy_records,
    current_step,
    deduplicated,
    encode_local_name,
    execution_namespaces,
    identifiers,
    input_file_identifiers,
    input_paths,
    iter_activity_records,
    json_compatible,
    lineage,
    note_used,
    package_reference,
    portable_identifier,
    portable_path,
    provenance_step,
    provider_agent,
    read_step_log,
    ref_agent,
    ref_label,
    registry_reference,
    run_of_namespace,
    software_identifier,
    software_name,
    start_run,
    tool_activity,
)
from climate_ref_core.provenance.identifiers import (
    _derived_run_uuid,
    _diagnostic_identifier,
    _read_tracking_id,
    _ref_distribution,
)
from climate_ref_core.provenance.steplog import _iter_files, _read_run_record
from climate_ref_core.providers import CondaDiagnosticProvider, DiagnosticProvider, data_roots
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.software_environment import ENVIRONMENT_FILE, SoftwareEnvironment

AGENT = "climate-ref-example==1.0"

TIME_A = "2026-01-01T00:00:00+00:00"
TIME_B = "2026-01-01T00:00:05+00:00"

PACKAGE_DIRECTORY = Path(email.__file__).parent
"""Directory of the package the test diagnostic claims to be defined in."""


class ProvenanceDiagnostic(Diagnostic):
    name = "Provenance test"
    slug = "provenance-test"
    data_requirements = (DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),)

    def execute(self, definition):
        """No-op execute."""

    def build_execution_result(self, definition):
        """Unused."""


# Test modules are not in a package with a directory, so stand in for a provider's package
ProvenanceDiagnostic.__module__ = "email.mime.text"


@pytest.fixture
def provider():
    provider = DiagnosticProvider("Example", "1.0")
    provider.register(ProvenanceDiagnostic())
    return provider


@pytest.fixture
def input_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def make_definition(tmp_path, provider, input_dir):
    """Build a definition whose CMIP6 datasets each hold the given files."""

    def _make(datasets=None):
        datasets = datasets or {"CMIP6.tas": ["tas.nc"]}
        rows = [
            {"instance_id": slug, "path": str(input_dir / slug / filename)}
            for slug, filenames in datasets.items()
            for filename in filenames
        ]
        collection = ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(pd.DataFrame(rows), "instance_id")}
        )
        return ExecutionDefinition(
            diagnostic=provider.get("provenance-test"),
            key="key",
            datasets=collection,
            root_directory=tmp_path / "scratch",
            output_directory=tmp_path / "scratch" / "example" / "provenance-test" / "key",
        )

    return _make


@pytest.fixture
def definition(make_definition):
    return make_definition()


def _logged_steps(definition):
    return read_step_log(definition.output_directory)


class TestProvenanceStep:
    def test_logged_step_round_trips(self, definition, input_dir):
        output = definition.output_directory
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.tools = ["tool==2.0"]
            step.used = [str(input_dir / "CMIP6.tas" / "tas.nc"), "package:climate-ref-example==1.0/x.yml"]
            step.generated = [str(output / "plot.png")]
            step.derivations = [(str(output / "plot.png"), str(input_dir / "CMIP6.tas" / "tas.nc"))]
            step.parameters = {"command": f"run --output {output}/plot.png"}

        (logged,) = _logged_steps(definition)

        assert logged == step
        assert logged.name == "run-provider"
        assert logged.agent == AGENT
        assert logged.ended >= logged.started
        assert logged.tools == ["tool==2.0"]
        assert logged.derivations == [("plot.png", str(input_dir / "CMIP6.tas" / "tas.nc"))]
        # Steps no longer carry a UUID: their activities are named after them
        assert "uuid" not in json.loads((definition.output_directory / OutputFile.STEP_LOG).read_text())

    def test_step_records_the_ref_commits(self, definition, mocker):
        commits = {"climate-ref-example": "a" * 40, "climate-ref": "b" * 40 + "-dirty"}
        mocker.patch("climate_ref_core.software_environment._installed_commit", side_effect=commits.get)

        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        (logged,) = _logged_steps(definition)
        assert logged.commits == commits

    def test_paths_under_output_directory_are_relative(self, definition, input_dir):
        output = definition.output_directory
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.used = [str(output / "recipe.yml"), str(input_dir / "CMIP6.tas" / "tas.nc")]
            step.generated = [str(output / "sub" / "plot.png")]
            step.parameters = {"command": f"run {output}/recipe.yml -o {output}/sub"}

        (logged,) = _logged_steps(definition)

        assert logged.used == ["recipe.yml", str(input_dir / "CMIP6.tas" / "tas.nc")]
        assert logged.generated == ["sub/plot.png"]
        assert logged.parameters == {"command": "run recipe.yml -o sub"}

    def test_output_directory_argument_becomes_dot(self, definition):
        output = definition.output_directory
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.parameters = {"command": f"run --results {output} --other {output}2/x --out {output}/a.nc"}

        (logged,) = _logged_steps(definition)

        assert logged.parameters == {"command": f"run --results . --other {output}2/x --out a.nc"}

    def test_current_step_is_set_while_the_block_runs(self, definition):
        assert current_step.get() is None
        with provenance_step(definition, "outer", agent=AGENT) as outer:
            assert current_step.get() is outer
            with provenance_step(definition, "inner", agent=AGENT) as inner:
                assert current_step.get() is inner
                current_step.get().used.append("cache:example/x.nc")
            assert current_step.get() is outer
        assert current_step.get() is None

        assert _logged_steps(definition)[0].used == ["cache:example/x.nc"]

    def test_current_step_is_reset_when_the_block_raises(self, definition):
        with pytest.raises(RuntimeError):
            with provenance_step(definition, "run-provider", agent=AGENT):
                raise RuntimeError("tool failed")

        assert current_step.get() is None

    def test_steps_are_appended(self, definition):
        for name in ("first", "second"):
            with provenance_step(definition, name, agent=AGENT):
                pass

        logged = _logged_steps(definition)
        assert [step.name for step in logged] == ["first", "second"]

    def test_failing_block_logs_nothing(self, definition):
        definition.output_directory.mkdir(parents=True)

        with pytest.raises(RuntimeError, match="tool failed"):
            with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True):
                (definition.output_directory / "partial.nc").write_text("partial")
                raise RuntimeError("tool failed")

        assert not (definition.output_directory / OutputFile.STEP_LOG).exists()

    def test_failure_to_log_does_not_fail_the_block(self, definition, mocker):
        mocker.patch("climate_ref_core.provenance.steplog._finish_step", side_effect=OSError("disk full"))

        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        assert not (definition.output_directory / OutputFile.STEP_LOG).exists()

    def test_from_record_ignores_unknown_fields(self):
        record = {
            "name": "run-provider",
            "agent": AGENT,
            "started": "2026-11-30T10:00:00+00:00",
            "ended": "2026-11-30T10:01:00+00:00",
            "derivations": [["out.nc", "in.nc"]],
            "added_in_a_later_version": {"anything": 1},
            "activities": [{"name": "tool/run", "tools": ["tool==1"], "unknown": True}],
        }

        step = ProvenanceStep.from_record(record)

        assert step.name == "run-provider"
        assert step.started == "2026-11-30T10:00:00+00:00"
        assert step.derivations == [("out.nc", "in.nc")]
        assert not hasattr(step, "added_in_a_later_version")
        assert step.activities == [
            ToolActivity(name="tool/run", started=step.activities[0].started, tools=["tool==1"])
        ]

    def test_track_outputs_finds_new_and_changed_files(self, definition, tmp_path):
        output = definition.output_directory
        output.mkdir(parents=True)
        (output / "unchanged.txt").write_text("same")
        (output / "changed.txt").write_text("before")
        target = tmp_path / "elsewhere.nc"
        target.write_text("input")

        # A first step, so that the step log exists before the tracked step
        with provenance_step(definition, "first", agent=AGENT):
            pass

        with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True) as step:
            (output / "changed.txt").write_text("after, and longer")
            (output / "sub").mkdir()
            (output / "sub" / "new.png").write_text("new")
            (output / "link.nc").symlink_to(target)
            step.generated = ["declared.json"]

        logged = _logged_steps(definition)[-1]
        assert logged.generated[0] == "declared.json"
        assert sorted(logged.generated[1:]) == ["changed.txt", "sub/new.png"]
        assert OutputFile.STEP_LOG not in logged.generated

    def test_unlistable_output_directory_tracks_nothing(self, definition, mocker, caplog):
        definition.output_directory.mkdir(parents=True)
        (definition.output_directory / "earlier.nc").write_text("earlier")
        mocker.patch(
            "climate_ref_core.provenance.steplog._file_states", side_effect=[OSError("unreadable"), {}]
        )

        with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True) as step:
            step.generated = ["declared.nc"]

        # Without the files before the block, none present after it counts as generated
        assert _logged_steps(definition)[0].generated == ["declared.nc"]
        _assert_warned(caplog, "Could not list the files")

    def test_track_outputs_creates_output_directory(self, definition):
        with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True):
            definition.output_directory.mkdir(parents=True)
            (definition.output_directory / "out.nc").write_text("out")

        assert _logged_steps(definition)[0].generated == ["out.nc"]


def _assert_warned(caplog, message):
    """A failure to record provenance is logged as a warning, never as an error."""
    records = [record for record in caplog.records if message in record.getMessage()]
    assert records
    assert {record.levelname for record in records} == {"WARNING"}


def _identifiers(document, cls):
    return {record.identifier for record in document.get_records(cls)}


def _types(document, identifier):
    return {value for record in document.get_record(identifier) for value in record.get_attribute(PROV_TYPE)}


def _label(document, identifier):
    (record,) = document.get_record(identifier)
    (label,) = record.get_attribute(PROV_LABEL)
    return str(label)


def _activities_by_label(document):
    return {_label(document, identifier): identifier for identifier in _identifiers(document, ProvActivity)}


def _netcdf(path, **attributes):
    """Write a netCDF file with global attributes."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.setncatts(attributes)
    return path


def _definition_with(definition, frames):
    """The definition with other input datasets: source types mapped to their rows."""
    return attrs.evolve(
        definition,
        datasets=ExecutionDatasetCollection(
            {
                source_type: DatasetCollection(pd.DataFrame(rows), "instance_id")
                for source_type, rows in frames.items()
            }
        ),
    )


class TestExecutionProvenance:
    def test_diagnostic_is_the_plan(self, make_definition, input_dir):
        definition = make_definition({"CMIP6.tas": ["tas_1.nc", "tas_2.nc"], "CMIP6.pr": ["pr.nc"]})

        provenance = ExecutionProvenance(definition)

        entities = _identifiers(provenance.document, ProvEntity)
        assert provenance.plan in entities
        assert provenance.plan == Ns.DIAGNOSTIC["example/provenance-test@1"]
        assert provenance.plan == _diagnostic_identifier("example", "provenance-test", 1)
        assert provenance.plan.uri == "https://climate-ref.org/id/diagnostic/example/provenance-test@1"
        assert {Ns.ESGF["CMIP6.tas"], Ns.ESGF["CMIP6.pr"]} <= entities
        assert provenance.input_files == {
            str(input_dir / "CMIP6.tas" / "tas_1.nc"): Ns.ESGF["CMIP6.tas/tas_1.nc"],
            str(input_dir / "CMIP6.tas" / "tas_2.nc"): Ns.ESGF["CMIP6.tas/tas_2.nc"],
            str(input_dir / "CMIP6.pr" / "pr.nc"): Ns.ESGF["CMIP6.pr/pr.nc"],
        }
        assert input_file_identifiers(definition.datasets) == provenance.input_files
        # The plan is the diagnostic version, not a collection of this execution's datasets
        assert _types(provenance.document, provenance.plan) == {PROV["Plan"]}
        (plan,) = provenance.document.get_record(provenance.plan)
        assert dict(plan.extra_attributes) == {
            PROV_TYPE: PROV["Plan"],
            PROV_LABEL: "example/provenance-test@1",
            Attribute.PROVIDER: "example",
            Attribute.DIAGNOSTIC: "provenance-test",
            Attribute.DIAGNOSTIC_VERSION: 1,
            Attribute.TITLE: "Provenance test",
        }
        collections = {
            membership.get_attribute(PROV["collection"]).pop()
            for membership in provenance.document.get_records(ProvMembership)
        }
        assert collections == {Ns.ESGF["CMIP6.tas"], Ns.ESGF["CMIP6.pr"]}
        # Datasets are collections of their files, which are not typed by their role
        assert _types(provenance.document, Ns.ESGF["CMIP6.tas"]) == {Type.DATASET, PROV["Collection"]}
        (dataset,) = provenance.document.get_record(Ns.ESGF["CMIP6.tas"])
        assert dataset.get_attribute(Attribute.SLUG) == {"CMIP6.tas"}
        assert _types(provenance.document, Ns.ESGF["CMIP6.tas/tas_1.nc"]) == set()

    def test_plan_is_shared_by_executions(self, make_definition):
        plan = ExecutionProvenance(make_definition()).plan
        other = ExecutionProvenance(make_definition({"CMIP6.pr": ["pr.nc"]}))

        assert other.plan == plan
        assert other.plan.uri == plan.uri

    def test_every_ref_step_carries_the_execution(self, definition):
        start_run(definition.output_directory)
        provenance = ExecutionProvenance(definition)

        steps = [
            provenance.add_step(ProvenanceStep(name="run-provider", agent=AGENT, parameters={"x": "1"})),
            provenance.add_step(ProvenanceStep(name="build-result", agent=AGENT, produces_data=False)),
        ]

        expected = {
            Attribute.RUN: _read_run_record(definition.output_directory)["run"],
            Attribute.OUTPUT_FRAGMENT: "example/provenance-test/key",
            Attribute.EXECUTION_GROUP: "key",
            Attribute.SELECTORS: Literal(json.dumps({"cmip6": {}}), Datatype.JSON),
            Attribute.DATASET_HASH: definition.datasets.hash,
        }
        for step in steps:
            (activity,) = provenance.document.get_record(step)
            assert dict(activity.extra_attributes).items() >= expected.items()
        # Each step follows the diagnostic's plan
        plans = {
            association.get_attribute(PROV["plan"]).pop()
            for association in provenance.document.get_records(ProvAssociation)
            if association.get_attribute(PROV["plan"])
        }
        assert plans == {provenance.plan}

    def test_input_identifiers(self, definition, tmp_path):
        handle = "21.14100/d71226cc-4b59-4cf3-af72-e470c782b40c"
        definition = _definition_with(
            definition,
            {
                SourceDatasetType.CMIP6: [
                    {
                        "instance_id": "CMIP6.a",
                        "path": "/data/a/with_handle.nc",
                        "tracking_id": f"hdl:{handle}",
                    },
                    {"instance_id": "CMIP6.a", "path": "/data/a/without.nc", "tracking_id": None},
                    # Not a handle
                    {"instance_id": "CMIP6.a", "path": "/data/a/uuid.nc", "tracking_id": "d71226cc"},
                ],
                SourceDatasetType.obs4REF: [
                    {"instance_id": "obs4REF.GPCP", "path": "/registry/pr.nc", "tracking_id": "hdl:21.1/x"},
                ],
                SourceDatasetType.obs4MIPs: [
                    {"instance_id": "obs4MIPs.AIRS", "path": "/esgf/ta.nc", "tracking_id": "hdl:21.1/ta"},
                    # obs4REF data standing in for obs4MIPs is not on ESGF
                    {
                        "instance_id": "obs4REF.HadISST",
                        "path": "/registry/ts.nc",
                        "tracking_id": "hdl:21.1/ts",
                    },
                ],
                SourceDatasetType.PMPClimatology: [
                    {"instance_id": "PMP.clim", "path": "/registry/clim.nc"},
                ],
            },
        )

        provenance = ExecutionProvenance(definition)

        assert provenance.input_files == {
            "/data/a/with_handle.nc": Ns.HANDLE[handle],
            "/data/a/without.nc": Ns.ESGF["CMIP6.a/without.nc"],
            "/data/a/uuid.nc": Ns.ESGF["CMIP6.a/uuid.nc"],
            # Only CMIP6 and CMIP7 files are named by their handle: obs4MIPs handles are mostly not registered
            "/registry/pr.nc": Ns.REGISTRY["obs4ref/obs4REF.GPCP/pr.nc"],
            "/esgf/ta.nc": Ns.ESGF["obs4MIPs.AIRS/ta.nc"],
            "/registry/ts.nc": Ns.REGISTRY["obs4ref/obs4REF.HadISST/ts.nc"],
            "/registry/clim.nc": Ns.REGISTRY["pmp-climatology/PMP.clim/clim.nc"],
        }
        assert Ns.HANDLE[handle].uri == f"https://hdl.handle.net/{handle}"
        entities = _identifiers(provenance.document, ProvEntity)
        assert {
            Ns.ESGF["CMIP6.a"],
            Ns.REGISTRY["obs4ref/obs4REF.GPCP"],
            Ns.REGISTRY["pmp-climatology/PMP.clim"],
        } <= entities
        # A file of a dataset's directory that is not an input is named after the dataset
        assert provenance.reference("/registry/other.nc") == Ns.REGISTRY["pmp-climatology/PMP.clim/other.nc"]

    def test_tracking_id_read_from_the_file(self, definition, tmp_path, mocker):
        """A CMIP6 or CMIP7 row without a tracking id takes the file's; other files are not opened."""
        cmip6 = _netcdf(tmp_path / "cmip6.nc", tracking_id="hdl:21.14100/from-file")
        cmip7 = _netcdf(tmp_path / "cmip7.nc", tracking_id=" hdl:21.14100/cmip7 ")
        no_attribute = _netcdf(tmp_path / "no_attribute.nc")
        not_netcdf = tmp_path / "not_netcdf.nc"
        not_netcdf.write_text("not netCDF")
        obs = _netcdf(tmp_path / "obs.nc", tracking_id="hdl:21.14102/obs")
        definition = _definition_with(
            definition,
            {
                SourceDatasetType.CMIP6: [
                    {"instance_id": "CMIP6.a", "path": str(cmip6)},
                    {"instance_id": "CMIP6.a", "path": str(no_attribute)},
                    {"instance_id": "CMIP6.a", "path": str(not_netcdf)},
                    # Missing, as when a result is rebuilt on another machine
                    {"instance_id": "CMIP6.a", "path": str(tmp_path / "missing.nc")},
                ],
                SourceDatasetType.CMIP7: [{"instance_id": "CMIP7.b", "path": str(cmip7)}],
                SourceDatasetType.obs4MIPs: [{"instance_id": "obs4MIPs.c", "path": str(obs)}],
            },
        )
        read = mocker.spy(identifiers, "_read_tracking_id")

        identifiers_ = input_file_identifiers(definition.datasets)

        assert identifiers_ == {
            str(cmip6): Ns.HANDLE["21.14100/from-file"],
            str(cmip7): Ns.HANDLE["21.14100/cmip7"],
            str(no_attribute): Ns.ESGF["CMIP6.a/no_attribute.nc"],
            str(not_netcdf): Ns.ESGF["CMIP6.a/not_netcdf.nc"],
            str(tmp_path / "missing.nc"): Ns.ESGF["CMIP6.a/missing.nc"],
            # An obs4MIPs file is never named by its handle, so it is not opened
            str(obs): Ns.ESGF["obs4MIPs.c/obs.nc"],
        }
        assert sorted(call.args[0] for call in read.call_args_list) == sorted(
            [str(cmip6), str(no_attribute), str(not_netcdf), str(tmp_path / "missing.nc"), str(cmip7)]
        )
        assert ExecutionProvenance(definition).input_files == identifiers_

    def test_tracking_id_of_the_row_is_not_read_again(self, definition, tmp_path, mocker):
        """A row with a tracking id keeps the file closed."""
        path = _netcdf(tmp_path / "tas.nc", tracking_id="hdl:21.14100/from-file")
        definition = _definition_with(
            definition,
            {
                SourceDatasetType.CMIP6: [
                    {"instance_id": "CMIP6.a", "path": str(path), "tracking_id": "hdl:21.14100/row"},
                ]
            },
        )
        read = mocker.patch.object(identifiers, "_read_tracking_id")

        provenance = ExecutionProvenance(definition)

        assert provenance.input_files == {str(path): Ns.HANDLE["21.14100/row"]}
        read.assert_not_called()

    def test_read_tracking_id(self, tmp_path):
        assert _read_tracking_id(str(_netcdf(tmp_path / "a.nc", tracking_id="hdl:x/y"))) == "hdl:x/y"
        assert _read_tracking_id(str(_netcdf(tmp_path / "b.nc"))) is None
        assert _read_tracking_id(str(tmp_path / "missing.nc")) is None
        assert _read_tracking_id(str(tmp_path)) is None

    def test_namespaces_are_scoped_by_the_run(self, definition):
        run = start_run(definition.output_directory)
        provenance = ExecutionProvenance(definition)

        base = f"https://climate-ref.org/id/execution/{run}/"
        assert provenance.run_uuid == run
        assert provenance.namespaces == execution_namespaces(run)
        assert {(ns.prefix, ns.uri) for ns in attrs.astuple(provenance.namespaces, recurse=False)} == {
            ("ref-execution", base),
            ("ref-activity", f"{base}activity/"),
            ("ref-entity", f"{base}entity/"),
        }
        assert provenance.id("sub/plot.png").uri == f"{base}entity/sub/plot.png"
        assert provenance.activity_id("ref/build-result").uri == f"{base}activity/ref/build-result"
        assert provenance.execution_id("ilamb/setup").uri == f"{base}ilamb/setup"
        assert run_of_namespace(base) == str(run)
        assert run_of_namespace(f"{base}entity/") is None
        assert run_of_namespace("https://climate-ref.org/id/execution/not-a-uuid/") is None
        prefixes = {ns.prefix: ns.uri for ns in provenance.document.namespaces}
        assert prefixes["ref-entity"] == f"{base}entity/"
        assert "uuid" not in prefixes

    def test_reference(self, definition, input_dir):
        provenance = ExecutionProvenance(definition)
        package = provenance.relative(f"{PACKAGE_DIRECTORY}/params.json")

        assert provenance.reference(str(input_dir / "CMIP6.tas" / "tas.nc")) == Ns.ESGF["CMIP6.tas/tas.nc"]
        # A file in an input dataset's directory that is not itself an input
        assert (
            provenance.reference(str(input_dir / "CMIP6.tas" / "areacella.nc"))
            == Ns.ESGF["CMIP6.tas/areacella.nc"]
        )
        assert provenance.reference(str(definition.output_directory / "a b.png")) == provenance.id("a b.png")
        assert provenance.reference("a b.png").uri == f"{EXECUTION_URI}{provenance.run_uuid}/entity/a%20b.png"
        assert provenance.reference("execution:ilamb/setup") == provenance.execution_id("ilamb/setup")
        assert (
            provenance.reference("registry:esmvaltool-datasets/x.nc")
            == Ns.REGISTRY["esmvaltool-datasets/x.nc"]
        )
        assert provenance.reference("cache:ilamb-coarsened/x.nc") == Ns.CACHE["ilamb-coarsened/x.nc"]
        assert package == f"package:{AGENT}/params.json"
        assert provenance.reference(package) == Ns.PACKAGE[f"{AGENT}/params.json"]
        assert provenance.reference("software:conda/env/bin/python") == Ns.SOFTWARE["conda/env/bin/python"]

    def test_portable_identifier(self, definition):
        provenance = ExecutionProvenance(definition)

        for reference in (
            "esgf:CMIP6.tas/tas.nc",
            "hdl:21.14100/abc",
            "registry:ilamb/a b.nc",
            "cache:ilamb-coarsened/x.nc",
            f"package:{AGENT}/params.json",
        ):
            assert portable_identifier(reference) == provenance.reference(reference)
        assert portable_identifier("esgf:CMIP6.tas/tas.nc") == Ns.ESGF["CMIP6.tas/tas.nc"]
        assert portable_identifier("hdl:21.14100/abc") == Ns.HANDLE["21.14100/abc"]
        assert portable_identifier("out.nc") is None
        assert portable_identifier("/abs/out.nc") is None
        assert (
            software_identifier("tool==1.0") == provenance.software("tool==1.0") == Ns.SOFTWARE["tool==1.0"]
        )

    def test_relative_output_directory(self, definition):
        provenance = ExecutionProvenance(definition)
        output = definition.output_directory

        assert provenance.relative(f"--out {output} --file {output}/a.nc") == "--out . --file a.nc"

    def test_add_step(self, definition, input_dir):
        provenance = ExecutionProvenance(definition)
        step = ProvenanceStep(
            name="run-provider",
            agent=AGENT,
            started="2026-11-30T10:00:00+00:00",
            ended="2026-11-30T10:01:00+00:00",
            ref_version="0.20.5",
            tools=["tool==2.0"],
            used=[str(input_dir / "CMIP6.tas" / "tas.nc")],
            generated=["out.nc"],
            parameters={"command": f"tool {input_dir}/CMIP6.tas/tas.nc"},
        )

        activity_id = provenance.add_step(step)

        assert activity_id == provenance.activity_id("ref/run-provider")
        assert activity_id.uri == f"{EXECUTION_URI}{provenance.run_uuid}/activity/ref/run-provider"
        assert str(activity_id) == "ref-activity:ref/run-provider"
        # The label and identifier are prefixed: the step keeps its name, as in the step log
        assert _label(provenance.document, activity_id) == "ref/run-provider"
        assert step.name == "run-provider"
        assert provenance.steps == {"run-provider": activity_id}
        (activity,) = provenance.document.get_record(activity_id)
        assert activity.get_startTime().isoformat() == "2026-11-30T10:00:00+00:00"
        assert (
            dict(activity.extra_attributes)[Ns.PARAMETER[Parameter.COMMAND]] == "tool esgf:CMIP6.tas/tas.nc"
        )
        assert provenance.credited == {AGENT, "climate-ref==0.20.5", "tool==2.0"}
        usages = {
            (usage.get_attribute(PROV_ATTR_ACTIVITY).pop(), usage.get_attribute(PROV_ATTR_ENTITY).pop())
            for usage in provenance.document.get_records(ProvUsage)
        }
        assert usages == {(activity_id, Ns.ESGF["CMIP6.tas/tas.nc"])}
        (generation,) = provenance.document.get_records(ProvGeneration)
        assert generation.get_attribute(PROV_ATTR_ENTITY) == {provenance.id("out.nc")}

    def test_ref_label(self):
        assert ref_label("run-provider") == "ref/run-provider"
        assert ref_label("ref/run-provider") == "ref/run-provider"

    def test_repeated_step_names_get_distinct_activities(self, definition):
        provenance = ExecutionProvenance(definition)

        first = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))
        second = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))
        third = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))

        assert (first, second, third) == tuple(
            provenance.activity_id(name) for name in ("ref/run", "ref/run-2", "ref/run-3")
        )
        assert set(provenance.steps) == {"run", "run-2", "run-3"}
        assert _label(provenance.document, second) == "ref/run"

    def test_step_keys_follow_their_identifiers(self, definition):
        provenance = ExecutionProvenance(definition)
        # An activity that is not a REF step, such as a callback, already has the step's name
        provenance.add_tool_activity(ToolActivity(name="ref/run"))

        step = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))

        assert step == provenance.activity_id("ref/run-2")
        assert provenance.steps == {"run-2": step}

    def test_redacted_times_are_left_out(self, definition):
        provenance = ExecutionProvenance(definition)

        activity_id = provenance.add_step(
            ProvenanceStep(name="run", agent=AGENT, started=Placeholder.TIME, ended=Placeholder.TIME)
        )

        (activity,) = provenance.document.get_record(activity_id)
        assert activity.get_startTime() is None
        assert activity.get_endTime() is None

    def test_steps_that_only_repackage_are_not_credited(self, definition):
        provenance = ExecutionProvenance(definition)

        provenance.add_step(ProvenanceStep(name="build-result", agent=AGENT, produces_data=False))

        assert provenance.credited == set()
        assert Ns.SOFTWARE[AGENT] in _identifiers(provenance.document, ProvAgent)

    def test_cited_falls_back_to_the_software_that_built_the_result(self, definition):
        provenance = ExecutionProvenance(definition)

        provenance.add_step(
            ProvenanceStep(name="build-result", agent=AGENT, ref_version="0.20.5", produces_data=False)
        )

        assert provenance.credited == set()
        assert provenance.cited == {AGENT, "climate-ref==0.20.5"}

    def test_cited_leaves_out_repackaging_once_a_step_produced_data(self, definition):
        provenance = ExecutionProvenance(definition)
        provenance.add_step(
            ProvenanceStep(name="run", agent=AGENT, ref_version="0.20.5", tools=["tool==2.0"])
        )

        provenance.add_step(
            ProvenanceStep(
                name="build-result", agent="climate-ref-other==3.0", ref_version="0.21.0", produces_data=False
            )
        )

        assert provenance.ran >= {"climate-ref-other==3.0", "climate-ref==0.21.0"}
        assert provenance.cited == {AGENT, "climate-ref==0.20.5", "tool==2.0"}

    def test_add_logged_steps(self, definition):
        with provenance_step(definition, "first", agent=AGENT) as step:
            step.generated = ["a.nc"]
        with provenance_step(definition, "second", agent=AGENT) as step:
            step.used = ["a.nc"]

        provenance = ExecutionProvenance(definition)
        steps = provenance.add_logged_steps()

        assert [step.name for step in steps] == ["first", "second"]
        assert provenance.steps == {
            "first": provenance.activity_id("ref/first"),
            "second": provenance.activity_id("ref/second"),
        }

    def test_rebuilding_gives_the_same_identifiers(self, definition):
        run = start_run(definition.output_directory)
        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        documents = []
        for _ in range(2):
            provenance = ExecutionProvenance(definition)
            provenance.add_logged_steps()
            provenance.add_step(ProvenanceStep(name="build-result", agent=AGENT, started="", ended=""))
            documents.append(_activities_by_label(provenance.document))

        assert documents[0] == documents[1]
        # The run's namespaces are the logged run's
        assert provenance.run_uuid == run
        assert provenance.id("out.nc").localpart == "out.nc"
        assert provenance.id("out.nc").namespace == execution_namespaces(run).entity
        assert documents[0]["ref/build-result"] == execution_namespaces(run).activity["ref/build-result"]

    def test_reingest_keeps_the_identifiers_and_names_the_rebuild(self, make_definition, tmp_path):
        """
        A reingest copies the step log into another output directory, and the run keeps its identifiers.

        The build there is a new activity, ``ref/rebuild-result``, not the original ``ref/build-result``.
        """
        original = make_definition()
        start_run(original.output_directory, original.output_fragment().as_posix())
        with provenance_step(original, "run-provider", agent=AGENT):
            pass
        moved = attrs.evolve(
            original, key="reingested", output_directory=tmp_path / "scratch" / "elsewhere" / "reingested"
        )
        moved.output_directory.mkdir(parents=True)
        shutil.copy(
            original.output_directory / OutputFile.STEP_LOG, moved.output_directory / OutputFile.STEP_LOG
        )

        activities = []
        for definition in (original, moved):
            provenance = ExecutionProvenance(definition)
            provenance.add_logged_steps()
            provenance.add_step(ProvenanceStep(name=provenance.build_step, agent=AGENT))
            activities.append(_activities_by_label(provenance.document))

        before, after = ExecutionProvenance(original), ExecutionProvenance(moved)
        assert (before.build_step, after.build_step) == (
            ActivityName.BUILD_RESULT,
            ActivityName.REBUILD_RESULT,
        )
        assert set(activities[0]) == {"ref/run-provider", "ref/build-result"}
        assert set(activities[1]) == {"ref/run-provider", "ref/rebuild-result"}
        assert activities[0]["ref/run-provider"] == activities[1]["ref/run-provider"]
        assert before.id("out.nc") == after.id("out.nc")
        assert after.run_fragment == before.fragment == "example/provenance-test/key"
        assert before.execution_attributes[Attribute.OUTPUT_FRAGMENT] == "example/provenance-test/key"
        assert after.execution_attributes[Attribute.OUTPUT_FRAGMENT] == "elsewhere/reingested"

    def test_build_result_writes_rebuild_after_a_reingest(self, make_definition, tmp_path):
        original = make_definition()
        start_run(original.output_directory, "original/fragment")
        output, metric = _bundles(original.output_directory)

        Result.build_from_output_bundle(original, cmec_output_bundle=output, cmec_metric_bundle=metric)

        document = ProvDocument.deserialize(
            original.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        assert set(_activities_by_label(document)) == {"ref/rebuild-result"}

    @pytest.mark.parametrize("run_record", [True, False], ids=["redacted-run", "older-log"])
    def test_redacted_log_replays_stably(self, definition, run_record):
        """A step log redacted by regression capture, or one without a run, gives the same identifiers."""
        definition.output_directory.mkdir(parents=True)
        record = {
            "name": "run-provider",
            "agent": AGENT,
            "started": Placeholder.TIME,
            "activities": [{"name": "tool/run", "environment": Placeholder.ENVIRONMENT}],
        }
        lines = [json.dumps(record), json.dumps(record | {"name": "other", "activities": []})]
        if run_record:
            lines.insert(
                0, json.dumps({"run": Placeholder.UUID, "output_fragment": Placeholder.OUTPUT_FRAGMENT})
            )
        (definition.output_directory / OutputFile.STEP_LOG).write_text("\n".join(lines) + "\n")

        activities = []
        for _ in range(2):
            provenance = ExecutionProvenance(definition)
            provenance.add_logged_steps()
            activities.append(_activities_by_label(provenance.document))

        assert activities[0] == activities[1]
        assert set(activities[0]) == {"ref/run-provider", "ref/other", "tool/run"}
        # Without a logged run UUID, it is derived from the execution's output fragment
        run = uuid.uuid5(
            uuid.NAMESPACE_URL, "https://climate-ref.org/id/execution/example/provenance-test/key"
        )
        assert provenance.run_uuid == run == _derived_run_uuid("example/provenance-test/key")
        assert activities[0]["ref/run-provider"] == execution_namespaces(run).activity["ref/run-provider"]
        # A redacted fragment builds the result, and a redacted environment is left out
        assert provenance.build_step == ActivityName.BUILD_RESULT
        assert not [
            entity
            for entity in provenance.document.get_records(ProvEntity)
            if Type.SOFTWARE_ENVIRONMENT in entity.get_attribute(PROV_TYPE)
        ]

    def test_tools_record_their_commits(self, definition):
        provenance = ExecutionProvenance(definition)

        provenance.add_step(
            ProvenanceStep(
                name="run-provider",
                agent=AGENT,
                ref_version="0.20.5",
                tools=["tool==2.0", "other==1.0", "redacted==<VERSION>"],
                commits={
                    "tool": "abc123",
                    "redacted": Placeholder.COMMIT,
                    "unlisted": "def456",
                    "climate-ref-example": "f00",
                    "climate-ref": "ba5-dirty",
                },
            )
        )

        def attribute(name_version, term):
            (agent,) = provenance.document.get_record(Ns.SOFTWARE[encode_local_name(name_version)])
            return agent.get_attribute(term)

        assert attribute("tool==2.0", Attribute.GIT_COMMIT) == {"abc123"}
        assert attribute("other==1.0", Attribute.GIT_COMMIT) == set()
        assert attribute("redacted==<VERSION>", Attribute.GIT_COMMIT) == set()
        assert attribute(AGENT, Attribute.GIT_COMMIT) == {"f00"}
        assert attribute(AGENT, Attribute.GIT_DIRTY) == set()
        assert attribute("climate-ref==0.20.5", Attribute.GIT_COMMIT) == {"ba5"}
        assert attribute("climate-ref==0.20.5", Attribute.GIT_DIRTY) == {True}
        assert "unlisted" not in str(provenance.document.get_records(ProvAgent))

    def test_software_states_its_name_and_version(self, definition):
        provenance = ExecutionProvenance(definition)

        for name_version in ("tool==2.0", "unversioned", "redacted==<VERSION>"):
            provenance.software(name_version)

        def attributes(name_version):
            (agent,) = provenance.document.get_record(Ns.SOFTWARE[encode_local_name(name_version)])
            return {
                key: agent.get_attribute(key)
                for key in (PROV_TYPE, Attribute.SOFTWARE_NAME, Attribute.SOFTWARE_VERSION)
            }

        assert attributes("tool==2.0") == {
            PROV_TYPE: {PROV["SoftwareAgent"]},
            Attribute.SOFTWARE_NAME: {"tool"},
            Attribute.SOFTWARE_VERSION: {"2.0"},
        }
        # An unknown or redacted version is left out
        assert attributes("unversioned")[Attribute.SOFTWARE_VERSION] == set()
        assert attributes("redacted==<VERSION>")[Attribute.SOFTWARE_NAME] == {"redacted"}
        assert attributes("redacted==<VERSION>")[Attribute.SOFTWARE_VERSION] == set()

    def test_add_types(self, definition):
        provenance = ExecutionProvenance(definition)

        identifier = provenance.add_types("plot.png", Type.FIGURE, Type.SETTINGS)
        provenance.add_types("plot.png", Type.FIGURE)

        assert identifier == provenance.id("plot.png")
        assert _types(provenance.document.unified(), identifier) == {Type.FIGURE, Type.SETTINGS}

    def test_import_native(self, definition):
        native = ProvDocument()
        native.add_namespace("tool", "https://tool.example.org/")
        run = native.activity("tool:run")
        output = native.entity("tool:file/out.nc", {"tool:path": f"{definition.output_directory}/out.nc"})
        native.wasGeneratedBy(output, run)
        provenance = ExecutionProvenance(definition)

        def rename(value):
            if isinstance(value, str):
                return provenance.relative(value)
            if getattr(value, "localpart", None) == "file/out.nc":
                return provenance.reference("out.nc")
            return value

        provenance.import_native(native, rename)

        assert provenance.id("out.nc") in _identifiers(provenance.document, ProvEntity)
        assert native.valid_qualified_name("tool:run") in _identifiers(provenance.document, ProvActivity)
        (imported,) = provenance.document.get_record(provenance.id("out.nc"))
        assert {str(value) for _, value in imported.extra_attributes} == {"out.nc"}

    def test_import_native_declares_only_used_namespaces(self, definition):
        native = ProvDocument()
        # Renamed away, and with a prefix the REF uses itself
        native.add_namespace("software", "https://tool.example.org/software")
        native.add_namespace("unused", "https://tool.example.org/unused")
        attribute = native.add_namespace("attribute", "https://tool.example.org/attribute")
        native.activity("software:tool==1.0", other_attributes={attribute["name"]: "tool"})
        provenance = ExecutionProvenance(definition)
        run = provenance.activity_id("tool/run")

        def rename(value):
            renamed = getattr(getattr(value, "namespace", None), "prefix", None) == "software"
            return run if renamed else value

        provenance.import_native(native, rename)
        provenance.write()

        prefixes = json.loads((definition.output_directory / OutputFile.PROVENANCE_DOCUMENT).read_text())[
            "prefix"
        ]
        assert prefixes["software"] == Ns.SOFTWARE.uri
        assert prefixes["attribute"] == attribute.uri
        assert "unused" not in prefixes
        assert not [prefix for prefix in prefixes if prefix.startswith("software_")]

    def test_write_has_no_absolute_paths(self, definition, input_dir, tmp_path):
        provider = definition.diagnostic.provider
        package_directory = provider._package_directory()
        with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True) as step:
            step.used = [str(input_dir / "CMIP6.tas" / "tas.nc"), f"{package_directory}/params.json"]
            step.parameters["command"] = (
                f"tool --params {package_directory}/params.json "
                f"--input {input_dir}/CMIP6.tas/tas.nc --output {definition.output_directory}/out"
            )
            definition.output_directory.mkdir(parents=True, exist_ok=True)
            (definition.output_directory / "out.nc").write_text("out")

        provenance = ExecutionProvenance(definition)
        provenance.add_logged_steps()
        assert provenance.write() == OutputFile.PROVENANCE_DOCUMENT

        text = (definition.output_directory / OutputFile.PROVENANCE_DOCUMENT).read_text()
        assert str(tmp_path) not in text
        assert os.path.expanduser("~") not in text

        def strings(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    yield key
                    yield from strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from strings(item)
            elif isinstance(value, str):
                yield value

        for value in strings(json.loads(text)):
            assert not value.startswith("/"), value
            assert " /" not in value, value

    def test_write_is_deterministic(self, definition):
        documents = []
        for _ in range(2):
            provenance = ExecutionProvenance(definition)
            step = ProvenanceStep(name="run", agent=AGENT, started="2026-11-30T10:00:00+00:00", ended="")
            step.generated = ["b.nc", "a.nc"]
            provenance.add_step(step)
            provenance.add_step(step)
            provenance.write()
            documents.append((definition.output_directory / OutputFile.PROVENANCE_DOCUMENT).read_text())

        assert documents[0] == documents[1]
        document = ProvDocument.deserialize(content=documents[0], format="json")
        assert len(document.get_records()) == len(set(document.get_records()))

    def test_identifiers_serialise_as_rdf_and_xml(self, make_definition):
        definition = make_definition({"CMIP6.CDRMIP CMIP.MPI-M.esm 1pctCO2": ["tas file.nc"]})
        provenance = ExecutionProvenance(definition)
        activity = provenance.add_step(
            ProvenanceStep(
                name="run provider",
                agent=AGENT,
                tools=["some tool==1 beta"],
                generated=["plot with spaces.png"],
                parameters={"a setting": "a value"},
                activities=[ToolActivity(name="some tool/run", environment="software:conda/env x")],
            )
        )
        provenance.write()
        document = ProvDocument.deserialize(
            definition.output_directory / OutputFile.PROVENANCE_DOCUMENT, format="json"
        )

        turtle = document.serialize(format="rdf", rdf_format="turtle")

        graph = Graph().parse(data=turtle, format="turtle")
        subjects = {str(subject) for subject in graph.subjects()}
        assert provenance.id("plot with spaces.png").uri in subjects
        assert provenance.id("plot with spaces.png").uri.endswith("/entity/plot%20with%20spaces.png")
        assert "https://climate-ref.org/id/diagnostic/example/provenance-test@1" in subjects
        assert f"{Ns.ESGF.uri}CMIP6.CDRMIP%20CMIP.MPI-M.esm%201pctCO2/tas%20file.nc" in subjects
        assert activity.uri in subjects
        assert provenance.activity_id("some tool/run").uri in subjects
        assert f"{Ns.SOFTWARE.uri}conda/env%20x" in subjects
        assert activity.uri.startswith(EXECUTION_URI)

        pytest.importorskip("lxml")
        xml = document.serialize(format="xml")
        assert ProvDocument.deserialize(content=xml, format="xml").get_record(activity)


class TestProvenanceRoots:
    def test_default_maps_package_directory(self, provider):
        roots = provider._provenance_roots()

        # The provider is a DiagnosticProvider, so its package is the one of its diagnostics
        assert roots == {**data_roots(), f"{PACKAGE_DIRECTORY}/": f"package:{provider_agent(provider)}/"}

    def test_core_provider_without_diagnostics_has_no_package(self):
        # Its class is defined in climate-ref-core, and no diagnostic names its package
        assert DiagnosticProvider("Empty", "2.0")._provenance_roots() == data_roots()

    def test_provider_class_defines_package(self):
        class PackagedProvider(DiagnosticProvider):
            pass

        PackagedProvider.__module__ = "email.mime.text"

        roots = PackagedProvider("Packaged", "2.0")._provenance_roots()

        assert roots == {**data_roots(), f"{PACKAGE_DIRECTORY}/": "package:climate-ref-packaged==2.0/"}

    def test_conda_adds_environment_root(self, tmp_path):
        provider = CondaDiagnosticProvider("Conda", "2.0")
        provider.prefix = tmp_path / "software" / "conda"

        roots = provider._provenance_roots()

        assert roots == {**data_roots(), f"{tmp_path}/software/conda/": "software:conda/"}


class TestDataRoots:
    @pytest.fixture
    def registries(self, tmp_path, mocker, monkeypatch):
        """Registries in a cache directory of their own, two of which share a directory."""
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path / "cache"))
        directories = {
            "masks": tmp_path / "cache" / "shared",
            "shared": tmp_path / "cache" / "shared",
            "versioned": tmp_path / "cache" / "versioned" / "v1",
        }
        manager = mocker.patch.object(providers, "dataset_registry_manager")
        manager.keys.return_value = list(directories)
        manager.__getitem__.side_effect = lambda name: mocker.Mock(abspath=directories[name])
        return tmp_path / "cache"

    def test_registries_and_caches(self, registries):
        assert data_roots() == {
            f"{registries}/": "cache:",
            # Of registries sharing a directory, the name that sorts first names it
            f"{registries}/shared/": "registry:masks/",
            f"{registries}/versioned/v1/": "registry:versioned/",
        }

    def test_files_are_named_by_registry_key_or_cache(self, registries):
        roots = data_roots()

        assert portable_path(f"{registries}/shared/a/b.nc", roots) == "registry:masks/a/b.nc"
        assert portable_path(f"{registries}/versioned/v1/c.nc", roots) == "registry:versioned/c.nc"
        assert portable_path(f"{registries}/coarsened/x.nc", roots) == "cache:coarsened/x.nc"
        assert (
            portable_identifier(portable_path(f"{registries}/coarsened/x.nc", roots))
            == Ns.CACHE["coarsened/x.nc"]
        )
        assert portable_path("/elsewhere/x.nc", roots) is None

    def test_registered_registries(self):
        roots = data_roots()

        for name in dataset_registry_manager.keys():
            directory = f"{dataset_registry_manager[name].abspath}/"
            sharing = [
                other
                for other in dataset_registry_manager.keys()
                if f"{dataset_registry_manager[other].abspath}/" == directory
            ]
            assert roots[directory] == f"registry:{min(sharing)}/"

    def test_output_directory_in_the_cache(self, tmp_path, provider, monkeypatch):
        """The output directory is removed before the cache directory it is in could replace it."""
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path))
        output = tmp_path / "scratch" / "out"
        definition = ExecutionDefinition(
            diagnostic=provider.get("provenance-test"),
            key="key",
            datasets=ExecutionDatasetCollection({}),
            root_directory=tmp_path / "scratch",
            output_directory=output,
        )

        provenance = ExecutionProvenance(definition)

        assert provenance.relative(f"--out {output} --file {output}/a.nc --cached {tmp_path}/c/x.nc") == (
            "--out . --file a.nc --cached cache:c/x.nc"
        )


def _bundles(output_directory, plots=("plot.png",)):
    output = CMECOutput.create_template()
    output["plots"] = {name: {"filename": name, "long_name": name, "description": ""} for name in plots}
    metric = {"DIMENSIONS": {"json_structure": []}, "RESULTS": {}}
    return output, metric


class TestBuildFromOutputBundle:
    def test_default_document(self, definition, input_dir):
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.used = [str(input_dir / "CMIP6.tas" / "tas.nc")]
            step.generated = ["plot.png"]
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
        assert bundle["provenance"][OutputCV.PROV_DOCUMENT.value] == OutputFile.PROVENANCE_DOCUMENT
        document = ProvDocument.deserialize(
            result.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        activities = _activities_by_label(document)
        assert set(activities) == {"ref/run-provider", ref_label(ActivityName.BUILD_RESULT)}
        provenance = ExecutionProvenance(definition)
        assert activities["ref/run-provider"] == provenance.activity_id("ref/run-provider")
        assert activities[ref_label(ActivityName.BUILD_RESULT)] == provenance.activity_id("ref/build-result")
        labels = {identifier: label for label, identifier in activities.items()}
        generated = {
            (
                labels[generation.get_attribute(PROV_ATTR_ACTIVITY).pop()],
                generation.get_attribute(PROV_ATTR_ENTITY).pop(),
            )
            for generation in document.get_records(ProvGeneration)
        }
        assert generated == {
            ("ref/run-provider", provenance.id("plot.png")),
            (ref_label(ActivityName.BUILD_RESULT), provenance.id("output.json")),
            (ref_label(ActivityName.BUILD_RESULT), provenance.id("diagnostic.json")),
            (ref_label(ActivityName.BUILD_RESULT), provenance.id("series.json")),
        }
        used = {
            usage.get_attribute(PROV_ATTR_ENTITY).pop()
            for usage in document.get_records(ProvUsage)
            if usage.get_attribute(PROV_ATTR_ACTIVITY).pop()
            == activities[ref_label(ActivityName.BUILD_RESULT)]
        }
        assert used == {provenance.id("plot.png")}

    def test_only_figures_are_typed(self, definition, input_dir):
        """Figures say what they are; no file is typed by its role, which the relations give."""
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.used = [str(input_dir / "CMIP6.tas" / "tas.nc")]
            step.generated = ["plot.png", "data.nc"]
        output, metric = _bundles(definition.output_directory)
        output["data"] = {"data": {"filename": "data.nc", "long_name": "data", "description": ""}}
        output["html"] = {"index": {"filename": "index.html", "long_name": "index", "description": ""}}

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        document = ProvDocument.deserialize(
            result.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        provenance = ExecutionProvenance(definition)
        assert _types(document, provenance.id("plot.png")) == {Type.FIGURE}
        for name in ("data.nc", "index.html", "output.json", "diagnostic.json", "series.json"):
            assert _types(document, provenance.id(name)) == set(), name
        assert _types(document, Ns.ESGF["CMIP6.tas/tas.nc"]) == set()

    def test_citations_credit_the_builders_without_logged_steps(self, definition):
        # A diagnostic that computes its outputs in Python, such as the example provider, logs no steps
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        entries = read_citations(result.to_output_path(CITATIONS_FILE))
        assert {entry.key for entry in entries if entry.kind == SOFTWARE_KIND} == {
            f"software:{AGENT}",
            f"software:{ref_agent()}",
        }

    def test_citations_credit_only_data_producers_with_logged_steps(self, definition):
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.tools = ["tool==2.0"]
            step.generated = ["plot.png"]
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        keys = [entry.key for entry in read_citations(result.to_output_path(CITATIONS_FILE))]
        # build-result ran with the same wrapper and climate-ref, which are listed once
        assert sorted(keys) == sorted({f"software:{AGENT}", f"software:{ref_agent()}", "software:tool==2.0"})

    def test_citations_without_a_document_credit_the_builders(self, definition, mocker):
        mocker.patch.object(ExecutionProvenance, "__init__", side_effect=RuntimeError("broken"))
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        keys = {entry.key for entry in read_citations(result.to_output_path(CITATIONS_FILE))}
        assert keys == {f"software:{AGENT}", f"software:{ref_agent()}"}

    def test_caller_provenance_is_used(self, definition):
        provenance = ExecutionProvenance(definition)
        provenance.add_step(ProvenanceStep(name="custom", agent=AGENT, generated=["plot.png"]))
        provenance.add_step(
            ProvenanceStep(
                name=ActivityName.BUILD_RESULT, agent=AGENT, produces_data=False, generated=["output.json"]
            )
        )
        output, metric = _bundles(definition.output_directory)

        Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric, provenance=provenance
        )

        # The caller's build step is kept, and no second one is added
        assert set(provenance.steps) == {"custom", ActivityName.BUILD_RESULT}
        document = ProvDocument.deserialize(
            definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        assert set(_activities_by_label(document)) == {"ref/custom", ref_label(ActivityName.BUILD_RESULT)}

    def test_caller_provenance_gets_build_step(self, definition):
        provenance = ExecutionProvenance(definition)
        output, metric = _bundles(definition.output_directory)

        Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric, provenance=provenance
        )

        assert set(provenance.steps) == {ActivityName.BUILD_RESULT}

    def test_failure_does_not_fail_the_result(self, definition, mocker):
        mocker.patch.object(ExecutionProvenance, "write", side_effect=RuntimeError("broken"))
        output, metric = _bundles(definition.output_directory)
        cmec_output = CMECOutput.model_validate(output)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=cmec_output, cmec_metric_bundle=CMECMetric.model_validate(metric)
        )

        assert result.successful
        bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
        assert OutputCV.PROV_DOCUMENT.value not in bundle["provenance"]
        assert not definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT).exists()

    def test_caller_bundle_is_not_changed(self, definition):
        output, metric = _bundles(definition.output_directory)
        cmec_output = CMECOutput.model_validate(output)

        Result.build_from_output_bundle(definition, cmec_output_bundle=cmec_output, cmec_metric_bundle=metric)

        assert OutputCV.PROV_DOCUMENT.value not in (cmec_output.provenance.model_extra or {})


class SteppingDiagnostic(Diagnostic):
    """Logs one ``run-provider`` step per execute, tagged with the run number."""

    name = "Stepping test"
    slug = "stepping-test"
    data_requirements = (DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),)

    def __init__(self):
        super().__init__()
        self.runs = 0

    def execute(self, definition):
        self.runs += 1
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.parameters["run"] = str(self.runs)
            step.generated = ["plot.png"]

    def build_execution_result(self, definition):
        output, metric = _bundles(definition.output_directory)
        return Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )


SteppingDiagnostic.__module__ = "email.mime.text"


class TestStepLogPerRun:
    @pytest.fixture
    def stepping(self, provider, definition):
        diagnostic = SteppingDiagnostic()
        provider.register(diagnostic)
        return attrs.evolve(definition, diagnostic=diagnostic)

    def test_rerun_into_the_same_directory_keeps_only_its_own_steps(self, stepping):
        first = stepping.diagnostic.run(stepping)
        first_document = ProvDocument.deserialize(
            first.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )

        first_uuid = uuid.UUID(_read_run_record(stepping.output_directory)["run"])
        second = stepping.diagnostic.run(stepping)

        (logged,) = _logged_steps(stepping)
        assert logged.parameters == {"run": "2"}
        # Each run gets its own UUID, which scopes its identifiers
        second_uuid = uuid.UUID(_read_run_record(stepping.output_directory)["run"])
        assert first_uuid != second_uuid
        document = ProvDocument.deserialize(
            second.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        activities = [
            identifier
            for identifier in _identifiers(document, ProvActivity)
            if _label(document, identifier) == "ref/run-provider"
        ]
        assert activities == [execution_namespaces(second_uuid).activity["ref/run-provider"]]
        assert _identifiers(document, ProvActivity).isdisjoint(_identifiers(first_document, ProvActivity))
        # The run record names the output fragment the run wrote to
        assert _read_run_record(stepping.output_directory)["output_fragment"] == "example/provenance-test/key"

    def test_building_from_an_existing_directory_keeps_the_log(self, stepping):
        """Reingest and regression replay build from the log a run left, and must not clear it."""
        stepping.diagnostic.run(stepping)
        log = (stepping.output_directory / OutputFile.STEP_LOG).read_text()

        result = stepping.diagnostic.build_execution_result(stepping)

        assert (stepping.output_directory / OutputFile.STEP_LOG).read_text() == log
        document = ProvDocument.deserialize(
            result.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        run = _read_run_record(stepping.output_directory)["run"]
        assert (
            _activities_by_label(document)["ref/run-provider"]
            == execution_namespaces(run).activity["ref/run-provider"]
        )
        assert ref_label(ActivityName.BUILD_RESULT) in _activities_by_label(document)

    def test_start_run(self, definition):
        assert _read_run_record(definition.output_directory) == {}

        run = start_run(definition.output_directory, "example/provenance-test/key")
        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        first, _ = (definition.output_directory / OutputFile.STEP_LOG).read_text().splitlines()
        assert json.loads(first) == {"run": str(run), "output_fragment": "example/provenance-test/key"}
        assert _read_run_record(definition.output_directory) == json.loads(first)
        assert run.version == 4
        # The run record is not a step
        assert [step.name for step in read_step_log(definition.output_directory)] == ["run-provider"]

    def test_failure_to_start_the_run_is_logged(self, definition, mocker, caplog):
        mocker.patch("pathlib.Path.open", side_effect=OSError("read-only"))

        run = start_run(definition.output_directory)

        assert run.version == 4
        _assert_warned(caplog, "Could not record the run UUID")

    def test_clear_step_log(self, definition):
        clear_step_log(definition.output_directory)  # nothing to remove, not even the directory
        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        clear_step_log(definition.output_directory)

        assert not (definition.output_directory / OutputFile.STEP_LOG).exists()
        assert definition.output_directory.is_dir()

    def test_failure_to_clear_the_step_log_does_not_fail_the_run(self, stepping, mocker, caplog):
        mocker.patch("pathlib.Path.unlink", side_effect=PermissionError("read-only"))

        result = stepping.diagnostic.run(stepping)

        assert result.successful
        _assert_warned(caplog, "Could not remove the provenance step log")

    def test_corrupt_line_loses_only_itself(self, definition, caplog):
        start_run(definition.output_directory)
        with provenance_step(definition, "first", agent=AGENT):
            pass
        # A worker killed while writing a step leaves a line cut short
        with (definition.output_directory / OutputFile.STEP_LOG).open("a", encoding="utf-8") as stream:
            stream.write('{"name": "second", "agent": \n')
        with provenance_step(definition, "third", agent=AGENT):
            pass

        assert [step.name for step in read_step_log(definition.output_directory)] == ["first", "third"]
        assert "run" in _read_run_record(definition.output_directory)
        _assert_warned(caplog, "Skipping line 3")


ENVIRONMENT = SoftwareEnvironment(
    reference="software:conda/tool-0123abcd",
    platform="linux-64",
    python="3.12.1",
    packages={"tool": "2.0", "numpy": "2.1.0", "python": "3.12.1", "unrelated": "9"},
    selected=("numpy", "python", "tool"),
    commits={"tool": "c0ffee"},
)


def _relations(document, cls, *, subject=0, obj=1):
    return {
        (values[subject], values[obj])
        for values in (
            [value for _, value in record.formal_attributes] for record in document.get_records(cls)
        )
    }


class TestToolActivity:
    def test_is_logged_inside_its_step(self, definition, input_dir):
        output = definition.output_directory
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            step.parameters["command"] = "tool"
            with tool_activity(
                definition, step, "tool/run", tools=["tool"], environment=ENVIRONMENT, track_outputs=True
            ) as activity:
                assert current_step.get() is activity
                activity.used = [str(input_dir / "CMIP6.tas" / "tas.nc")]
                output.mkdir(parents=True, exist_ok=True)
                (output / "out.nc").write_text("out")
            assert current_step.get() is step

        (logged,) = _logged_steps(definition)
        assert logged.generated == []
        (run,) = logged.activities
        assert run.name == "tool/run"
        assert run.tools == ["tool==2.0"]
        assert run.commits == {"tool": "c0ffee"}
        assert run.environment == "software:conda/tool-0123abcd"
        # The environment's snapshot is written, and is not an output
        assert run.generated == ["out.nc"]
        snapshot = json.loads((output / ENVIRONMENT_FILE).read_text())
        assert snapshot["software:conda/tool-0123abcd"]["packages"]["unrelated"] == "9"

    def test_failing_call_logs_nothing(self, definition):
        with pytest.raises(RuntimeError):
            with provenance_step(definition, "run-provider", agent=AGENT) as step:
                with tool_activity(definition, step, "tool/run"):
                    raise RuntimeError("tool failed")

        assert _logged_steps(definition) == []
        assert current_step.get() is None

    def test_callbacks_keep_their_end_times(self, definition):
        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            with tool_activity(definition, step, "tool/run") as call:
                call.activities.append(
                    ToolActivity(name="ref/transform", started=TIME_A, ended=TIME_B, tools=[AGENT])
                )
                # A callback still running when the call ends gets the call's end time
                call.activities.append(ToolActivity(name="ref/unfinished", started=TIME_A, tools=[AGENT]))

        (logged,) = _logged_steps(definition)
        (call,) = logged.activities
        finished, unfinished = call.activities
        assert (finished.started, finished.ended) == (TIME_A, TIME_B)
        assert call.ended > TIME_B
        assert unfinished.ended == call.ended

    def test_failure_to_record_the_environment_does_not_fail(self, definition, mocker):
        mocker.patch(
            "climate_ref_core.provenance.steplog._record_environment", side_effect=OSError("read-only")
        )

        with provenance_step(definition, "run-provider", agent=AGENT) as step:
            with tool_activity(definition, step, "tool/run", tools=["tool"], environment=ENVIRONMENT):
                pass

        (logged,) = _logged_steps(definition)
        assert logged.activities[0].environment == ""
        assert logged.activities[0].tools == ["tool==2.0"]

    def test_document(self, definition, input_dir):
        start_run(definition.output_directory)
        with provenance_step(definition, "prepare", agent=AGENT) as step:
            step.settings["tool/setup"] = {"options": {"out": f"{definition.output_directory}/x"}, "a": "b"}
            with tool_activity(definition, step, "tool/run", tools=["tool"], environment=ENVIRONMENT) as run:
                run.used = [str(input_dir / "CMIP6.tas" / "tas.nc"), "execution:tool/setup"]
                run.generated = ["out.nc"]
                run.parameters["options"] = {"path": f"{definition.output_directory}/y"}
                run.activities.append(
                    ToolActivity(
                        name="ref/transform",
                        tools=["climate-ref-example==1.0"],
                        used=["cache:c/x.nc"],
                        parameters={"settings": [{"path": f"{definition.output_directory}/z"}]},
                    )
                )

        provenance = ExecutionProvenance(definition)
        provenance.add_logged_steps()
        document = provenance.document.unified()

        prepare, call = provenance.steps["prepare"], provenance.activity_id("tool/run")
        assert _label(document, call) == "tool/run"
        (activity,) = document.get_record(call)
        # Values other than strings are JSON, with the output directory removed
        assert dict(activity.extra_attributes)[Ns.PARAMETER["options"]] == Literal(
            '{"path": "y"}', Datatype.JSON
        )
        # Tool activities do not carry the execution's facts, which are on the REF's steps
        assert Attribute.RUN not in dict(activity.extra_attributes)
        # The step started the call, and the call started the callback, which informed it;
        # the step and the call are not linked by communication
        transform = provenance.activity_id("ref/transform")
        assert _relations(provenance.document, ProvStart, obj=2) == {(call, prepare), (transform, call)}
        assert _relations(provenance.document, ProvCommunication) == {(call, transform)}
        associations = {
            (values[1], values[2])
            for values in (
                [value for _, value in record.formal_attributes]
                for record in provenance.document.get_records(ProvAssociation)
            )
            if values[0] == call
        }
        assert associations == {(Ns.SOFTWARE["tool==2.0"], provenance.plan)}
        assert "tool==2.0" in provenance.credited
        # The callback is an activity of the REF code the tool called, with its own settings and usage
        assert _types(document, transform) == {Type.CALLBACK}
        assert _label(document, transform) == "ref/transform"
        (callback,) = document.get_record(transform)
        assert callback.get_attribute(Ns.PARAMETER[Parameter.CALLBACK_SETTINGS]) == {
            Literal('[{"path": "z"}]', Datatype.JSON)
        }
        assert (transform, Ns.SOFTWARE["climate-ref-example==1.0"]) in _relations(
            provenance.document, ProvAssociation
        )
        assert (transform, Ns.CACHE["c/x.nc"]) in _relations(provenance.document, ProvUsage)
        # The step generated the settings; the call used them, the environment and the input
        setup = provenance.execution_id("tool/setup")
        assert _types(document, setup) == {Type.SETTINGS}
        (settings,) = document.get_record(setup)
        assert settings.get_attribute(Ns.PARAMETER["options"]) == {Literal('{"out": "x"}', Datatype.JSON)}
        assert settings.get_attribute(Ns.PARAMETER["a"]) == {"b"}
        assert (setup, prepare) in _relations(provenance.document, ProvGeneration)
        environment = Ns.SOFTWARE["conda/tool-0123abcd"]
        assert {(call, setup), (call, environment), (call, Ns.ESGF["CMIP6.tas/tas.nc"])} <= _relations(
            provenance.document, ProvUsage
        )
        # The environment is used in its role
        roles = {
            usage.get_attribute(PROV_ATTR_ENTITY).pop(): usage.get_attribute(PROV["role"])
            for usage in provenance.document.get_records(ProvUsage)
            if usage.get_attribute(PROV_ATTR_ACTIVITY) == {call}
        }
        assert roles[environment] == {Role.ENVIRONMENT}
        assert roles[setup] == set()
        # Outputs derive from the files used, not from the settings or the environment
        assert _relations(provenance.document, ProvDerivation) == {
            (provenance.id("out.nc"), Ns.ESGF["CMIP6.tas/tas.nc"])
        }
        (entity,) = document.get_record(environment)
        attributes = {str(key): value for key, value in entity.attributes}
        assert attributes["prov:type"] == Type.SOFTWARE_ENVIRONMENT
        assert attributes["ref:platform"] == "linux-64"
        assert attributes["ref:python_version"] == "3.12.1"
        assert attributes["ref:package_count"] == 4
        assert attributes["ref:packages_sha256"] == ENVIRONMENT.packages_sha256
        assert attributes["ref:packages"] == Literal(
            json.dumps({"numpy": "2.1.0", "python": "3.12.1", "tool": "2.0"}), Datatype.JSON
        )

    def test_lineage_keeps_the_context_of_the_call(self, definition, input_dir):
        with provenance_step(definition, "prepare", agent=AGENT) as step:
            step.settings["tool/setup"] = {"a": "1"}
            with tool_activity(definition, step, "tool/run", tools=["tool"], environment=ENVIRONMENT) as run:
                run.used = [
                    str(input_dir / "CMIP6.tas" / "tas.nc"),
                    "registry:other/unrelated.nc",
                    "execution:tool/setup",
                ]
                run.generated = ["out.nc"]
                run.derivations = [("out.nc", str(input_dir / "CMIP6.tas" / "tas.nc"))]
                # A call back into the REF explains how the tool ran
                run.activities.append(ToolActivity(name="ref/transform", tools=["climate-ref-example==1.0"]))
        provenance = ExecutionProvenance(definition)
        provenance.add_logged_steps()

        kept = lineage(provenance.document, provenance.id("out.nc"))

        identifiers = {record.identifier for record in kept.get_records() if record.identifier}
        assert {
            provenance.activity_id("tool/run"),
            provenance.activity_id("ref/transform"),
            Ns.SOFTWARE["climate-ref-example==1.0"],
            provenance.steps["prepare"],
            provenance.execution_id("tool/setup"),
            Ns.SOFTWARE["conda/tool-0123abcd"],
            Ns.SOFTWARE["tool==2.0"],
            Ns.ESGF["CMIP6.tas"],
        } <= identifiers
        assert Ns.REGISTRY["other/unrelated.nc"] not in identifiers

    def test_without_an_environment_snapshot(self, definition):
        provenance = ExecutionProvenance(definition)

        call = provenance.add_tool_activity(ToolActivity(name="tool/run", environment="software:python/abc"))

        (entity,) = provenance.document.get_record(Ns.SOFTWARE["python/abc"])
        assert dict(entity.extra_attributes) == {PROV_TYPE: Type.SOFTWARE_ENVIRONMENT}
        assert (call, Ns.SOFTWARE["python/abc"]) in _relations(provenance.document, ProvUsage)
        assert provenance.environment("") is None
        assert provenance.environment("/abs/env") is None

    def test_repeated_calls_get_distinct_activities(self, definition):
        provenance = ExecutionProvenance(definition)

        step = ProvenanceStep(
            name="run", agent=AGENT, activities=[ToolActivity(name="tool/run"), ToolActivity(name="tool/run")]
        )
        provenance.add_step(step)

        assert {provenance.activity_id("tool/run"), provenance.activity_id("tool/run-2")} <= _identifiers(
            provenance.document, ProvActivity
        )


def test_package_files_configure_rather_than_feed_an_activity(definition, input_dir):
    provenance = ExecutionProvenance(definition)

    provenance.add_step(
        ProvenanceStep(
            name="run-provider",
            agent=AGENT,
            used=[str(input_dir / "CMIP6.tas" / "tas.nc"), f"package:{AGENT}/params.py"],
            generated=["out.nc"],
        )
    )

    # The activity used both, but its output derives from the data only
    used = _relations(provenance.document, ProvUsage)
    assert {entity for _, entity in used} >= {Ns.ESGF["CMIP6.tas/tas.nc"], Ns.PACKAGE[f"{AGENT}/params.py"]}
    derivations = _relations(provenance.document, ProvDerivation)
    assert derivations == {(provenance.id("out.nc"), Ns.ESGF["CMIP6.tas/tas.nc"])}


def test_identifiers_are_below_one_path():
    for namespace in (Ns.SOFTWARE, Ns.ESGF, Ns.REGISTRY, Ns.DIAGNOSTIC, Ns.CACHE, Ns.PACKAGE):
        assert namespace.uri.startswith("https://climate-ref.org/id/")
    assert EXECUTION_URI.startswith("https://climate-ref.org/id/")


class ComputingDiagnostic(Diagnostic):
    """Computes its output in Python, logging no steps, like the example provider."""

    name = "Computing test"
    slug = "computing-test"
    data_requirements = (DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),)
    fail = False

    def execute(self, definition):
        if self.fail:
            raise RuntimeError("the computation failed")
        definition.to_output_path("result.nc").write_text("computed")

    def build_execution_result(self, definition):
        output, metric = _bundles(definition.output_directory)
        return Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )


ComputingDiagnostic.__module__ = "email.mime.text"


class TestExecuteStep:
    @pytest.fixture
    def computing(self, provider, definition):
        diagnostic = ComputingDiagnostic()
        provider.register(diagnostic)
        return attrs.evolve(definition, diagnostic=diagnostic)

    def test_a_diagnostic_without_steps_gets_one(self, computing, input_dir):
        result = computing.diagnostic.run(computing)

        (step,) = _logged_steps(computing)
        assert step.name == ActivityName.EXECUTE
        assert step.agent == AGENT
        assert step.used == [str(input_dir / "CMIP6.tas" / "tas.nc")]
        assert step.generated == ["result.nc"]
        # The output is linked to the input it was computed from
        document = ProvDocument.deserialize(
            result.to_output_path(OutputFile.PROVENANCE_DOCUMENT), format="json"
        )
        provenance = ExecutionProvenance(computing)
        execute = provenance.activity_id("ref/execute")
        assert (provenance.id("result.nc"), execute) in _relations(document, ProvGeneration)
        assert (provenance.id("result.nc"), Ns.ESGF["CMIP6.tas/tas.nc"]) in _relations(
            document, ProvDerivation
        )
        assert (execute, Ns.SOFTWARE[AGENT]) in _relations(document, ProvAssociation)

    def test_nothing_is_logged_when_execute_fails(self, computing):
        computing.diagnostic.fail = True

        with pytest.raises(RuntimeError):
            computing.diagnostic.run(computing)

        assert _logged_steps(computing) == []


class TestReferences:
    def test_software_name(self):
        assert software_name("ilamb3==2026.6.15") == "ilamb3"
        assert software_name("ilamb3") == "ilamb3"

    def test_ref_agent(self):
        name, version = _ref_distribution()
        assert name in {"climate-ref", "climate-ref-core"}
        assert ref_agent() == f"climate-ref=={version}"
        assert ref_agent("0.20.5") == "climate-ref==0.20.5"

    def test_reference_builders(self):
        assert registry_reference("ilamb", "a/b.nc") == "registry:ilamb/a/b.nc"
        assert cache_reference("ilamb-coarsened", "x.nc") == "cache:ilamb-coarsened/x.nc"
        assert package_reference("pmp==1.0", "params/p.py") == "package:pmp==1.0/params/p.py"
        # Without a file, the root, as provenance roots map directories to
        assert registry_reference("ilamb") == "registry:ilamb/"
        assert portable_identifier(cache_reference("c", "x.nc")) == Ns.CACHE["c/x.nc"]
        assert portable_identifier(package_reference("p==1", "f")) == Ns.PACKAGE["p==1/f"]
        assert portable_identifier(registry_reference("r", "k")) == Ns.REGISTRY["r/k"]

    def test_portable_path_uses_the_longest_root(self):
        roots = {"/data/": "registry:a/", "/data/nested/": "registry:b/"}

        assert portable_path("/data/nested/x.nc", roots) == "registry:b/x.nc"
        assert portable_path("/data/x.nc", roots) == "registry:a/x.nc"
        assert portable_path("/elsewhere/data/x.nc", roots) is None

    def test_shared_namespaces_are_declared_by_every_document(self, definition):
        provenance = ExecutionProvenance(definition)

        declared = {namespace.prefix for namespace in provenance.document.get_registered_namespaces()}
        assert {namespace.prefix for namespace in Ns.SHARED} <= declared


def test_input_paths(tmp_path, provider):
    frames = {
        SourceDatasetType.CMIP6: DatasetCollection(
            pd.DataFrame([{"instance_id": "m", "path": "/m/a.nc"}, {"instance_id": "m", "path": "/m/b.nc"}]),
            "instance_id",
        ),
        SourceDatasetType.obs4MIPs: DatasetCollection(
            pd.DataFrame([{"instance_id": "o", "path": "/o/c.nc"}]), "instance_id"
        ),
    }
    definition = ExecutionDefinition(
        diagnostic=provider.get("provenance-test"),
        key="key",
        datasets=ExecutionDatasetCollection(frames),
        root_directory=tmp_path,
        output_directory=tmp_path / "out",
    )

    assert input_paths(definition) == ["/m/a.nc", "/m/b.nc", "/o/c.nc"]
    assert input_paths(definition, [SourceDatasetType.obs4MIPs]) == ["/o/c.nc"]
    # A source type the execution has no datasets of gives no files
    assert input_paths(definition, [SourceDatasetType.CMIP7]) == []


def test_iter_files_lists_links_without_following_linked_directories(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.nc").write_text("a")
    (tmp_path / "link.nc").symlink_to(tmp_path / "sub" / "a.nc")
    (tmp_path / "dangling.nc").symlink_to(tmp_path / "missing.nc")
    (tmp_path / "linked").symlink_to(tmp_path / "sub", target_is_directory=True)

    files = {path.relative_to(tmp_path).as_posix() for path in _iter_files(tmp_path)}

    assert files == {"sub/a.nc", "link.nc", "dangling.nc", "linked"}


class TestCallbackActivity:
    def test_runs_of_one_name_are_one_callback(self, definition):
        with provenance_step(definition, "run", agent=AGENT) as step:
            with tool_activity(definition, step, "tool/run") as call:
                for settings in ({"b": 1, "a": Path("/x")}, {"a": Path("/x"), "b": 1}, {"b": 2}):
                    with callback_activity("transform", tools=[AGENT], settings=settings) as callback:
                        assert current_step.get() is callback
                        assert calling_activity() is call
                assert current_step.get() is call
                assert calling_activity() is None

        (logged,) = _logged_steps(definition)
        (call,) = logged.activities
        (callback,) = call.activities
        assert callback.name == "ref/transform"
        assert callback.tools == [AGENT]
        # Settings are kept as JSON holds them, once each
        assert callback.parameters == {"settings": [{"a": "/x", "b": 1}, {"b": 2}]}
        assert callback.started <= callback.ended <= call.ended

    def test_outside_a_tool_activity_nothing_is_recorded(self, definition):
        with callback_activity("transform", tools=[AGENT]) as callback:
            assert callback is None
            assert current_step.get() is None
        with provenance_step(definition, "run", agent=AGENT) as step:
            with callback_activity("transform", tools=[AGENT]) as callback:
                assert callback is None
                assert current_step.get() is step
        assert step.activities == []

    def test_a_failure_does_not_fail_the_callback(self, definition, caplog):
        ran = False
        with provenance_step(definition, "run", agent=AGENT) as step:
            with tool_activity(definition, step, "tool/run") as call:
                call.activities.append(ToolActivity(name="ref/transform", parameters={"settings": 1}))
                with callback_activity("transform", tools=[AGENT], settings={"a": 1}) as callback:
                    ran = True
        assert ran
        assert callback is None
        _assert_warned(caplog, "Could not record the 'transform' callback")

    def test_note_used_records_on_the_caller_too(self, definition):
        note_used("cache:c/outside.nc")
        with provenance_step(definition, "run", agent=AGENT) as step:
            with tool_activity(definition, step, "tool/run") as call:
                with callback_activity("transform", tools=[AGENT]) as callback:
                    note_used("cache:c/x.nc", caller=True)
                    note_used("cache:c/x.nc", caller=True)
                    note_used("cache:c/own.nc")

        assert callback is not None
        assert callback.used == ["cache:c/x.nc", "cache:c/own.nc"]
        assert call.used == ["cache:c/x.nc"]

    def test_json_compatible(self):
        class Unknown:
            def __str__(self):
                return "unknown"

        assert json_compatible({"b": (1, 2), "a": Unknown()}) == {"a": "unknown", "b": [1, 2]}
        assert json_compatible([1, "x"]) == [1, "x"]


def test_iter_activity_records_yields_callbacks_after_their_call():
    callback = ToolActivity(name="ref/transform")
    call = ToolActivity(name="tool/run", activities=[callback])
    other = ToolActivity(name="tool/other")
    first = ProvenanceStep(name="first", agent=AGENT, activities=[call, other])
    second = ProvenanceStep(name="second", agent=AGENT)

    assert list(iter_activity_records([first, second])) == [first, call, callback, other, second]


class TestBuildProvenance:
    def test_prepare_and_extend(self, definition):
        with provenance_step(definition, "run", agent=AGENT) as step:
            step.tools = ["tool"]
        seen = []

        def prepare(steps):
            steps[0].tools = ["tool==2.0"]

        def extend(provenance, steps):
            seen.extend(steps)
            provenance.add_types("extra.nc", Type.FIGURE)

        provenance = build_provenance(definition, prepare=prepare, extend=extend)

        assert provenance is not None
        assert [step.name for step in seen] == ["run"]
        assert set(provenance.steps) == {"run"}
        assert "tool==2.0" in provenance.ran
        assert _types(provenance.document, provenance.id("extra.nc")) == {Type.FIGURE}

    def test_failure_gives_none(self, definition, caplog):
        def extend(provenance, steps):
            raise ValueError("unreadable")

        assert build_provenance(definition, extend=extend) is None
        _assert_warned(caplog, "Could not build the Example provenance")


def test_add_build_step(definition):
    output, _ = _bundles(definition.output_directory, plots=("a.png", "b.png"))
    output["data"] = {"a": {"filename": "a.png", "long_name": "", "description": ""}}
    provenance = ExecutionProvenance(definition)

    activity = provenance.add_build_step(
        CMECOutput.model_validate(output), ["output.json", "series.json"], [("series.json", "b.png")]
    )

    assert activity == provenance.activity_id("ref/build-result")
    assert set(provenance.steps) == {ActivityName.BUILD_RESULT}
    assert provenance.credited == set()
    (record,) = provenance.document.get_record(activity)
    assert record.get_startTime() == record.get_endTime()
    assert {used for _, used in _relations(provenance.document, ProvUsage)} == {
        provenance.id("a.png"),
        provenance.id("b.png"),
    }
    # A bundle derives from every output unless its sources are named
    assert _relations(provenance.document, ProvDerivation) == {
        (provenance.id("output.json"), provenance.id("a.png")),
        (provenance.id("output.json"), provenance.id("b.png")),
        (provenance.id("series.json"), provenance.id("b.png")),
    }


class TestRecords:
    def test_copy_records_renames_formal_and_extra_values(self):
        source = ProvDocument()
        ns = source.add_namespace("ex", "https://example.org/")
        source.entity(ns["a"], {PROV_LABEL: "a"})
        source.wasDerivedFrom(ns["a"], ns["b"])

        def rename(value):
            return ns[f"{value.localpart}2"] if hasattr(value, "localpart") else f"{value}!"

        renamed = ProvDocument()
        copy_records(source, renamed, rename)
        kept = ProvDocument()
        copy_records(source, kept, rename, rename_extra=False)

        assert _label(renamed, ns["a2"]) == "a!"
        assert _label(kept, ns["a2"]) == "a"
        assert _relations(renamed, ProvDerivation) == {(ns["a2"], ns["b2"])}

    def test_deduplicated(self):
        document = ProvDocument()
        ns = document.add_namespace("ex", "https://example.org/")
        document.entity(ns["b"], {PROV_LABEL: "b"})
        document.entity(ns["a"])
        document.entity(ns["b"], {PROV_TYPE: Type.FIGURE})
        document.wasDerivedFrom(ns["b"], ns["a"])
        document.wasDerivedFrom(ns["b"], ns["a"])

        result = deduplicated(document)

        assert len(result.get_records(ProvDerivation)) == 1
        (entity,) = result.get_record(ns["b"])
        assert dict(entity.extra_attributes) == {PROV_LABEL: "b", PROV_TYPE: Type.FIGURE}
        records = [str(record) for record in result.get_records()]
        assert records == sorted(records)
        # The document itself is not changed
        assert len(document.get_records(ProvDerivation)) == 2

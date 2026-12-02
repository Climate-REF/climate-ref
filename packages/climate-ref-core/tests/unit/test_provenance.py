"""Unit tests for :mod:`climate_ref_core.provenance`."""

import email
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from prov.constants import PROV_ATTR_ACTIVITY, PROV_ATTR_ENTITY
from prov.model import ProvActivity, ProvAgent, ProvDocument, ProvEntity, ProvGeneration, ProvUsage
from rdflib import Graph

from climate_ref_core.citations import CITATIONS_FILE, read_citations
from climate_ref_core.citations import SOFTWARE as SOFTWARE_KIND
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import BUILD_RESULT_STEP, DataRequirement, Diagnostic, ExecutionDefinition
from climate_ref_core.diagnostics import ExecutionResult as Result
from climate_ref_core.provenance import (
    DATASET,
    DEFAULT_BASE_URI,
    PROVENANCE_DOCUMENT,
    REF,
    SOFTWARE,
    STEP_LOG,
    TIME_PLACEHOLDER,
    ExecutionProvenance,
    ProvenanceStep,
    current_step,
    lineage,
    portable_identifier,
    provenance_step,
    provider_agent,
    ref_version,
    software_identifier,
)
from climate_ref_core.providers import CondaDiagnosticProvider, DiagnosticProvider
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV

AGENT = "climate-ref-example==1.0"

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
    lines = (definition.output_directory / STEP_LOG).read_text().splitlines()
    return [ProvenanceStep.from_record(json.loads(line)) for line in lines]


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

        assert [step.name for step in _logged_steps(definition)] == ["first", "second"]

    def test_failing_block_logs_nothing(self, definition):
        definition.output_directory.mkdir(parents=True)

        with pytest.raises(RuntimeError, match="tool failed"):
            with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True):
                (definition.output_directory / "partial.nc").write_text("partial")
                raise RuntimeError("tool failed")

        assert not (definition.output_directory / STEP_LOG).exists()

    def test_failure_to_log_does_not_fail_the_block(self, definition, mocker):
        mocker.patch("climate_ref_core.provenance._finish_step", side_effect=OSError("disk full"))

        with provenance_step(definition, "run-provider", agent=AGENT):
            pass

        assert not (definition.output_directory / STEP_LOG).exists()

    def test_from_record_ignores_unknown_fields(self):
        record = {
            "name": "run-provider",
            "agent": AGENT,
            "started": "2026-11-30T10:00:00+00:00",
            "ended": "2026-11-30T10:01:00+00:00",
            "derivations": [["out.nc", "in.nc"]],
            "added_in_a_later_version": {"anything": 1},
        }

        step = ProvenanceStep.from_record(record)

        assert step.name == "run-provider"
        assert step.started == "2026-11-30T10:00:00+00:00"
        assert step.derivations == [("out.nc", "in.nc")]
        assert not hasattr(step, "added_in_a_later_version")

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
        assert STEP_LOG not in logged.generated

    def test_track_outputs_creates_output_directory(self, definition):
        with provenance_step(definition, "run-provider", agent=AGENT, track_outputs=True):
            definition.output_directory.mkdir(parents=True)
            (definition.output_directory / "out.nc").write_text("out")

        assert _logged_steps(definition)[0].generated == ["out.nc"]


def _identifiers(document, cls):
    return {record.identifier for record in document.get_records(cls)}


class TestExecutionProvenance:
    def test_definition_is_the_plan(self, make_definition, input_dir):
        definition = make_definition({"CMIP6.tas": ["tas_1.nc", "tas_2.nc"], "CMIP6.pr": ["pr.nc"]})

        provenance = ExecutionProvenance(definition)

        entities = _identifiers(provenance.document, ProvEntity)
        assert provenance.plan in entities
        assert {DATASET["CMIP6.tas"], DATASET["CMIP6.pr"]} <= entities
        assert provenance.input_files == {
            str(input_dir / "CMIP6.tas" / "tas_1.nc"): DATASET["CMIP6.tas/tas_1.nc"],
            str(input_dir / "CMIP6.tas" / "tas_2.nc"): DATASET["CMIP6.tas/tas_2.nc"],
            str(input_dir / "CMIP6.pr" / "pr.nc"): DATASET["CMIP6.pr/pr.nc"],
        }
        (plan,) = provenance.document.get_record(provenance.plan)
        attributes = dict(plan.extra_attributes)
        assert attributes[REF["diagnostic"]] == "example/provenance-test"
        assert attributes[REF["dataset_hash"]] == definition.datasets.hash

    def test_namespace_is_execution_scoped(self, definition, monkeypatch):
        monkeypatch.delenv("REF_PROVENANCE_BASE_URI", raising=False)
        assert (
            ExecutionProvenance(definition).namespace.uri
            == f"{DEFAULT_BASE_URI}executions/example/provenance-test/key/"
        )

        monkeypatch.setenv("REF_PROVENANCE_BASE_URI", "https://ref.example.org/api")
        provenance = ExecutionProvenance(definition)
        assert (
            provenance.namespace.uri == "https://ref.example.org/api/executions/example/provenance-test/key/"
        )
        assert provenance.id("plot.png").uri == f"{provenance.namespace.uri}plot.png"

    def test_reference(self, definition, input_dir):
        provenance = ExecutionProvenance(definition)
        package = provenance.relative(f"{PACKAGE_DIRECTORY}/params.json")

        assert provenance.reference(str(input_dir / "CMIP6.tas" / "tas.nc")) == DATASET["CMIP6.tas/tas.nc"]
        # A file in an input dataset's directory that is not itself an input
        assert (
            provenance.reference(str(input_dir / "CMIP6.tas" / "areacella.nc"))
            == DATASET["CMIP6.tas/areacella.nc"]
        )
        assert provenance.reference(str(definition.output_directory / "a b.png")) == provenance.id("a b.png")
        assert provenance.reference("a b.png").uri == f"{provenance.namespace.uri}a%20b.png"
        assert (
            provenance.reference("registry:esmvaltool-datasets/x.nc")
            == REF["registry/esmvaltool-datasets/x.nc"]
        )
        assert provenance.reference("cache:ilamb-coarsened/x.nc") == REF["cache/ilamb-coarsened/x.nc"]
        assert package == f"package:{AGENT}/params.json"
        assert provenance.reference(package) == SOFTWARE[f"package/{AGENT}/params.json"]
        assert (
            provenance.reference("software:conda/env/bin/python") == SOFTWARE["software/conda/env/bin/python"]
        )

    def test_portable_identifier(self, definition):
        provenance = ExecutionProvenance(definition)

        for reference in (
            "ref-dataset:CMIP6.tas/tas.nc",
            "registry:ilamb/a b.nc",
            "cache:ilamb-coarsened/x.nc",
            f"package:{AGENT}/params.json",
        ):
            assert portable_identifier(reference) == provenance.reference(reference)
        assert portable_identifier("out.nc") is None
        assert portable_identifier("/abs/out.nc") is None
        assert software_identifier("tool==1.0") == provenance.software("tool==1.0")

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

        assert activity_id == provenance.id("ref/run-provider")
        (activity,) = provenance.document.get_record(activity_id)
        assert activity.get_startTime().isoformat() == "2026-11-30T10:00:00+00:00"
        assert dict(activity.extra_attributes)[REF["command"]] == "tool ref-dataset:CMIP6.tas/tas.nc"
        assert provenance.credited == {AGENT, "climate-ref==0.20.5", "tool==2.0"}
        usages = {
            (usage.get_attribute(PROV_ATTR_ACTIVITY).pop(), usage.get_attribute(PROV_ATTR_ENTITY).pop())
            for usage in provenance.document.get_records(ProvUsage)
        }
        assert usages == {(activity_id, DATASET["CMIP6.tas/tas.nc"])}
        (generation,) = provenance.document.get_records(ProvGeneration)
        assert generation.get_attribute(PROV_ATTR_ENTITY) == {provenance.id("out.nc")}

    def test_repeated_step_names_get_distinct_activities(self, definition):
        provenance = ExecutionProvenance(definition)

        first = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))
        second = provenance.add_step(ProvenanceStep(name="run", agent=AGENT))

        assert first != second
        assert set(provenance.steps) == {"run", "run-1"}

    def test_redacted_times_are_left_out(self, definition):
        provenance = ExecutionProvenance(definition)

        activity_id = provenance.add_step(
            ProvenanceStep(name="run", agent=AGENT, started=TIME_PLACEHOLDER, ended=TIME_PLACEHOLDER)
        )

        (activity,) = provenance.document.get_record(activity_id)
        assert activity.get_startTime() is None
        assert activity.get_endTime() is None

    def test_steps_that_only_repackage_are_not_credited(self, definition):
        provenance = ExecutionProvenance(definition)

        provenance.add_step(ProvenanceStep(name="build-result", agent=AGENT, produces_data=False))

        assert provenance.credited == set()
        assert SOFTWARE[AGENT] in _identifiers(provenance.document, ProvAgent)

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
        provenance.add_logged_steps()

        assert set(provenance.steps) == {"first", "second"}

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
        assert provenance.write() == PROVENANCE_DOCUMENT

        text = (definition.output_directory / PROVENANCE_DOCUMENT).read_text()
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
            documents.append((definition.output_directory / PROVENANCE_DOCUMENT).read_text())

        assert documents[0] == documents[1]
        document = ProvDocument.deserialize(content=documents[0], format="json")
        assert len(document.get_records()) == len(set(document.get_records()))

    def test_identifiers_with_spaces_serialise_as_rdf(self, make_definition):
        definition = make_definition({"CMIP6.CDRMIP CMIP.MPI-M.esm 1pctCO2": ["tas file.nc"]})
        provenance = ExecutionProvenance(definition)
        provenance.add_step(
            ProvenanceStep(
                name="run provider",
                agent=AGENT,
                tools=["some tool==1 beta"],
                generated=["plot with spaces.png"],
                parameters={"a setting": "a value"},
            )
        )
        provenance.write()
        document = ProvDocument.deserialize(definition.output_directory / PROVENANCE_DOCUMENT, format="json")

        turtle = document.serialize(format="rdf", rdf_format="turtle")

        graph = Graph().parse(data=turtle, format="turtle")
        subjects = {str(subject) for subject in graph.subjects()}
        assert f"{provenance.namespace.uri}plot%20with%20spaces.png" in subjects
        assert f"{DATASET.uri}CMIP6.CDRMIP%20CMIP.MPI-M.esm%201pctCO2/tas%20file.nc" in subjects


class TestLineage:
    def test_outputs_keep_only_their_own_inputs(self, make_definition, input_dir):
        definition = make_definition({"CMIP6.tas": ["tas.nc"], "CMIP6.pr": ["pr.nc"]})
        tas = str(input_dir / "CMIP6.tas" / "tas.nc")
        pr = str(input_dir / "CMIP6.pr" / "pr.nc")
        provenance = ExecutionProvenance(definition)
        provenance.add_step(
            ProvenanceStep(
                name="run-provider",
                agent=AGENT,
                tools=["tool==2.0"],
                used=[tas, pr],
                derivations=[("tas.png", tas), ("pr.png", pr)],
            )
        )
        build = provenance.add_step(
            ProvenanceStep(
                name="build-result",
                agent=AGENT,
                used=["tas.png", "pr.png"],
                generated=["output.json"],
                produces_data=False,
            )
        )

        views = {name: lineage(provenance.document, provenance.id(name)) for name in ("tas.png", "pr.png")}

        for name, own, other in (("tas.png", "tas", "pr"), ("pr.png", "pr", "tas")):
            view = views[name]
            entities = _identifiers(view, ProvEntity)
            assert provenance.id(name) in entities
            assert DATASET[f"CMIP6.{own}/{own}.nc"] in entities
            assert DATASET[f"CMIP6.{own}"] in entities
            assert provenance.plan in entities
            assert DATASET[f"CMIP6.{other}/{other}.nc"] not in entities
            assert DATASET[f"CMIP6.{other}"] not in entities
            # The later step and what it generated are not part of how the output came to be
            assert build not in _identifiers(view, ProvActivity)
            assert provenance.id("output.json") not in entities
            assert provenance.steps["run-provider"] in _identifiers(view, ProvActivity)
            assert SOFTWARE["tool==2.0"] in _identifiers(view, ProvAgent)

    def test_output_without_derivations_derives_from_everything_used(self, make_definition, input_dir):
        definition = make_definition({"CMIP6.tas": ["tas.nc"], "CMIP6.pr": ["pr.nc"]})
        provenance = ExecutionProvenance(definition)
        provenance.add_step(
            ProvenanceStep(
                name="run-provider",
                agent=AGENT,
                used=[str(input_dir / "CMIP6.tas" / "tas.nc"), str(input_dir / "CMIP6.pr" / "pr.nc")],
                generated=["both.png"],
            )
        )

        view = lineage(provenance.document, provenance.id("both.png"))

        assert {DATASET["CMIP6.tas/tas.nc"], DATASET["CMIP6.pr/pr.nc"]} <= _identifiers(view, ProvEntity)


class TestProvenanceRoots:
    def test_default_maps_package_directory(self, provider):
        roots = provider.provenance_roots()

        # The provider is a DiagnosticProvider, so its package is the one of its diagnostics
        assert roots == {f"{PACKAGE_DIRECTORY}/": f"package:{provider_agent(provider)}/"}

    def test_core_provider_without_diagnostics_has_no_package(self):
        # Its class is defined in climate-ref-core, and no diagnostic names its package
        assert DiagnosticProvider("Empty", "2.0").provenance_roots() == {}

    def test_provider_class_defines_package(self):
        class PackagedProvider(DiagnosticProvider):
            pass

        PackagedProvider.__module__ = "email.mime.text"

        roots = PackagedProvider("Packaged", "2.0").provenance_roots()

        assert roots == {f"{PACKAGE_DIRECTORY}/": "package:climate-ref-packaged==2.0/"}

    def test_conda_adds_environment_root(self, tmp_path):
        provider = CondaDiagnosticProvider("Conda", "2.0")
        provider.prefix = tmp_path / "software" / "conda"

        roots = provider.provenance_roots()

        assert roots == {f"{tmp_path}/software/conda/": "software:conda/"}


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
        assert bundle["provenance"][OutputCV.PROV_DOCUMENT.value] == PROVENANCE_DOCUMENT
        document = ProvDocument.deserialize(result.to_output_path(PROVENANCE_DOCUMENT), format="json")
        activities = {record.identifier.localpart for record in document.get_records(ProvActivity)}
        assert activities == {"ref/run-provider", f"ref/{BUILD_RESULT_STEP}"}
        generated = {
            (
                generation.get_attribute(PROV_ATTR_ACTIVITY).pop().localpart,
                generation.get_attribute(PROV_ATTR_ENTITY).pop().localpart,
            )
            for generation in document.get_records(ProvGeneration)
        }
        assert generated == {
            ("ref/run-provider", "plot.png"),
            (f"ref/{BUILD_RESULT_STEP}", "output.json"),
            (f"ref/{BUILD_RESULT_STEP}", "diagnostic.json"),
            (f"ref/{BUILD_RESULT_STEP}", "series.json"),
        }
        used = {
            usage.get_attribute(PROV_ATTR_ENTITY).pop().localpart
            for usage in document.get_records(ProvUsage)
            if usage.get_attribute(PROV_ATTR_ACTIVITY).pop().localpart == f"ref/{BUILD_RESULT_STEP}"
        }
        assert used == {"plot.png"}

    def test_citations_credit_the_builders_without_logged_steps(self, definition):
        # A diagnostic that computes its outputs in Python, such as the example provider, logs no steps
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        entries = read_citations(result.to_output_path(CITATIONS_FILE))
        assert {entry.key for entry in entries if entry.kind == SOFTWARE_KIND} == {
            f"software:{AGENT}",
            f"software:climate-ref=={ref_version()}",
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
        assert sorted(keys) == sorted(
            {f"software:{AGENT}", f"software:climate-ref=={ref_version()}", "software:tool==2.0"}
        )

    def test_citations_without_a_document_credit_the_builders(self, definition, mocker):
        mocker.patch.object(ExecutionProvenance, "__init__", side_effect=RuntimeError("broken"))
        output, metric = _bundles(definition.output_directory)

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        keys = {entry.key for entry in read_citations(result.to_output_path(CITATIONS_FILE))}
        assert keys == {f"software:{AGENT}", f"software:climate-ref=={ref_version()}"}

    def test_caller_provenance_is_used(self, definition):
        provenance = ExecutionProvenance(definition)
        provenance.add_step(ProvenanceStep(name="custom", agent=AGENT, generated=["plot.png"]))
        provenance.add_step(
            ProvenanceStep(
                name=BUILD_RESULT_STEP, agent=AGENT, produces_data=False, generated=["output.json"]
            )
        )
        output, metric = _bundles(definition.output_directory)

        Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric, provenance=provenance
        )

        # The caller's build step is kept, and no second one is added
        assert set(provenance.steps) == {"custom", BUILD_RESULT_STEP}
        document = ProvDocument.deserialize(definition.to_output_path(PROVENANCE_DOCUMENT), format="json")
        assert {record.identifier.localpart for record in document.get_records(ProvActivity)} == {
            "ref/custom",
            f"ref/{BUILD_RESULT_STEP}",
        }

    def test_caller_provenance_gets_build_step(self, definition):
        provenance = ExecutionProvenance(definition)
        output, metric = _bundles(definition.output_directory)

        Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric, provenance=provenance
        )

        assert set(provenance.steps) == {BUILD_RESULT_STEP}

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
        assert not definition.to_output_path(PROVENANCE_DOCUMENT).exists()

    def test_caller_bundle_is_not_changed(self, definition):
        output, metric = _bundles(definition.output_directory)
        cmec_output = CMECOutput.model_validate(output)

        Result.build_from_output_bundle(definition, cmec_output_bundle=cmec_output, cmec_metric_bundle=metric)

        assert OutputCV.PROV_DOCUMENT.value not in (cmec_output.provenance.model_extra or {})

"""Provenance of executions, outputs and charts, through ``Reader(db, results=...).provenance``."""

import datetime
import json

import pandas as pd
import pytest
from prov.constants import PROV_ATTR_ENTITY, PROV_LABEL, PROV_TYPE
from prov.model import ProvActivity, ProvDocument, ProvEntity, ProvUsage
from prov.serializers import Registry
from sqlalchemy import insert

from climate_ref.models import (
    Citation,
    Execution,
    ExecutionGroup,
    ExecutionOutput,
    ScalarMetricValue,
    dataset_citation,
    execution_citation,
)
from climate_ref.models.dataset import CMIP6Dataset
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.execution import ResultOutputType, execution_datasets
from climate_ref.results import MetricValueFilter, OutlierPolicy, Reader
from climate_ref.results.provenance import (
    _execution_file,
    _execution_namespace,
    _execution_run,
    to_prov_json,
    to_prov_xml,
)
from climate_ref_core.citations import MODEL_DATA, SOFTWARE
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement, ExecutionDefinition, ExecutionResult
from climate_ref_core.diagnostics import Diagnostic as CoreDiagnostic
from climate_ref_core.provenance import (
    QUERY_URI,
    Attribute,
    Datatype,
    ExecutionProvenance,
    Ns,
    OutputFile,
    ProvenanceStep,
    Type,
    ref_agent,
    software_identifier,
    start_run,
)
from climate_ref_core.provenance.identifiers import _derived_run_uuid, _diagnostic_identifier
from climate_ref_core.providers import DiagnosticProvider
from climate_ref_core.pycmec.output import CMECOutput, OutputCV

AGENT = "climate-ref-example==1.0"

TAS = "CMIP6.CMIP.NCAR.CESM2.historical.r1i1p1f1.Amon.tas.gn.v29990101"
PR = "CMIP6.CMIP.NCAR.CESM2.historical.r1i1p1f1.Amon.pr.gn.v29990101"


class _Diagnostic(CoreDiagnostic):
    name = "Provenance reader test"
    slug = "provenance-reader-test"
    data_requirements = (DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),)

    def execute(self, definition):
        """No-op execute."""

    def build_execution_result(self, definition):
        """Unused."""


@pytest.fixture
def core_diagnostic():
    provider = DiagnosticProvider("Example", "1.0")
    provider.register(_Diagnostic())
    return provider.get("provenance-reader-test")


def _write_result(results, fragment, diagnostic, input_dir, *, steps=True):
    """
    Write the result of an execution that made ``tas.png`` from the tas dataset and ``pr.png`` from pr.

    The files are written as a real execution writes them, with the PROV document named by ``output.json``.
    Without ``steps``, nothing but the ``build-result`` step is recorded,
    as for a diagnostic that computes its outputs in Python, such as the example provider.
    """
    rows = [{"instance_id": slug, "path": str(input_dir / slug / "file.nc")} for slug in (TAS, PR)]
    definition = ExecutionDefinition(
        diagnostic=diagnostic,
        key=fragment,
        datasets=ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(pd.DataFrame(rows), "instance_id")}
        ),
        root_directory=results,
        output_directory=results / fragment,
    )
    tas, pr = (row["path"] for row in rows)
    # A new run UUID, as Diagnostic.run starts, so identifiers cannot be rebuilt from the fragment
    start_run(definition.output_directory)
    provenance = ExecutionProvenance(definition)
    if steps:
        provenance.add_step(
            ProvenanceStep(
                name="run-provider",
                agent=AGENT,
                tools=["tool==2.0"],
                used=[tas, pr],
                derivations=[("tas.png", tas), ("pr.png", pr)],
            )
        )
    output = CMECOutput.create_template()
    output["plots"] = {
        name: {"filename": name, "long_name": name, "description": ""} for name in ("tas.png", "pr.png")
    }
    ExecutionResult.build_from_output_bundle(
        definition,
        cmec_output_bundle=output,
        cmec_metric_bundle={"DIMENSIONS": {"json_structure": []}, "RESULTS": {}},
        provenance=provenance,
    )
    return provenance


def _cmip6(slug, variable):
    return CMIP6Dataset(
        slug=slug,
        instance_id=slug,
        activity_id="CMIP",
        institution_id="NCAR",
        source_id="CESM2",
        experiment_id="historical",
        member_id="r1i1p1f1",
        table_id="Amon",
        variable_id=variable,
        grid_label="gn",
        variant_label="r1i1p1f1",
        version="v29990101",
    )


def _execution(session, diagnostic_id, key, values, datasets):
    group = ExecutionGroup(key=key, diagnostic_id=diagnostic_id, selectors={})
    session.add(group)
    session.flush()
    execution = Execution(
        execution_group_id=group.id,
        output_fragment=f"example/provenance-reader-test/{key}",
        dataset_hash=key,
        successful=True,
        path="diagnostic.json",
    )
    session.add(execution)
    session.flush()
    session.add_all(
        ScalarMetricValue.build(
            execution_id=execution.id,
            value=value,
            attributes=None,
            dimensions={"source_id": source_id, "metric": "tas", "statistic": "rmse"},
        )
        for source_id, value in values.items()
    )
    outputs = {}
    for name in ("tas.png", "pr.png"):
        output = ExecutionOutput.build(
            execution_id=execution.id,
            output_type=ResultOutputType.Plot,
            dimensions={},
            filename=name,
            short_name=name,
        )
        session.add(output)
        session.flush()
        outputs[name] = output.id
    session.execute(
        insert(execution_datasets),
        [{"execution_id": execution.id, "dataset_id": dataset.id} for dataset in datasets],
    )
    return execution, outputs


@pytest.fixture
def chart(db_seeded, tmp_path, core_diagnostic):
    """
    Two executions of one diagnostic, each using the tas and the pr dataset.

    The first recorded its provenance; the second is from before provenance was recorded,
    and its single value is an outlier.
    """
    results = tmp_path / "results"
    session = db_seeded.session
    with session.begin():
        diagnostic = session.query(Diagnostic).order_by(Diagnostic.id).first()
        datasets = [_cmip6(TAS, "tas"), _cmip6(PR, "pr")]
        tas_citation = Citation(key=f"cmip6:{TAS}", kind=MODEL_DATA)
        pr_citation = Citation(key=f"cmip6:{PR}", kind=MODEL_DATA)
        software = Citation(key="software:tool==2.0", kind=SOFTWARE, version="2.0")
        session.add_all([*datasets, tas_citation, pr_citation, software])
        session.flush()
        for dataset, citation in zip(datasets, (tas_citation, pr_citation)):
            session.execute(
                insert(dataset_citation), [{"dataset_id": dataset.id, "citation_id": citation.id}]
            )

        first, first_outputs = _execution(
            session, diagnostic.id, "first", {f"M{i}": 1.0 + i / 100 for i in range(8)}, datasets
        )
        second, second_outputs = _execution(session, diagnostic.id, "second", {"M9": 1000.0}, datasets)
        for execution in (first, second):
            session.execute(
                insert(execution_citation), [{"execution_id": execution.id, "citation_id": software.id}]
            )
        first_fragment, second_fragment = first.output_fragment, second.output_fragment
        first_id, second_id = first.id, second.id
        slug = diagnostic.slug

    provenance = _write_result(results, first_fragment, core_diagnostic, tmp_path / "data")
    # The second execution's results are from before provenance was recorded
    (results / second_fragment).mkdir(parents=True)
    (results / second_fragment / "output.json").write_text(json.dumps({"provenance": {}}))
    return {
        "db": db_seeded,
        "results": results,
        "reader": Reader(db_seeded, results=results),
        "first": first_id,
        "second": second_id,
        "first_outputs": first_outputs,
        "second_outputs": second_outputs,
        "first_fragment": first_fragment,
        "core_diagnostic": core_diagnostic,
        "namespace": provenance.namespaces.execution,
        "entity_namespace": provenance.namespaces.entity,
        "id": provenance.id,
        "run": provenance.run_uuid,
        "slug": slug,
    }


@pytest.fixture
def older_format(chart):
    """
    The first execution's document in the format before the run's namespaces:
    one ``ref-execution`` namespace below a deployment's base, which is no longer read.
    """
    path = chart["results"] / chart["first_fragment"] / OutputFile.PROVENANCE_DOCUMENT
    document = json.loads(path.read_text())
    document["prefix"]["ref-execution"] = "https://climate-ref.org/deployments/unnamed/executions/"
    path.write_text(json.dumps(document))
    return chart


@pytest.fixture
def without_steps(chart, tmp_path):
    """The first execution's results, written again as by a diagnostic that logs no steps."""
    _write_result(
        chart["results"], chart["first_fragment"], chart["core_diagnostic"], tmp_path / "data", steps=False
    )
    return chart


def _entities(document):
    return {record.identifier for record in document.get_records(ProvEntity)}


def _query(document):
    (activity,) = document.get_records(ProvActivity)
    return activity


def _used(document):
    return {usage.get_attribute(PROV_ATTR_ENTITY).pop() for usage in document.get_records(ProvUsage)}


def _json_attribute(record, attribute):
    """Return the parsed value of a JSON attribute, which is typed ``rdf:JSON``."""
    (value,) = record.get_attribute(attribute)
    assert value.datatype == Datatype.JSON
    return json.loads(value.value)


class TestForExecution:
    def test_document_is_found(self, chart):
        document = chart["reader"].provenance.for_execution(chart["first"])

        assert isinstance(document, ProvDocument)
        assert _execution_namespace(document).uri == chart["namespace"].uri
        assert chart["id"]("tas.png") in _entities(document)
        assert Ns.ESGF[TAS] in _entities(document)

    def test_run_is_read_from_the_document(self, chart):
        document = chart["reader"].provenance.for_execution(chart["first"])

        assert _execution_run(document) == str(chart["run"])
        assert _execution_namespace(document).uri == f"https://climate-ref.org/id/execution/{chart['run']}/"
        # The run UUID was minted when the run started, not derived from the execution
        assert chart["run"] != _derived_run_uuid(chart["first_fragment"])
        assert chart["id"]("tas.png").localpart == "tas.png"
        assert _execution_file(str(chart["run"]), "tas.png") == chart["id"]("tas.png")
        assert _execution_file(str(chart["run"]), "a b.png").uri.endswith("/entity/a%20b.png")

    def test_document_in_an_older_format_is_not_read(self, older_format):
        provenance = older_format["reader"].provenance
        tas = older_format["first_outputs"]["tas.png"]

        assert _execution_run(provenance.for_execution(older_format["first"])) is None
        assert provenance.for_output(tas) is None
        assert provenance.datasets_of_output(tas) is None
        document = provenance.for_values(MetricValueFilter(diagnostic_slug=older_format["slug"]))
        assert _used(document) == set()
        unrecorded = _json_attribute(_query(document), Attribute.UNRECORDED_EXECUTIONS)
        assert unrecorded == [older_format["first"], older_format["second"]]

    def test_retracted_execution_is_read(self, chart):
        session = chart["db"].session
        with session.begin():
            session.get(Execution, chart["first"]).retracted = True

        assert chart["reader"].provenance.for_execution(chart["first"]) is not None

    def test_missing_document_is_not_recorded(self, chart):
        provenance = chart["reader"].provenance

        assert provenance.for_execution(chart["second"]) is None
        assert provenance.for_execution(999_999) is None

    def test_bundle_naming_a_missing_file_is_not_recorded(self, chart):
        bundle = chart["results"] / "example/provenance-reader-test/second/output.json"
        bundle.write_text(json.dumps({"provenance": {OutputCV.PROV_DOCUMENT.value: "provenance.json"}}))

        assert chart["reader"].provenance.for_execution(chart["second"]) is None

    def test_path_outside_the_output_folder_is_refused(self, chart):
        # Point the second execution at the first execution's document
        bundle = chart["results"] / "example/provenance-reader-test/second/output.json"
        bundle.write_text(
            json.dumps({"provenance": {OutputCV.PROV_DOCUMENT.value: "../first/provenance.json"}})
        )

        with pytest.raises(ValueError, match="escapes"):
            chart["reader"].provenance.for_execution(chart["second"])

    def test_needs_a_results_root(self, chart):
        with pytest.raises(ValueError, match="results root"):
            Reader(chart["db"]).provenance
        with pytest.raises(ValueError, match="results root"):
            Reader(chart["db"]).citations.for_output(chart["first_outputs"]["tas.png"])


class TestForOutput:
    def test_lineage_keeps_only_its_own_inputs(self, chart):
        provenance = chart["reader"].provenance
        identifier = chart["id"]

        for name, own, other in (("tas.png", TAS, PR), ("pr.png", PR, TAS)):
            view = provenance.for_output(chart["first_outputs"][name])

            entities = _entities(view)
            assert identifier(name) in entities
            (figure,) = view.get_record(identifier(name))
            assert set(figure.get_attribute(PROV_TYPE)) == {Type.FIGURE}
            assert {Ns.ESGF[own], Ns.ESGF[f"{own}/file.nc"]} <= entities
            assert Ns.ESGF[other] not in entities
            assert Ns.ESGF[f"{other}/file.nc"] not in entities
            assert identifier("output.json") not in entities
            # The steps that made it followed the diagnostic, the plan every execution of it shares
            assert _diagnostic_identifier("example", "provenance-reader-test", 1) in entities

    def test_datasets_of_output(self, chart):
        provenance = chart["reader"].provenance

        assert provenance.datasets_of_output(chart["first_outputs"]["tas.png"]) == (TAS,)
        assert provenance.datasets_of_output(chart["first_outputs"]["pr.png"]) == (PR,)
        assert provenance.datasets_of_output(chart["second_outputs"]["tas.png"]) is None

    def test_datasets_of_output_without_logged_steps(self, without_steps):
        provenance = without_steps["reader"].provenance
        output_id = without_steps["first_outputs"]["tas.png"]

        # The document names the figure, but nothing links it to a dataset
        assert without_steps["id"]("tas.png") in _entities(provenance.for_output(output_id))
        assert provenance.datasets_of_output(output_id) == ()

    def test_not_recorded(self, chart):
        provenance = chart["reader"].provenance

        assert provenance.for_output(chart["second_outputs"]["tas.png"]) is None
        assert provenance.for_output(999_999) is None

    def test_output_missing_from_the_document(self, chart):
        session = chart["db"].session
        with session.begin():
            session.get(ExecutionOutput, chart["first_outputs"]["tas.png"]).filename = "other.png"

        assert chart["reader"].provenance.for_output(chart["first_outputs"]["tas.png"]) is None


class TestCitationsForOutput:
    def test_cites_only_the_data_the_output_was_made_from(self, chart):
        citations = chart["reader"].citations

        tas = citations.for_output(chart["first_outputs"]["tas.png"])
        pr = citations.for_output(chart["first_outputs"]["pr.png"])

        assert {item.key for item in tas} == {f"cmip6:{TAS}", "software:tool==2.0"}
        assert {item.key for item in pr} == {f"cmip6:{PR}", "software:tool==2.0"}
        assert tas.execution_ids == (chart["first"],)

    def test_without_a_document_cites_the_whole_execution(self, chart):
        collection = chart["reader"].citations.for_output(chart["second_outputs"]["tas.png"])

        assert {item.key for item in collection} == {f"cmip6:{TAS}", f"cmip6:{PR}", "software:tool==2.0"}

    def test_without_logged_steps_cites_all_the_execution_data(self, without_steps):
        citations = without_steps["reader"].citations

        for name in ("tas.png", "pr.png"):
            collection = citations.for_output(without_steps["first_outputs"][name])

            assert {item.key for item in collection.of_kind(MODEL_DATA)} == {f"cmip6:{TAS}", f"cmip6:{PR}"}
            assert collection == citations.for_execution(without_steps["first"])

    def test_missing_output(self, chart):
        assert chart["reader"].citations.for_output(999_999) is None

    def test_output_id_from_the_executions_reader(self, chart):
        reader = chart["reader"]

        outputs = {output.filename: output for output in reader.executions.outputs(chart["first"])}

        assert outputs["tas.png"].id == chart["first_outputs"]["tas.png"]
        tas = outputs["tas.png"].id
        assert reader.provenance.datasets_of_output(tas) == (TAS,)
        assert chart["id"]("tas.png") in _entities(reader.provenance.for_output(tas))
        assert {item.key for item in reader.citations.for_output(tas)} == {
            f"cmip6:{TAS}",
            "software:tool==2.0",
        }


class TestForValues:
    def test_query_uses_the_bundles_of_every_execution(self, chart):
        filters = MetricValueFilter(diagnostic_slug=chart["slug"])

        document = chart["reader"].provenance.for_values(filters)

        activity = _query(document)
        assert activity.identifier.namespace.prefix == "ref-query"
        assert activity.identifier.namespace.uri.startswith(QUERY_URI)
        assert activity.identifier.localpart == "activity/query-values"
        assert activity.get_attribute(PROV_LABEL) == {"ref/query-values"}
        assert _used(document) == {chart["id"]("diagnostic.json"), chart["id"]("series.json")}
        # The execution's files are in its run's namespace
        assert [ns.prefix for ns in document.namespaces if ns.uri == chart["entity_namespace"].uri] == [
            "ref-entity"
        ]
        assert _json_attribute(activity, Attribute.UNRECORDED_EXECUTIONS) == [chart["second"]]
        assert _json_attribute(activity, Attribute.FILTER) == {"diagnostic_slug": [chart["slug"]]}
        assert _json_attribute(activity, Attribute.DIAGNOSTIC_VERSIONS) == {f"example/{chart['slug']}": [1]}
        # The time of the read is the activity's start, in UTC
        assert activity.get_startTime().utcoffset() == datetime.timedelta(0)
        assert Ns.REF["retrieved_at"] not in dict(activity.extra_attributes)
        # The executions' own documents are not copied in
        assert Ns.ESGF[TAS] not in _entities(document)

    def test_same_chart_gets_the_same_identifier(self, chart):
        provenance = chart["reader"].provenance
        filters = MetricValueFilter(diagnostic_slug=chart["slug"])

        first = _query(provenance.for_values(filters)).identifier
        again = _query(provenance.for_values(MetricValueFilter(diagnostic_slug=chart["slug"]))).identifier
        other = _query(provenance.for_values(filters, outliers=OutlierPolicy())).identifier

        assert first == again
        assert other != first

    def test_outliers_are_left_out_as_reader_values_leaves_them_out(self, chart):
        filters = MetricValueFilter(diagnostic_slug=chart["slug"])
        policy = OutlierPolicy()

        document = chart["reader"].provenance.for_values(filters, outliers=policy)
        with_unverified = chart["reader"].provenance.for_values(
            filters, outliers=policy, include_unverified=True
        )

        activity = _query(document)
        assert Attribute.UNRECORDED_EXECUTIONS not in dict(activity.attributes)
        assert {qn.namespace.uri for qn in _used(document)} == {chart["entity_namespace"].uri}
        assert _json_attribute(activity, Attribute.OUTLIERS)["method"] == "iqr"
        assert _json_attribute(_query(with_unverified), Attribute.UNRECORDED_EXECUTIONS) == [chart["second"]]

    def test_each_execution_has_its_own_namespace(self, chart, tmp_path):
        second = _write_result(
            chart["results"],
            "example/provenance-reader-test/second",
            chart["core_diagnostic"],
            tmp_path / "data",
        )

        document = chart["reader"].provenance.for_values(MetricValueFilter(diagnostic_slug=chart["slug"]))

        assert _used(document) == {
            chart["id"]("diagnostic.json"),
            chart["id"]("series.json"),
            second.id("diagnostic.json"),
            second.id("series.json"),
        }
        # Every run declares the prefix, so all but the first are numbered
        assert {ns.prefix: ns.uri for ns in document.namespaces if ns.prefix.startswith("ref-entity")} == {
            "ref-entity": chart["entity_namespace"].uri,
            "ref-entity_1": second.namespaces.entity.uri,
        }
        assert Attribute.UNRECORDED_EXECUTIONS not in dict(_query(document).attributes)

    def test_no_values(self, chart):
        document = chart["reader"].provenance.for_values(MetricValueFilter(diagnostic_slug="nothing"))

        assert _used(document) == set()
        assert _json_attribute(_query(document), Attribute.DIAGNOSTIC_VERSIONS) == {}


def _dois(document, identifier):
    return {
        str(value)
        for record in document.get_record(identifier)
        for value in record.get_attribute(Attribute.IDENTIFIER)
    }


@pytest.fixture
def resolved(chart):
    """The tas dataset has two citations with a DOI, the tool and climate-ref one each; pr has none."""
    session = chart["db"].session
    with session.begin():
        session.query(Citation).filter_by(key=f"cmip6:{TAS}").one().doi = "10.22033/esgf/cmip6.tas"
        session.query(Citation).filter_by(key="software:tool==2.0").one().doi = "10.5281/zenodo.2"
        session.add(Citation(key=f"software:{ref_agent()}", kind=SOFTWARE, doi="10.5281/zenodo.3"))
        paper = Citation(key="doi:10.1000/tas-paper", kind=MODEL_DATA, doi="10.1000/tas-paper")
        session.add(paper)
        session.flush()
        tas = session.query(CMIP6Dataset).filter_by(slug=TAS).one()
        session.execute(insert(dataset_citation), [{"dataset_id": tas.id, "citation_id": paper.id}])
    return chart


TAS_DOIS = {"https://doi.org/10.22033/esgf/cmip6.tas", "https://doi.org/10.1000/tas-paper"}


class TestDoiIdentifiers:
    def test_unresolved_citations_add_nothing(self, chart):
        document = chart["reader"].provenance.for_execution(chart["first"])

        assert "dcterms:identifier" not in to_prov_json(document)
        assert _dois(document, Ns.ESGF[TAS]) == set()
        assert _dois(document, software_identifier("tool==2.0")) == set()

    def test_execution(self, resolved):
        document = resolved["reader"].provenance.for_execution(resolved["first"])

        assert _dois(document, Ns.ESGF[TAS]) == TAS_DOIS
        assert _dois(document, Ns.ESGF[PR]) == set()
        assert _dois(document, software_identifier("tool==2.0")) == {"https://doi.org/10.5281/zenodo.2"}
        assert _dois(document, software_identifier(AGENT)) == set()
        text = to_prov_json(document)
        assert '"dcterms": "http://purl.org/dc/terms/"' in text
        assert "dcterms:identifier" in text

    def test_output(self, resolved):
        document = resolved["reader"].provenance.for_output(resolved["first_outputs"]["tas.png"])

        assert _dois(document, Ns.ESGF[TAS]) == TAS_DOIS
        assert _dois(document, software_identifier("tool==2.0")) == {"https://doi.org/10.5281/zenodo.2"}
        assert Ns.ESGF[PR] not in _entities(document)
        assert resolved["reader"].provenance.datasets_of_output(resolved["first_outputs"]["tas.png"]) == (
            TAS,
        )

    def test_values(self, resolved):
        document = resolved["reader"].provenance.for_values(
            MetricValueFilter(diagnostic_slug=resolved["slug"])
        )

        agent = software_identifier(ref_agent())
        assert _dois(document, agent) == {"https://doi.org/10.5281/zenodo.3"}

    def test_stored_document_is_unchanged(self, resolved):
        resolved["reader"].provenance.for_execution(resolved["first"])

        stored = resolved["results"] / resolved["first_fragment"] / "provenance.json"
        assert "dcterms:identifier" not in stored.read_text()

    def test_json_round_trips(self, resolved):
        document = resolved["reader"].provenance.for_execution(resolved["first"])

        assert ProvDocument.deserialize(content=to_prov_json(document), format="json") == document


TAS_HANDLE = "21.14100/194fe939-4d95-373b-b744-c035ba3a8927"


def _set_handle(chart, slug, handle):
    session = chart["db"].session
    with session.begin():
        session.query(CMIP6Dataset).filter_by(slug=slug).one().handle = handle


class TestHandleIdentifiers:
    def test_dataset_handle(self, chart):
        _set_handle(chart, TAS, TAS_HANDLE)

        document = chart["reader"].provenance.for_execution(chart["first"])

        assert _dois(document, Ns.ESGF[TAS]) == {f"https://hdl.handle.net/{TAS_HANDLE}"}
        assert _dois(document, Ns.ESGF[PR]) == set()
        # The dataset keeps its identifier
        assert Ns.ESGF[TAS] in _entities(document)

    def test_next_to_the_dois(self, resolved):
        _set_handle(resolved, TAS, TAS_HANDLE)

        document = resolved["reader"].provenance.for_output(resolved["first_outputs"]["tas.png"])

        assert _dois(document, Ns.ESGF[TAS]) == {*TAS_DOIS, f"https://hdl.handle.net/{TAS_HANDLE}"}

    def test_looked_up_without_a_handle(self, chart):
        _set_handle(chart, TAS, "")

        document = chart["reader"].provenance.for_execution(chart["first"])

        assert "dcterms:identifier" not in to_prov_json(document)


class TestSerialisation:
    def test_json_round_trips(self, chart):
        document = chart["reader"].provenance.for_output(chart["first_outputs"]["tas.png"])

        text = to_prov_json(document)

        assert ProvDocument.deserialize(content=text, format="json") == document

    def test_xml(self, chart):
        document = chart["reader"].provenance.for_values(MetricValueFilter(diagnostic_slug=chart["slug"]))

        text = to_prov_xml(document)

        assert text.lstrip().startswith("<?xml")
        assert "ref/query-values" in text

    def test_xml_without_lxml(self, chart, monkeypatch):
        document = chart["reader"].provenance.for_values()
        Registry.load_serializers()
        serializers = {k: v for k, v in Registry.serializers.items() if k != "xml"}
        monkeypatch.setattr(Registry, "serializers", serializers)

        with pytest.raises(ImportError, match=r"prov\[xml\]"):
            to_prov_xml(document)

"""Citations of executions and charts, through ``Reader(db).citations``."""

import datetime

import pytest
from sqlalchemy import insert

from climate_ref.models import (
    Citation,
    Execution,
    ExecutionGroup,
    ScalarMetricValue,
    SeriesIndex,
    SeriesMetricValue,
    dataset_citation,
    execution_citation,
)
from climate_ref.models.dataset import CMIP6Dataset, Obs4MIPsDataset
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.execution import execution_datasets
from climate_ref.results import MetricValueFilter, OutlierPolicy, Reader
from climate_ref.results.citations import CitationItem
from climate_ref_core.citations import METHOD, MODEL_DATA, REFERENCE_DATA, SOFTWARE, parse_citations

RESOLVED = datetime.datetime(2026, 12, 1)

MODEL_DOI_CSL = {
    "type": "dataset",
    "title": "NCAR CESM2 model output prepared for CMIP6 CMIP historical",
    "author": [{"family": "Danabasoglu", "given": "Gokhan"}],
    "publisher": "Earth System Grid Federation",
    "issued": {"date-parts": [[2019]]},
    "DOI": "10.22033/ESGF/CMIP6.7627",
}
MODEL_DOI_BIBTEX = """@misc{https://doi.org/10.22033/esgf/cmip6.7627,
  doi = {10.22033/ESGF/CMIP6.7627},
  author = {Danabasoglu, Gokhan},
  title = {NCAR CESM2 model output prepared for CMIP6 CMIP historical},
  year = {2019}
}"""


def _cmip6(member):
    slug = f"CMIP6.CMIP.NCAR.CESM2.historical.{member}.Amon.tas.gn.v29990101"
    return CMIP6Dataset(
        slug=slug,
        instance_id=slug,
        activity_id="CMIP",
        institution_id="NCAR",
        source_id="CESM2",
        experiment_id="historical",
        member_id=member,
        table_id="Amon",
        variable_id="tas",
        grid_label="gn",
        variant_label=member,
        version="v29990101",
    )


def _obs():
    slug = "obs4MIPs.MOHC.Test-Obs-1-0.mon.ts.gn.v29990101"
    return Obs4MIPsDataset(
        slug=slug,
        instance_id=slug,
        activity_id="obs4MIPs",
        institution_id="MOHC",
        source_id="Test-Obs-1-0",
        frequency="mon",
        grid="native",
        grid_label="gn",
        nominal_resolution="100 km",
        realm="ocean",
        product="observations",
        source_type="satellite",
        units="K",
        variable_id="ts",
        variant_label="v1",
        vertical_levels=1,
        source_version_number="1",
        version="v20250415",
    )


def _execution(session, diagnostic_id, key, values):
    group = ExecutionGroup(key=key, diagnostic_id=diagnostic_id, selectors={})
    session.add(group)
    session.flush()
    execution = Execution(execution_group_id=group.id, output_fragment=key, dataset_hash=key, successful=True)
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
    session.flush()
    return execution.id


def _link(session, table, column, owner_id, *citations):
    session.execute(insert(table), [{column: owner_id, "citation_id": c.id} for c in citations])


@pytest.fixture
def chart(db_seeded):
    """
    Two executions of one diagnostic that share a model DOI, and one of another diagnostic.

    The first ran climate-ref 0.20.5 and the second 0.20.6.
    The second also used an observational dataset, whose citation has not been looked up.
    """
    session = db_seeded.session
    with session.begin():
        first_diagnostic, other_diagnostic = (
            d.id for d in session.query(Diagnostic).order_by(Diagnostic.id).limit(2)
        )
        model_doi = Citation(
            key="doi:10.22033/esgf/cmip6.7627",
            kind=MODEL_DATA,
            doi="10.22033/esgf/cmip6.7627",
            title=MODEL_DOI_CSL["title"],
            url="https://doi.org/10.22033/esgf/cmip6.7627",
            csl=MODEL_DOI_CSL,
            bibtex=MODEL_DOI_BIBTEX,
            resolved_at=RESOLVED,
        )
        obs = Citation(key="obs:Test-Obs-1-0", kind=REFERENCE_DATA)
        method = Citation(key="doi:10.1029/2018ms001354", kind=METHOD, doi="10.1029/2018ms001354")
        old, new, other = (
            Citation(key=entry.index_key, kind=SOFTWARE, version=entry.field("version"), bibtex=entry.bibtex)
            for entry in parse_citations(
                "@software{software:climate-ref==0.20.5, title = {climate-ref}, version = {0.20.5}}\n"
                "@software{software:climate-ref==0.20.6, title = {climate-ref}, version = {0.20.6}}\n"
                "@software{software:pcmdi_metrics==3.9, title = {pcmdi_metrics}, version = {3.9}}",
                SOFTWARE,
            )
        )
        datasets = [_cmip6("r1i1p1f1"), _cmip6("r2i1p1f1"), _obs()]
        session.add_all([model_doi, obs, method, old, new, other, *datasets])
        session.flush()
        for dataset in datasets[:2]:
            _link(session, dataset_citation, "dataset_id", dataset.id, model_doi)
        _link(session, dataset_citation, "dataset_id", datasets[2].id, obs)

        first = _execution(session, first_diagnostic, "first", {f"M{i}": 1.0 + i / 100 for i in range(8)})
        second = _execution(session, first_diagnostic, "second", {"M9": 1000.0})
        third = _execution(session, other_diagnostic, "third", {"M0": 2.0})
        session.execute(
            insert(execution_datasets),
            [
                {"execution_id": first, "dataset_id": datasets[0].id},
                {"execution_id": second, "dataset_id": datasets[1].id},
                {"execution_id": second, "dataset_id": datasets[2].id},
                {"execution_id": third, "dataset_id": datasets[0].id},
            ],
        )
        _link(session, execution_citation, "execution_id", first, old, method)
        _link(session, execution_citation, "execution_id", second, new, method)
        _link(session, execution_citation, "execution_id", third, other)
        slug = session.get(Diagnostic, first_diagnostic).slug
    return {"db": db_seeded, "first": first, "second": second, "third": third, "slug": slug}


def _counts(collection):
    return {item.key: item.execution_count for item in collection}


class TestForValues:
    def test_two_executions_share_one_model_doi(self, chart):
        collection = Reader(chart["db"]).citations.for_values(
            MetricValueFilter(diagnostic_slug=chart["slug"])
        )

        assert collection.execution_ids == (chart["first"], chart["second"])
        assert _counts(collection) == {
            "doi:10.1029/2018ms001354": 2,
            "doi:10.22033/esgf/cmip6.7627": 2,
            "obs:Test-Obs-1-0": 1,
            "software:climate-ref==0.20.5": 1,
            "software:climate-ref==0.20.6": 1,
        }
        assert [item.kind for item in collection] == [METHOD, MODEL_DATA, REFERENCE_DATA, SOFTWARE, SOFTWARE]
        assert collection.mixed_versions == {"climate-ref": ("0.20.5", "0.20.6")}
        assert {item.key for item in collection.pending} == {
            "doi:10.1029/2018ms001354",
            "obs:Test-Obs-1-0",
            "software:climate-ref==0.20.5",
            "software:climate-ref==0.20.6",
        }
        assert [item.key for item in collection.of_kind(MODEL_DATA)] == ["doi:10.22033/esgf/cmip6.7627"]

    def test_outliers_are_left_out_as_reader_values_leaves_them_out(self, chart):
        filters = MetricValueFilter(diagnostic_slug=chart["slug"])
        policy = OutlierPolicy()
        citations = Reader(chart["db"]).citations
        values = Reader(chart["db"]).values.scalar_values(filters, outliers=policy)

        without = citations.for_values(filters, outliers=policy)
        with_unverified = citations.for_values(filters, outliers=policy, include_unverified=True)

        assert without.execution_ids == tuple(sorted({value.execution_id for value in values}))
        assert without.execution_ids == (chart["first"],)
        assert "obs:Test-Obs-1-0" not in _counts(without)
        assert without.mixed_versions == {}
        assert with_unverified.execution_ids == (chart["first"], chart["second"])

    def test_series(self, chart):
        session = chart["db"].session
        with session.begin():
            session.add(
                SeriesMetricValue.build(
                    execution_id=chart["third"],
                    values=[1.0, 2.0],
                    index_axis=SeriesIndex.get_or_create(session, "time", [0, 1]),
                    attributes=None,
                    dimensions={"source_id": "M0", "metric": "tas"},
                )
            )
        citations = Reader(chart["db"]).citations

        collection = citations.for_values(value_type="series")

        assert collection.execution_ids == (chart["third"],)
        assert set(_counts(collection)) == {"doi:10.22033/esgf/cmip6.7627", "software:pcmdi_metrics==3.9"}
        with pytest.raises(ValueError, match="only to scalar"):
            citations.for_values(value_type="series", outliers=OutlierPolicy())

    def test_no_values(self, chart):
        collection = Reader(chart["db"]).citations.for_values(MetricValueFilter(diagnostic_slug="nothing"))

        assert len(collection) == 0
        assert collection.execution_ids == ()
        assert collection.to_bibtex() == ""


class TestForExecution:
    def test_one_execution(self, chart):
        collection = Reader(chart["db"]).citations.for_execution(chart["second"])

        assert collection.execution_ids == (chart["second"],)
        assert set(_counts(collection).values()) == {1}
        assert set(_counts(collection)) == {
            "doi:10.1029/2018ms001354",
            "doi:10.22033/esgf/cmip6.7627",
            "obs:Test-Obs-1-0",
            "software:climate-ref==0.20.6",
        }


class TestExports:
    def test_bibtex(self, chart):
        collection = Reader(chart["db"]).citations.for_values(
            MetricValueFilter(diagnostic_slug=chart["slug"])
        )

        entries = parse_citations(collection.to_bibtex())

        assert [entry.key for entry in entries] == [item.key for item in collection]
        model = entries[1]
        # Keyed by the REF's key, with the looked-up BibTeX
        assert model.key == "doi:10.22033/esgf/cmip6.7627"
        assert model.field("author") == "Danabasoglu, Gokhan"
        assert model.kind == MODEL_DATA
        software = [entry for entry in entries if entry.kind == SOFTWARE]
        assert [entry.field("version") for entry in software] == ["0.20.5", "0.20.6"]
        # A pending citation still gets an entry
        assert entries[2].key == "obs:Test-Obs-1-0"
        assert entries[2].field("title") == "obs:Test-Obs-1-0"

    def test_csl_json(self, chart):
        collection = Reader(chart["db"]).citations.for_values(
            MetricValueFilter(diagnostic_slug=chart["slug"])
        )

        items = {item["id"]: item for item in collection.to_csl_json()}

        assert items["doi:10.22033/esgf/cmip6.7627"]["author"] == [
            {"family": "Danabasoglu", "given": "Gokhan"}
        ]
        assert items["software:climate-ref==0.20.6"]["type"] == "software"
        assert items["software:climate-ref==0.20.6"]["version"] == "0.20.6"
        assert items["doi:10.1029/2018ms001354"]["DOI"] == "10.1029/2018ms001354"

    def test_to_pandas(self, chart):
        frame = Reader(chart["db"]).citations.for_execution(chart["first"]).to_pandas()

        assert list(frame["key"]) == [
            "doi:10.1029/2018ms001354",
            "doi:10.22033/esgf/cmip6.7627",
            "software:climate-ref==0.20.5",
        ]


def test_software_name_of_a_release_doi():
    item = CitationItem(
        id=1,
        key="doi:10.5281/zenodo.24150257",
        kind=SOFTWARE,
        doi="10.5281/zenodo.24150257",
        url=None,
        title="Rapid Evaluation Framework",
        version="0.20.5",
        csl=None,
        bibtex=None,
        resolved_at=RESOLVED,
        execution_count=1,
    )

    assert item.software_name == "Rapid Evaluation Framework"
    assert "version = {0.20.5}" in item.to_bibtex()
    assert not item.pending

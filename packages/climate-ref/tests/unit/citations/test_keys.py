"""Citation keys of datasets, and recording them when datasets are ingested."""

import math

import pandas as pd
import pytest
from sqlalchemy import select

from climate_ref.citations.keys import (
    CITATION_DOI_COLUMN,
    _cmip6_keys,
    _cmip7_keys,
    _esmvaltool_reference_key,
    _obs_key,
    dataset_citation_keys,
)
from climate_ref.citations.store import _link_dataset_citations
from climate_ref.datasets import ingest_datasets
from climate_ref.datasets.base import _files_citation_doi
from climate_ref.datasets.cmip7 import CMIP7DatasetAdapter
from climate_ref.datasets.obs4mips import Obs4REFDatasetAdapter
from climate_ref.models import Citation, dataset_citation
from climate_ref.models.dataset import CMIP6Dataset, CMIP7Dataset, Dataset
from climate_ref_core.citations import MODEL_DATA, REFERENCE_DATA
from climate_ref_core.source_types import SourceDatasetType


class TestCMIP7Keys:
    def test_single_activity(self):
        assert _cmip7_keys("CMIP", "UKNCSP", "UKCM2-0-LL", "piControl") == [
            "cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl"
        ]

    def test_one_key_per_activity(self):
        assert _cmip7_keys("C4MIP CDRMIP", "CSIRO", "ACCESS-ESM1-6", "esm-flat10") == [
            "cmip7:C4MIP.CSIRO.ACCESS-ESM1-6.esm-flat10",
            "cmip7:CDRMIP.CSIRO.ACCESS-ESM1-6.esm-flat10",
        ]

    def test_repeated_activity_and_extra_spaces(self):
        assert _cmip7_keys(" CMIP  CMIP ", "UKNCSP", "UKCM2-0-LL", "amip") == [
            "cmip7:CMIP.UKNCSP.UKCM2-0-LL.amip"
        ]

    @pytest.mark.parametrize(
        "facets",
        [
            (None, "UKNCSP", "UKCM2-0-LL", "piControl"),
            ("CMIP", None, "UKCM2-0-LL", "piControl"),
            ("CMIP", "UKNCSP", math.nan, "piControl"),
            ("CMIP", "UKNCSP", "UKCM2-0-LL", pd.NA),
            ("", "UKNCSP", "UKCM2-0-LL", "piControl"),
        ],
    )
    def test_missing_facets_give_no_key(self, facets):
        assert _cmip7_keys(*facets) == []

    def test_matches_the_citation_service_title(self):
        """The service titles its records ``CMIP7.<activity>.<institution>.<source>.<experiment>``."""
        (key,) = _cmip7_keys("CMIP", "UKNCSP", "UKCM2-0-LL", "piControl")

        assert f"CMIP7.{key.removeprefix('cmip7:')}" == "CMIP7.CMIP.UKNCSP.UKCM2-0-LL.piControl"


class TestOtherKeys:
    def test_cmip6_two_activities(self):
        assert _cmip6_keys("C4MIP CDRMIP", "MPI-M", "MPI-ESM1-2-LR", "esm-1pctCO2") == [
            "cmip6:C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2",
            "cmip6:CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2",
        ]

    def test_obs(self):
        assert _obs_key("HadISST-1-1") == ["obs:HadISST-1-1"]
        assert _obs_key(None) == []

    def test_esmvaltool_reference(self):
        assert _esmvaltool_reference_key("OBS6", "ERA5") == ["esmvaltool-obs:OBS6.ERA5"]
        assert _esmvaltool_reference_key("OBS6", None) == []

    @pytest.mark.parametrize(
        ("dataset_type", "metadata", "expected"),
        [
            (
                SourceDatasetType.CMIP7,
                {
                    "activity_id": "CMIP",
                    "institution_id": "UKNCSP",
                    "source_id": "UKCM2-0-LL",
                    "experiment_id": "piControl",
                },
                [("cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl", MODEL_DATA)],
            ),
            (
                SourceDatasetType.CMIP6,
                {
                    "activity_id": "C4MIP CDRMIP",
                    "institution_id": "MIROC",
                    "source_id": "MIROC-ES2L",
                    "experiment_id": "esm-1pctCO2",
                },
                [
                    ("cmip6:C4MIP.MIROC.MIROC-ES2L.esm-1pctCO2", MODEL_DATA),
                    ("cmip6:CDRMIP.MIROC.MIROC-ES2L.esm-1pctCO2", MODEL_DATA),
                ],
            ),
            (
                SourceDatasetType.obs4MIPs,
                {"source_id": "CERES-EBAF-4-2"},
                [("obs:CERES-EBAF-4-2", REFERENCE_DATA)],
            ),
            (SourceDatasetType.obs4REF, {"source_id": "HadISST-1-1"}, [("obs:HadISST-1-1", REFERENCE_DATA)]),
            # A PMP climatology cites the obs4MIPs dataset it was computed from, which has its source_id
            (SourceDatasetType.PMPClimatology, {"source_id": "ERA-5"}, [("obs:ERA-5", REFERENCE_DATA)]),
            (
                SourceDatasetType.ESMValToolReference,
                {"project": "native6", "source_id": "ERA5"},
                [("esmvaltool-obs:native6.ERA5", REFERENCE_DATA)],
            ),
            ("cmip6", {"source_id": "x"}, []),
        ],
    )
    def test_dataset_citation_keys(self, dataset_type, metadata, expected):
        assert dataset_citation_keys(dataset_type, metadata) == expected


def _links(session, dataset_id):
    return sorted(
        session.execute(
            select(Citation.key, Citation.kind, Citation.resolved_at)
            .join(dataset_citation, dataset_citation.c.citation_id == Citation.id)
            .where(dataset_citation.c.dataset_id == dataset_id)
        ).all()
    )


def _cmip7(activity_id, slug_suffix="1"):
    return CMIP7Dataset(
        slug=f"CMIP7.{activity_id.split()[0]}.CSIRO.ACCESS-ESM1-6.esm-flat10.r1i1p1f1.glb.mon.tas.x.gn.v{slug_suffix}",
        activity_id=activity_id,
        institution_id="CSIRO",
        source_id="ACCESS-ESM1-6",
        experiment_id="esm-flat10",
        variant_label="r1i1p1f1",
        variable_id="tas",
        grid_label="gn",
        frequency="mon",
        region="glb",
        branding_suffix="x",
        version=f"v{slug_suffix}",
        mip_era="CMIP7",
        instance_id=f"CMIP7.x.{slug_suffix}",
    )


class TestLinkDatasetCitations:
    def test_cmip7_dataset_with_two_activities(self, db):
        with db.session.begin():
            dataset = _cmip7("C4MIP CDRMIP")
            db.session.add(dataset)
            db.session.flush()

            _link_dataset_citations(db.session, dataset)
            # Idempotent
            _link_dataset_citations(db.session, dataset)

            assert _links(db.session, dataset.id) == [
                ("cmip7:C4MIP.CSIRO.ACCESS-ESM1-6.esm-flat10", MODEL_DATA, None),
                ("cmip7:CDRMIP.CSIRO.ACCESS-ESM1-6.esm-flat10", MODEL_DATA, None),
            ]

    def test_datasets_share_a_citation(self, db):
        with db.session.begin():
            first, second = _cmip7("CMIP", "1"), _cmip7("CMIP", "2")
            db.session.add_all([first, second])
            db.session.flush()

            _link_dataset_citations(db.session, first)
            _link_dataset_citations(db.session, second)

            citations = db.session.execute(select(Citation)).scalars().all()
            assert [citation.key for citation in citations] == ["cmip7:CMIP.CSIRO.ACCESS-ESM1-6.esm-flat10"]
            assert _links(db.session, first.id) == _links(db.session, second.id)

    def test_alias_links_to_the_doi(self, db):
        """A key already found to have a DOI links new datasets to the DOI's row."""
        with db.session.begin():
            db.session.add_all(
                [
                    Citation(key="cmip7:CMIP.CSIRO.ACCESS-ESM1-6.esm-flat10", kind=MODEL_DATA, doi="10.1/x"),
                    Citation(key="doi:10.1/x", kind=MODEL_DATA, doi="10.1/x"),
                ]
            )
            dataset = _cmip7("CMIP")
            db.session.add(dataset)
            db.session.flush()

            _link_dataset_citations(db.session, dataset)

            assert [key for key, _, _ in _links(db.session, dataset.id)] == ["doi:10.1/x"]

    def test_the_doi_of_the_files_is_kept_with_the_link(self, db):
        def link_dois():
            return (
                db.session.execute(
                    select(dataset_citation.c.doi).where(dataset_citation.c.dataset_id == dataset.id)
                )
                .scalars()
                .all()
            )

        with db.session.begin():
            dataset = _cmip7("CMIP")
            db.session.add(dataset)
            db.session.flush()

            _link_dataset_citations(db.session, dataset, "10.1/first")
            assert link_dois() == ["10.1/first"]
            # Linking again without a DOI keeps it, as a catalog loaded from the database has none
            _link_dataset_citations(db.session, dataset)
            assert link_dois() == ["10.1/first"]
            # Files that give another DOI replace it
            _link_dataset_citations(db.session, dataset, "10.1/second")
            assert link_dois() == ["10.1/second"]


class TestFilesCitationDoi:
    def test_the_most_common_doi(self, caplog):
        catalog = pd.DataFrame({CITATION_DOI_COLUMN: ["10.1/b", None, "10.1/a", "10.1/b", math.nan]})

        assert _files_citation_doi(catalog, "obs4REF.X") == "10.1/b"
        assert "The files of obs4REF.X give different DOIs" in caplog.text
        assert "10.1/b (2), 10.1/a (1)" in caplog.text

    def test_files_that_agree_are_not_logged(self, caplog):
        catalog = pd.DataFrame({CITATION_DOI_COLUMN: ["10.1/a", "10.1/a"]})

        assert _files_citation_doi(catalog, "obs4REF.X") == "10.1/a"
        assert "different DOIs" not in caplog.text

    def test_none(self):
        assert _files_citation_doi(pd.DataFrame({CITATION_DOI_COLUMN: [None]}), "x") is None
        # Such as model data, or a catalog loaded from the database
        assert _files_citation_doi(pd.DataFrame({"path": ["a.nc"]}), "x") is None


def test_obs4ref_ingest_stores_the_doi_of_the_files(db, sample_data_dir):
    """The DOI an obs4REF file gives, in ``doi`` or else ``references``, is stored with its citation link."""
    ingest_datasets(Obs4REFDatasetAdapter(), sample_data_dir / "obs4REF", db)

    with db.session.begin():
        rows = db.session.execute(
            select(Citation.key, dataset_citation.c.doi).join(
                dataset_citation, dataset_citation.c.citation_id == Citation.id
            )
        ).all()
    dois = {}
    for key, doi in rows:
        dois.setdefault(key, set()).add(doi)
    # In the ``doi`` attribute
    assert dois["obs:WOA2023"] == {"10.25921/va26-hv25"}
    # ``doi`` is N/A, and ``references`` holds a DOI URL
    assert dois["obs:WECANN-1-0"] == {"10.5194/bg-14-4101-2017"}
    # Files that name no citation
    assert dois["obs:AVISO-1-0"] == {None}


DRS = {
    "activity_id": "CMIP",
    "institution_id": "UKNCSP",
    "source_id": "UKCM2-0-LL",
    "experiment_id": "piControl",
    "variant_label": "r1i1p1f1",
    "region": "glb",
    "frequency": "mon",
    "variable_id": "tas",
    "branding_suffix": "tavg-h2m-hxy-u",
    "grid_label": "gn",
    "version": "v20251101",
}


def test_cmip7_ingest_records_citations(db, config, tmp_path):
    """Registering a CMIP7 dataset through its adapter records its citation, without network access."""
    drs = tmp_path / "MIP-DRS7" / "CMIP7"
    for facet in list(DRS)[:-1]:
        drs = drs / DRS[facet]
    drs = drs / DRS["version"]
    drs.mkdir(parents=True)
    (drs / "tas_tavg-h2m-hxy-u_mon_glb_gn_UKCM2-0-LL_piControl_r1i1p1f1_185001-189912.nc").touch()
    config.cmip7_parser = "drs"
    adapter = CMIP7DatasetAdapter(config=config)
    catalog = adapter.find_local_datasets(tmp_path)

    for _ in range(2):
        with db.session.begin():
            result = adapter.register_dataset(db, catalog)

    with db.session.begin():
        assert _links(db.session, result.dataset.id) == [
            ("cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl", MODEL_DATA, None)
        ]


def test_seeded_datasets_have_citations(db_seeded):
    """The sample data ingest records a key per CMIP6 activity and per obs4MIPs source."""
    with db_seeded.session.begin():
        rows = db_seeded.session.execute(
            select(Dataset.dataset_type, Citation.key)
            .join(dataset_citation, dataset_citation.c.dataset_id == Dataset.id)
            .join(Citation, Citation.id == dataset_citation.c.citation_id)
        ).all()
        cmip6 = db_seeded.session.execute(select(CMIP6Dataset)).scalars().all()

    keys = {key for _, key in rows}
    expected_cmip6 = {
        key
        for dataset in cmip6
        for key in _cmip6_keys(
            dataset.activity_id, dataset.institution_id, dataset.source_id, dataset.experiment_id
        )
    }
    assert expected_cmip6
    assert expected_cmip6 <= keys
    assert any(key.startswith("obs:") for _, key in rows if _ != SourceDatasetType.CMIP6)
    # Every CMIP6 dataset is linked
    linked_cmip6 = {
        dataset_id for (dataset_id,) in db_seeded.session.execute(select(dataset_citation.c.dataset_id)).all()
    }
    assert {dataset.id for dataset in cmip6} <= linked_cmip6

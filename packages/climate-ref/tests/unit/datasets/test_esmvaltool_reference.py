"""Tests for the ESMValTool reference dataset adapter and its custom-format parser."""

import importlib.resources
from pathlib import Path

import netCDF4
import pytest
from sqlalchemy import select

from climate_ref.citations.keys import CITATION_DOI_COLUMN
from climate_ref.datasets import ingest_datasets
from climate_ref.datasets.esmvaltool_reference import (
    ESMValToolReferenceDatasetAdapter,
    parse_esmvaltool_reference,
)
from climate_ref.models import Citation, dataset_citation


@pytest.mark.parametrize(
    "path, expected",
    [
        pytest.param(
            "/root/ESMValTool/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_sat_Ed4.2_Amon_rlut_200003-202311.nc",
            {
                "project": "OBS",
                "source_id": "CERES-EBAF",
                "variable_id": "rlut",
                "frequency": "mon",
                "version": "Ed4.2",
                "data_type": "sat",
                "tier": 2,
                "start_time": "2000-03-01",
                "end_time": "2023-11-30",
            },
            id="obs",
        ),
        pytest.param(
            "/root/ESMValTool/OBS/Tier2/TROPFLUX/OBS6_TROPFLUX_reanaly_v1_Omon_tos_197901-201812.nc",
            {
                "project": "OBS6",
                "source_id": "TROPFLUX",
                "variable_id": "tos",
                "frequency": "mon",
                "version": "v1",
                "data_type": "reanaly",
                "tier": 2,
            },
            id="obs6",
        ),
        pytest.param(
            "/root/ESMValTool/native6/Tier3/ERA5/v1/mon/hus/era5_specific_humidity_1980_monthly.nc",
            {
                "project": "native6",
                "source_id": "ERA5",
                "variable_id": "hus",
                "frequency": "mon",
                "version": "v1",
                "data_type": None,
                "tier": 3,
                "start_time": None,
                "end_time": None,
            },
            id="native6",
        ),
        pytest.param(
            "/root/ESMValTool/obs4MIPs/GPCP-V2.3/v20180519/pr_GPCP-SG_L3_v2.3_197901-201710.nc",
            {
                "project": "obs4MIPs",
                "source_id": "GPCP-V2.3",
                "variable_id": "pr",
                "frequency": "mon",
                "version": "v20180519",
                "tier": None,
            },
            id="obs4mips",
        ),
    ],
)
def test_parse_layouts(path, expected):
    result = parse_esmvaltool_reference(path)
    assert "INVALID_ASSET" not in result
    for key, value in expected.items():
        assert result[key] == value, key
    assert result["path"] == path


def test_parse_rejects_unknown_layout():
    result = parse_esmvaltool_reference("/root/somewhere/random.nc")
    assert result["INVALID_ASSET"] == "/root/somewhere/random.nc"


def test_parse_rejects_a_path_that_does_not_fit_its_project_layout():
    # A native6 path that is too shallow to carry the full DRS is flagged rather than
    # read with whatever components happen to be present.
    result = parse_esmvaltool_reference("/root/ESMValTool/native6/Tier3/ERA5/v1/tas.nc")
    assert "INVALID_ASSET" in result


def test_parse_rejects_malformed_obs_filename():
    result = parse_esmvaltool_reference("/root/ESMValTool/OBS/Tier2/FOO/OBS_FOO_sat.nc")
    assert "INVALID_ASSET" in result


def test_parse_rejects_unknown_mip_table():
    # An unrecognised MIP table cannot be reduced to a frequency and must be flagged,
    # otherwise a mis-parsed path could collapse distinct datasets onto one slug.
    result = parse_esmvaltool_reference(
        "/root/ESMValTool/OBS/Tier2/FOO/OBS_FOO_sat_v1_NotATable_tas_200001-200012.nc"
    )
    assert "INVALID_ASSET" in result


def test_parse_rejects_empty_obs4mips_filename():
    # An empty filename stem would otherwise yield an empty variable_id rather than being flagged.
    result = parse_esmvaltool_reference("/root/ESMValTool/obs4MIPs/FOO/v1/.nc")
    assert "INVALID_ASSET" in result


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


@pytest.fixture
def reference_tree(tmp_path) -> Path:
    """A minimal ESMValTool reference tree of empty .nc files (parser is path-based)."""
    root = tmp_path / "ESMValTool"
    files = [
        # single-file OBS dataset
        "OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_sat_Ed4.2_Amon_rlut_200003-202311.nc",
        # two-file OBS dataset (same slug -> one dataset, two files)
        "OBS/Tier2/OSI-450-nh/OBS_OSI-450-nh_reanaly_v3_SImon_siconc_197901-197912.nc",
        "OBS/Tier2/OSI-450-nh/OBS_OSI-450-nh_reanaly_v3_SImon_siconc_198001-198012.nc",
        # two-file native6 dataset
        "native6/Tier3/ERA5/v1/mon/hus/era5_specific_humidity_1980_monthly.nc",
        "native6/Tier3/ERA5/v1/mon/hus/era5_specific_humidity_1981_monthly.nc",
        # single-file obs4MIPs dataset
        "obs4MIPs/GPCP-V2.3/v20180519/pr_GPCP-SG_L3_v2.3_197901-201710.nc",
    ]
    for rel in files:
        _touch(root / rel)
    return root


def test_ingest_end_to_end(reference_tree, db):
    adapter = ESMValToolReferenceDatasetAdapter()

    stats = ingest_datasets(adapter, reference_tree, db, skip_invalid=True)

    # 4 distinct datasets across the three layouts, 6 files total
    assert stats.datasets_created == 4
    assert stats.files_added == 6

    catalog = adapter.load_catalog(db)
    assert set(catalog["instance_id"]) == {
        "esmvaltool-reference.OBS.CERES-EBAF.mon.rlut.Ed4.2",
        "esmvaltool-reference.OBS.OSI-450-nh.mon.siconc.v3",
        "esmvaltool-reference.native6.ERA5.mon.hus.v1",
        "esmvaltool-reference.obs4MIPs.GPCP-V2.3.mon.pr.v20180519",
    }
    # the OSI-450 and ERA5 datasets each own two files
    counts = catalog["instance_id"].value_counts()
    assert counts["esmvaltool-reference.OBS.OSI-450-nh.mon.siconc.v3"] == 2
    assert counts["esmvaltool-reference.native6.ERA5.mon.hus.v1"] == 2


def test_ingest_is_idempotent(reference_tree, db):
    adapter = ESMValToolReferenceDatasetAdapter()

    ingest_datasets(adapter, reference_tree, db, skip_invalid=True)
    stats = ingest_datasets(adapter, reference_tree, db, skip_invalid=True)

    assert stats.datasets_created == 0
    assert stats.datasets_unchanged == 4
    assert stats.files_added == 0


def test_ingest_streamed_matches_whole_catalog(reference_tree, db):
    adapter = ESMValToolReferenceDatasetAdapter()

    stats = ingest_datasets(adapter, reference_tree, db, skip_invalid=True, chunk_size=2)

    assert stats.datasets_created == 4
    assert stats.files_added == 6


def test_iter_local_datasets_skips_everything(reference_tree):
    adapter = ESMValToolReferenceDatasetAdapter()

    assert list(adapter.iter_local_datasets(reference_tree, chunk_size=2, skip=set)) == []


def test_bundled_data_registry_fully_parses():
    """Every path in the ESMValTool ``data.txt`` registry parses with no ``INVALID_ASSET`` drops.

    The registry is annotated as ``esmvaltool-reference``, so its whole contents are meant to
    ingest. This guards against a new MIP table silently dropping files at ingest, the way the
    CMIP5-era ``OImon`` (OSI-450 sea ice) did before it was added to the frequency map.
    """
    data_txt = importlib.resources.files("climate_ref_esmvaltool.dataset_registry") / "data.txt"
    paths = [line.split()[0] for line in data_txt.read_text().splitlines() if line.strip()]
    assert paths, "data.txt registry is empty"

    invalid = [p for p in paths if "INVALID_ASSET" in parse_esmvaltool_reference(p)]
    assert not invalid, f"{len(invalid)} of {len(paths)} registry entries failed to parse: {invalid[:5]}"


def _write(path: Path, **attributes: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        for name, value in attributes.items():
            ds.setncattr(name, value)
    return path


class TestCitationDoi:
    """The DOI an ESMValTool reference file gives for its citation, in its ``reference`` attribute."""

    def test_read_from_the_file(self, tmp_path):
        path = _write(
            tmp_path / "ESMValTool/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_sat_Ed4.2_Amon_rlut_200003-202311.nc",
            reference="doi:10.1175/jcli-d-17-0208.1",
        )

        assert parse_esmvaltool_reference(str(path))[CITATION_DOI_COLUMN] == "10.1175/jcli-d-17-0208.1"

    def test_a_file_that_cannot_be_read_has_none(self, reference_tree):
        path = reference_tree / "OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_sat_Ed4.2_Amon_rlut_200003-202311.nc"

        result = parse_esmvaltool_reference(str(path))

        assert "INVALID_ASSET" not in result
        assert result[CITATION_DOI_COLUMN] is None

    def test_stored_with_the_citation_at_ingest(self, tmp_path, db):
        root = tmp_path / "ESMValTool"
        for year in (1979, 1980):
            _write(
                root / f"OBS/Tier2/OSI-450-nh/OBS_OSI-450-nh_reanaly_v3_SImon_siconc_{year}01-{year}12.nc",
                reference="doi:10.15770/EUM_SAF_OSI_0013",
            )

        ingest_datasets(ESMValToolReferenceDatasetAdapter(), root, db, skip_invalid=True)

        with db.session.begin():
            rows = db.session.execute(
                select(Citation.key, dataset_citation.c.doi).join(
                    dataset_citation, dataset_citation.c.citation_id == Citation.id
                )
            ).all()
        assert rows == [("esmvaltool-obs:OBS.OSI-450-nh", "10.15770/eum_saf_osi_0013")]

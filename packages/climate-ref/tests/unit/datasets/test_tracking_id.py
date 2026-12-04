"""The ``tracking_id`` of CMIP6 and obs4MIPs files, from parsing to the execution definition."""

import shutil
from pathlib import Path

import netCDF4
import pytest
from climate_ref_example import provider as example_provider
from sqlalchemy import select, update

from climate_ref.datasets.cmip6 import CMIP6DatasetAdapter
from climate_ref.datasets.cmip6_parsers import parse_cmip6_complete, parse_cmip6_drs
from climate_ref.datasets.obs4mips import Obs4MIPsDatasetAdapter, parse_obs4mips
from climate_ref.models.dataset import CMIP6Dataset, DatasetFile, Obs4MIPsDataset
from climate_ref.provider_registry import ProviderRegistry
from climate_ref.solver import ExecutionSolver
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.provenance import HANDLE, input_file_identifiers
from climate_ref_core.serialisation import from_wire, to_wire

CMIP6_DIR = Path("CMIP6") / "ScenarioMIP" / "CSIRO" / "ACCESS-ESM1-5" / "ssp126" / "r1i1p1f1"
CMIP6_FILE = (
    CMIP6_DIR
    / "Amon"
    / "tas"
    / "gn"
    / "v20210318"
    / "tas_Amon_ACCESS-ESM1-5_ssp126_r1i1p1f1_gn_201501-210012.nc"
)
OBS4MIPS_FILE = (
    Path("obs4MIPs") / "ECMWF" / "ERA-5" / "psl" / "gn" / "v20250220" / "psl_ERA-5_gn_200801-200812.nc"
)


def _tracking_id(path: Path) -> str:
    with netCDF4.Dataset(path) as ds:
        return str(ds.tracking_id)


def _without_tracking_id(source: Path, tmp_path: Path) -> Path:
    """Copy a file into a directory named after its version and remove its ``tracking_id``."""
    target = tmp_path / source.parent.name / source.name
    target.parent.mkdir(parents=True)
    shutil.copy(source, target)
    with netCDF4.Dataset(target, "a") as ds:
        ds.delncattr("tracking_id")
    return target


def _file_tracking_ids(db, dataset_cls) -> dict[str, str | None]:
    with db.session.begin():
        rows = db.session.execute(
            select(DatasetFile.path, DatasetFile.tracking_id).join(
                dataset_cls, DatasetFile.dataset_id == dataset_cls.id
            )
        ).all()
    return {path: tracking_id for path, tracking_id in rows}


class TestParsers:
    def test_cmip6_complete_parser_reads_it(self, sample_data_dir):
        path = sample_data_dir / CMIP6_FILE

        info = parse_cmip6_complete(str(path))

        assert info["tracking_id"] == _tracking_id(path)
        assert info["tracking_id"].startswith("hdl:21.14100/")

    def test_cmip6_drs_parser_does_not_open_the_file(self, sample_data_dir, mocker):
        dataset = mocker.patch("netCDF4.Dataset")

        info = parse_cmip6_drs(str(sample_data_dir / CMIP6_FILE))

        dataset.assert_not_called()
        assert "tracking_id" not in info

    def test_obs4mips_parser_reads_it(self, sample_data_dir):
        path = sample_data_dir / OBS4MIPS_FILE

        info = parse_obs4mips(str(path))

        assert info["tracking_id"] == _tracking_id(path)
        assert info["tracking_id"].startswith("hdl:21.14102/")

    @pytest.mark.parametrize(
        "parser, relative", [(parse_cmip6_complete, CMIP6_FILE), (parse_obs4mips, OBS4MIPS_FILE)]
    )
    def test_missing_is_none(self, sample_data_dir, tmp_path, parser, relative):
        path = _without_tracking_id(sample_data_dir / relative, tmp_path)

        info = parser(str(path))

        assert "INVALID_ASSET" not in info
        assert info["tracking_id"] is None


class TestCatalog:
    def test_drs_catalog_has_an_empty_column(self, config, sample_data_dir):
        config.cmip6_parser = "drs"

        catalog = CMIP6DatasetAdapter(config=config).find_local_datasets(sample_data_dir / CMIP6_DIR)

        assert "tracking_id" in catalog.columns
        assert catalog["tracking_id"].isna().all()

    @pytest.mark.parametrize(
        "adapter, directory",
        [(CMIP6DatasetAdapter(), CMIP6_DIR), (Obs4MIPsDatasetAdapter(), Path("obs4MIPs"))],
    )
    def test_complete_catalog_has_handles(self, sample_data_dir, adapter, directory):
        catalog = adapter.find_local_datasets(sample_data_dir / directory)

        assert catalog["tracking_id"].str.startswith("hdl:").all()

    def test_finalisation_stores_it(self, config, db, sample_data_dir):
        config.cmip6_parser = "drs"
        adapter = CMIP6DatasetAdapter(config=config)
        catalog = adapter.validate_data_catalog(adapter.find_local_datasets(sample_data_dir / CMIP6_DIR))
        with db.session.begin():
            for _, rows in catalog.groupby(adapter.slug_column):
                adapter.register_dataset(db, rows)
        assert set(_file_tracking_ids(db, CMIP6Dataset).values()) == {None}

        loaded = adapter.load_catalog(db)
        assert loaded["tracking_id"].isna().all()
        finalised = adapter.finalise_datasets(db, loaded)

        assert finalised["tracking_id"].str.startswith("hdl:").all()
        stored = _file_tracking_ids(db, CMIP6Dataset)
        assert stored == {path: _tracking_id(Path(path)) for path in stored}
        assert adapter.load_catalog(db)["tracking_id"].str.startswith("hdl:").all()


class TestIngest:
    """Ingest stores the tracking id, and a re-ingest without ``--skip-existing`` fills in missing ones."""

    @pytest.mark.parametrize(
        "source_type, directory, dataset_cls",
        [("cmip6", CMIP6_DIR, CMIP6Dataset), ("obs4mips", Path("obs4MIPs"), Obs4MIPsDataset)],
    )
    def test_reingest_backfills(self, sample_data_dir, db, invoke_cli, source_type, directory, dataset_cls):
        args = ["datasets", "ingest", "--source-type", source_type, str(sample_data_dir / directory)]
        invoke_cli(args)
        stored = _file_tracking_ids(db, dataset_cls)
        assert stored
        assert all(value and value.startswith("hdl:") for value in stored.values())

        # Rows ingested before tracking ids were read
        with db.session.begin():
            db.session.execute(update(DatasetFile).values(tracking_id=None))

        invoke_cli([*args, "--skip-existing"])
        assert set(_file_tracking_ids(db, dataset_cls).values()) == {None}

        invoke_cli(args)
        assert _file_tracking_ids(db, dataset_cls) == stored

    def test_drs_reingest_keeps_it(self, sample_data_dir, db, invoke_cli, monkeypatch):
        args = ["datasets", "ingest", "--source-type", "cmip6", str(sample_data_dir / CMIP6_DIR)]
        invoke_cli(args)
        stored = _file_tracking_ids(db, CMIP6Dataset)

        monkeypatch.setenv("REF_CMIP6_PARSER", "drs")
        invoke_cli(args)

        assert _file_tracking_ids(db, CMIP6Dataset) == stored


def test_definition_carries_it_to_the_worker(config, db_seeded, tmp_path):
    """The solver's datasets keep the column, through the wire format, so input files get handles."""
    solver = ExecutionSolver.build_from_db(config, db_seeded)
    solver.provider_registry = ProviderRegistry(providers=[example_provider])
    execution = next(e for e in solver.solve() if SourceDatasetType.CMIP6 in e.datasets)

    definition = from_wire(to_wire(execution.build_execution_definition(tmp_path)))

    frame = definition.datasets[SourceDatasetType.CMIP6].datasets
    assert frame["tracking_id"].str.startswith("hdl:").all()
    identifiers = input_file_identifiers(definition.datasets)
    for path, tracking_id in zip(frame["path"], frame["tracking_id"]):
        assert identifiers[path] == HANDLE[tracking_id.removeprefix("hdl:")]

"""Looking up the handles of CMIP6 and CMIP7 datasets, against recorded responses of the Handle service."""

import copy
import datetime
import json
from pathlib import Path

import pytest
import requests
from sqlalchemy import select

from climate_ref.citations.handles import (
    _HANDLE_API_URL,
    _Dataset,
    _dataset_handle,
    _handles,
    _without_version,
    resolve_dataset_handles,
)
from climate_ref.models.dataset import CMIP6Dataset, CMIP7Dataset, Dataset, DatasetFile

RECORDED = Path(__file__).parent / "recorded"
"""Handle records recorded from https://hdl.handle.net/api/handles/ on 2026-12-09, without admin values."""

CMIP6_FILE = "21.14100/a0a30848-5810-467b-822a-1a11fa994e15"
CMIP6_DATASET = "21.14100/194fe939-4d95-373b-b744-c035ba3a8927"
CMIP6_NAME = "tas_Amon_ACCESS-ESM1-5_esm-1pct-brch-1000PgC_r1i1p1f1_gn_016801-026812.nc"
CMIP6_SIZE = 102679604
CMIP6_INSTANCE = "CMIP6.C4MIP.CSIRO.ACCESS-ESM1-5.esm-1pct-brch-1000PgC.r1i1p1f1.Amon.tas.gn.v20191206"

CMIP7_FILE = "21.14107/00b0ee7b-3485-4dd5-a0a2-d1807364cb05"
CMIP7_DATASET = "21.14107/0d0de3ee-2ea5-3b73-8bd6-22237f54b75d"
CMIP7_NAME = "tas_tavg-h2m-hxy-u_mon_glb_g115_ACCESS-ESM1-6_piControl_r1i1p1f1_039001-039912.nc"
CMIP7_SIZE = 7455146
CMIP7_INSTANCE = (
    "CMIP7.CMIP.ACCESS-Consortium.ACCESS-ESM1-6.piControl.r1i1p1f1.glb.mon.tas.tavg-h2m-hxy-u.g115.v20261002"
)


def recorded_json(name):
    return json.loads((RECORDED / name).read_text(encoding="utf-8"))


def _with_value(record, kind, value):
    """Return a copy of a handle record with one value replaced."""
    record = copy.deepcopy(record)
    for entry in record["values"]:
        if entry["type"] == kind:
            entry["data"]["value"] = value
    return record


def add_handles(recorded, *, file=None, dataset=None):
    """Serve the recorded CMIP6 records, or the given replacements."""
    recorded.add(f"{_HANDLE_API_URL}{CMIP6_FILE}", file or recorded_json("handle_cmip6_file.json"))
    recorded.add(f"{_HANDLE_API_URL}{CMIP6_DATASET}", dataset or recorded_json("handle_cmip6_dataset.json"))


def add_cmip7_handles(recorded):
    recorded.add(f"{_HANDLE_API_URL}{CMIP7_FILE}", recorded_json("handle_cmip7_file.json"))
    recorded.add(f"{_HANDLE_API_URL}{CMIP7_DATASET}", recorded_json("handle_cmip7_dataset.json"))


def _file(directory: Path, name: str, size: int) -> Path:
    """A file of the given size, without writing its contents."""
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size)
    return path


def _cmip6(tmp_path, *, name=CMIP6_NAME, size=CMIP6_SIZE, version="v20191206"):
    path = _file(tmp_path / "cmip6", name, size)
    instance_id = CMIP6_INSTANCE.replace("v20191206", version)
    return _Dataset(
        id=1,
        slug=instance_id,
        instance_id=instance_id,
        version=version,
        path=str(path),
        file_handle=CMIP6_FILE,
    )


class TestHelpers:
    def test_is_part_of_can_name_several(self):
        assert _handles(f"hdl:{CMIP6_DATASET};hdl:21.14100/other") == [CMIP6_DATASET, "21.14100/other"]
        assert _handles(None) == []

    def test_without_version(self):
        assert _without_version(CMIP7_INSTANCE, "v20261002") == CMIP7_INSTANCE.removesuffix(".v20261002")
        # An instance id that does not end with the version is kept, so it matches nothing
        assert _without_version("CMIP6.x.y", "v1") == "CMIP6.x.y"


class TestDatasetHandle:
    def test_cmip6(self, http, recorded, tmp_path):
        add_handles(recorded)

        assert _dataset_handle(http, _cmip6(tmp_path)) == CMIP6_DATASET
        assert [request.url for request in recorded.requests] == [
            f"{_HANDLE_API_URL}{CMIP6_FILE}",
            f"{_HANDLE_API_URL}{CMIP6_DATASET}",
        ]

    def test_cmip7(self, http, recorded, tmp_path):
        """CMIP7 records name the dataset by ``DATASET_ID``, which starts with ``MIP-DRS7``."""
        add_cmip7_handles(recorded)
        path = _file(tmp_path, CMIP7_NAME, CMIP7_SIZE)
        dataset = _Dataset(
            id=1,
            slug=CMIP7_INSTANCE,
            instance_id=CMIP7_INSTANCE,
            version="v20261002",
            path=str(path),
            file_handle=CMIP7_FILE,
        )

        assert _dataset_handle(http, dataset) == CMIP7_DATASET

    def test_a_copy_of_another_size_is_another_file(self, http, recorded, tmp_path):
        """Such as the REF's sample data, reduced copies that keep the original's tracking id."""
        add_handles(recorded)

        assert _dataset_handle(http, _cmip6(tmp_path, size=1024)) == ""
        # The dataset record is not looked up
        assert len(recorded.requests) == 1

    def test_another_file_name(self, http, recorded, tmp_path):
        add_handles(recorded)

        assert _dataset_handle(http, _cmip6(tmp_path, name="tas_renamed.nc")) == ""

    def test_a_record_without_a_size(self, http, recorded, tmp_path):
        add_handles(
            recorded, file=_with_value(recorded_json("handle_cmip6_file.json"), "FILE_SIZE", "unknown")
        )

        assert _dataset_handle(http, _cmip6(tmp_path)) == ""

    def test_the_tracking_id_names_a_dataset(self, http, recorded, tmp_path):
        """A tracking id whose record is not a file record."""
        add_handles(recorded, file=recorded_json("handle_cmip6_dataset.json"))

        assert _dataset_handle(http, _cmip6(tmp_path)) == ""

    def test_the_file_is_part_of_something_that_is_not_a_dataset(self, http, recorded, tmp_path):
        add_handles(recorded, dataset=recorded_json("handle_cmip6_file.json"))

        assert _dataset_handle(http, _cmip6(tmp_path)) == ""

    def test_the_dataset_record_names_another_version(self, http, recorded, tmp_path):
        add_handles(recorded)

        assert _dataset_handle(http, _cmip6(tmp_path, version="v20191115")) == ""

    def test_the_dataset_record_names_another_dataset(self, http, recorded, tmp_path):
        dataset = _with_value(recorded_json("handle_cmip6_dataset.json"), "DRS_ID", "CMIP6.CMIP.X.Y.z")
        add_handles(recorded, dataset=dataset)

        assert _dataset_handle(http, _cmip6(tmp_path)) == ""

    def test_the_first_matching_dataset_of_several(self, http, recorded, tmp_path):
        file = _with_value(
            recorded_json("handle_cmip6_file.json"), "IS_PART_OF", f"hdl:21.14100/older;hdl:{CMIP6_DATASET}"
        )
        add_handles(recorded, file=file)
        older = _with_value(recorded_json("handle_cmip6_dataset.json"), "VERSION_NUMBER", "20190101")
        recorded.add(f"{_HANDLE_API_URL}21.14100/older", older)

        assert _dataset_handle(http, _cmip6(tmp_path)) == CMIP6_DATASET

    @pytest.mark.parametrize("status", [404, 200])
    def test_not_registered(self, http, recorded, tmp_path, status):
        """The service answers 404 with ``responseCode`` 100 for a handle it does not know."""
        recorded.add(
            f"{_HANDLE_API_URL}{CMIP6_FILE}", recorded_json("handle_not_registered.json"), status=status
        )

        assert _dataset_handle(http, _cmip6(tmp_path)) == ""

    def test_an_error_of_the_service_raises(self, http, recorded, tmp_path):
        recorded.add(f"{_HANDLE_API_URL}{CMIP6_FILE}", {"responseCode": 2, "handle": CMIP6_FILE})

        with pytest.raises(requests.RequestException, match="responseCode 2"):
            _dataset_handle(http, _cmip6(tmp_path))

    def test_outage_raises(self, http, recorded, tmp_path):
        recorded.add(f"{_HANDLE_API_URL}{CMIP6_FILE}", "Bad gateway", status=502)

        with pytest.raises(requests.HTTPError):
            _dataset_handle(http, _cmip6(tmp_path))

    def test_a_missing_file_raises_before_any_request(self, http, recorded, tmp_path):
        dataset = _cmip6(tmp_path)
        Path(dataset.path).unlink()

        with pytest.raises(FileNotFoundError):
            _dataset_handle(http, dataset)
        assert recorded.requests == []


@pytest.fixture
def factory(http):
    return lambda: http


def _add_cmip6(session, path: Path, tracking_id: str | None, version="v20191206") -> int:
    instance_id = CMIP6_INSTANCE.replace("v20191206", version)
    dataset = CMIP6Dataset(
        slug=instance_id,
        instance_id=instance_id,
        activity_id="C4MIP",
        institution_id="CSIRO",
        source_id="ACCESS-ESM1-5",
        experiment_id="esm-1pct-brch-1000PgC",
        member_id="r1i1p1f1",
        table_id="Amon",
        variable_id="tas",
        grid_label="gn",
        variant_label="r1i1p1f1",
        version=version,
        updated_at=datetime.datetime(2026, 1, 1),
    )
    session.add(dataset)
    session.flush()
    session.add(DatasetFile(dataset_id=dataset.id, path=str(path), tracking_id=tracking_id))
    return dataset.id


def _handles_by_id(db):
    with db.session.begin():
        return dict(db.session.execute(select(Dataset.id, Dataset.handle)).tuples().all())


class TestResolveDatasetHandles:
    def test_finds_and_stores(self, db, recorded, factory, tmp_path):
        add_handles(recorded)
        add_cmip7_handles(recorded)
        recorded.add(f"{_HANDLE_API_URL}21.14100/slow", error=requests.ConnectTimeout("timed out"))
        with db.session.begin():
            found = _add_cmip6(db.session, _file(tmp_path / "a", CMIP6_NAME, CMIP6_SIZE), f"hdl:{CMIP6_FILE}")
            copy_id = _add_cmip6(
                db.session, _file(tmp_path / "b", CMIP6_NAME, 1024), f"hdl:{CMIP6_FILE}", version="v1"
            )
            slow = _add_cmip6(db.session, _file(tmp_path / "c", "x.nc", 1), "hdl:21.14100/slow", version="v2")
            missing = _add_cmip6(db.session, tmp_path / "gone.nc", f"hdl:{CMIP6_FILE}", version="v3")
            # Not looked up: no tracking id, or a handle that is not a CMIP6 file's
            untracked = _add_cmip6(db.session, tmp_path / "d.nc", None, version="v4")
            other = _add_cmip6(db.session, tmp_path / "e.nc", "hdl:21.14102/obs", version="v5")
            cmip7 = CMIP7Dataset(
                slug=CMIP7_INSTANCE,
                instance_id=CMIP7_INSTANCE,
                activity_id="CMIP",
                institution_id="ACCESS-Consortium",
                source_id="ACCESS-ESM1-6",
                experiment_id="piControl",
                variant_label="r1i1p1f1",
                variable_id="tas",
                grid_label="g115",
                frequency="mon",
                region="glb",
                branding_suffix="tavg-h2m-hxy-u",
                version="v20261002",
                mip_era="CMIP7",
            )
            db.session.add(cmip7)
            db.session.flush()
            db.session.add(
                DatasetFile(
                    dataset_id=cmip7.id,
                    path=str(_file(tmp_path / "f", CMIP7_NAME, CMIP7_SIZE)),
                    tracking_id=f"hdl:{CMIP7_FILE}",
                )
            )
            cmip7_id = cmip7.id
        outcomes = {}

        summary = resolve_dataset_handles(
            db.session, session_factory=factory, workers=2, progress=outcomes.__setitem__
        )

        assert (summary.looked_up, summary.found, summary.not_found, summary.failed) == (3, 2, 1, 2)
        handles = _handles_by_id(db)
        assert handles[found] == CMIP6_DATASET
        assert handles[cmip7_id] == CMIP7_DATASET
        # Looked up, and not this file
        assert handles[copy_id] == ""
        # Failures are tried again
        assert handles[slow] is None
        assert handles[missing] is None
        assert (handles[untracked], handles[other]) == (None, None)
        assert outcomes[CMIP7_INSTANCE] == "handle"
        with db.session.begin():
            # The dataset itself has not changed
            updated = db.session.get(Dataset, found).updated_at
        assert updated == datetime.datetime(2026, 1, 1)

    def test_refresh_looks_up_again_the_datasets_without_a_handle(self, db, recorded, factory, tmp_path):
        add_handles(recorded)
        path = _file(tmp_path, CMIP6_NAME, 1024)
        with db.session.begin():
            dataset_id = _add_cmip6(db.session, path, f"hdl:{CMIP6_FILE}")

        first = resolve_dataset_handles(db.session, session_factory=factory)
        again = resolve_dataset_handles(db.session, session_factory=factory)
        # The file is replaced by the original
        _file(tmp_path, CMIP6_NAME, CMIP6_SIZE)
        refreshed = resolve_dataset_handles(db.session, session_factory=factory, refresh=True)

        assert (first.not_found, again.looked_up, refreshed.found) == (1, 0, 1)
        assert _handles_by_id(db)[dataset_id] == CMIP6_DATASET
        # Nothing is left to refresh
        assert resolve_dataset_handles(db.session, session_factory=factory, refresh=True).looked_up == 0

    def test_inside_a_transaction(self, db, recorded, factory, tmp_path):
        add_handles(recorded)
        with db.session.begin():
            dataset_id = _add_cmip6(db.session, _file(tmp_path, CMIP6_NAME, CMIP6_SIZE), f"hdl:{CMIP6_FILE}")
            summary = resolve_dataset_handles(db.session, session_factory=factory)

        assert summary.found == 1
        assert _handles_by_id(db)[dataset_id] == CMIP6_DATASET

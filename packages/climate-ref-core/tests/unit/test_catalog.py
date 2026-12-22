"""The same selection can move from discovery to an offline fixture and back."""

import json
from pathlib import Path

import cftime
import pandas as pd
import pytest

from climate_ref_core.catalog import Catalog, DatasetCollection
from climate_ref_core.catalog._model import finalise_selection
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.testing import load_datasets_from_yaml, save_datasets_to_yaml

CMIP6 = SourceDatasetType.CMIP6
OBS = SourceDatasetType.obs4MIPs


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "instance_id": ["tas.v1", "tas.v1", "tas.v2"],
            "path": ["/old/b.nc", "/old/a.nc", "/old/new.nc"],
            "source_type": ["AOGCM", "AOGCM", "ESM"],
            "start_time": [cftime.Datetime360Day(2000, 2, 30)] * 3,
        },
        index=[99, 99, 10],
    )


def test_scope_and_copy(rows):
    catalog = Catalog.from_frames({CMIP6: rows, OBS: pd.DataFrame({"instance_id": ["ref"]})})
    rows.loc[:, "instance_id"] = "modified"
    with pytest.raises(ValueError, match="one source"):
        catalog.to_pandas()
    scoped = catalog.filter(source_type=["AOGCM"]).filter(instance_id="tas.v1")
    assert scoped.to_pandas(OBS).empty
    selected = scoped.select("cmip6")
    frame = selected.to_pandas()
    assert frame["instance_id"].tolist() == ["tas.v1", "tas.v1"]
    frame.loc[:, "instance_id"] = "changed"
    assert selected.to_pandas()["instance_id"].tolist() == ["tas.v1", "tas.v1"]
    assert len(catalog.to_pandas(CMIP6)) == 3
    assert catalog.filter(source_type="ESM").to_pandas(OBS)["instance_id"].tolist() == ["ref"]


def test_pinned_selection(rows, tmp_path):
    selector = (("experiment_id", "historical"),)
    catalog = Catalog({CMIP6: DatasetCollection(rows, "instance_id", selector)})
    pinned = catalog.filter(instance_id="tas.v1").materialize()
    rows.loc[:, "instance_id"] = "changed"
    path = tmp_path / "catalog.yaml"
    pinned.save(path)
    assert "/old/" not in path.read_text()
    offline = Catalog.load(path)
    assert isinstance(offline, Catalog)
    assert offline.selectors == {"cmip6": selector}
    assert offline.hash == pinned.hash
    assert offline.to_pandas()["filename"].tolist() == ["b.nc", "a.nc"]
    assert offline.to_pandas()["start_time"].iloc[0].calendar == "360_day"

    def locate(source, slug, name):
        assert source == CMIP6 and slug == "tas.v1"
        return tmp_path / name

    with pytest.raises(FileNotFoundError):
        offline.resolve(locate)
    for filename in ["a.nc", "b.nc"]:
        (tmp_path / filename).touch()
    rebound = offline.resolve(locate)
    assert rebound.to_pandas()["path"].tolist() == [str(tmp_path / name) for name in ("b.nc", "a.nc")]
    assert "path" not in offline.to_pandas()
    assert rebound.hash == pinned.hash


def test_ambiguous_reference_retains_both_rows(rows, tmp_path):
    rows["path"] = ["/one/a.nc", "/two/a.nc", "/three/b.nc"]
    path = tmp_path / "catalog.yaml"
    Catalog.from_frames({CMIP6: rows}).save(path)
    catalog = Catalog.load(path)
    assert len(catalog.to_pandas()) == 3
    with pytest.raises(ValueError, match="Ambiguous"):
        catalog.resolve(lambda source, slug, name: tmp_path / name)


def test_empty_selection(rows, tmp_path):
    empty = Catalog.from_frames({"cmip6": rows}).filter(instance_id="absent")
    path = tmp_path / "empty.yaml"
    empty.save(path)
    loaded = Catalog.load(path)
    assert loaded.to_pandas().empty
    assert "instance_id" in loaded.to_pandas()
    assert loaded.hash == empty.hash
    resolved = loaded.resolve(lambda *_: pytest.fail("No file lookup for an empty catalog"))
    assert resolved.to_pandas().empty


def test_resolve_uses_origin_and_preserves_requested_source(tmp_path):
    rows = pd.DataFrame(
        {
            "instance_id": ["registry.v1"],
            "origin_source": ["obs4ref"],
            "filename": ["obs.nc"],
        }
    )
    catalog = Catalog.from_frames({OBS: rows})
    (tmp_path / "obs4ref").mkdir()
    (tmp_path / "obs4ref/obs.nc").touch()
    resolved = catalog.resolve(lambda origin, slug, name: tmp_path / origin.value / name)
    assert list(resolved) == [OBS]
    assert resolved.to_pandas()["path"].tolist() == [str(tmp_path / "obs4ref/obs.nc")]


def test_rebinding_preserves_filename(tmp_path: Path):
    catalog = Catalog.from_frames(
        {"cmip6": pd.DataFrame({"instance_id": ["tas.v1"], "filename": ["original.nc"]})}
    )
    cache = tmp_path / "cache-key.nc"
    cache.touch()
    pinned = tmp_path / "snapshot.yaml"
    catalog.resolve(lambda *args: cache).save(pinned)
    assert Catalog.load(pinned).to_pandas().filename.tolist() == ["original.nc"]


def test_legacy_fallback_origin(tmp_path):
    cat = Catalog.from_frames(
        {OBS: pd.DataFrame({"instance_id": ["obs4REF.test.v1"], "filename": ["test.nc"]})}
    )
    path = tmp_path / "test.nc"
    path.touch()

    def locate(origin, slug, name):
        assert origin == SourceDatasetType.obs4REF
        return path

    assert list(cat.resolve(locate)) == [OBS]


@pytest.mark.parametrize("name", ["../escape.nc", "/local/test.nc", "..", ""])
def test_invalid_portable_filename(tmp_path, name):
    cat = Catalog.from_frames({OBS: pd.DataFrame({"instance_id": ["test.v1"], "filename": [name]})})
    with pytest.raises(ValueError, match="Invalid filename"):
        cat.save(tmp_path / "bad.json")


def test_json_offline_calendar_and_relocation(tmp_path, rows):
    cat = Catalog.from_frames({CMIP6: rows})
    path = tmp_path / "inputs.json"
    cat.save(path)
    data = json.loads(path.read_text())
    assert data["_metadata"] == {"format_version": 1, "hash": cat.hash}
    assert "/old/" not in path.read_text()
    restored = Catalog.load(path)
    assert restored.hash == cat.hash
    assert restored.to_pandas()["start_time"].iloc[0].calendar == "360_day"
    assert restored.to_pandas()["filename"].tolist() == ["b.nc", "a.nc", "new.nc"]


@pytest.mark.parametrize("calendar, day", [("360_day", "2000-02-30"), (None, "2000-02-29")])
def test_legacy_dates_follow_the_source_calendar(tmp_path, calendar, day):
    path = tmp_path / "catalog.yaml"
    path.write_text(
        json.dumps(
            {
                "cmip6": {
                    "datasets": [
                        {
                            "instance_id": "tas.v1",
                            "filename": "a.nc",
                            "calendar": calendar,
                            "start_time": day + " 12:00:00",
                            "end_time": "2001-02-01 12:00:00",
                        }
                    ]
                }
            }
        )
    )
    loaded = Catalog.load(path)
    frame = loaded.to_pandas()
    assert str(frame.start_time.iloc[0]).startswith(day)
    assert frame.start_time.iloc[0] < frame.end_time.iloc[0]


@pytest.mark.parametrize("ext", ["yaml", "json"])
def test_saved_timestamp_is_still_comparable(tmp_path, ext):
    stamp = pd.Timestamp("2002-03-04 00:00:00.123456")
    frame = pd.DataFrame(
        {"instance_id": ["a"], "path": ["/data/a.nc"], "start_time": [stamp], "end_time": [stamp]}
    )
    path = tmp_path / f"inputs.{ext}"
    Catalog.from_frames({CMIP6: frame}).save(path)
    loaded = Catalog.load(path)
    assert loaded.to_pandas().start_time.iloc[0].microsecond == 123456
    assert loaded.to_pandas().start_time.iloc[0] == loaded.to_pandas().end_time.iloc[0]


def test_invalid_legacy_date_cannot_silently_skip_a_time_constraint(tmp_path):
    path = tmp_path / "bad.json"
    row = {"instance_id": "v1", "filename": "a.nc", "calendar": "noleap", "start_time": "2001-02-29"}
    path.write_text(json.dumps({"cmip6": {"datasets": [row]}}))
    with pytest.raises(ValueError, match="Invalid start_time"):
        Catalog.load(path)


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ({"instance_id": "tas.v1"}, "Missing file identity"),
        ({"instance_id": "tas.v1", "filename": None}, "Missing file identity"),
        ({"instance_id": "", "filename": "tas.nc"}, "Invalid dataset identifier"),
    ],
)
def test_incomplete_file_identity_is_rejected_before_lookup(row, error):
    catalog = Catalog.from_frames({CMIP6: pd.DataFrame([row])})
    with pytest.raises(ValueError, match=error):
        catalog.resolve(lambda *_: pytest.fail("Unexpected lookup"))


def test_distinct_files_cannot_resolve_to_the_same_path(tmp_path):
    catalog = Catalog.from_frames(
        {CMIP6: pd.DataFrame({"instance_id": ["tas.v1", "tas.v1"], "filename": ["a.nc", "b.nc"]})}
    )
    cache_file = tmp_path / "cache.nc"
    cache_file.touch()
    with pytest.raises(ValueError, match="Ambiguous local file"):
        catalog.resolve(lambda *_: cache_file)


def test_conflicting_local_paths_cannot_overwrite_sidecar(tmp_path, rows):
    rows["path"] = ["/one/a.nc", "/two/a.nc", "/three/b.nc"]
    catalog = Catalog.from_frames({CMIP6: rows})
    sidecar = tmp_path / "paths.yaml"
    sidecar.write_text("existing: /local/ref.nc")
    with pytest.raises(ValueError, match="Ambiguous file identity"):
        save_datasets_to_yaml(catalog, tmp_path / "catalog.yaml", sidecar)
    assert sidecar.read_text() == "existing: /local/ref.nc"


def test_legacy_path_fallback_and_file_override(tmp_path):
    path = tmp_path / "catalog.yaml"
    path.write_text(
        "cmip6:\n  datasets:\n  - {instance_id: tas.v1, filename: a.nc}\n  - {instance_id: pr.v1}\n"
    )
    sidecar = tmp_path / "paths.yaml"
    sidecar.write_text("tas.v1: /old.nc\ntas.v1::a.nc: /new.nc\npr.v1: /pr.nc\n")
    catalog = load_datasets_from_yaml(path, sidecar)
    assert catalog.to_pandas().path.tolist() == ["/new.nc", "/pr.nc"]


@pytest.mark.parametrize("ext", ["yaml", "json"])
def test_snapshot_with_missing_metadata_is_reusable(tmp_path, ext):
    frame = pd.DataFrame(
        {
            "instance_id": ["tas.v1"],
            "filename": ["file.nc"],
            "units": [pd.NA],
            "latitude": [float("nan")],
            "date": [pd.Timestamp("2001-01-01")],
        }
    )
    catalog = Catalog.from_frames({CMIP6: frame})
    path = tmp_path / f"inputs.{ext}"
    catalog.filter().save(path)
    restored = Catalog.load(path)
    assert restored.to_pandas().iloc[0].to_dict() == {
        "instance_id": "tas.v1",
        "filename": "file.nc",
        "units": None,
        "latitude": None,
        "date": "2001-01-01 00:00:00",
    }
    restored.save(path)
    assert Catalog.load(path).hash == catalog.hash


@pytest.mark.parametrize("version", [0, 2, "1", True, None])
def test_unknown_format_version_is_rejected(tmp_path, rows, version):
    path = tmp_path / "inputs.json"
    Catalog.from_frames({CMIP6: rows}).save(path)
    data = json.loads(path.read_text())
    data["_metadata"]["format_version"] = version
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unsupported catalog format version"):
        Catalog.load(path)


def test_catalog_without_format_version_is_read_as_legacy(tmp_path, rows):
    path = tmp_path / "inputs.json"
    cat = Catalog.from_frames({CMIP6: rows})
    cat.save(path)
    data = json.loads(path.read_text())
    del data["_metadata"]["format_version"]
    path.write_text(json.dumps(data))
    assert Catalog.load(path).hash == cat.hash


def test_values_and_items_can_be_iterated_twice(rows):
    catalog = Catalog.from_frames({CMIP6: rows})
    values, items = catalog.values(), catalog.items()
    assert list(values) == list(values) == [catalog[CMIP6]]
    assert list(items) == list(items) == [(CMIP6, catalog[CMIP6])]


def test_catalog_views_load_only_the_sources_visited(rows, mocker):
    first, unused = mocker.Mock(), mocker.Mock()
    first.to_frame.return_value = rows
    catalog = Catalog({CMIP6: first, OBS: unused})

    items, values = catalog.items(), catalog.values()
    assert len(items) == len(values) == 2
    first.to_frame.assert_not_called()
    unused.to_frame.assert_not_called()

    source, part = next(iter(items))
    assert source == CMIP6
    assert part.datasets is rows
    assert next(iter(values)).datasets is rows
    unused.to_frame.assert_not_called()


@pytest.mark.parametrize("year", [-1, 10000])
def test_sidecar_preserves_dates_outside_four_digit_years(tmp_path, year):
    date = cftime.datetime(year, 1, 1, calendar="noleap")
    frame = pd.DataFrame(
        [{"instance_id": "tas.v1", "path": "/tas.nc", "start_time": date, "calendar": date.calendar}]
    )
    path, sidecar = tmp_path / "inputs.yaml", tmp_path / "paths.yaml"
    save_datasets_to_yaml(Catalog.from_frames({CMIP6: frame}), path, sidecar)
    restored = load_datasets_from_yaml(path, sidecar).to_pandas()
    assert restored.start_time.iloc[0] == date
    assert restored.path.iloc[0] == "/tas.nc"


def test_finalisation_preserves_parsed_rows_and_uses_reloaded_file_labels(rows):
    original = rows.reset_index(drop=True)
    original.loc[2, "path"] = original.loc[0, "path"]
    refreshed = original.iloc[[2, 1, 0]].reset_index(drop=True)

    class Source:
        def finalise(self, subset):
            return subset.assign(calendar="360_day")

        def to_frame(self):
            return refreshed

    frame, selected = finalise_selection(Source(), original, original.iloc[:2])
    assert frame is refreshed
    assert selected.index.tolist() == [2, 1]
    assert selected.calendar.tolist() == ["360_day", "360_day"]
    assert selected.path.tolist() == original.path.tolist()[:2]


@pytest.mark.parametrize("positions, error", [([1, 2], "disappeared"), ([0, 0], "Ambiguous")])
def test_finalisation_refuses_to_guess_file_labels(rows, positions, error):
    original = rows.reset_index(drop=True)

    class Source:
        def finalise(self, subset):
            return subset

        def to_frame(self):
            return original.iloc[positions].reset_index(drop=True)

    with pytest.raises(ValueError, match=error):
        finalise_selection(Source(), original, original.iloc[:1])


@pytest.mark.parametrize("reload", [True, False])
def test_metadata_only_source_keeps_its_own_labels_after_finalisation(reload):
    original = pd.DataFrame({"instance_id": ["a", "b"]}, index=[12, 4])

    class Source:
        def finalise(self, subset):
            return subset.assign(calendar="standard")

        def to_frame(self):
            return original.copy() if reload else original

    _, selected = finalise_selection(Source(), original, original.loc[[4]])
    pd.testing.assert_frame_equal(selected, original.loc[[4]].assign(calendar="standard"))


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_saved_catalog_leaves_out_database_ids(tmp_path, rows, suffix):
    plain = Catalog.from_frames({"cmip6": rows})
    with_ids = Catalog.from_frames({"cmip6": rows.assign(dataset_id=7, file_id=range(len(rows)))})
    assert with_ids.hash == plain.hash

    plain.save(tmp_path / f"plain.{suffix}")
    with_ids.save(tmp_path / f"ids.{suffix}")
    assert (tmp_path / f"ids.{suffix}").read_text() == (tmp_path / f"plain.{suffix}").read_text()

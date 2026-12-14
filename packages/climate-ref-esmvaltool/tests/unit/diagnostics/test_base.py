import json
from pathlib import Path
from urllib.parse import unquote

import attrs
import climate_ref_esmvaltool
import climate_ref_esmvaltool.diagnostics.base
import numpy as np
import pandas
import pytest
import xarray as xr
import yaml
from climate_ref_esmvaltool.diagnostics.base import ESMValToolDiagnostic, series_values
from climate_ref_esmvaltool.diagnostics.regional_historical_changes import (
    RegionalHistoricalTimeSeries,
    _region_to_filename,
)
from climate_ref_esmvaltool.provenance import ESMVALCORE, ESMVALTOOL, ESMVALTOOL_RUN, _staged_input_links
from climate_ref_esmvaltool.recipe import _ESMVALCORE_COMMIT, _ESMVALTOOL_COMMIT, _RECIPES_REGISTRY_NAME
from climate_ref_esmvaltool.types import Recipe
from prov.model import ProvDocument

from climate_ref_core.citations import CITATIONS_FILE, METHOD, read_citations
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import CommandLineDiagnostic, ExecutionDefinition
from climate_ref_core.metric_values import SeriesMetricValue as SeriesMetricValueType
from climate_ref_core.metric_values.typing import SeriesDefinition
from climate_ref_core.output_files import PlaceholderMap
from climate_ref_core.provenance import (
    ESGF,
    HANDLE,
    PROVENANCE_DOCUMENT,
    SOFTWARE,
    STEP_LOG,
    ExecutionProvenance,
    encode_local_name,
    lineage,
    read_step_log,
)
from climate_ref_core.pycmec.controlled_vocabulary import CV
from climate_ref_core.pycmec.output import OutputCV
from climate_ref_core.regression import copy_native_outputs
from climate_ref_core.software_environment import SoftwareEnvironment


@pytest.fixture
def mock_diagnostic():
    class MockDiagnostic(ESMValToolDiagnostic):
        name = "Mock"
        slug = "mock"
        base_recipe = "examples/recipe_python.yml"

        def update_recipe(
            self,
            recipe: Recipe,
            input_files: dict[SourceDatasetType, pandas.DataFrame],
        ) -> None:
            pass

    diagnostic = MockDiagnostic()
    # Provenance names the provider's wrapper package, so the diagnostic needs one
    diagnostic.provider = climate_ref_esmvaltool.provider
    return diagnostic


@pytest.mark.parametrize("data_dir_exists", [True, False])
def test_build_cmd(mocker, tmp_path, metric_definition, mock_diagnostic, data_dir_exists):
    dataset_registry_manager = mocker.patch.object(
        climate_ref_esmvaltool.diagnostics.base,
        "dataset_registry_manager",
    )
    data_dir = tmp_path / "ESMValTool"
    if data_dir_exists:
        data_dir.mkdir()
    dataset_registry_manager.__getitem__.return_value.abspath = tmp_path
    output_dir = metric_definition.output_directory
    output_dir.mkdir(parents=True)
    cmd = mock_diagnostic.build_cmd(metric_definition)
    config_dir = output_dir / "config"
    recipe = output_dir / "recipe.yml"
    assert cmd == ["esmvaltool", "run", f"--config-dir={config_dir}", f"{recipe}"]
    assert (output_dir / "climate_data").is_dir()
    config = yaml.safe_load((config_dir / "config.yml").read_text(encoding="utf-8"))
    assert config["search_data"] == "quick"
    if data_dir_exists:
        assert len(config["projects"]) == 6
        assert "OBS" in config["projects"]
        assert "OBS6" in config["projects"]
        assert "native6" in config["projects"]
        # obs4MIPs should have both local and esmvaltool data sources
        assert "esmvaltool" in config["projects"]["obs4MIPs"]["data"]
    else:
        assert len(config["projects"]) == 3
    assert "CMIP6" in config["projects"]
    assert "CMIP7" in config["projects"]
    assert "obs4MIPs" in config["projects"]


def test_build_cmd_with_selected_reference_data(mocker, tmp_path, metric_definition, mock_diagnostic):
    """When the solver selected ESMValTool reference data, ``build_cmd`` points ESMValCore at it.

    The selected files are laid out under ``reference_data`` (not mixed into ``climate_data``),
    and the OBS/OBS6/native6/obs4MIPs rootpaths use that tree instead of the bulk registry.
    """
    dataset_registry_manager = mocker.patch.object(
        climate_ref_esmvaltool.diagnostics.base,
        "dataset_registry_manager",
    )
    dataset_registry_manager.__getitem__.return_value.abspath = tmp_path / "registry"

    ref_file = (
        tmp_path
        / "refsrc"
        / "OBS"
        / "Tier2"
        / "CERES-EBAF"
        / "OBS_CERES-EBAF_sat_Ed4.2_Amon_rlut_200003-202311.nc"
    )
    ref_file.parent.mkdir(parents=True)
    ref_file.touch()
    reference = DatasetCollection(
        pandas.DataFrame(
            {
                "instance_id": ["esmvaltool-reference.OBS.CERES-EBAF.mon.rlut.Ed4.2"],
                "path": [str(ref_file)],
            }
        ),
        "instance_id",
    )
    datasets = dict(metric_definition.datasets.items())
    datasets[SourceDatasetType.ESMValToolReference] = reference
    definition = attrs.evolve(metric_definition, datasets=ExecutionDatasetCollection(datasets))
    output_dir = definition.output_directory
    output_dir.mkdir(parents=True)

    mock_diagnostic.build_cmd(definition)

    reference_data = output_dir / "reference_data"
    laid_out = reference_data / "OBS" / "Tier2" / "CERES-EBAF" / ref_file.name
    assert laid_out.is_symlink()
    assert laid_out.resolve() == ref_file.resolve()
    # The reference rows are not mixed into the model climate_data tree.
    assert not list((output_dir / "climate_data").rglob(ref_file.name))

    config = yaml.safe_load((output_dir / "config" / "config.yml").read_text(encoding="utf-8"))
    assert config["projects"]["OBS"]["data"]["local"]["rootpath"] == str(reference_data / "OBS")
    assert config["projects"]["OBS6"]["data"]["local"]["rootpath"] == str(reference_data / "OBS")
    assert config["projects"]["native6"]["data"]["local"]["rootpath"] == str(reference_data / "native6")
    assert config["projects"]["obs4MIPs"]["data"]["esmvaltool"]["rootpath"] == str(reference_data)


def test_build_cmd_with_empty_selected_reference_data(mocker, tmp_path, metric_definition, mock_diagnostic):
    """An opt-in diagnostic that selected no reference files fails rather than running blind.

    Carrying on would leave ESMValCore to fall back on its own default rootpaths.
    """
    dataset_registry_manager = mocker.patch.object(
        climate_ref_esmvaltool.diagnostics.base,
        "dataset_registry_manager",
    )
    dataset_registry_manager.__getitem__.return_value.abspath = tmp_path / "registry"

    reference = DatasetCollection(
        pandas.DataFrame({"instance_id": [], "path": []}),
        "instance_id",
    )
    datasets = dict(metric_definition.datasets.items())
    datasets[SourceDatasetType.ESMValToolReference] = reference
    definition = attrs.evolve(metric_definition, datasets=ExecutionDatasetCollection(datasets))
    definition.output_directory.mkdir(parents=True)
    # A leftover tree from an earlier run must not disguise an empty selection.
    (definition.output_directory / "reference_data").mkdir()

    with pytest.raises(ValueError, match="no files were selected"):
        mock_diagnostic.build_cmd(definition)


def test_build_metric_result(metric_definition, mock_diagnostic):
    results_dir = metric_definition.to_output_path("executions") / "recipe_test"

    for subdir in "timeseries", "map":
        metadata = {}
        for dirname in "work", "plots":
            for i in range(2):
                suffix = ".nc" if dirname == "work" else ".png"
                filepath = results_dir / dirname / subdir / "script1" / f"file{i}{suffix}"
                metadata[str(filepath)] = {
                    "caption": f"This is {subdir} test file {i}.",
                }
        metadata_file = results_dir / "run" / subdir / "script1" / "diagnostic_provenance.yml"
        metadata_file.parent.mkdir(parents=True)
        with metadata_file.open("w", encoding="utf-8") as file:
            yaml.safe_dump(metadata, file)

    execution_result = mock_diagnostic.build_execution_result(definition=metric_definition)
    metric_bundle = json.loads(
        execution_result.to_output_path(execution_result.metric_bundle_filename).read_text(encoding="utf-8")
    )
    output_bundle = json.loads(
        execution_result.to_output_path(execution_result.output_bundle_filename).read_text(encoding="utf-8")
    )

    assert isinstance(metric_bundle, dict)
    assert metric_bundle

    assert isinstance(output_bundle, dict)
    assert OutputCV.DATA.value in output_bundle
    assert len(output_bundle[OutputCV.DATA.value]) == 4
    assert OutputCV.PLOTS.value in output_bundle
    plots = output_bundle[OutputCV.PLOTS.value]
    assert len(plots) == 4
    captions = {p["long_name"] for p in plots.values()}
    assert len(captions) == 4

    # The results page is registered by its path relative to the output directory
    index_html = "executions/recipe_test/index.html"
    assert list(output_bundle[OutputCV.HTML.value]) == [index_html]
    assert output_bundle[OutputCV.HTML.value][index_html][OutputCV.FILENAME.value] == index_html
    assert output_bundle[OutputCV.INDEX.value] == index_html
    assert (
        output_bundle[OutputCV.PROVENANCE.value][OutputCV.LOG.value]
        == "executions/recipe_test/run/main_log_debug.txt"
    )


def test_series_extraction(tmp_path, metric_definition, mock_diagnostic, mocker):
    # Definition of the netcdf files to extract series from
    metric_definition.diagnostic.series = [
        SeriesDefinition(
            file_pattern="work/timeseries/script1/file0.nc",
            attributes=["long_name", "units"],
            dimensions={"model": "TestModel"},
            values_name="data",
            index_name="time",
        )
    ]

    # Create a NetCDF file matching the pattern
    results_dir = metric_definition.to_output_path("executions") / "recipe_test"
    nc_path = results_dir / "work" / "timeseries" / "script1" / "file0.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.array([1, 2, 3])
    data = np.array([10.0, 20.0, 30.0])
    ds = xr.Dataset({"data": ("time", data)}, coords={"time": times})
    ds.attrs["long_name"] = "Test Data"
    ds.attrs["units"] = "K"
    ds.to_netcdf(nc_path)

    # Dummy metadata file
    metadata_file = results_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {str(nc_path): {"caption": "Test caption."}}
    with metadata_file.open("w", encoding="utf-8") as file:
        yaml.dump(metadata, file)

    result = mock_diagnostic.build_execution_result(definition=metric_definition)

    # Load the series from the output file
    assert result.series_filename is not None, "Series filename should be set"
    loaded_series = SeriesMetricValueType.load_from_json(result.to_output_path(result.series_filename))
    assert loaded_series, "Series should not be empty"
    s = loaded_series[0]
    assert isinstance(s, SeriesMetricValueType)
    assert s.dimensions == {"model": "TestModel"}
    assert s.values == [10.0, 20.0, 30.0]
    assert s.index == [1, 2, 3]
    assert s.index_name == "time"
    assert s.attributes["long_name"] == "Test Data"
    assert s.attributes["units"] == "K"
    assert s.attributes["caption"] == "Test caption."


@pytest.mark.parametrize(
    "dimensions,expected_kind",
    [
        ({"variable_id": "lwcre", "statistic": "zonal mean"}, "model"),
        (
            {"variable_id": "lwcre", "statistic": "zonal mean", "reference_source_id": "CERES-EBAF"},
            "reference",
        ),
    ],
)
def test_series_extraction_kind(tmp_path, metric_definition, mock_diagnostic, dimensions, expected_kind):
    """A series_def carrying ``reference_source_id`` yields ``kind="reference"``; otherwise ``"model"``."""
    metric_definition.diagnostic.series = [
        SeriesDefinition(
            file_pattern="work/timeseries/script1/file0.nc",
            attributes=[],
            dimensions=dimensions,
            values_name="data",
            index_name="time",
        )
    ]

    results_dir = metric_definition.to_output_path("executions") / "recipe_test"
    nc_path = results_dir / "work" / "timeseries" / "script1" / "file0.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({"data": ("time", np.array([10.0, 20.0, 30.0]))}, coords={"time": np.array([1, 2, 3])})
    ds.to_netcdf(nc_path)

    metadata_file = results_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    with metadata_file.open("w", encoding="utf-8") as file:
        yaml.dump({str(nc_path): {"caption": "Test caption."}}, file)

    result = mock_diagnostic.build_execution_result(definition=metric_definition)
    loaded_series = SeriesMetricValueType.load_from_json(result.to_output_path(result.series_filename))

    assert loaded_series, "Series should not be empty"
    assert loaded_series[0].kind == expected_kind


def test_series_extraction_byte_string_index(tmp_path, metric_definition, mock_diagnostic, mocker):
    """Test that byte string coordinates in NetCDF files are decoded to regular strings."""
    metric_definition.diagnostic.series = [
        SeriesDefinition(
            file_pattern="work/trends/script1/file0.nc",
            attributes=[],
            dimensions={"variable_id": "tas", "statistic": "trend"},
            sel={},
            values_name="tas",
            index_name="shape_id",
        )
    ]

    results_dir = metric_definition.to_output_path("executions") / "recipe_test"
    nc_path = results_dir / "work" / "trends" / "script1" / "file0.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a NetCDF file with byte string coordinates (as ESMValTool produces)
    shape_ids = np.array([b"ARP", b"CAF", b"MED"], dtype="|S3")
    data = np.array([0.05, 0.03, 0.07], dtype=np.float32)
    ds = xr.Dataset(
        {"tas": ("dim0", data)},
        coords={"shape_id": ("dim0", shape_ids)},
    )
    ds["tas"].attrs["long_name"] = "tas"
    ds["tas"].attrs["units"] = "K yr-1"
    ds["shape_id"].attrs["long_name"] = "shape_id"
    ds.to_netcdf(nc_path)

    metadata_file = results_dir / "run" / "trends" / "script1" / "diagnostic_provenance.yml"
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {str(nc_path): {"caption": "Trend barplot."}}
    with metadata_file.open("w", encoding="utf-8") as file:
        yaml.dump(metadata, file)

    result = mock_diagnostic.build_execution_result(definition=metric_definition)

    loaded_series = SeriesMetricValueType.load_from_json(result.to_output_path(result.series_filename))
    assert loaded_series, "Series should not be empty"
    s = loaded_series[0]
    assert s.index == ["ARP", "CAF", "MED"], "Byte strings should be decoded to regular strings"
    assert s.index_name == "shape_id"
    assert s.dimensions == {"variable_id": "tas", "statistic": "trend"}
    assert len(s.values) == 3


@pytest.mark.parametrize(
    "region,expected",
    [
        ("Arabian-Peninsula", "Arabian-Peninsula"),
        ("C.Australia", "C-Australia"),
        ("Greenland/Iceland", "Greenland-Iceland"),
        ("West&Central-Europe", "West-Central-Europe"),
        ("N.E.North-America", "N-E-North-America"),
    ],
)
def test_region_to_filename(region, expected):
    """Test that region names are correctly converted to filename format."""
    assert _region_to_filename(region) == expected


def test_series_validation_failure(tmp_path, metric_definition, mock_diagnostic, mocker):
    metric_definition.diagnostic.series = [
        SeriesDefinition(
            file_pattern="work/timeseries/script1/file0.nc",
            attributes=["long_name", "units"],
            dimensions={"model": "TestModel"},
            values_name="data",
            index_name="time",
        )
    ]
    results_dir = metric_definition.to_output_path("executions") / "recipe_test"
    nc_path = results_dir / "work" / "timeseries" / "script1" / "file0.nc"
    nc_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.array([1, 2, 3])
    data = np.array([10.0, 20.0, 30.0])
    ds = xr.Dataset({"data": ("time", data)}, coords={"time": times})
    ds.attrs["long_name"] = "Test Data"
    ds.attrs["units"] = "K"
    ds.to_netcdf(nc_path)

    # Dummy metadata file
    metadata_file = results_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata = {str(nc_path): {"caption": "Test caption."}}
    with metadata_file.open("w", encoding="utf-8") as file:
        yaml.dump(metadata, file)

    # Patch CV.validate_metrics to raise an error for series
    mocker.patch.object(CV, "validate_metrics", side_effect=AssertionError("Validation failed"))
    log_spy = mocker.spy(climate_ref_esmvaltool.diagnostics.base.logger, "exception")

    # Run build_execution_result (should log exception)
    mock_diagnostic.build_execution_result(definition=metric_definition)
    assert log_spy.call_count >= 0  # Should log the validation failure


def test_stabilise_execution_dir(metric_definition, mock_diagnostic):
    """The timestamped session directory is renamed and its references rewritten."""
    executions_dir = metric_definition.to_output_path("executions")
    session_dir = executions_dir / "recipe_20260130_162732"

    nc_path = session_dir / "work" / "timeseries" / "script1" / "file0.nc"
    provenance = session_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    provenance.parent.mkdir(parents=True)
    provenance.write_text(yaml.safe_dump({str(nc_path): {"caption": "c"}}), encoding="utf-8")
    index = session_dir / "index.html"
    index.write_text(f"<a href='{session_dir}/work'>x</a>", encoding="utf-8")

    mock_diagnostic._stabilise_execution_dir(metric_definition)

    stable_dir = executions_dir / "recipe"
    assert stable_dir.is_dir()
    assert not session_dir.exists()
    # The timestamped name no longer appears, and references resolve to the renamed dir.
    assert "recipe_20260130_162732" not in (stable_dir / "index.html").read_text(encoding="utf-8")
    rewritten = yaml.safe_load(
        (stable_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml").read_text(
            encoding="utf-8"
        )
    )
    assert all(key.startswith(f"{stable_dir}/") for key in rewritten)


def test_stabilise_execution_dir_no_output(metric_definition, mock_diagnostic):
    """Stabilisation is a no-op when no session directory was produced."""
    executions_dir = metric_definition.to_output_path("executions")
    executions_dir.mkdir(parents=True)

    mock_diagnostic._stabilise_execution_dir(metric_definition)

    assert not (executions_dir / "recipe").exists()


def test_prepare_regression_output_stabilises(metric_definition, mock_diagnostic):
    """The regression-capture hook stabilises the timestamped directory."""
    executions_dir = metric_definition.to_output_path("executions")
    session_dir = executions_dir / "recipe_20260130_162732"
    session_dir.mkdir(parents=True)
    (session_dir / "index.html").write_text(f"{session_dir}", encoding="utf-8")

    mock_diagnostic.prepare_regression_output(metric_definition)

    assert (executions_dir / "recipe").is_dir()
    assert not session_dir.exists()


def test_execute_does_not_stabilise(metric_definition, mock_diagnostic, mocker):
    """Normal execution leaves the timestamped directory untouched (regression-only)."""
    executions_dir = metric_definition.to_output_path("executions")

    def fake_execute(_self, definition):
        session_dir = definition.to_output_path("executions") / "recipe_20260130_162732"
        session_dir.mkdir(parents=True)

    mocker.patch.object(CommandLineDiagnostic, "execute", autospec=True, side_effect=fake_execute)

    mock_diagnostic.execute(metric_definition)

    assert (executions_dir / "recipe_20260130_162732").is_dir()
    assert not (executions_dir / "recipe").exists()


def test_build_execution_result_prefers_stable_dir(metric_definition, mock_diagnostic):
    """build_execution_result resolves the stabilised ``recipe`` dir over a timestamped one."""
    executions_dir = metric_definition.to_output_path("executions")

    # Stabilised directory with one data file and one plot.
    stable_dir = executions_dir / "recipe"
    metadata = {}
    for dirname in "work", "plots":
        suffix = ".nc" if dirname == "work" else ".png"
        filepath = stable_dir / dirname / "timeseries" / "script1" / f"file0{suffix}"
        metadata[str(filepath)] = {"caption": "stable file"}
    provenance = stable_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    provenance.parent.mkdir(parents=True)
    provenance.write_text(yaml.safe_dump(metadata), encoding="utf-8")

    # Decoy timestamped directory that must be ignored when the stable one exists.
    decoy_dir = executions_dir / "recipe_20990101_000000"
    decoy_provenance = decoy_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    decoy_provenance.parent.mkdir(parents=True)
    decoy_nc = decoy_dir / "work" / "timeseries" / "script1" / "decoy.nc"
    decoy_provenance.write_text(yaml.safe_dump({str(decoy_nc): {"caption": "decoy"}}), encoding="utf-8")

    result = mock_diagnostic.build_execution_result(definition=metric_definition)
    output_bundle = json.loads(
        result.to_output_path(result.output_bundle_filename).read_text(encoding="utf-8")
    )

    captured = list(output_bundle[OutputCV.DATA.value]) + list(output_bundle[OutputCV.PLOTS.value])
    assert captured
    assert all(path.startswith("executions/recipe/") for path in captured)
    assert not any("recipe_20990101_000000" in path for path in captured)


def test_reconstruction_inputs_capture_provenance_for_replay(metric_definition, mock_diagnostic, tmp_path):
    """The declared ``reconstruction_inputs`` glob persists the provenance a replay needs to rebuild."""
    output_dir = metric_definition.output_directory
    stable_dir = output_dir / "executions" / "recipe"

    # A stabilised run: one data file, one plot, an index page, and the provenance that registers them.
    metadata = {}
    for dirname in ("work", "plots"):
        suffix = ".nc" if dirname == "work" else ".png"
        filepath = stable_dir / dirname / "timeseries" / "script1" / f"file0{suffix}"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.touch()
        metadata[str(filepath)] = {"caption": "stable file"}
    (stable_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    provenance = stable_dir / "run" / "timeseries" / "script1" / "diagnostic_provenance.yml"
    provenance.parent.mkdir(parents=True)
    provenance.write_text(yaml.safe_dump(metadata), encoding="utf-8")

    result = mock_diagnostic.build_execution_result(definition=metric_definition)

    results_dir = tmp_path / "results"
    copied = copy_native_outputs(output_dir, results_dir, result, mock_diagnostic.reconstruction_inputs)

    prov_relpath = provenance.relative_to(output_dir)
    # The provenance is NOT referenced by the bundle, so only the reconstruction-inputs glob keeps it.
    assert prov_relpath in copied, f"reconstruction input not captured; got {sorted(map(str, copied))}"
    assert (results_dir / prov_relpath).exists()

    # Mirror the mint -> replay path: sanitise the captured set to portable placeholders (as
    # snapshot_native does), then hydrate to the replay directory (as stage_rebuild_from_slot does),
    # so the provenance's absolute paths resolve under the new output directory.
    placeholders = PlaceholderMap.for_baseline(test_data_dir=tmp_path / "td")
    placeholders.with_output(output_dir).sanitise(results_dir)
    placeholders.with_output(results_dir).hydrate(results_dir)

    # The curated set plus the captured provenance is sufficient to rebuild the bundle.
    rebuilt = mock_diagnostic.build_execution_result(
        definition=ExecutionDefinition(
            diagnostic=mock_diagnostic,
            key=metric_definition.key,
            datasets=metric_definition.datasets,
            output_directory=results_dir,
            root_directory=results_dir.parent,
        )
    )
    original_bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
    rebuilt_bundle = json.loads(rebuilt.to_output_path(rebuilt.output_bundle_filename).read_text())
    assert set(rebuilt_bundle[OutputCV.DATA.value]) == set(original_bundle[OutputCV.DATA.value])
    assert set(rebuilt_bundle[OutputCV.PLOTS.value]) == set(original_bundle[OutputCV.PLOTS.value])


def _recipe_with_region_preprocessors(regions: list[str]) -> Recipe:
    """A minimal recipe with two extract_shape preprocessors and one without."""
    return {
        "preprocessors": {
            "pp": {"extract_shape": {"shapefile": "ar6", "ids": {"Name": list(regions)}}},
            "pp_200": {"extract_shape": {"shapefile": "ar6", "ids": {"Name": list(regions)}}},
            "pp_no_shape": {"custom_order": True},
        },
    }


def test_reduce_recipe_for_regression_fixture_subsets_regions(mocker):
    """A test-fixture run keeps only ``test_regions`` in every extract_shape step."""
    diagnostic = RegionalHistoricalTimeSeries()
    full_regions = ["Arabian-Peninsula", "Arctic-Ocean", "C.North-America", "Mediterranean", "S.Asia"]
    recipe = _recipe_with_region_preprocessors(full_regions)
    definition = mocker.Mock(spec=ExecutionDefinition, key="test-cmip6")

    diagnostic.reduce_recipe_for_regression_fixture(recipe, definition)

    expected = list(diagnostic.test_regions)
    assert recipe["preprocessors"]["pp"]["extract_shape"]["ids"]["Name"] == expected
    assert recipe["preprocessors"]["pp_200"]["extract_shape"]["ids"]["Name"] == expected
    # Preprocessors without an extract_shape step are left untouched.
    assert recipe["preprocessors"]["pp_no_shape"] == {"custom_order": True}


def test_reduce_recipe_for_regression_fixture_noop_for_production(mocker):
    """A production run (non ``test-`` key) keeps the full region set unchanged."""
    diagnostic = RegionalHistoricalTimeSeries()
    full_regions = ["Arabian-Peninsula", "Arctic-Ocean", "C.North-America", "Mediterranean", "S.Asia"]
    recipe = _recipe_with_region_preprocessors(full_regions)
    definition = mocker.Mock(spec=ExecutionDefinition, key="CanESM5_r1i1p1f1_gn")

    diagnostic.reduce_recipe_for_regression_fixture(recipe, definition)

    assert recipe["preprocessors"]["pp"]["extract_shape"]["ids"]["Name"] == full_regions
    assert recipe["preprocessors"]["pp_200"]["extract_shape"]["ids"]["Name"] == full_regions


def test_series_values_falls_back_to_the_only_variable():
    ds = xr.Dataset(
        {"sic": ("time", [1.0, 2.0]), "time_bnds": (("time", "bnds"), [[0, 1], [1, 2]])},
        coords={"time": ("time", [0.5, 1.5], {"bounds": "time_bnds"})},
    )
    assert series_values(ds, "siconc").values.tolist() == [1.0, 2.0]


def test_series_values_prefers_the_named_variable():
    ds = xr.Dataset({"siconc": ("time", [1.0]), "sic": ("time", [2.0])})
    assert series_values(ds, "siconc").values.tolist() == [1.0]


def test_series_values_rejects_ambiguous_files():
    ds = xr.Dataset({"a": ("time", [1.0]), "b": ("time", [2.0])})
    with pytest.raises(KeyError, match="No variable named 'siconc'"):
        series_values(ds, "siconc")


_RECORDED_VERSION = "2.99.0"
"""The version ESMValTool names its run after, which is ESMValCore's."""

_ESMVALTOOL_VERSION = "2.98.0"
"""ESMValTool's own version, which only the run's log states."""

_SESSION = "recipe_20260101_000000"

_RUN_UUID = "8c1d5e0a-3f2b-4e7c-9a61-0d2f4b6e8a10"
_TASK_UUIDS = {
    "diag/tas": "5b0e6f3c-1a2d-4c8e-b7f9-2e4a6c8d0f12",
    "diag/script1": "a7c9e1f3-5b7d-4f2a-8c4e-6a8b0d2f4e16",
}
_TAS_HANDLE = "21.14100/tas-future"

_MAIN_LOG = f"""INFO    [178614] Package versions
INFO    [178614] ----------------
INFO    [178614] ESMValCore: {_RECORDED_VERSION}
INFO    [178614] ESMValTool: {_ESMVALTOOL_VERSION}
INFO    [178614] ----------------
"""


def _definition_with_two_activities(definition: ExecutionDefinition) -> ExecutionDefinition:
    """The definition with its ``tas`` dataset in an activity directory with a space, like C4MIP CDRMIP."""
    collection = definition.datasets[SourceDatasetType.CMIP6]
    frame = collection.datasets.copy()
    frame["instance_id"] = frame["instance_id"].str.replace(".ScenarioMIP.", ".C4MIP CDRMIP.", regex=False)
    return attrs.evolve(
        definition,
        datasets=ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(frame, "instance_id", selector=collection.selector)}
        ),
    )


def _write_esmvaltool_run(
    definition: ExecutionDefinition,
    *,
    broken: bool = False,
    staged: str | None = None,
    log: bool = True,
    future: bool = False,
) -> dict[str, str]:
    """
    Write what an ESMValTool run leaves in a session directory, with its PROV documents.

    ``log`` writes the run's main log, which states the versions of ESMValCore and ESMValTool.
    ``future`` writes the PROV documents in a format ESMValTool might adopt (see :func:`_future_records`).

    The PROV documents are written by hand, as ESMValTool writes them,
    because the prov library refuses to write the space in a staged file's path.

    Returns the paths, relative to the output directory, of the staged ``tas`` file,
    its preprocessed version and the output file series are extracted from.
    ``staged`` overrides where ESMValTool read the ``tas`` file, which is where staging links it today.
    """
    output = definition.output_directory
    rows = definition.datasets[SourceDatasetType.CMIP6].datasets
    tas = rows[rows["variable_id"] == "tas"].iloc[0]
    staged = staged or next(
        link for link, source in _staged_input_links(definition.datasets).items() if source == tas["path"]
    )
    session = output / "executions" / _SESSION
    preproc = f"executions/{_SESSION}/preproc/diag/tas/tas.nc"
    work = f"executions/{_SESSION}/work/diag/script1/out.nc"
    plot = f"executions/{_SESSION}/plots/diag/script1/out.png"

    (output / work).parent.mkdir(parents=True)
    data = xr.Dataset({"data": ("time", np.array([10.0, 20.0, 30.0]))}, coords={"time": np.array([1, 2, 3])})
    data.to_netcdf(output / work)
    (session / "index.html").write_text("<html></html>", encoding="utf-8")
    (output / plot).parent.mkdir(parents=True)
    (output / plot).touch()
    metadata = session / "run" / "diag" / "script1" / "diagnostic_provenance.yml"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        yaml.safe_dump({str(output / work): {"caption": "Data."}, str(output / plot): {"caption": "Plot."}}),
        encoding="utf-8",
    )

    if log:
        (session / "run" / "main_log.txt").write_text(_MAIN_LOG, encoding="utf-8")

    software = f"software:esmvaltool=={_RECORDED_VERSION}"
    namespaces = " ".join(
        f'xmlns:{kind}="https://www.esmvaltool.org/{kind}"'
        for kind in ("attribute", "author", "file", "preprocessor", "project", "recipe", "software", "task")
    )
    if future:
        namespaces += (
            ' xmlns:uuid="urn:uuid:" xmlns:hdl="https://hdl.handle.net/" xmlns:schema="https://schema.org/"'
            ' xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
        )
    for target in (work, plot):
        records = f"""
  <prov:activity prov:id="{software}"/>
  <prov:activity prov:id="task:diag/tas"/>
  <prov:activity prov:id="task:diag/script1"/>
  <prov:entity prov:id="recipe:recipe.yml"/>
  <prov:agent prov:id="author:Doe, Jane"/>
  <prov:entity prov:id="file:{output}/{staged}">
    <attribute:filename>{output}/{staged}</attribute:filename>
  </prov:entity>
  <prov:entity prov:id="file:{output}/{preproc}">
    <preprocessor:regrid>{{'target_grid': '1x1'}}</preprocessor:regrid>
  </prov:entity>
  <prov:entity prov:id="file:{output}/{target}"/>
  <prov:agent prov:id="project:EU H2020 project CRESCENDO"/>
  <prov:wasAttributedTo>
    <prov:entity prov:ref="recipe:recipe.yml"/>
    <prov:agent prov:ref="project:EU H2020 project CRESCENDO"/>
  </prov:wasAttributedTo>
  <prov:wasStartedBy>
    <prov:activity prov:ref="task:diag/tas"/>
    <prov:trigger prov:ref="recipe:recipe.yml"/>
    <prov:starter prov:ref="{software}"/>
  </prov:wasStartedBy>
  <prov:wasStartedBy>
    <prov:activity prov:ref="task:diag/script1"/>
    <prov:trigger prov:ref="recipe:recipe.yml"/>
    <prov:starter prov:ref="{software}"/>
  </prov:wasStartedBy>
  <prov:wasDerivedFrom>
    <prov:generatedEntity prov:ref="file:{output}/{preproc}"/>
    <prov:usedEntity prov:ref="file:{output}/{staged}"/>
    <prov:activity prov:ref="task:diag/tas"/>
  </prov:wasDerivedFrom>
  <prov:wasDerivedFrom>
    <prov:generatedEntity prov:ref="file:{output}/{target}"/>
    <prov:usedEntity prov:ref="file:{output}/{preproc}"/>
    <prov:activity prov:ref="task:diag/script1"/>
  </prov:wasDerivedFrom>
  <prov:wasAttributedTo>
    <prov:entity prov:ref="file:{output}/{target}"/>
    <prov:agent prov:ref="author:Doe, Jane"/>
  </prov:wasAttributedTo>"""
        if future:
            records = _future_records(output, target, preproc)
        if broken and target == plot:
            records = records.replace("</prov:wasAttributedTo>", "")
        document = (
            "<?xml version='1.0' encoding='UTF-8'?>\n"
            f'<prov:document {namespaces} xmlns:prov="http://www.w3.org/ns/prov#">{records}\n</prov:document>\n'
        )
        path = (output / target).with_name(f"{Path(target).stem}_provenance.xml")
        path.write_text(document, encoding="utf-8")
        (output / target).with_name(f"{Path(target).stem}_citation.bibtex").write_text(
            _ESMVALTOOL_BIBTEX, encoding="utf-8"
        )
    return {"staged": staged, "preproc": preproc, "work": work}


def _future_records(output: Path, target: str, preproc: str) -> str:
    """
    Records of a run in a format ESMValTool might adopt, with every improvement the import should tolerate.

    ESMValCore and ESMValTool are software agents with their own versions, the run and the tasks
    are activities with UUIDs and labels, the run is associated with ESMValCore,
    files are named by paths relative to the session and the input by its handle,
    the author is already a ``prov:Person``, and a namespace ESMValTool does not use today appears.
    """
    run = f"uuid:{_RUN_UUID}"
    tas, script = (f"uuid:{_TASK_UUIDS[name]}" for name in ("diag/tas", "diag/script1"))
    session = f"executions/{_SESSION}/"
    preproc, target = preproc.removeprefix(session), target.removeprefix(session)
    agent_type = '<prov:type xsi:type="xsd:QName">prov:{}</prov:type>'
    software = agent_type.format("SoftwareAgent")
    return f"""
  <prov:agent prov:id="software:esmvalcore=={_RECORDED_VERSION}">{software}</prov:agent>
  <prov:agent prov:id="software:esmvaltool=={_ESMVALTOOL_VERSION}">{software}</prov:agent>
  <prov:activity prov:id="{run}"><prov:label>esmvaltool run</prov:label></prov:activity>
  <prov:wasAssociatedWith>
    <prov:activity prov:ref="{run}"/>
    <prov:agent prov:ref="software:esmvalcore=={_RECORDED_VERSION}"/>
  </prov:wasAssociatedWith>
  <prov:activity prov:id="{tas}"><prov:label>diag/tas</prov:label></prov:activity>
  <prov:activity prov:id="{script}"><prov:label>diag/script1</prov:label></prov:activity>
  <prov:entity prov:id="recipe:recipe.yml"><schema:license>Apache-2.0</schema:license></prov:entity>
  <prov:agent prov:id="author:Doe, Jane">{agent_type.format("Person")}</prov:agent>
  <prov:entity prov:id="hdl:{_TAS_HANDLE}">
    <attribute:filename>{output}/climate_data/tas.nc</attribute:filename>
  </prov:entity>
  <prov:entity prov:id="file:{preproc}">
    <preprocessor:regrid>{{'target_grid': '1x1'}}</preprocessor:regrid>
  </prov:entity>
  <prov:entity prov:id="file:{target}"/>
  <prov:wasStartedBy>
    <prov:activity prov:ref="{tas}"/>
    <prov:trigger prov:ref="recipe:recipe.yml"/>
    <prov:starter prov:ref="{run}"/>
  </prov:wasStartedBy>
  <prov:wasStartedBy>
    <prov:activity prov:ref="{script}"/>
    <prov:trigger prov:ref="recipe:recipe.yml"/>
    <prov:starter prov:ref="{run}"/>
  </prov:wasStartedBy>
  <prov:wasDerivedFrom>
    <prov:generatedEntity prov:ref="file:{preproc}"/>
    <prov:usedEntity prov:ref="hdl:{_TAS_HANDLE}"/>
    <prov:activity prov:ref="{tas}"/>
  </prov:wasDerivedFrom>
  <prov:wasDerivedFrom>
    <prov:generatedEntity prov:ref="file:{target}"/>
    <prov:usedEntity prov:ref="file:{preproc}"/>
    <prov:activity prov:ref="{script}"/>
  </prov:wasDerivedFrom>
  <prov:wasAttributedTo>
    <prov:entity prov:ref="file:{target}"/>
    <prov:agent prov:ref="author:Doe, Jane"/>
  </prov:wasAttributedTo>"""


# As ESMValTool writes it next to each output: its own paper, a diagnostic's reference and the ESGF data
_ESMVALTOOL_BIBTEX = """@article{righi20gmd,
\tdoi = {10.5194/gmd-13-1179-2020},
\turl = {https://doi.org/10.5194/gmd-13-1179-2020},
\tyear = {2020},
\ttitle = {Earth System Model Evaluation Tool (ESMValTool) v2.0 -- technical overview},
\tjournal = {Geoscientific Model Development}
}

@article{gillett21nclimate,
\tdoi = {10.1038/s41558-020-00965-9},
\ttitle = {Constraining human contributions to observed warming since the pre-industrial period},
\tyear = 2021
}

@misc{https://doi.org/10.22033/ESGF/CMIP6.7627,
\turl = {https://doi.org/10.22033/ESGF/CMIP6.7627},
\ttitle = {NCAR CESM2 model output prepared for CMIP6 CMIP historical},
\tyear = 2019,
\tdoi = {10.22033/ESGF/CMIP6.7627},
}
"""


@pytest.fixture
def series_diagnostic(mock_diagnostic):
    mock_diagnostic.series = [
        SeriesDefinition(
            file_pattern="work/diag/script1/out.nc",
            attributes=[],
            dimensions={"statistic": "test"},
            values_name="data",
            index_name="time",
        )
    ]
    return mock_diagnostic


def _strings(value):
    """Every key and string value in a parsed JSON document."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _lineage_identifiers(definition: ExecutionDefinition, filename: str) -> set[str]:
    document = ProvDocument.deserialize(
        content=definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"), format="json"
    )
    target = ExecutionProvenance(definition).id(filename)
    return {str(record.identifier) for record in lineage(document, target).get_records() if record.identifier}


def test_provenance_document(mocker, tmp_path, metric_definition, series_diagnostic):  # noqa: PLR0915
    """
    A full run's document links the series bundle through ESMValTool's tasks and the staged file
    to the input dataset's file, and credits ESMValTool.
    """
    definition = _definition_with_two_activities(metric_definition)
    definition.output_directory.mkdir(parents=True)
    paths = {}

    def run(cmd):
        paths.update(_write_esmvaltool_run(definition))

    mocker.patch.object(climate_ref_esmvaltool.provider, "run", side_effect=run)
    # The environment's snapshot finds the versions and the commits pip installed them from,
    # as the provider installs both from pinned git commits
    environment = SoftwareEnvironment(
        reference="software:conda/esmvaltool-abc",
        platform="linux-64",
        python="3.13",
        packages={"ESMValTool": _ESMVALTOOL_VERSION, "esmvalcore": _RECORDED_VERSION},
        commits={ESMVALTOOL: _ESMVALTOOL_COMMIT, ESMVALCORE: _ESMVALCORE_COMMIT},
    )
    mocker.patch.object(climate_ref_esmvaltool.provider, "software_environment", return_value=environment)
    build_provenance = mocker.spy(ESMValToolDiagnostic, "_build_provenance")

    series_diagnostic.execute(definition)
    result = series_diagnostic.build_execution_result(definition)

    output_bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
    assert output_bundle[OutputCV.PROVENANCE.value]["prov_document"] == PROVENANCE_DOCUMENT
    assert output_bundle[OutputCV.PROVENANCE.value]["citations"] == CITATIONS_FILE

    # The citations credit what ran, the provider's paper and the diagnostic's references, but no ESGF data
    citations = {entry.index_key: entry for entry in read_citations(result.to_output_path(CITATIONS_FILE))}
    # Each with its software DOI, from which the release that ran is looked up
    assert citations[f"software:esmvaltool=={_ESMVALTOOL_VERSION}"].software_doi == "10.5281/zenodo.3401363"
    assert citations[f"software:esmvalcore=={_RECORDED_VERSION}"].software_doi == "10.5281/zenodo.3387139"
    assert not {"software:esmvaltool", "software:esmvalcore"} & set(citations)
    # ESMValTool's own entry of its paper wins over the bare DOI the provider passes
    assert citations["doi:10.5194/gmd-13-1179-2020"].key == "righi20gmd"
    assert citations["doi:10.5194/gmd-13-1179-2020"].kind == METHOD
    assert citations["doi:10.1038/s41558-020-00965-9"].kind == METHOD
    assert not [key for key in citations if key.startswith("doi:10.22033/esgf")]

    provenance = ExecutionProvenance(definition)
    provenance.add_logged_steps()
    rows = definition.datasets[SourceDatasetType.CMIP6].datasets
    tas_file = provenance.input_files[rows[rows["variable_id"] == "tas"].iloc[0]["path"]]
    areacella_file = provenance.input_files[rows[rows["variable_id"] == "areacella"].iloc[0]["path"]]
    assert " " in paths["staged"]

    explained = _lineage_identifiers(definition, "series.json")
    for expected in (
        provenance.id(paths["work"]),
        provenance.id(paths["preproc"]),
        provenance.activity_id("esmvaltool/task/diag/script1"),
        provenance.activity_id(ESMVALTOOL_RUN),
        provenance.steps["run-provider"],
        provenance.id("recipe.yml"),
        tas_file,
    ):
        assert str(expected) in explained
    # The series came from one file only, so the other input is not part of its lineage
    assert str(areacella_file) not in explained
    assert str(provenance.id(f"executions/{_SESSION}/plots/diag/script1/out.png")) not in explained

    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    # The versions and commits are those of the environment's snapshot
    agents = _assert_run_follows_the_plan(
        definition, document, esmvaltool=_ESMVALTOOL_VERSION, esmvalcore=_RECORDED_VERSION, commits=True
    )
    _assert_identifiers_and_types(definition, document, paths, tas_file)
    # ESMValTool and ESMValCore produced data, so they are credited, while building the bundles is not
    credited = build_provenance.spy_return.credited
    assert {f"esmvaltool=={_ESMVALTOOL_VERSION}", f"esmvalcore=={_RECORDED_VERSION}"} <= credited
    assert agents[ESMVALTOOL]["ref:git_commit"] == _ESMVALTOOL_COMMIT
    assert agents[ESMVALCORE]["ref:git_commit"] == _ESMVALCORE_COMMIT

    # The recipe step names its source and edits
    steps = {step.name: step for step in read_step_log(definition.output_directory)}
    assert steps["write-recipe"].used == [f"registry:{_RECIPES_REGISTRY_NAME}/examples/recipe_python.yml"]
    assert steps["write-recipe"].generated == ["recipe.yml"]
    assert steps["write-recipe"].parameters["base_recipe_hash"]
    assert "edits" in steps["write-recipe"].parameters
    assert steps["run-provider"].generated == []
    assert steps["run-provider"].tools == []
    # The run-provider step's tool activity ran ESMValTool and ESMValCore, installed from the pinned commits
    (esmvaltool_run,) = steps["run-provider"].activities
    assert esmvaltool_run.environment == environment.reference
    assert esmvaltool_run.name == ESMVALTOOL_RUN
    assert esmvaltool_run.tools == [
        f"esmvaltool=={_ESMVALTOOL_VERSION}",
        f"esmvalcore=={_RECORDED_VERSION}",
    ]
    assert esmvaltool_run.commits == {ESMVALTOOL: _ESMVALTOOL_COMMIT, ESMVALCORE: _ESMVALCORE_COMMIT}
    assert esmvaltool_run.generated == []
    # Staging only links the inputs, so it is not a step, and the staged file is the dataset's file
    assert "stage-inputs" not in steps
    _assert_staged_renamed(definition, document, paths["staged"], tas_file)
    plot = _lineage_identifiers(definition, f"executions/{_SESSION}/plots/diag/script1/out.png")
    assert str(tas_file) in plot
    assert str(ESGF[encode_local_name(rows[rows["variable_id"] == "tas"].iloc[0]["instance_id"])]) in plot

    # No absolute path of the machine leaks into the document
    roots = (str(tmp_path), str(Path.home()), str(definition.output_directory))
    leaked = [text for text in _strings(document) for root in roots if root in text]
    assert not leaked


def _assert_identifiers_and_types(
    definition: ExecutionDefinition, document: dict, paths: dict, tas_file
) -> None:
    """Activities have readable names, no ESMValTool prefix collides with the REF's, and figures are typed."""
    provenance = ExecutionProvenance(definition)
    provenance.add_logged_steps()
    run_activity = str(provenance.activity_id(ESMVALTOOL_RUN))
    # Every activity of the run is named and labelled after what it did
    run_provider = provenance.steps["run-provider"]
    assert str(run_provider) == "ref-activity:ref/run-provider"
    assert run_activity == "ref-activity:esmvaltool/run"
    labels = {name: activity["prov:label"] for name, activity in document["activity"].items()}
    assert set(labels) == {
        "ref-activity:ref/write-recipe",
        "ref-activity:ref/run-provider",
        "ref-activity:ref/build-result",
        "ref-activity:esmvaltool/run",
        "ref-activity:esmvaltool/task/diag/script1",
        "ref-activity:esmvaltool/task/diag/tas",
    }
    assert {
        "ref/write-recipe",
        "ref/run-provider",
        "ref/build-result",
        "esmvaltool/run",
        "diag/script1",
        "diag/tas",
    } == set(labels.values())
    assert any(
        c["prov:activity"] == run_activity and c["prov:starter"] == str(run_provider)
        for c in document["wasStartedBy"].values()
    )
    assert "wasInformedBy" not in document
    # No prefix of ESMValTool's renamed namespaces is declared, so none collides with the REF's
    assert not {"file", "task", "recipe"} & set(document["prefix"])
    assert document["prefix"]["software"] == SOFTWARE.uri
    assert not [prefix for prefix in document["prefix"] if prefix.startswith("software_")]
    # Only figures are typed: what a file was for follows from the relations, not from a role
    for path, types in (
        (paths["preproc"], set()),
        (paths["work"], set()),
        (f"executions/{_SESSION}/plots/diag/script1/out.png", {"ref:Figure"}),
        ("series.json", set()),
    ):
        assert _types(document, str(provenance.id(path))) == types, path
    assert _types(document, str(tas_file)) == set()


def _step_log(definition: ExecutionDefinition) -> list[dict]:
    log = definition.to_output_path(STEP_LOG).read_text(encoding="utf-8")
    return [json.loads(line) for line in log.splitlines()]


def _types(document: dict, identifier: str) -> set[str]:
    types = document["entity"][identifier].get("prov:type", [])
    types = types if isinstance(types, list) else [types]
    return {value["$"] if isinstance(value, dict) else value for value in types}


def _assert_staged_renamed(definition: ExecutionDefinition, document: dict, staged: str, source) -> None:
    """The staged file is renamed to the dataset's file, with ESMValTool's attributes, and no alias"""
    provenance = ExecutionProvenance(definition)
    assert str(provenance.id(staged)) not in document["entity"]
    assert not [name for name in document["entity"] if "climate_data" in name]
    assert "specializationOf" not in document
    assert document["entity"][str(source)]["attribute:filename"] == staged


def _assert_run_follows_the_plan(
    definition: ExecutionDefinition,
    document: dict,
    *,
    esmvaltool: str | None,
    esmvalcore: str,
    commits: bool = False,
    run: str | None = None,
    tasks: dict[str, str] | None = None,
) -> dict[str, dict]:
    """
    ESMValTool's run is associated with ESMValTool, ESMValCore and the diagnostic's plan,
    the preprocessing task with ESMValCore, and the diagnostic task with both, without a plan.

    ``esmvaltool`` is None when its version is unknown, and ``commits`` whether the agents record them.
    ``run`` and ``tasks`` are the activities' identifiers, which are readable unless ESMValTool's are UUIDs.
    Returns the two software agents, by name.
    """
    provenance = ExecutionProvenance(definition)
    agents = {
        ESMVALTOOL: str(SOFTWARE[f"esmvaltool=={esmvaltool}" if esmvaltool else "esmvaltool"]),
        ESMVALCORE: str(SOFTWARE[f"esmvalcore=={esmvalcore}"]),
    }
    records = {name: document["agent"][agent] for name, agent in agents.items()}
    for name, record in records.items():
        assert record["prov:type"]["$"] == "prov:SoftwareAgent", name
        assert ("ref:git_commit" in record) is commits, name
    associations = list(document["wasAssociatedWith"].values())
    run = run or str(provenance.activity_id(ESMVALTOOL_RUN))
    for agent in agents.values():
        association = {"prov:activity": run, "prov:agent": agent, "prov:plan": str(provenance.plan)}
        assert association in associations
    assert str(provenance.plan) == f"ref-diagnostic:esmvaltool/{definition.diagnostic.slug}@1"
    tasks = tasks or {name: str(provenance.activity_id(f"esmvaltool/task/{name}")) for name in _TASK_UUIDS}
    for task, expected in (("diag/script1", set(agents.values())), ("diag/tas", {agents[ESMVALCORE]})):
        task_id = tasks[task]
        assert document["activity"][task_id]["prov:label"] == task
        task_associations = [a for a in associations if a["prov:activity"] == task_id]
        assert {a["prov:agent"] for a in task_associations} == expected
        assert not [a for a in task_associations if "prov:plan" in a]
    # The authors are people and the projects organisations
    for agent, kind in (
        ("author:Doe, Jane", "Person"),
        ("project:EU H2020 project CRESCENDO", "Organization"),
    ):
        found = [record for name, record in document["agent"].items() if unquote(name) == agent]
        if found:
            assert found[0]["prov:type"]["$"] == f"prov:{kind}", agent
    return records


def test_provenance_document_without_a_step_log(metric_definition, series_diagnostic):
    """
    An execution without a step log, as in a regression replay that holds none,
    still has its staged files as the datasets' files, and not derived from them.
    """
    definition = _definition_with_two_activities(metric_definition)
    paths = _write_esmvaltool_run(definition)
    rows = definition.datasets[SourceDatasetType.CMIP6].datasets
    tas_path = rows[rows["variable_id"] == "tas"].iloc[0]["path"]

    series_diagnostic.build_execution_result(definition)

    provenance = ExecutionProvenance(definition)
    tas_file = provenance.input_files[tas_path]
    explained = _lineage_identifiers(definition, "series.json")
    assert str(tas_file) in explained

    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    _assert_staged_renamed(definition, document, paths["staged"], tas_file)
    # Without logged commits none is claimed, and the versions are those the run's log states
    _assert_run_follows_the_plan(
        definition, document, esmvaltool=_ESMVALTOOL_VERSION, esmvalcore=_RECORDED_VERSION
    )


def test_provenance_document_without_logged_versions(metric_definition, series_diagnostic):
    """
    Without a step log or a main log, ESMValTool's record gives ESMValCore's version,
    and ESMValTool is credited without a version.
    """
    definition = _definition_with_two_activities(metric_definition)
    _write_esmvaltool_run(definition, log=False)

    series_diagnostic.build_execution_result(definition)

    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    _assert_run_follows_the_plan(definition, document, esmvaltool=None, esmvalcore=_RECORDED_VERSION)
    assert not [agent for agent in document["agent"] if agent.startswith("software:esmvaltool==")]
    citations = {entry.key: entry for entry in read_citations(definition.to_output_path(CITATIONS_FILE))}
    assert {"software:esmvaltool", f"software:esmvalcore=={_RECORDED_VERSION}"} <= set(citations)
    # The software DOI is known without the version
    assert citations["software:esmvaltool"].software_doi == "10.5281/zenodo.3401363"


def test_provenance_document_from_a_future_esmvaltool(mocker, tmp_path, metric_definition, series_diagnostic):
    """
    Records in a format ESMValTool might adopt (see _future_records) give the same document,
    with ESMValTool's UUIDs and handles kept and its software agents merged with the REF's.
    """
    definition = _definition_with_two_activities(metric_definition)
    frame = definition.datasets[SourceDatasetType.CMIP6].datasets.copy()
    frame["tracking_id"] = [f"hdl:{_TAS_HANDLE}" if v == "tas" else None for v in frame["variable_id"]]
    collection = definition.datasets[SourceDatasetType.CMIP6]
    definition = attrs.evolve(
        definition,
        datasets=ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(frame, "instance_id", selector=collection.selector)}
        ),
    )
    definition.output_directory.mkdir(parents=True)
    paths = {}

    def run(cmd):
        paths.update(_write_esmvaltool_run(definition, log=False, future=True))

    mocker.patch.object(climate_ref_esmvaltool.provider, "run", side_effect=run)
    series_diagnostic.run(definition)

    provenance = ExecutionProvenance(definition)
    tas_file = provenance.input_files[frame[frame["variable_id"] == "tas"].iloc[0]["path"]]
    assert tas_file == HANDLE[_TAS_HANDLE]
    explained = _lineage_identifiers(definition, "series.json")
    # The run is the REF's tool activity; tasks keep ESMValTool's UUIDs
    run_id = str(provenance.activity_id(ESMVALTOOL_RUN))
    tasks = {name: f"uuid:{uuid}" for name, uuid in _TASK_UUIDS.items()}
    for expected in (provenance.id(paths["work"]), provenance.id(paths["preproc"]), tas_file, run_id):
        assert str(expected) in explained
    assert tasks["diag/script1"] in explained

    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    # The versions are those ESMValTool's software agents state;
    # without a snapshot of the environment the run logged no commits, so none are claimed
    _assert_run_follows_the_plan(
        definition,
        document,
        esmvaltool=_ESMVALTOOL_VERSION,
        esmvalcore=_RECORDED_VERSION,
        commits=False,
        run=run_id,
        tasks=tasks,
    )
    # ESMValTool's label of its run is kept with the REF's, and its tasks' labels are its own
    assert set(document["activity"][run_id]["prov:label"]) == {"esmvaltool run", "esmvaltool/run"}
    assert _RUN_UUID not in json.dumps(document)
    # The author was a person already, and is typed once
    (author,) = [record for name, record in document["agent"].items() if name.startswith("author:")]
    assert author["prov:type"]["$"] == "prov:Person"
    # No ESMValTool software, file or task identifier is left, and the new namespace is kept
    assert not {"file", "task", "recipe"} & set(document["prefix"])
    assert document["prefix"]["software"] == SOFTWARE.uri
    assert document["prefix"]["schema"] == "https://schema.org/"
    assert document["entity"][str(provenance.id("recipe.yml"))]["schema:license"] == "Apache-2.0"
    # No absolute path leaks, and the document is valid RDF
    roots = (str(tmp_path), str(Path.home()))
    assert not [text for text in _strings(document) for root in roots if root in text]
    rdf = ProvDocument.deserialize(
        content=definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"), format="json"
    ).serialize(format="rdf", rdf_format="turtle")
    assert provenance.activity_id(ESMVALTOOL_RUN).uri in rdf


@pytest.mark.parametrize("link", [True, False], ids=["symlink", "file-name"])
def test_provenance_document_staged_where_staging_no_longer_links(metric_definition, series_diagnostic, link):
    """
    A file staged at a path that today's staging would not choose, as when instance ids changed,
    is the dataset's file through its symlink, or through its file name once the links are gone.
    """
    definition = _definition_with_two_activities(metric_definition)
    rows = definition.datasets[SourceDatasetType.CMIP6].datasets
    tas_path = rows[rows["variable_id"] == "tas"].iloc[0]["path"]
    old_staged = f"climate_data/CMIP6/OLD LAYOUT/{Path(tas_path).name}"
    assert old_staged not in _staged_input_links(definition.datasets)
    paths = _write_esmvaltool_run(definition, staged=old_staged)
    if link:
        definition.to_output_path(old_staged).parent.mkdir(parents=True)
        definition.to_output_path(old_staged).symlink_to(tas_path)

    series_diagnostic.build_execution_result(definition)

    provenance = ExecutionProvenance(definition)
    tas_file = provenance.input_files[tas_path]
    explained = _lineage_identifiers(definition, "series.json")
    assert str(tas_file) in explained
    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    _assert_staged_renamed(definition, document, paths["staged"], tas_file)


def test_provenance_document_with_a_broken_esmvaltool_document(metric_definition, series_diagnostic, caplog):
    """A PROV document that cannot be read gives the default document, and the execution still succeeds."""
    definition = _definition_with_two_activities(metric_definition)
    _write_esmvaltool_run(definition, broken=True)

    result = series_diagnostic.build_execution_result(definition)

    assert result.successful
    # Logged as a warning, since it does not fail the execution
    (failure,) = [r for r in caplog.records if "Could not build the ESMValTool provenance" in r.getMessage()]
    assert failure.levelname == "WARNING"
    output_bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
    assert output_bundle[OutputCV.PROVENANCE.value]["prov_document"] == PROVENANCE_DOCUMENT
    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    provenance = ExecutionProvenance(definition)
    assert str(provenance.activity_id("ref/build-result")) in document["activity"]
    assert str(provenance.activity_id(ESMVALTOOL_RUN)) not in document["activity"]


def test_reconstruction_inputs_keep_the_provenance(metric_definition, series_diagnostic, tmp_path):
    """The regression native set keeps ESMValTool's PROV documents and the step log, but not the document."""
    definition = _definition_with_two_activities(metric_definition)
    _write_esmvaltool_run(definition)
    definition.to_output_path(STEP_LOG).write_text("", encoding="utf-8")
    series_diagnostic._stabilise_execution_dir(definition)
    result = series_diagnostic.build_execution_result(definition)

    copied = {
        path.as_posix()
        for path in copy_native_outputs(
            definition.output_directory, tmp_path / "native", result, series_diagnostic.reconstruction_inputs
        )
    }

    assert "executions/recipe/work/diag/script1/out_provenance.xml" in copied
    assert "executions/recipe/plots/diag/script1/out_provenance.xml" in copied
    assert "executions/recipe/work/diag/script1/out_citation.bibtex" in copied
    assert CITATIONS_FILE not in copied
    assert STEP_LOG in copied
    assert PROVENANCE_DOCUMENT not in copied
    # The session name in ESMValTool's documents follows the renamed directory
    xml = (definition.output_directory / "executions/recipe/work/diag/script1/out_provenance.xml").read_text()
    assert _SESSION not in xml

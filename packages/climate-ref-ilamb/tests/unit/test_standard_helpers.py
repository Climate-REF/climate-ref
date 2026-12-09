"""
Unit tests for the helpers in the standard module.
"""

from types import SimpleNamespace

import ilamb3
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from climate_ref_ilamb import provider, standard
from climate_ref_ilamb.standard import (
    ILAMBStandard,
    _build_cmec_bundle,
    _build_series,
    _clean_units,
    _CoarsenSpatial,
    _RelationshipTimeTransform,
    _set_ilamb3_options,
)
from ilamb3.dataset import coarsen_dataset, convert
from ilamb3.run import find_related_variables, setup_transforms
from ilamb3.transform.amoc import msftmz_to_rapid

from climate_ref.solver import solve_executions
from climate_ref_core.constraints import SelectPreferredFacet
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType


class TestRelationshipTimeTransform:
    def _dataset(self, values: list[float]) -> xr.Dataset:
        time = pd.date_range("2000-01-01", periods=len(values), freq="MS")
        return xr.Dataset({"pr": ("time", values)}, coords={"time": time})

    def test_trims_to_valid_time_range(self):
        transform = _RelationshipTimeTransform("pr")
        ds = self._dataset([1.0, 2.0, 3.0, np.nan, np.nan])

        result = transform(ds)

        assert result.sizes["time"] == 3
        assert result["pr"].notnull().all()

    def test_no_time_coordinate_returns_unchanged(self):
        transform = _RelationshipTimeTransform("pr")
        ds = xr.Dataset({"pr": ("x", [1.0, 2.0])})

        result = transform(ds)

        assert result.identical(ds)

    def test_missing_variable_returns_unchanged(self):
        transform = _RelationshipTimeTransform("tas")
        ds = self._dataset([1.0, 2.0, 3.0])

        result = transform(ds)

        assert result.identical(ds)

    def test_all_missing_returns_unchanged(self):
        transform = _RelationshipTimeTransform("pr")
        ds = self._dataset([np.nan, np.nan, np.nan])

        result = transform(ds)

        # Nothing valid to align to, so the dataset is returned as-is
        assert result.sizes["time"] == 3

    def test_required_variables(self):
        assert _RelationshipTimeTransform("pr").required_variables() == ["pr"]


class TestCoarsenSpatial:
    def _dataset(self, spacing: float, extent: float = 2.0) -> xr.Dataset:
        lat = np.arange(0, extent, spacing)
        lon = np.arange(0, extent, spacing)
        data = np.arange(len(lat) * len(lon), dtype=float).reshape(len(lat), len(lon))
        return xr.Dataset(
            {"tas": (("lat", "lon"), data)},
            coords={"lat": lat, "lon": lon},
        )

    def test_required_variables(self):
        assert _CoarsenSpatial("tas").required_variables() == ["tas"]

    def test_missing_variable_returns_unchanged(self):
        transform = _CoarsenSpatial("tas")
        ds = xr.Dataset({"pr": (("lat", "lon"), [[1.0, 2.0], [3.0, 4.0]])})

        result = transform(ds)

        assert result.identical(ds)

    def test_already_coarse_returns_unchanged(self):
        # 1-degree spacing is already coarser than the default 0.5-degree target.
        ds = self._dataset(spacing=1.0, extent=5.0)
        transform = _CoarsenSpatial("tas")

        result = transform(ds)

        assert result.identical(ds)

    def test_fine_field_is_coarsened(self):
        # ~0.1-degree spacing is finer than the 0.5-degree target, so it gets coarsened.
        ds = self._dataset(spacing=0.1, extent=2.0)
        transform = _CoarsenSpatial("tas", resolution=0.5)

        result = transform(ds)

        assert result.sizes["lat"] < ds.sizes["lat"]
        assert result.sizes["lon"] < ds.sizes["lon"]
        original_spacing = float(np.diff(ds["lat"].values).mean())
        coarsened_spacing = float(np.diff(result["lat"].values).mean())
        assert coarsened_spacing > original_spacing

    def test_coarsened_to_target_resolution(self, monkeypatch):
        monkeypatch.setenv("REF_ILAMB_COARSEN_NO_CACHE", "1")
        ds = self._dataset(spacing=0.1, extent=10.0)

        result = _CoarsenSpatial("tas", resolution=0.5)(ds)

        assert float(np.diff(result["lat"].values).mean()) == pytest.approx(0.5)
        assert float(np.diff(result["lon"].values).mean()) == pytest.approx(0.5)

    def test_bounds_span_the_coarse_cells(self, monkeypatch):
        monkeypatch.setenv("REF_ILAMB_COARSEN_NO_CACHE", "1")
        ds = self._dataset(spacing=0.1, extent=10.0)
        for dim in ("lat", "lon"):
            ds[f"{dim}_bnds"] = ((dim, "bnds"), np.stack([ds[dim] - 0.05, ds[dim] + 0.05], axis=1))
            ds[dim].attrs["bounds"] = f"{dim}_bnds"

        result = _CoarsenSpatial("tas", resolution=0.5)(ds)

        for dim in ("lat", "lon"):
            bounds = result[f"{dim}_bnds"].values
            np.testing.assert_allclose(bounds[:, 0], np.arange(0, 10, 0.5) - 0.05)
            np.testing.assert_allclose(bounds[:, 1], np.arange(0.5, 10.5, 0.5) - 0.05)

    def test_time_varying_bounds_span_the_coarse_cells(self, monkeypatch):
        monkeypatch.setenv("REF_ILAMB_COARSEN_NO_CACHE", "1")
        ds = self._timed_dataset(extent=10.0, ntime=14)
        for dim in ("lat", "lon"):
            edges = np.stack([ds[dim] - 0.05, ds[dim] + 0.05], axis=1)
            ds[f"{dim}_bnds"] = (
                ("time", dim, "bnds"),
                np.broadcast_to(edges, (ds.sizes["time"], *edges.shape)),
            )
            ds[dim].attrs["bounds"] = f"{dim}_bnds"

        result = _CoarsenSpatial("tas", resolution=0.5)(ds)

        for dim in ("lat", "lon"):
            assert result[f"{dim}_bnds"].dims == (dim, "bnds")
            np.testing.assert_allclose(result[f"{dim}_bnds"].values[:, 0], np.arange(0, 10, 0.5) - 0.05)

    def _timed_dataset(self, spacing: float = 0.1, extent: float = 2.0, ntime: int = 4) -> xr.Dataset:
        lat = np.arange(0, extent, spacing)
        lon = np.arange(0, extent, spacing)
        time = pd.date_range("2000-01-01", periods=ntime, freq="MS")
        rng = np.random.default_rng(0)
        data = rng.random((ntime, len(lat), len(lon)))
        return xr.Dataset(
            {"tas": (("time", "lat", "lon"), data)},
            coords={"time": time, "lat": lat, "lon": lon},
        )

    def test_streaming_matches_eager_coarsen(self):
        # The chunked (streaming) coarsen must produce the same numbers as coarsening the
        # whole materialised cube in one pass.
        ds = self._timed_dataset()
        # ``coarsen_dataset`` takes the diagonal resolution, so 0.5 degree cells need 0.5 * sqrt(2).
        expected = coarsen_dataset(ds.compute(), "tas", res=0.5 * np.sqrt(2))

        transform = _CoarsenSpatial("tas", resolution=0.5)
        result = transform._coarsen(ds)

        xr.testing.assert_allclose(result["tas"], expected["tas"])

    def test_result_is_cached_and_reused(self, tmp_path, monkeypatch):
        # First call computes and writes the cache; a second call reads it back rather
        # than recomputing. Proven by overwriting the cached file with a sentinel value.
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path))
        monkeypatch.delenv("REF_ILAMB_COARSEN_NO_CACHE", raising=False)
        ds = self._timed_dataset()
        transform = _CoarsenSpatial("tas", resolution=0.5)

        first = transform(ds)
        cache_path = transform._cache_path(ds)
        assert cache_path is not None
        assert cache_path.exists()

        with xr.open_dataset(cache_path) as cached:
            sentinel = cached.load()
        sentinel["tas"] = sentinel["tas"] * 0.0 + 42.0
        sentinel.to_netcdf(cache_path)

        second = transform(ds)
        assert float(second["tas"].mean()) == 42.0
        # The uncached compute is unchanged and still available.
        assert not np.allclose(first["tas"].values, 42.0)

    def test_cached_file_does_not_keep_the_source_tracking_id(self, tmp_path, monkeypatch):
        """The coarsened field is a new file: no tracking id of its source, and a history line saying so."""
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("REF_ILAMB_COARSEN_NO_CACHE", raising=False)
        source = tmp_path / "tas_fine.nc"
        fine = self._timed_dataset()
        fine.attrs = {"tracking_id": "hdl:21.14102/source", "history": "made by the source", "title": "fine"}
        fine.to_netcdf(source)
        transform = _CoarsenSpatial("tas", resolution=0.5)

        with xr.open_dataset(source) as ds:
            computed = transform(ds)
            cache_path = transform._cache_path(ds)
            read = transform(ds)
        assert cache_path is not None
        assert cache_path.exists()
        with xr.open_dataset(cache_path) as cached:
            attributes = dict(cached.attrs)

        assert "tracking_id" not in attributes
        assert attributes["title"] == "fine"
        first, line = attributes["history"].split("\n")
        assert first == "made by the source"
        assert line.endswith(
            ": coarsened by the Climate REF (climate_ref_coarsen_spatial) to 0.5 degrees, "
            "computed from 1 file"
        )
        # Computed or read from the cache, the field ilamb3 gets is described alike
        assert computed.attrs == read.attrs == attributes
        assert transform._CACHE_VERSION == 4

    def test_history_without_source_history(self):
        coarse = xr.Dataset(attrs={"tracking_id": "hdl:21.14100/x"})

        described = _CoarsenSpatial("tas", resolution=1.0)._describe(coarse, "2026-01-01T00:00:00+00:00", 3)

        assert described.attrs == {
            "history": "2026-01-01T00:00:00+00:00: coarsened by the Climate REF "
            "(climate_ref_coarsen_spatial) to 1 degrees, computed from 3 files"
        }
        no_sources = _CoarsenSpatial("tas")._describe(xr.Dataset(), "t", 0)
        assert (
            no_sources.attrs["history"]
            == "t: coarsened by the Climate REF (climate_ref_coarsen_spatial) to 0.5 degrees"
        )

    def test_cache_disabled_by_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path))
        monkeypatch.setenv("REF_ILAMB_COARSEN_NO_CACHE", "1")
        ds = self._timed_dataset()
        transform = _CoarsenSpatial("tas", resolution=0.5)

        transform(ds)

        assert transform._cache_path(ds) is None
        assert not list(tmp_path.rglob("*.nc"))


class TestMsftmzToRapid:
    """
    The RAPID-2023-1a obs4REF reference has no `basin` dimension.
    """

    def _dataset(self, *, with_basin: bool) -> xr.Dataset:
        time = pd.date_range("2000-01-01", periods=4, freq="MS")
        lat = np.array([20.0, 26.5, 30.0])
        depth = np.array([100.0, 1000.0])
        # A distinct value per (lat, depth) so the 26.5N maximum-over-depth is identifiable.
        values = 1.0e10 * (
            1.0
            + np.arange(len(time) * len(depth) * len(lat), dtype=float).reshape(
                len(time), len(depth), len(lat)
            )
        )
        dims = ("time", "depth", "lat")
        coords = {"time": time, "depth": depth, "lat": lat}
        if with_basin:
            # CMIP orders msftmz as (time, basin, depth, lat); basin 0 is the Atlantic.
            values = np.stack([values, values + 5.0e10], axis=1)
            dims = ("time", "basin", "depth", "lat")
            coords["basin"] = np.array([0, 1])
        ds = xr.Dataset({"msftmz": (dims, values)}, coords=coords)
        ds["msftmz"].attrs["units"] = "kg s-1"
        ds["lat"].attrs.update({"units": "degrees_north", "standard_name": "latitude"})
        ds["depth"].attrs.update({"units": "m", "positive": "down"})
        return ds

    def test_reference_without_basin_is_transformed(self):
        transform = ilamb3.transform.ALL_TRANSFORMS["climate_ref_msftmz_to_rapid"]()

        result = transform(self._dataset(with_basin=False))

        assert "amoc" in result
        assert "msftmz" not in result
        assert "basin" not in result["amoc"].dims
        assert result["amoc"].sizes["time"] == 4

    def test_matches_upstream_when_basin_is_present(self):
        """The guard must not alter data that already has a basin dimension."""
        ds = self._dataset(with_basin=True)

        result = ilamb3.transform.ALL_TRANSFORMS["climate_ref_msftmz_to_rapid"]()(ds)
        expected = msftmz_to_rapid()(ds)

        xr.testing.assert_identical(result["amoc"], expected["amoc"])

    def test_expanded_basin_selects_the_same_values(self):
        """Restoring a length-1 basin must be value-preserving, not a different section."""
        ds = self._dataset(with_basin=False)

        amoc = ilamb3.transform.ALL_TRANSFORMS["climate_ref_msftmz_to_rapid"]()(ds)["amoc"]

        # Same section and reduction as the transform, converted with ILAMB's own helper so the
        # assertion pins the selection rather than restating the kg s-1 -> Sv factor.
        expected = convert(ds["msftmz"].sel(lat=26.5, method="nearest").max("depth"), "Sv", "msftmz")
        np.testing.assert_allclose(amoc.values, expected.values)

        off_section = convert(ds["msftmz"].sel(lat=20.0).max("depth"), "Sv", "msftmz")
        assert not np.allclose(amoc.values, off_section.values)

    def test_accepts_cmip7_msftm_name(self):
        ds = self._dataset(with_basin=True).rename(msftmz="msftm")
        transform = ilamb3.transform.ALL_TRANSFORMS["climate_ref_msftmz_to_rapid"]()

        assert transform.required_variables() == ["msftmz", "msftm"]
        result = transform(ds)

        assert "amoc" in result
        assert "msftm" not in result

    def test_ilamb_pipeline_filter_keeps_cmip7_msftm(self):
        """Exercise the same variable filtering used by ``run_single_block``."""
        transforms = setup_transforms({"transforms": ["climate_ref_msftmz_to_rapid"]})
        related_vars = [
            *find_related_variables({}, transforms, []),
            "areacella",
            "sftlf",
            "areacello",
            "sftof",
        ]
        comparison_data = pd.DataFrame({"variable_id": ["msftm", "areacello", "sftof", "unrelated"]})

        filtered = comparison_data[comparison_data["variable_id"].isin(related_vars)]

        assert filtered["variable_id"].tolist() == ["msftm", "areacello", "sftof"]


class TestCleanUnits:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            # A pint object repr (what ILAMB writes for model traces) becomes CF/UDUNITS.
            ("kg / meter ** 2 / second", "kg m-2 s-1"),
            ("gram / day / meter ** 2", "g d-1 m-2"),
            # Already-clean CF units round-trip unchanged.
            ("kg m-2 s-1", "kg m-2 s-1"),
            ("K", "K"),
            # A fractional exponent keeps its float power.
            ("m ** 0.5", "m0.5"),
            # Dimensionless and unparseable strings are preserved as-is.
            ("1", "1"),
            ("", ""),
            ("months since 1980", "months since 1980"),
        ],
    )
    def test_clean_units(self, raw, expected):
        assert _clean_units(raw) == expected

    def test_model_and_reference_units_agree(self):
        # The model trace pint repr and the reference CF units normalise to the same string.
        assert _clean_units("kg / meter ** 2 / second") == _clean_units("kg m-2 s-1")


def _write_trace(path, varname, units, *, calendar="noleap"):
    """Write a 1-d time trace netCDF mimicking an ILAMB output file."""
    time = xr.date_range("2000-01-01", periods=3, freq="YS", calendar=calendar, use_cftime=True)
    da = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims="time",
        coords={"time": time},
        attrs={"units": units, "long_name": "Gross Primary Productivity", "standard_name": "gpp"},
    )
    xr.Dataset({varname: da}).to_netcdf(path)


class TestBuildSeries:
    def test_reference_and_model_series(self, tmp_path):
        _write_trace(tmp_path / "Reference.nc", "gpp_global", "kg m-2 s-1")
        _write_trace(tmp_path / "CanESM5.nc", "gpp_global", "kg / meter ** 2 / second")
        common_dimensions = {
            "source_id": "CanESM5",
            "experiment_id": "historical",
            "reference_source_id": "FLUXNET2015",
        }

        series = _build_series(tmp_path, "FLUXNET2015", common_dimensions)
        by_kind = {s.kind: s for s in series}
        assert set(by_kind) == {"reference", "model"}

        reference = by_kind["reference"]
        model = by_kind["model"]

        # The reference is a standalone observation: reference identity, no model source_id.
        assert reference.kind == "reference"
        assert "source_id" not in reference.dimensions
        assert reference.dimensions["reference_source_id"] == "FLUXNET2015"

        # The model series keeps both identities so it groups with its reference.
        assert model.kind == "model"
        assert model.dimensions["source_id"] == "CanESM5"
        assert model.dimensions["reference_source_id"] == "FLUXNET2015"

        # Units are clean (no pint repr) and identical between model and reference.
        assert model.value_units == "kg m-2 s-1"
        assert reference.value_units == "kg m-2 s-1"
        assert "**" not in model.value_units
        assert "meter" not in model.value_units

        # The metric/region split and presentation metadata are populated.
        assert model.dimensions["metric"] == "gpp"
        assert model.dimensions["region"] == "global"
        assert model.value_long_name == "Gross Primary Productivity"
        assert model.calendar == "noleap"
        # The decoded time axis has no units attribute, so index_units stays unset.
        assert model.index_units is None

    def test_month_index_and_higher_dims_skipped(self, tmp_path):
        # A month index has no calendar and stays numeric; a 2-d field is not a series.
        ds = xr.Dataset(
            {
                "nbp_global": ("month", [1.0, 2.0, 3.0]),
                "map_global": (("month", "region"), [[1.0], [2.0], [3.0]]),
            },
            coords={"month": [1, 2, 3]},
        )
        ds["nbp_global"].attrs["units"] = "kg m-2 s-1"
        ds.to_netcdf(tmp_path / "CanESM5.nc")

        series = _build_series(tmp_path, "GFED", {"source_id": "CanESM5"})

        # Only the 1-d month trace becomes a series; the 2-d field is skipped.
        assert len(series) == 1
        (s,) = series
        assert s.index_name == "month"
        assert s.index == [1, 2, 3]
        assert s.calendar is None
        assert s.index_units is None


class TestBuildCmecBundle:
    def test_json_structure_carries_reference_identity_and_kind(self):
        df = pd.DataFrame(
            {
                "source": ["CanESM5"],
                "analysis": ["Bias"],
                "name": ["bias [kg m-2 s-1]"],
                "value": [0.5],
                "experiment_id": ["historical"],
                "source_id": ["CanESM5"],
                "member_id": ["r1i1p1f1"],
                "grid_label": ["gn"],
                "region": ["None"],
                "type": ["scalar"],
                "units": ["kg m-2 s-1"],
                "reference_source_id": ["FLUXNET2015"],
            }
        )

        bundle = _build_cmec_bundle(df)
        json_structure = bundle["DIMENSIONS"]["json_structure"]

        assert "reference_source_id" in json_structure
        assert "kind" in json_structure
        # ILAMB scalars are model-vs-reference comparisons -> kind "model".
        assert list(bundle["DIMENSIONS"]["kind"]) == ["model"]
        assert list(bundle["DIMENSIONS"]["reference_source_id"]) == ["FLUXNET2015"]


class TestVersionOverride:
    def test_per_diagnostic_version_override(self):
        diagnostic = ILAMBStandard(
            realm="land",
            metric_name="test-ver",
            sources={"tas": "ilamb/test/Site/tas.nc"},
            ilamb_registry="ilamb-test",
            version=3,
        )

        assert diagnostic.version == 3

    def test_default_version_used_when_not_overridden(self):
        diagnostic = ILAMBStandard(
            realm="land",
            metric_name="test-ver-default",
            sources={"tas": "ilamb/test/Site/tas.nc"},
            ilamb_registry="ilamb-test",
        )

        assert diagnostic.version == ILAMBStandard.version


class TestCmip7VariableRequirements:
    def test_derived_analysis_variable_requires_only_its_inputs(self):
        diagnostic = next(
            diagnostic for diagnostic in provider.diagnostics() if diagnostic.slug == "amoc-rapid"
        )

        cmip6_requirement = diagnostic.data_requirements[0][0]
        cmip7_requirement = diagnostic.data_requirements[1][0]

        assert cmip6_requirement.constraints[0].required_facets == ("msftmz",)
        assert cmip7_requirement.constraints[0].required_facets == ("msftm",)


class TestModelVariables:
    """
    ``model_variables`` names the interchangeable model variables, most preferred first.

    CMIP7 folds ``Lmon.mrsos`` and ``Emon.mrsol`` into one ``mrsol`` that only the branding tells apart.
    """

    @pytest.fixture
    def diagnostic(self):
        return next(d for d in provider.diagnostics() if d.slug == "mrsos-wangmao")

    @staticmethod
    def _preference(requirement):
        (preference,) = [c for c in requirement.constraints if isinstance(c, SelectPreferredFacet)]
        return preference

    def test_cmip6_prefers_the_top_10cm_variable(self, diagnostic):
        preference = self._preference(diagnostic.data_requirements[0][0])

        assert preference.dimension == "variable_id"
        assert preference.preference == ("mrsos", "mrsol")

    def test_cmip7_tells_the_variants_apart_by_branding(self, diagnostic):
        requirement = diagnostic.data_requirements[1][0]
        preference = self._preference(requirement)

        assert preference.dimension == "branded_variable"
        assert preference.preference == ("mrsol_tavg-d10cm-hxy-lnd", "mrsol_tavg-sl-hxy-lnd")
        assert requirement.filters[0].facets["branded_variable"] == preference.preference

    def test_ilamb3_renames_the_variable_to_the_analysis_variable(self, diagnostic):
        assert diagnostic.variable_id == "mrsol"
        assert diagnostic.ilamb_kwargs["alternate_vars"] == ["mrsos"]
        assert "model_variables" not in diagnostic.ilamb_kwargs

    def test_without_model_variables_there_is_no_preference(self):
        diagnostic = next(d for d in provider.diagnostics() if d.slug == "gpp-wecann")

        constraints = [c for reqs in diagnostic.data_requirements for c in reqs[0].constraints]

        assert not any(isinstance(c, SelectPreferredFacet) for c in constraints)
        assert "alternate_vars" not in diagnostic.ilamb_kwargs

    def test_alternate_vars_is_rejected(self):
        with pytest.raises(ValueError, match="model_variables"):
            ILAMBStandard(
                realm="land",
                metric_name="test-alternates",
                sources={"tas": "ilamb/test/Site/tas.nc"},
                ilamb_registry="ilamb-test",
                alternate_vars=["ts"],
            )

    def test_duplicate_model_variables_are_rejected(self):
        with pytest.raises(ValueError, match="more than once"):
            ILAMBStandard(
                realm="land",
                metric_name="test-duplicate",
                sources={"mrsol": "ilamb/test/Site/tas.nc"},
                ilamb_registry="ilamb-test",
                model_variables=["mrsos", "mrsos"],
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({}, id="analysis_variable"),
            pytest.param({"model_variables": ["Lmon.mrsos"]}, id="model_variables"),
            pytest.param({"related_vars": ["ta"]}, id="related_vars"),
            pytest.param({"relationships": {"ta": "ilamb/test/Grid/ta.nc"}}, id="relationships"),
        ],
    )
    def test_variable_without_a_cmip7_branded_variable_is_rejected(self, kwargs):
        with pytest.raises(KeyError, match="CMIP7_BRANDED_VARIABLES"):
            ILAMBStandard(
                realm="land",
                metric_name="test-undeclared",
                sources={"hfls": "ilamb/test/Site/tas.nc"},
                ilamb_registry="ilamb-test",
                **kwargs,
            )

    def test_solver_keeps_the_preferred_variant(self, diagnostic):
        rows = [
            {
                "variable_id": variable_id,
                "branded_variable": branded_variable,
                "source_id": "MODEL",
                "experiment_id": "historical",
                "variant_label": "r1i1p1f1",
                "frequency": frequency,
                "grid_label": "g1",
                "region": "glb",
                "realm": "land",
                "version": "v20260101",
                "path": f"{branded_variable}.nc",
            }
            for variable_id, branded_variable, frequency in (
                ("mrsol", "mrsol_tavg-sl-hxy-lnd", "mon"),
                ("mrsol", "mrsol_tavg-d10cm-hxy-lnd", "mon"),
                ("areacella", "areacella_ti-u-hxy-u", "fx"),
                ("sftlf", "sftlf_ti-u-hxy-u", "fx"),
            )
        ]
        data_catalog = {SourceDatasetType.CMIP7: pd.DataFrame(rows)}

        (execution,) = solve_executions(data_catalog, diagnostic, provider=provider)

        assert sorted(execution.datasets[SourceDatasetType.CMIP7].datasets["branded_variable"]) == [
            "areacella_ti-u-hxy-u",
            "mrsol_tavg-d10cm-hxy-lnd",
            "sftlf_ti-u-hxy-u",
        ]


class TestCmip7TestCase:
    def _request(self, slug: str):
        diagnostic = next(diagnostic for diagnostic in provider.diagnostics() if diagnostic.slug == slug)
        return diagnostic.test_data_spec.get_case("cmip7").requests[0]

    def test_uses_published_cmip7_data(self):
        request = self._request("mrsos-wangmao")

        assert type(request).__name__ == "CMIP7Request"
        assert request.facets["source_id"] == "CanESM6-0-MR"
        assert request.facets["variable_id"] == ("areacella", "mrsol", "sftlf")
        # Only the preferred of the two mrsol variants is fetched
        assert request.facets["branding_suffix"] == ["tavg-d10cm-hxy-lnd", "ti-u-hxy-u"]

    def test_is_expected_to_fail_where_no_data_is_published(self):
        diagnostic = next(d for d in provider.diagnostics() if d.slug == "amoc-rapid")
        case = diagnostic.test_data_spec.get_case("cmip7")

        assert type(case.requests[0]).__name__ == "CMIP7Request"
        assert "msftm" in case.xfail

    def test_leaves_out_a_3d_variable_less_preferred_than_its_surface_field(self):
        """so-woa2023-surface prefers sos, so the full 3D so is not downloaded."""
        assert self._request("so-woa2023-surface").facets["variable_id"] == ("areacello", "sftof", "sos")


class TestRealmMaskDecoupling:
    """
    Proves mask-loading is independent of realm, not just "is land".

    ``ilamb-test`` is a land-realm registry that carries no region masks, so a
    land diagnostic built against it must not attempt to load any.
    """

    def test_land_realm_without_region_masks_loads_no_masks(self):
        diagnostic = ILAMBStandard(
            realm="land",
            metric_name="test-land-no-masks",
            sources={"tas": "ilamb/test/Site/tas.nc"},
            ilamb_registry="ilamb-test",
        )

        assert diagnostic.realm == "land"
        assert diagnostic.region_masks is None

        _set_ilamb3_options(None)
        assert ilamb3.conf["regions"] == [None]

    def test_land_realm_with_region_masks_loads_masks(self):
        diagnostic = ILAMBStandard(
            realm="land",
            metric_name="test-land-with-masks",
            sources={"tas": "ilamb/tas/CRU4.02/tas.nc"},
            region_masks="ilamb-regions",
        )

        assert diagnostic.region_masks == "ilamb-regions"

        _set_ilamb3_options(dataset_registry_manager[diagnostic.region_masks])
        assert set(["global", "tropical"]).issubset(ilamb3.conf["regions"])

    def test_ocean_realm_has_empty_ilamb_data(self):
        diagnostic = ILAMBStandard(
            realm="ocean",
            metric_name="test-ocean-empty",
            sources={
                "thetao": {
                    "obs_source": "obs4ref",
                    "source_id": "WOA-23",
                    "variable_id": "thetao",
                    "grid_label": "gn",
                    "version": "v20251024",
                }
            },
        )

        assert diagnostic.region_masks is None
        assert diagnostic.ilamb_registry is None
        assert diagnostic.ilamb_data.datasets.empty
        assert list(diagnostic.ilamb_data.datasets.columns) == ["key", "path"]
        # The merge in `execute()` must not crash on an empty ILAMB side.
        merged = diagnostic.ilamb_data.datasets.set_index(diagnostic.ilamb_data.slug_column)
        assert merged.empty


class TestObs4MIPsSourceRewrite:
    """
    The obs4MIPs source rewrite in ``execute()`` must not leak between executions.

    The provider shares one diagnostic instance across executions.
    """

    def _diagnostic(self) -> ILAMBStandard:
        diagnostic = ILAMBStandard(
            realm="ocean",
            metric_name="test-amoc-sources",
            sources={
                "amoc": {
                    "obs_source": "obs4ref",
                    "source_id": "RAPID-2023-1a",
                    "variable_id": "msftmz",
                }
            },
            analysis_variable="amoc",
            related_vars=["msftmz"],
        )
        diagnostic.provider = provider
        return diagnostic

    def _definition(self, tmp_path, *refs: tuple[str, str, int]):
        """Build a definition from `(instance_id, variable_id, n_files)` reference datasets."""
        obs = pd.DataFrame(
            [
                {
                    "instance_id": instance_id,
                    "variable_id": variable_id,
                    "path": f"/data/{instance_id}_{i}.nc",
                }
                for instance_id, variable_id, n_files in refs
                for i in range(n_files)
            ]
        ).set_index("instance_id")
        model = pd.DataFrame(
            {
                "instance_id": ["CMIP6.model"],
                "variable_id": ["msftmz"],
                "source_id": ["CanESM5"],
                "path": ["/data/model.nc"],
            }
        )
        datasets = ExecutionDatasetCollection(
            {
                SourceDatasetType.obs4MIPs: DatasetCollection(obs, "instance_id"),
                SourceDatasetType.CMIP6: DatasetCollection(model, "instance_id"),
            }
        )
        return SimpleNamespace(datasets=datasets, output_directory=tmp_path)

    def _run_and_capture(self, diagnostic, definition, monkeypatch) -> dict:
        captured: dict = {}

        def _capture(slug, ref_datasets, model_datasets, output_directory, **kwargs):
            captured.update(kwargs, ref_datasets=ref_datasets)

        monkeypatch.setattr(standard.run, "run_single_block", _capture)
        monkeypatch.setattr(standard.run, "set_model_colors", lambda _: None)
        diagnostic.execute(definition)
        return captured

    def test_derived_analysis_variable_keeps_the_configured_key(self, tmp_path, monkeypatch):
        diagnostic = self._diagnostic()
        captured = self._run_and_capture(
            diagnostic, self._definition(tmp_path, ("obs4REF.first", "msftmz", 1)), monkeypatch
        )

        # `amoc` is derived from the on-disk `msftmz`, so the configure key must survive.
        assert captured["sources"] == {"amoc": r"^obs4REF\.first#\d+$"}

    def test_second_execution_is_unaffected_by_the_first(self, tmp_path, monkeypatch):
        diagnostic = self._diagnostic()

        first = self._run_and_capture(
            diagnostic, self._definition(tmp_path, ("obs4REF.first", "msftmz", 1)), monkeypatch
        )
        second = self._run_and_capture(
            diagnostic, self._definition(tmp_path, ("obs4REF.second", "msftmz", 1)), monkeypatch
        )

        assert first["sources"] == {"amoc": r"^obs4REF\.first#\d+$"}
        # Without the copy this is `{"amoc": ..first.., "msftmz": ..second..}`.
        assert second["sources"] == {"amoc": r"^obs4REF\.second#\d+$"}
        # The diagnostic itself still holds the configured mapping.
        assert diagnostic.ilamb_kwargs["sources"]["amoc"]["source_id"] == "RAPID-2023-1a"

    def test_source_matches_only_the_ingested_files(self, tmp_path, monkeypatch):
        # The obs4ref registry also contains `obs4REF/IIASA-FAO/HWSD-2-0/fx/cSoil/gn/v20250903/...`,
        # which an unescaped instance_id pattern would match too.
        instance_id = "obs4REF.IIASA-FAO.HWSD-2-0.fx.cSoil.gn.v20250903"
        definition = self._definition(tmp_path, (instance_id, "cSoil", 12))
        captured = self._run_and_capture(self._diagnostic(), definition, monkeypatch)

        found = ilamb3.load._lookup(captured["ref_datasets"].set_index("key"), captured["sources"]["cSoil"])

        assert found == sorted(f"/data/{instance_id}_{i}.nc" for i in range(12))

    def test_source_does_not_match_instance_ids_sharing_a_prefix(self, tmp_path, monkeypatch):
        definition = self._definition(tmp_path, ("obs.v1", "pr", 2), ("obs.v10", "tas", 2))
        captured = self._run_and_capture(self._diagnostic(), definition, monkeypatch)
        ref_datasets = captured["ref_datasets"].set_index("key")

        assert ilamb3.load._lookup(ref_datasets, captured["sources"]["pr"]) == [
            "/data/obs.v1_0.nc",
            "/data/obs.v1_1.nc",
        ]
        assert ilamb3.load._lookup(ref_datasets, captured["sources"]["tas"]) == [
            "/data/obs.v10_0.nc",
            "/data/obs.v10_1.nc",
        ]


class TestEmpComputesEMinusPForTheModel:
    """
    emp-gleamgpcp2.3 compares E - P, which the model has to be given both inputs for.

    The model side used to fall back on ``evspsbl`` as an alternate name for ``emp``,
    so the model was scored on evaporation alone against the reference's E - P.
    """

    @pytest.fixture
    def diagnostic(self):
        return next(d for d in provider.diagnostics() if d.slug == "emp-gleamgpcp2.3")

    @staticmethod
    def _dataset(**values: float) -> xr.Dataset:
        time = pd.date_range("2001-01-01", periods=2, freq="MS")
        ds = xr.Dataset({name: ("time", np.full(len(time), value)) for name, value in values.items()})
        ds = ds.assign_coords(time=time)
        for name in values:
            ds[name].attrs["units"] = "kg m-2 s-1"
        return ds

    @pytest.mark.parametrize("cmip_era", [0, 1], ids=["cmip6", "cmip7"])
    def test_requires_evaporation_and_precipitation(self, diagnostic, cmip_era):
        constraints = diagnostic.data_requirements[cmip_era][0].constraints

        all_of = [c for c in constraints if getattr(c, "operator", None) == "all"]

        assert [c.required_facets for c in all_of] == [("evspsbl", "pr")]

    def test_model_without_precipitation_is_not_selected(self, diagnostic):
        rows = [
            [
                variable_id,
                source_id,
                "historical",
                "r1i1p1f1",
                "mon",
                "gn",
                table_id,
                "v20191115",
                f"{source_id}/{variable_id}.nc",
            ]
            for source_id, variables in (
                ("ACCESS-ESM1-5", ("evspsbl", "pr")),
                ("CanESM5", ("evspsbl",)),
            )
            for variable_id, table_id in (
                *((variable_id, "Amon") for variable_id in variables),
                ("areacella", "fx"),
                ("sftlf", "fx"),
            )
        ]
        data_catalog = {
            SourceDatasetType.CMIP6: pd.DataFrame(
                rows,
                columns=(
                    "variable_id",
                    "source_id",
                    "experiment_id",
                    "member_id",
                    "frequency",
                    "grid_label",
                    "table_id",
                    "version",
                    "path",
                ),
            ),
        }

        executions = list(solve_executions(data_catalog, diagnostic, provider=provider))

        assert [dict(e.datasets[SourceDatasetType.CMIP6].selector)["source_id"] for e in executions] == [
            "ACCESS-ESM1-5"
        ]

    def test_reference_and_model_both_get_e_minus_p(self, diagnostic):
        transforms = setup_transforms(diagnostic.ilamb_kwargs)

        reference = self._dataset(et=3.0, pr=5.0)
        model = self._dataset(evspsbl=2.0, pr=7.0)
        for transform in transforms:
            reference = transform(reference)
            model = transform(model)

        np.testing.assert_allclose(reference["emp"].values, -2.0)
        np.testing.assert_allclose(model["emp"].values, -5.0)

"""Tests for netcdf_utils module."""

import netCDF4
import numpy as np
import pytest
import xarray as xr

from climate_ref.datasets.netcdf_utils import (
    find_doi,
    read_citation_doi,
    read_global_attrs,
    read_mandatory_attr,
    read_time_bounds,
    read_time_metadata,
    read_tracking_id,
    read_variable_attrs,
    read_vertical_levels,
)


@pytest.fixture
def sample_nc_file(tmp_path):
    """Create a sample netCDF file with time, vertical levels, and variable attrs."""
    filepath = tmp_path / "test.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        # Global attributes
        ds.activity_id = "CMIP"
        ds.variable_id = "tas"
        ds.frequency = "mon"
        ds.source_id = "ACCESS-ESM1-5"

        # Dimensions
        ds.createDimension("time", 12)
        ds.createDimension("lat", 10)
        ds.createDimension("lon", 20)
        ds.createDimension("plev", 5)

        # Time variable with CF-compliant attributes
        time_var = ds.createVariable("time", "f8", ("time",))
        time_var.units = "days since 1850-01-01"
        time_var.calendar = "standard"
        time_var[:] = np.arange(15, 360, 30)  # mid-month values

        # Data variable with metadata
        tas = ds.createVariable("tas", "f4", ("time", "lat", "lon"))
        tas.standard_name = "air_temperature"
        tas.long_name = "Near-Surface Air Temperature"
        tas.units = "K"
        tas[:] = np.random.default_rng(42).random((12, 10, 20))

    return str(filepath)


@pytest.fixture
def no_time_nc_file(tmp_path):
    """Create a netCDF file without a time dimension (fx frequency)."""
    filepath = tmp_path / "no_time.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        ds.activity_id = "CMIP"
        ds.variable_id = "areacella"
        ds.frequency = "fx"

        ds.createDimension("lat", 10)
        ds.createDimension("lon", 20)

        areacella = ds.createVariable("areacella", "f4", ("lat", "lon"))
        areacella.standard_name = "cell_area"
        areacella.long_name = "Grid-Cell Area"
        areacella.units = "m2"
        areacella[:] = np.ones((10, 20))

    return str(filepath)


@pytest.fixture
def empty_time_nc_file(tmp_path):
    """Create a netCDF file with a zero-length time dimension."""
    filepath = tmp_path / "empty_time.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        ds.activity_id = "CMIP"
        ds.variable_id = "tas"

        ds.createDimension("time", 0)
        ds.createDimension("lat", 5)
        ds.createDimension("lon", 5)

        time_var = ds.createVariable("time", "f8", ("time",))
        time_var.units = "days since 1850-01-01"
        time_var.calendar = "standard"

    return str(filepath)


@pytest.fixture
def no_time_units_nc_file(tmp_path):
    """Create a netCDF file with a time variable but no units attribute."""
    filepath = tmp_path / "no_units.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        ds.activity_id = "CMIP"
        ds.variable_id = "tas"

        ds.createDimension("time", 3)
        time_var = ds.createVariable("time", "f8", ("time",))
        time_var[:] = [0, 1, 2]

    return str(filepath)


class TestReadGlobalAttrs:
    def test_reads_existing_attrs(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_global_attrs(ds, ["activity_id", "variable_id", "frequency"])

        assert result == {
            "activity_id": "CMIP",
            "variable_id": "tas",
            "frequency": "mon",
        }

    def test_missing_attrs_return_none(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_global_attrs(ds, ["nonexistent_attr", "also_missing"])

        assert result == {"nonexistent_attr": None, "also_missing": None}

    def test_mixed_existing_and_missing(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_global_attrs(ds, ["activity_id", "nonexistent"])

        assert result["activity_id"] == "CMIP"
        assert result["nonexistent"] is None

    def test_empty_keys_list(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_global_attrs(ds, [])

        assert result == {}


class TestReadMandatoryAttr:
    def test_reads_existing_attr(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_mandatory_attr(ds, "activity_id")

        assert result == "CMIP"

    def test_missing_attr_raises(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            with pytest.raises(ValueError, match="Missing mandatory attribute: nonexistent_attr"):
                read_mandatory_attr(ds, "nonexistent_attr")

    def test_empty_attr_raises(self, tmp_path):
        filepath = tmp_path / "empty_attr.nc"
        with netCDF4.Dataset(filepath, "w") as ds:
            ds.activity_id = ""

        with netCDF4.Dataset(filepath, "r") as ds:
            with pytest.raises(ValueError, match="Missing mandatory attribute: activity_id"):
                read_mandatory_attr(ds, "activity_id")


class TestReadVariableAttrs:
    def test_reads_variable_attrs(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_variable_attrs(ds, "tas", ["standard_name", "long_name", "units"])

        assert result == {
            "standard_name": "air_temperature",
            "long_name": "Near-Surface Air Temperature",
            "units": "K",
        }

    def test_missing_variable_returns_none_values(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_variable_attrs(ds, "nonexistent_var", ["standard_name", "units"])

        assert result == {"standard_name": None, "units": None}

    def test_empty_variable_id_returns_none_values(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_variable_attrs(ds, "", ["standard_name"])

        assert result == {"standard_name": None}

    def test_missing_attr_on_existing_variable(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_variable_attrs(ds, "tas", ["standard_name", "nonexistent_attr"])

        assert result["standard_name"] == "air_temperature"
        assert result["nonexistent_attr"] is None


class TestReadVerticalLevels:
    def test_finds_plev(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            result = read_vertical_levels(ds)

        assert result == 5

    def test_no_vertical_dim_returns_one(self, no_time_nc_file):
        with netCDF4.Dataset(no_time_nc_file, "r") as ds:
            result = read_vertical_levels(ds)

        assert result == 1

    def test_finds_first_matching_dim(self, tmp_path):
        """When multiple vertical dim names exist, returns the first match."""
        filepath = tmp_path / "multi_vert.nc"
        with netCDF4.Dataset(filepath, "w") as ds:
            # 'lev' comes before 'plev' in VERTICAL_DIM_NAMES
            ds.createDimension("lev", 3)
            ds.createDimension("plev", 7)

        with netCDF4.Dataset(filepath, "r") as ds:
            result = read_vertical_levels(ds)

        assert result == 3


class TestReadTimeBounds:
    def test_reads_time_bounds(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            start, end = read_time_bounds(ds)

        assert start is not None
        assert end is not None
        assert "1850" in start
        assert start != end

    def test_no_time_variable(self, no_time_nc_file):
        with netCDF4.Dataset(no_time_nc_file, "r") as ds:
            start, end = read_time_bounds(ds)

        assert start is None
        assert end is None

    def test_zero_length_time(self, empty_time_nc_file):
        with netCDF4.Dataset(empty_time_nc_file, "r") as ds:
            start, end = read_time_bounds(ds)

        assert start is None
        assert end is None

    def test_no_time_units(self, no_time_units_nc_file):
        with netCDF4.Dataset(no_time_units_nc_file, "r") as ds:
            start, end = read_time_bounds(ds)

        assert start is None
        assert end is None

    def test_single_timestep(self, tmp_path):
        """File with exactly one time step should return same start and end."""
        filepath = tmp_path / "single_time.nc"
        with netCDF4.Dataset(filepath, "w") as ds:
            ds.createDimension("time", 1)
            time_var = ds.createVariable("time", "f8", ("time",))
            time_var.units = "days since 1850-01-01"
            time_var.calendar = "standard"
            time_var[:] = [15.0]

        with netCDF4.Dataset(filepath, "r") as ds:
            start, end = read_time_bounds(ds)

        assert start is not None
        assert start == end

    def test_matches_xarray_output(self, sample_nc_file):
        """Verify netCDF4+cftime produces the same time strings as xarray."""
        time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        with xr.open_dataset(sample_nc_file, decode_times=time_coder) as xr_ds:
            xr_start = str(xr_ds["time"].values[0])
            xr_end = str(xr_ds["time"].values[-1])

        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            nc_start, nc_end = read_time_bounds(ds)

        assert nc_start == xr_start, f"Start mismatch: netCDF4={nc_start!r}, xarray={xr_start!r}"
        assert nc_end == xr_end, f"End mismatch: netCDF4={nc_end!r}, xarray={xr_end!r}"

    def test_matches_xarray_with_noleap_calendar(self, tmp_path):
        """Verify matching output with a non-standard calendar."""
        filepath = tmp_path / "noleap.nc"
        with netCDF4.Dataset(filepath, "w") as ds:
            ds.createDimension("time", 3)
            time_var = ds.createVariable("time", "f8", ("time",))
            time_var.units = "days since 0001-01-01"
            time_var.calendar = "noleap"
            time_var[:] = [0.5, 365.5, 730.5]

        time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        with xr.open_dataset(filepath, decode_times=time_coder) as xr_ds:
            xr_start = str(xr_ds["time"].values[0])
            xr_end = str(xr_ds["time"].values[-1])

        with netCDF4.Dataset(filepath, "r") as ds:
            nc_start, nc_end = read_time_bounds(ds)

        assert nc_start == xr_start, f"Start mismatch: netCDF4={nc_start!r}, xarray={xr_start!r}"
        assert nc_end == xr_end, f"End mismatch: netCDF4={nc_end!r}, xarray={xr_end!r}"


class TestReadTimeMetadata:
    def test_reads_units_and_calendar(self, sample_nc_file):
        with netCDF4.Dataset(sample_nc_file, "r") as ds:
            units, calendar = read_time_metadata(ds)

        assert units == "days since 1850-01-01"
        assert calendar == "standard"

    def test_no_time_variable_returns_none(self, no_time_nc_file):
        with netCDF4.Dataset(no_time_nc_file, "r") as ds:
            units, calendar = read_time_metadata(ds)

        assert units is None
        assert calendar is None

    def test_no_calendar_attr_defaults_to_standard(self, no_time_units_nc_file):
        """When time variable has no calendar attribute, defaults to 'standard'."""
        with netCDF4.Dataset(no_time_units_nc_file, "r") as ds:
            units, calendar = read_time_metadata(ds)

        assert units is None
        assert calendar == "standard"

    def test_non_standard_calendar(self, tmp_path):
        filepath = tmp_path / "noleap_meta.nc"
        with netCDF4.Dataset(filepath, "w") as ds:
            ds.createDimension("time", 2)
            time_var = ds.createVariable("time", "f8", ("time",))
            time_var.units = "days since 1950-01-01"
            time_var.calendar = "365_day"
            time_var[:] = [0.0, 365.0]

        with netCDF4.Dataset(filepath, "r") as ds:
            units, calendar = read_time_metadata(ds)

        assert units == "days since 1950-01-01"
        assert calendar == "365_day"


@pytest.mark.parametrize(
    "value, expected",
    [
        ("hdl:21.14100/abc", "hdl:21.14100/abc"),
        ("  hdl:21.14100/abc \n", "hdl:21.14100/abc"),
        ("", None),
        ("   ", None),
        (np.int32(5), None),
        (None, None),
    ],
)
def test_read_tracking_id(tmp_path, value, expected):
    filepath = tmp_path / "tracking.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        if value is not None:
            ds.tracking_id = value

    with netCDF4.Dataset(filepath, "r") as ds:
        assert read_tracking_id(ds) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # As obs4REF, PMP climatology and ESMValTool files write it
        ("10.25921/va26-hv25", "10.25921/va26-hv25"),
        ("doi: 10.1175/JCLI-D-17-0523.1", "10.1175/jcli-d-17-0523.1"),
        ("doi:10.1175/jcli-d-17-0208.1", "10.1175/jcli-d-17-0208.1"),
        ("doi:https://doi.org/10.1029/2019JD032361", "10.1029/2019jd032361"),
        ("https://doi.org/10.1002/qj.3803", "10.1002/qj.3803"),
        (
            "Stengel et al., Earth Syst. Sci. Data, doi:10.5194/essd-9-881-2017, 2017",
            "10.5194/essd-9-881-2017",
        ),
        (
            "Rayner, N. A. et al. J. Geophys. Res .Vol. 108, No. D14, 4407 10.1029/2002JD002670",
            "10.1029/2002jd002670",
        ),
        (
            "Clim Dyn 38, 1521-1543 (2012). https://doi.org/10.1007/s00382-011-1115-0, Praveen Kumar, B. "
            "Clim Dyn 40, 2049-2071 (2013). https://doi.org/10.1007/s00382-012-1455-4,",
            "10.1007/s00382-011-1115-0",
        ),
        (
            "NOAA Atlas NESDIS 90, https://doi.org/10.25923/70qt-9574.",
            "10.25923/70qt-9574",
        ),
        # Brackets that belong to the DOI are kept, those around it are not
        (
            "Huffman 1997, http://dx.doi.org/10.1175/1520-0477(1997)078<0005:TGPCPG>2.0.CO;2; Adler 2003",
            "10.1175/1520-0477(1997)078<0005:tgpcpg>2.0.co;2",
        ),
        (
            "(doi:10.1175/1520-0477(1997)078<2539:GPAYMA>2.0.CO;2)",
            "10.1175/1520-0477(1997)078<2539:gpayma>2.0.co;2",
        ),
        ("<https://doi.org/10.5194/bg-14-4101-2017>", "10.5194/bg-14-4101-2017"),
        (
            "https://doi.org/10.1175/1520-0477%281997%29078%3C2539%3AGPAYMA%3E2.0.CO%3B2",
            ("10.1175/1520-0477(1997)078<2539:gpayma>2.0.co;2"),
        ),
        # No DOI
        ("N/A", None),
        ("to be added", None),
        ("", None),
        ("https://amt.copernicus.org/articles/8/3923/2015/amt-8-3923-2015.pdf", None),
        (
            "https://docserver.gesdisc.eosdis.nasa.gov/public/project/MEaSUREs/GPCP/GPCP_ATBD_V3.2_Monthly.pdf",
            None,
        ),
        ("version 2010.1234/5", None),
        (None, None),
        (5, None),
    ],
)
def test_find_doi(text, expected):
    assert find_doi(text) == expected


@pytest.mark.parametrize(
    "attributes, expected",
    [
        pytest.param(
            {"doi": "10.25921/va26-hv25", "references": "https://doi.org/10.25923/70qt-9574."},
            "10.25921/va26-hv25",
            id="doi-first",
        ),
        pytest.param(
            {
                "doi": "N/A",
                "references": "Biogeosciences, 14, https://doi.org/10.5194/bg-14-4101-2017, 2017.",
            },
            "10.5194/bg-14-4101-2017",
            id="not-applicable-falls-back-to-references",
        ),
        pytest.param(
            {"reference": "doi:10.1175/jcli-d-17-0208.1"}, "10.1175/jcli-d-17-0208.1", id="esmvaltool"
        ),
        pytest.param(
            {"references": "Hobeichi, S., 2018: Linear Optimal Runoff Aggregate"}, None, id="free-text"
        ),
        pytest.param({}, None, id="none"),
    ],
)
def test_read_citation_doi(tmp_path, attributes, expected):
    filepath = tmp_path / "citation.nc"
    with netCDF4.Dataset(filepath, "w") as ds:
        for name, value in attributes.items():
            ds.setncattr(name, value)

    with netCDF4.Dataset(filepath, "r") as ds:
        assert read_citation_doi(ds) == expected

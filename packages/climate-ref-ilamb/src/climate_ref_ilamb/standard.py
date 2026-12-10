import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import dask.config
import ilamb3
import ilamb3.regions as ilr
import ilamb3.transform
import numpy as np
import pandas as pd
import pint
import pooch
import xarray as xr
from ilamb3 import run
from ilamb3.dataset import coarsen_dataset, get_dim_name
from ilamb3.transform.amoc import msftmz_to_rapid
from ilamb3.transform.base import ILAMBTransform
from loguru import logger

from climate_ref_core.constraints import AddSupplementaryDataset, RequireFacets, SelectPreferredFacet
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import (
    DatasetCollection,
    ExecutionDatasetCollection,
    FacetFilter,
    SourceDatasetType,
)
from climate_ref_core.diagnostics import (
    DataRequirement,
    Diagnostic,
    ExecutionDefinition,
    ExecutionResult,
)
from climate_ref_core.esgf import CMIP6Request, CMIP7Request, RegistryRequest
from climate_ref_core.esgf.obs4mips import Obs4MIPsRequest
from climate_ref_core.metric_values.typing import MetricValueKind, SeriesMetricValue
from climate_ref_core.provenance import (
    cache_reference,
    provenance_step,
    provider_agent,
    registry_reference,
    tool_activity,
    utc_now,
)
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.testing import TestCase, TestDataSpecification
from climate_ref_ilamb.datasets import (
    registry_to_collection,
)
from climate_ref_ilamb.provenance import (
    ILAMB_ACTIVITY,
    ILAMB_CITATIONS,
    ILAMB_TOOLS,
    PREPARE_STEP,
    SETUP,
    build_ilamb_provenance,
    derive_outputs,
    describe_preparation,
    ilamb3_version,
    input_references,
    note_cache_used,
    reference_citations,
    source_files,
    transform_activity,
    write_cache_provenance,
)


class _RelationshipTimeTransform(ILAMBTransform):
    """
    Keep relationship-variable datasets aligned with the primary variable.

    ILAMB loads relationship variables into the same dataset as the primary variable before running.
    If the relationship variable spans a different time range,
    xarray's outer merge can make the primary analyses use the relationship variable's time bounds.
    """

    def __init__(self, variable_id: str):
        self.variable_id = variable_id

    def required_variables(self) -> list[str]:
        return [self.variable_id]

    def __call__(self, ds: xr.Dataset) -> xr.Dataset:
        with transform_activity("climate_ref_relationship_time", {"variable_id": self.variable_id}):
            return self._align(ds)

    def _align(self, ds: xr.Dataset) -> xr.Dataset:
        if "time" not in ds.coords:
            return ds

        if ds["time"].dtype == object:
            try:
                ds = ds.convert_calendar("proleptic_gregorian", use_cftime=False)
            except ValueError:
                pass

        if self.variable_id not in ds or "time" not in ds[self.variable_id].dims:
            return ds

        valid = ds[self.variable_id].notnull()
        other_dims = [dim for dim in valid.dims if dim != "time"]
        if other_dims:
            valid = valid.any(dim=other_dims)
        valid = valid.compute()

        if not valid.any():
            return ds

        return ds.sel(time=ds["time"].where(valid, drop=True))


ilamb3.transform.ALL_TRANSFORMS.setdefault("climate_ref_relationship_time", _RelationshipTimeTransform)


class _MsftmzToRapid(msftmz_to_rapid):
    """
    Derive the AMOC index from ``msftmz`` for references that carry no ``basin`` dimension.

    ILAMB's ``msftmz_to_rapid`` selects the Atlantic overturning with a hardcoded ``isel(basin=0)``
    That holds for CMIP ``msftmz``, which is resolved by basin, and for the older ``RAPID`` dataset.
    The ``RAPID-2023-1a`` file does not include a basin dimension.
    """

    def required_variables(self) -> list[str]:
        """Keep both MIP-era names through ILAMB's pre-transform filtering."""
        return ["msftmz", "msftm"]

    def __call__(self, ds: xr.Dataset) -> xr.Dataset:
        # CMIP7 renamed this DReq variable from ``msftmz`` to ``msftm``.
        # ILAMB's transform still uses the CMIP6 name internally.
        renamed = "msftmz" not in ds and "msftm" in ds
        if renamed:
            ds = ds.rename(msftm="msftmz")
        added_basin = "msftmz" in ds and "basin" not in ds["msftmz"].dims
        if added_basin:
            ds = ds.assign(msftmz=ds["msftmz"].expand_dims("basin"))
        with transform_activity(
            "climate_ref_msftmz_to_rapid",
            {"renamed_msftm_to_msftmz": renamed, "added_basin_dimension": added_basin},
        ):
            return super().__call__(ds)


ilamb3.transform.ALL_TRANSFORMS["climate_ref_msftmz_to_rapid"] = _MsftmzToRapid


class _CoarsenSpatial(ILAMBTransform):
    """
    Conservatively coarsen a very fine field before comparison.

    Some obs4MIPs references (e.g. ``NOAA-NCEI-LAI-AVHRR-5-0`` at ~0.05 degrees) are far finer
    than any CMIP model, which makes ilamb3's regrid/scoring step intractable.
    This coarsens the field to a common target resolution, which ESM outputs are compared to.
    Fields already at or coarser than the target (the models) are left untouched.

    The coarsened reference is the same for every model comparison in a solve, so the result
    is cached to disk keyed on the source data and resolution. The first execution computes it,
    later ones read the cached file. Set ``REF_ILAMB_COARSEN_NO_CACHE`` to disable the cache.

    A cached file has its provenance written next to it
    (see [climate_ref_ilamb.provenance.write_cache_provenance]),
    and the transform's activity (see [transform_activity][climate_ref_ilamb.provenance.transform_activity])
    and the ilamb3 call name it as ``cache:ilamb-coarsened/<file>``,
    whether it was computed or read, so that the execution's document shows the coarsening.
    The cache key and the provenance cover every file of the source, not only the first one
    that the dataset encoding names (see :meth:`_sources`).
    The coarsened field is a new file, so it does not keep its source's ``tracking_id``,
    and its ``history`` says that the REF coarsened it (see :meth:`_describe`).
    """

    # Bump when the coarsening algorithm or the cached file's attributes change,
    # so stale cache entries are ignored.
    _CACHE_VERSION = 4
    _CACHE_NAME = "ilamb-coarsened"
    _TRANSFORM = "climate_ref_coarsen_spatial"

    def __init__(self, variable_id: str, resolution: float = 0.5):
        self.variable_id = variable_id
        self.resolution = resolution

    def required_variables(self) -> list[str]:
        return [self.variable_id]

    def __call__(self, ds: xr.Dataset) -> xr.Dataset:
        if self.variable_id not in ds:
            return ds
        if self._spacing(ds) >= self.resolution:
            # Already at or coarser than the target (e.g. model data); leave it lazy.
            return ds
        with transform_activity(
            self._TRANSFORM, {"variable_id": self.variable_id, "resolution": self.resolution}
        ):
            return self._coarsen_or_read(ds)

    def _coarsen_or_read(self, ds: xr.Dataset) -> xr.Dataset:
        """Read the coarsened field from the cache, or coarsen it and cache it."""
        cache_path = self._cache_path(ds)
        if cache_path is not None and cache_path.exists():
            logger.debug(f"Reusing cached coarsened reference {cache_path}")
            note_cache_used(cache_reference(self._CACHE_NAME, cache_path.name), self._sources(ds))
            return xr.open_dataset(cache_path).load()

        started = utc_now()
        coarse = self._describe(self._coarsen(ds), started, len(self._sources(ds)))
        if cache_path is not None and self._write_cache(coarse, cache_path):
            write_cache_provenance(
                cache_path,
                cache_name=self._CACHE_NAME,
                transform=self._TRANSFORM,
                sources=self._sources(ds),
                attributes={
                    "variable_id": self.variable_id,
                    "resolution": self.resolution,
                    "cache_version": self._CACHE_VERSION,
                },
                started=started,
            )
            note_cache_used(cache_reference(self._CACHE_NAME, cache_path.name), self._sources(ds))
        return coarse

    def _describe(self, coarse: xr.Dataset, started: str, source_count: int) -> xr.Dataset:
        """
        Set the global attributes of the coarsened field, which it inherits from its source.

        The source's ``tracking_id`` names the source file, not the coarsened one, so it is dropped
        rather than replaced: the REF registers no handle for its derived files.
        A line is appended to ``history`` saying that the REF coarsened the field, to what resolution
        and from how many files.
        The field is described the same whether it is computed or read from the cache,
        so ilamb3's outputs, such as ``Reference.nc``, do not inherit the source's tracking id either.

        Parameters
        ----------
        coarse
            The coarsened field, changed in place
        started
            When the coarsening started, as an ISO 8601 time
        source_count
            Number of files the field was computed from (see :meth:`_sources`)
        """
        attributes = {key: value for key, value in coarse.attrs.items() if key != "tracking_id"}
        computed_from = (
            f", computed from {source_count} file{'' if source_count == 1 else 's'}" if source_count else ""
        )
        line = (
            f"{started}: coarsened by the Climate REF ({self._TRANSFORM}) "
            f"to {self.resolution:g} degrees{computed_from}"
        )
        history = attributes.get("history")
        attributes["history"] = f"{history}\n{line}" if isinstance(history, str) and history else line
        coarse.attrs = attributes
        return coarse

    # Time steps coarsened per pass, which bounds the memory of a cold coarsen.
    _TIME_CHUNK = 12

    @staticmethod
    def _spacing(ds: xr.Dataset) -> float:
        """Mean grid spacing in degrees, taking the coarser of the lat and lon axes."""
        return max(
            float(np.abs(ds[name].diff(name)).mean())
            for name in (get_dim_name(ds, "lat"), get_dim_name(ds, "lon"))
        )

    def _coarsen(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Coarsen the fine reference without materialising the whole cube.

        The reference is opened dask-backed and chunked over time (``open_mfdataset`` in ilamb3).

        ``coarsen_dataset`` also cannot run on a lazy field, because its nan-masking indexes with
        a boolean array that must be concrete.
        So the field is coarsened one time block at a time,
        materialising only that block, and the small coarse blocks are concatenated.
        """
        factor = round(self.resolution / self._spacing(ds))
        # ``coarsen_dataset`` measures resolution along the cell diagonal, not the cell side.
        lat = ds[get_dim_name(ds, "lat")]
        lon = ds[get_dim_name(ds, "lon")]
        res = factor * float(np.sqrt(lat.diff(lat.name).mean() ** 2 + lon.diff(lon.name).mean() ** 2))

        if "time" not in ds.dims:
            # A single 2D slice is small enough to coarsen in one pass.
            coarse = coarsen_dataset(ds.compute(), self.variable_id, res=res)
        else:
            blocks = [
                coarsen_dataset(
                    ds.isel(time=slice(start, start + self._TIME_CHUNK)).compute(),
                    self.variable_id,
                    res=res,
                )
                for start in range(0, ds.sizes["time"], self._TIME_CHUNK)
            ]
            # ``data_vars="minimal"`` concatenates only the time-varying field, so the time-invariant
            # ``cell_measures`` is kept once rather than broadcast across every block.
            coarse = xr.concat(blocks, dim="time", data_vars="minimal", coords="minimal", compat="override")
        return self._coarsen_bounds(coarse, ds, factor)

    @staticmethod
    def _coarsen_bounds(coarse: xr.Dataset, fine: xr.Dataset, factor: int) -> xr.Dataset:
        """Replace the lat/lon bounds, which ``coarsen_dataset`` sums like data, with the window extents."""
        for dim in (get_dim_name(fine, "lat"), get_dim_name(fine, "lon")):
            name = fine[dim].attrs.get("bounds")
            if name not in fine or name not in coarse:
                continue
            bounds = fine[name]
            if "time" in bounds.dims:
                # ``open_mfdataset`` concatenates the bounds along time with the data.
                bounds = bounds.isel(time=0, drop=True)
            bounds = bounds.transpose(dim, ...)
            values = np.asarray(bounds.values, dtype=float)
            # Pad like ``coarsen(boundary="pad")`` so the last partial window lines up.
            values = np.pad(values, ((0, -len(values) % factor), (0, 0)), constant_values=np.nan)
            windows = values.reshape(-1, factor * values.shape[1])
            extents = np.stack([np.nanmin(windows, axis=1), np.nanmax(windows, axis=1)], axis=1)
            coarse[name] = (bounds.dims, extents)
        return coarse

    def _cache_path(self, ds: xr.Dataset) -> Path | None:
        if os.environ.get("REF_ILAMB_COARSEN_NO_CACHE"):
            return None
        fingerprint = self._source_fingerprint(ds)
        if fingerprint is None:
            return None
        digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:32]
        return resolve_cache_dir(self._CACHE_NAME) / f"{self.variable_id}_{digest}.nc"

    def _sources(self, ds: xr.Dataset) -> list[str]:
        """
        Return the on-disk source files of the dataset, sorted.

        The dataset encoding names one file, the first of a dataset ilamb3 opened from several;
        inside an execution, [source_files][climate_ref_ilamb.provenance.source_files] gives all of them.
        """
        sources = set()
        for candidate in (ds, ds.get(self.variable_id)):
            source = getattr(candidate, "encoding", {}).get("source")
            if isinstance(source, str):
                sources.update(source_files(source))
        return sorted(sources)

    def _source_fingerprint(self, ds: xr.Dataset) -> str | None:
        """
        Build a stable identity for the source data behind a cached coarsening.

        Prefers the on-disk source files (path, size, mtime) recorded in the dataset encoding.
        Falls back to the grid and identifying attributes when no source path is available.
        Returns ``None`` only when nothing stable can be derived, which skips the cache.
        """
        parts = [f"v{self._CACHE_VERSION}", self.variable_id, f"{self.resolution:g}"]

        sources = self._sources(ds)
        if sources:
            for source in sources:
                try:
                    stat = os.stat(source)
                    parts.append(f"{source}:{stat.st_size}:{stat.st_mtime_ns}")
                except OSError:
                    parts.append(source)
            return "|".join(parts)

        # No source path (merged or in-memory dataset): fall back to grid + identity attrs.
        try:
            for dim in ("time", "lat", "lon"):
                name = get_dim_name(ds, dim) if dim in ("lat", "lon") else dim
                if name in ds.coords:
                    values = np.asarray(ds[name].values)
                    parts.append(f"{name}:{values.shape}:{values.dtype}")
                    parts.append(hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest())
        except Exception:  # pragma: no cover - defensive; skip caching if the grid is unreadable
            return None
        for attr in ("tracking_id", "source_id", "activity_id", "version", "variable_id"):
            if attr in ds.attrs:
                parts.append(f"{attr}={ds.attrs[attr]}")
        return "|".join(parts)

    def _write_cache(self, coarse: xr.Dataset, cache_path: Path) -> bool:
        """
        Write the coarsened reference atomically so concurrent executions never read a partial file.

        Returns whether the file was written.
        """
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp{cache_path.suffix}")
            coarse.to_netcdf(tmp_path)
            os.replace(tmp_path, cache_path)
            logger.debug(f"Cached coarsened reference {cache_path}")
        except Exception as exc:  # pragma: no cover - a cache write failure must not fail the run
            logger.warning(f"Could not cache coarsened reference {cache_path}: {exc}")
            return False
        return True


ilamb3.transform.ALL_TRANSFORMS.setdefault("climate_ref_coarsen_spatial", _CoarsenSpatial)


CMIP7_BRANDED_VARIABLES: dict[str, str] = {
    "burntFractionAll": "burntFractionAll_tavg-u-hxy-u",
    "cSoil": "cSoil_tavg-u-hxy-lnd",
    "evspsbl": "evspsbl_tavg-u-hxy-u",
    "gpp": "gpp_tavg-u-hxy-lnd",
    "lai": "lai_tavg-u-hxy-lnd",
    "mrro": "mrro_tavg-u-hxy-lnd",
    "mrsol": "mrsol_tavg-sl-hxy-lnd",
    "mrsos": "mrsol_tavg-d10cm-hxy-lnd",
    "msftmz": "msftm_tavg-ol-hyb-sea",
    "nbp": "nbp_tavg-u-hxy-lnd",
    "pr": "pr_tavg-u-hxy-u",
    "snc": "snc_tavg-u-hxy-lnd",
    "so": "so_tavg-ol-hxy-sea",
    "sos": "sos_tavg-u-hxy-sea",
    "tas": "tas_tavg-h2m-hxy-u",
    "thetao": "thetao_tavg-ol-hxy-sea",
    "tos": "tos_tavg-u-hxy-sea",
}
"""
The CMIP7 branded variable each CMIP6 model variable is compared as, keyed by CMIP6 ``variable_id``.

CMIP7 folds some CMIP6 variables into one ``variable_id`` that only the branding tells apart
(``mrsos`` and ``mrsol`` both become ``mrsol``).
"""


def _cmip7_names(cmip6_variable_ids: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """
    Name CMIP6 model variables in CMIP7.

    Returns
    -------
    :
        The CMIP7 ``variable_id`` values, deduplicated, and the CMIP7 branded variables

    Raises
    ------
    KeyError
        If a variable is not in :data:`CMIP7_BRANDED_VARIABLES`
    """
    branded: list[str] = []
    for variable_id in cmip6_variable_ids:
        if variable_id not in CMIP7_BRANDED_VARIABLES:
            raise KeyError(
                f"No CMIP7 branded variable for {variable_id!r}: add it to CMIP7_BRANDED_VARIABLES"
            )
        branded.append(CMIP7_BRANDED_VARIABLES[variable_id])
    variable_ids = tuple(dict.fromkeys(name.partition("_")[0] for name in branded))
    return variable_ids, tuple(branded)


def _get_cmip_source_type(
    datasets: ExecutionDatasetCollection,
) -> SourceDatasetType:
    """Get the CMIP source type (CMIP6 or CMIP7) from available datasets."""
    if SourceDatasetType.CMIP7 in datasets:
        return SourceDatasetType.CMIP7
    return SourceDatasetType.CMIP6


def _get_selectors(datasets: ExecutionDatasetCollection) -> dict[str, str]:
    """
    Get selector dict from the CMIP source, normalizing CMIP7 facet names.

    Renames ``variant_label`` to ``member_id`` so the CMEC output bundle
    uses a consistent dimension name regardless of input MIP era.
    """
    cmip_source = _get_cmip_source_type(datasets)
    selectors = datasets[cmip_source].selector_dict()
    if "variant_label" in selectors and "member_id" not in selectors:
        selectors["member_id"] = selectors.pop("variant_label")
    return selectors


def format_cmec_output_bundle(
    dataset: pd.DataFrame,
    dimensions: list[str],
    metadata_columns: list[str],
    value_column: str = "value",
) -> dict[str, Any]:
    """
    Create a CMEC output bundle for the dataset.

    Parameters
    ----------
    dataset
        Processed dataset
    dimensions
        The dimensions of the dataset (e.g., ["source_id", "member_id", "region"])
    metadata_columns
        The columns to be used as metadata (e.g., ["Description", "LongName"])
    value_column
        The column containing the values

    Returns
    -------
        A CMEC output bundle ready to be written to disk
    """
    # Validate that all required columns exist
    required_columns = set(dimensions) | {value_column} | set(metadata_columns)
    missing_columns = required_columns - set(dataset.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Build the dimensions section
    dimensions_dict: dict[str, dict[str, dict[str, str]]] = {}

    # For each dimension, create a dictionary of unique values and their metadata
    for dim in dimensions:
        unique_values = dataset[dim].unique()
        dim_dict: dict[str, dict[str, str]] = {}

        for val in unique_values:
            # Get the row for this dimension value

            dim_dict[str(val)] = {}

            if dim == dimensions[-1]:
                # Last dimension carries the value column's metadata.
                metadata = dataset[dataset[dim] == val].iloc[0][metadata_columns].to_dict()
                dim_dict[str(val)] = {column: str(value) for column, value in metadata.items()}

        dimensions_dict[dim] = dim_dict

    # Build the results section - create nested structure based on dimensions
    def nest_results(df: pd.DataFrame, dims: list[str]) -> dict[str, Any] | float:
        if not dims:
            return float(df[value_column].iloc[0].item())

        current_dim = dims[0]
        remaining_dims = dims[1:]

        return {
            str(group_name): nest_results(group_df, remaining_dims)
            for group_name, group_df in df.groupby(current_dim)
        }

    results = nest_results(dataset, list(dimensions))

    return {"DIMENSIONS": {"json_structure": list(dimensions), **dimensions_dict}, "RESULTS": results}


def _clean_units(units: str) -> str:
    """
    Normalise a units string to a clean CF/UDUNITS form.

    Model traces hold a pint repr (``"kg / meter ** 2 / second"``) while references keep
    CF units (``"kg m-2 s-1"``); parsing through the ilamb3 pint registry and re-emitting
    symbols gives both the same form. Unparseable and dimensionless strings pass through.
    """
    if not units:
        return units
    ureg = pint.get_application_registry()  # type: ignore[no-untyped-call]
    try:
        unit = ureg.Unit(units)
    except Exception:
        # Not something pint understands (e.g. "months since 1980"); leave it as-is.
        return units
    parts = []
    # Positive (and zero) exponents first, then negatives; alphabetical within each group.
    for name, exponent in sorted(unit._units.items(), key=lambda item: (item[1] < 0, item[0])):
        symbol = ureg.get_symbol(name)
        power = int(exponent) if exponent == int(exponent) else exponent
        parts.append(symbol if power == 1 else f"{symbol}{power}")
    return " ".join(parts) or units


def _build_series(
    output_directory: Path,
    dataset_source: str,
    common_dimensions: Mapping[str, str],
) -> list[SeriesMetricValue]:
    """
    Build series metric values from the 1-d time traces in the output directory.

    A ``Reference.nc`` trace is a reference series carrying only the reference identity;
    every other trace is a model series that also keeps the reference it was scored
    against so the two group together. Units are normalised to a clean CF form.
    """
    series: list[SeriesMetricValue] = []
    for ncfile in sorted(output_directory.glob("*.nc")):
        time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        ds = xr.open_dataset(ncfile, decode_times=time_coder)
        for name, da in sorted(ds.items()):
            # Only create series for 1d DataArray's with these dimensions
            if not (da.ndim == 1 and set(da.dims).intersection(["time", "month"])):
                continue
            str_name = str(name)
            index_name = str(da.dims[0])
            raw_index = ds[index_name].values.tolist()
            # Capture the calendar from the cftime index before converting it to
            # ISO strings (afterwards the values are plain strings with no calendar).
            calendar = raw_index[0].calendar if hasattr(raw_index[0], "calendar") else None
            if hasattr(raw_index[0], "isoformat"):
                index = [v.isoformat() for v in raw_index]
            else:
                index = raw_index

            # Presentation metadata; units normalised so model and reference agree.
            value_units = _clean_units(da.attrs.get("units", ""))
            value_long_name = da.attrs.get("long_name", str_name)
            index_units = ds[index_name].attrs.get("units") or None
            attrs: dict[str, str | float | int | None] = {
                "units": value_units,
                "long_name": value_long_name,
                "standard_name": da.attrs.get("standard_name", ""),
            }
            if calendar is not None:
                attrs["calendar"] = calendar

            # Parse out some dimensions
            kind: MetricValueKind
            if ncfile.stem == "Reference":
                # Reference series carry the reference identity only; drop the
                # "Reference" source_id sentinel (model identity is for comparisons).
                kind = "reference"
                dimensions = {
                    "reference_source_id": dataset_source,
                    "metric": str_name,
                }
            else:
                kind = "model"
                dimensions = {"metric": str_name, **common_dimensions}

            # Split the metric into metric and region if possible
            if "_" in str_name:
                metric_name, region_name = str_name.split("_", maxsplit=1)
                dimensions["metric"] = metric_name
                dimensions["region"] = region_name
            else:
                dimensions["region"] = "None"

            series.append(
                SeriesMetricValue(
                    kind=kind,
                    dimensions=dimensions,
                    values=da.values.tolist(),
                    index=index,
                    index_name=index_name,
                    value_units=value_units,
                    value_long_name=value_long_name,
                    index_units=index_units,
                    calendar=calendar,
                    attributes=attrs,
                )
            )
    return series


def _build_cmec_bundle(df: pd.DataFrame) -> dict[str, Any]:
    """
    Build a CMEC bundle from information in the dataframe.

    """
    # TODO: Handle the reference data
    # reference_df = df[df["source"] == "Reference"]
    model_df = df[df["source"] != "Reference"].copy()

    # Strip out units from the name (available in the attributes)
    extracted_source = model_df.name.str.extract(r"(.*)\s\[.*\]")[0]
    model_df = model_df.assign(name=extracted_source.where(extracted_source.notna(), model_df["name"]))

    model_df = model_df.rename(
        columns={
            "analysis": "metric",
            "name": "statistic",
        }
    )

    # Convert the value column to numeric, coercing errors to NaN
    model_df = model_df.assign(value=pd.to_numeric(model_df["value"], errors="coerce").astype("float64"))

    # Scalars are model-vs-reference comparisons: kind "model", keeping both identities.
    model_df["kind"] = "model"

    # kind and reference_source_id are constant, so they go outermost and wrap uniformly;
    # statistic stays terminal since metrics expose different (ragged) statistic sets.
    dimensions = [
        "kind",
        "reference_source_id",
        "experiment_id",
        "source_id",
        "member_id",
        "grid_label",
        "region",
        "metric",
        "statistic",
    ]
    attributes = ["type", "units"]
    for dimension in dimensions:
        model_df[dimension] = model_df[dimension].where(model_df[dimension].notna(), "None")

    bundle = format_cmec_output_bundle(
        model_df,
        dimensions=dimensions,
        metadata_columns=attributes,
        value_column="value",
    )

    ilamb_regions = ilr.Regions()
    for region, region_info in bundle["DIMENSIONS"]["region"].items():
        if region in {"None", "nan", "<NA>"}:
            region_info["LongName"] = "None"
            region_info["Description"] = "Reference data extents"
            region_info["Generator"] = "N/A"
        else:
            region_info["LongName"] = ilamb_regions.get_name(region)
            region_info["Description"] = ilamb_regions.get_name(region)
            region_info["Generator"] = ilamb_regions.get_source(region)

    return bundle


def _build_cmip_data_requirement(  # noqa: PLR0913
    source_type: SourceDatasetType,
    filters: dict[str, Any],
    group_by: tuple[str, ...],
    primary_variable_ids: tuple[str, ...],
    relationship_variable_ids: tuple[str, ...],
    is_land: bool,
    related_variable_ids: tuple[str, ...] = (),
    preference: SelectPreferredFacet | None = None,
) -> DataRequirement:
    """
    Build a CMIP data requirement with shared constraint logic.

    The constraints (RequireFacets for primary/relationship variables and
    AddSupplementaryDataset for land/ocean ancillary data) are identical
    for CMIP6 and CMIP7 except for the ``source_type`` parameter.

    Parameters
    ----------
    source_type
        CMIP6 or CMIP7
    filters
        Facet filters specific to this source type
    group_by
        Columns to group executions by
    primary_variable_ids
        Variables the diagnostic requires (model variables + related), any one of which is enough
    relationship_variable_ids
        Variables used in relationship analyses
    is_land
        Whether this is a land diagnostic (determines supplementary variables)
    related_variable_ids
        Model variables the analysis variable is derived from (``related_vars``).
        Unlike the model variables these are all needed, so every one of them must be present.
    preference
        Which of several interchangeable model variables (``model_variables``) to keep
        when a model publishes more than one of them.

    Returns
    -------
    :
        A DataRequirement for the given CMIP source type
    """
    constraints: list[RequireFacets | SelectPreferredFacet | AddSupplementaryDataset] = [
        RequireFacets(
            "variable_id",
            primary_variable_ids,
            operator="any",
        ),
    ]

    if preference is not None:
        constraints.append(preference)

    if related_variable_ids:
        constraints.append(
            RequireFacets(
                "variable_id",
                required_facets=related_variable_ids,
            )
        )

    if relationship_variable_ids:
        constraints.append(
            RequireFacets(
                "variable_id",
                required_facets=relationship_variable_ids,
            )
        )

    if is_land:
        constraints.extend(
            [
                AddSupplementaryDataset.from_defaults("areacella", source_type),
                AddSupplementaryDataset.from_defaults("sftlf", source_type),
            ]
        )
    else:
        constraints.extend(
            [
                AddSupplementaryDataset.from_defaults("volcello", source_type),
                AddSupplementaryDataset.from_defaults("areacello", source_type),
                AddSupplementaryDataset.from_defaults("sftof", source_type),
            ]
        )

    return DataRequirement(
        source_type=source_type,
        filters=(FacetFilter(facets=filters),),
        constraints=tuple(constraints),
        group_by=group_by,
    )


def _build_test_data_spec(  # noqa: PLR0913
    all_variable_ids: tuple[str, ...],
    cmip7_variable_ids: tuple[str, ...],
    cmip7_branded_variables: tuple[str, ...],
    test_source_id: str,
    is_land: bool,
    obs_filters: Mapping[str, tuple[str, ...]],
    obs_source: str | None = "obs4mips",
    test_cmip7: Mapping[str, Any] | None = None,
) -> TestDataSpecification:
    """
    Build a TestDataSpecification for an ILAMB diagnostic.

    Parameters
    ----------
    all_variable_ids
        All CMIP6 variable IDs used by the diagnostic (model variables + related + relationships)
    cmip7_variable_ids
        The CMIP7 variable IDs to request, without the supplementary variables
    cmip7_branded_variables
        The CMIP7 branded variables to request, without the supplementary variables.
        Of several interchangeable model variables only the most preferred one is requested.
    test_source_id
        CMIP source_id to use in test cases (e.g. "CanESM5")
    is_land
        Whether this is a land diagnostic (determines supplementary variables)
    obs_filters
        Filters extracted from dict-based sources.
        If non-empty the test-case will search for non-ilamb datasets.
    obs_source
        Which source to use for obs4MIPs data ("obs4ref" or "obs4mips").
        Determines if we fetch from ESGF or use the pre-fetched obs4REF registry.
        Ignored if no obs_filters provided.
    test_cmip7
        Overrides for the CMIP7 test case: ``source_id`` and ``variant_label`` of the published
        CMIP7 model to test with (default ACCESS-ESM1-6 r1i1p1f1), and ``xfail``, the reason the
        case is expected to fail (see :attr:`TestCase.xfail`), e.g. while its variables are not
        published as CMIP7 yet.

    Returns
    -------
    :
        Test data specification with cmip6 and cmip7 test cases
    """
    if is_land:
        supplementary_vars = ["areacella", "sftlf"]
    else:
        supplementary_vars = ["volcello", "areacello", "sftof"]
    test_variable_ids = tuple(sorted(set(all_variable_ids) | set(supplementary_vars)))

    obs4mips_requests: tuple[RegistryRequest | Obs4MIPsRequest, ...] = ()
    if obs_filters and obs_source is not None:
        slug = obs_filters.get("source_id", ["obs4mips"])[0]
        if obs_source == "obs4ref":
            obs4mips_requests = (
                RegistryRequest(
                    slug=slug,
                    registry_name="obs4ref",
                    facets=obs_filters,
                    source_type="obs4REF",
                ),
            )
        elif obs_source == "obs4mips":
            obs4mips_requests = (
                Obs4MIPsRequest(
                    slug=slug,
                    facets=obs_filters,  # type: ignore
                ),
            )
        else:
            raise ValueError(f"Invalid obs_source: {obs_source}")

    test_cmip7 = test_cmip7 or {}
    # volcello is only an optional supplement, and its monthly CMIP7 variant is a full 3D field.
    cmip7_supplementary_vars = [v for v in supplementary_vars if v != "volcello"]
    cmip7_request = CMIP7Request(
        slug="cmip7",
        facets={
            "experiment_id": "historical",
            "source_id": test_cmip7.get("source_id", "ACCESS-ESM1-6"),
            "variable_id": tuple(sorted(set(cmip7_variable_ids) | set(cmip7_supplementary_vars))),
            # The fx supplements (areacella, sftlf, ...) are not in CMIP7_BRANDED_VARIABLES.
            "branding_suffix": sorted(
                {"ti-u-hxy-u"} | {name.split("_", 1)[1] for name in cmip7_branded_variables}
            ),
            "variant_label": test_cmip7.get("variant_label", "r1i1p1f1"),
            "frequency": ["fx", "mon"],
            "region": "glb",
        },
        remove_ensembles=True,
    )

    return TestDataSpecification(
        test_cases=(
            TestCase(
                name="cmip6",
                description="Test with CMIP6 data.",
                requests=(
                    CMIP6Request(
                        slug="cmip6",
                        facets={
                            "experiment_id": "historical",
                            "source_id": test_source_id,
                            "variable_id": test_variable_ids,
                            "frequency": ("fx", "mon"),
                        },
                        remove_ensembles=True,
                    ),
                    *obs4mips_requests,
                ),
            ),
            TestCase(
                name="cmip7",
                description="Test with CMIP7 data.",
                requests=(
                    cmip7_request,
                    *obs4mips_requests,
                ),
                xfail=test_cmip7.get("xfail"),
            ),
        )
    )


_REGION_MASK_FILES = ("ilamb/regions/GlobalLand.nc", "ilamb/regions/Koppen_coarse.nc")
"""Keys of the region mask files ILAMB loads from the region masks registry."""


def _set_ilamb3_options(masks_registry: pooch.Pooch | None) -> None:
    """
    Set options for ILAMB, optionally loading region masks from a registry.

    Parameters
    ----------
    masks_registry
        Pooch registry holding the ``ilamb/regions/*.nc`` mask files
        (typically the ``ilamb-regions`` registry),
        or ``None`` if this diagnostic does not use region masks.
    """
    ilamb3.conf.reset()  # type: ignore
    if masks_registry is not None:
        ilamb_regions = ilr.Regions()
        for key in _REGION_MASK_FILES:
            ilamb_regions.add_netcdf(masks_registry.fetch(key))
        ilamb3.conf.set(regions=["global", "tropical"])
    # REF's data requirement correctly will add measure data from another
    # ensemble, but internally I also groupby. Since REF is only giving 1
    # source_id/member_id/grid_label at a time, relax the groupby option here so
    # these measures are part of the dataframe in ilamb3.
    ilamb3.conf.set(comparison_groupby=["source_id", "grid_label"])
    # You can control how models are known in the results, drop some facets for
    # legibility.
    ilamb3.conf.set(model_name_facets=["source_id"])


def _load_csv_and_merge(output_directory: Path) -> pd.DataFrame:
    """
    Load individual csv scalar data and merge into a dataframe.
    """
    df = pd.concat(
        [pd.read_csv(f, keep_default_na=False, na_values=["NaN"]) for f in output_directory.glob("*.csv")]
    ).drop_duplicates(subset=["source", "region", "analysis", "name"])
    return df


def _register_data_outputs(output_bundle: dict[str, Any], definition: ExecutionDefinition) -> None:
    """
    Register ILAMB's scalar CSV and netCDF outputs in the data section of a CMEC output bundle.

    These files are re-read by ``build_execution_result`` (via ``_load_csv_and_merge`` and the
    netCDF series loop) to reconstruct the metrics and series, so they must be persisted with the
    execution outputs and captured in the regression baseline rather than left in the scratch
    directory.
    """
    for datafile in sorted(
        [*definition.output_directory.glob("*.csv"), *definition.output_directory.glob("*.nc")]
    ):
        relative_path = str(definition.as_relative_path(datafile))
        output_bundle[OutputCV.DATA.value][relative_path] = {
            OutputCV.FILENAME.value: relative_path,
            OutputCV.LONG_NAME.value: datafile.name,
            OutputCV.DESCRIPTION.value: "Scalar and time-series data produced by ILAMB.",
        }


class ILAMBStandard(Diagnostic):
    """
    Apply the standard ILAMB analysis with respect to a given reference dataset.
    """

    version = 2
    """
    Default version for ILAMB diagnostics.

    Individual diagnostics can override this with a ``version`` key in their configuration entry.
    """

    def __init__(  # noqa: PLR0915, PLR0912
        self,
        realm: str,
        metric_name: str,
        sources: dict[str, str | dict[str, str]],
        region_masks: str | None = None,
        ilamb_registry: str | None = None,
        **ilamb_kwargs: Any,
    ):
        """
        Set up an ILAMB standard diagnostic.

        Parameters
        ----------
        realm
            Diagnostic realm, ``"land"`` or ``"ocean"``.
            Selects the land vs ocean supplementary variables.
        metric_name
            Name of the ILAMB diagnostic, used to build the REF slug.
        sources
            ILAMB source specification (string-form registry keys or dict-form
            REF data requirement filters).
        region_masks
            Name of the registry holding the ``ilamb/regions/*.nc`` mask files
            (typically ``"ilamb-regions"``), or ``None`` if this diagnostic does not need region masks.

            Deliberately independent of ``realm``,
            because a land diagnostic may still not need masks.
        ilamb_registry
            Name of the registry that resolves this diagnostic's string-form reference sources.

            Defaults to ``"ilamb"`` for land diagnostics and to ``None``
            (no ILAMB registry data, e.g. ocean diagnostics whose sources are all dict-form obs4REF requests)
            otherwise.

            Tests may override this to point at the small ``"ilamb-test"`` fixture
            registry instead of the real reference data.
        """
        if ilamb_registry is None:
            ilamb_registry = "ilamb" if realm == "land" else None
        # Setup the diagnostic
        self.variable_id = ilamb_kwargs.get("analysis_variable", next(iter(sources.keys())))
        if "sources" not in ilamb_kwargs:  # pragma: no cover
            ilamb_kwargs["sources"] = sources
        if "relationships" not in ilamb_kwargs:
            ilamb_kwargs["relationships"] = {}
        if ilamb_kwargs["relationships"]:
            transforms = list(ilamb_kwargs.get("transforms", []))
            transform_names = [
                next(iter(transform.keys())) if isinstance(transform, dict) else transform
                for transform in transforms
            ]
            if "climate_ref_relationship_time" not in transform_names:
                transforms.append({"climate_ref_relationship_time": {"variable_id": self.variable_id}})
            ilamb_kwargs["transforms"] = transforms

        # Allow per-diagnostic override of the test source_id
        # (not all variables are available from CanESM5)
        test_source_id = ilamb_kwargs.pop("test_source_id", "CanESM5")
        test_cmip7 = ilamb_kwargs.pop("test_cmip7", None)

        if "alternate_vars" in ilamb_kwargs:
            raise ValueError(
                f"{metric_name}: list the model variables in `model_variables`, most preferred first, "
                "instead of `alternate_vars`"
            )
        # Model variables the analysis variable is computed from, e.g. by an `expression` transform.
        # Unlike `model_variables` (interchangeable) the diagnostic needs every one of them.
        related_variable_ids = tuple(ilamb_kwargs.get("related_vars", []))

        model_variables = tuple(ilamb_kwargs.pop("model_variables", ()))
        if len(set(model_variables)) != len(model_variables):
            raise ValueError(f"{metric_name}: model_variables lists a variable more than once")
        # By default a model publishes the analysis variable, unless it is derived from `related_vars`
        model_variable_ids = model_variables or (() if related_variable_ids else (self.variable_id,))
        cmip7_model_variable_ids, cmip7_model_branded = _cmip7_names(model_variable_ids)
        # The solver passes only one of the model variables, which ilamb3 renames to the analysis variable
        alternate_vars = [
            v
            for v in dict.fromkeys((*model_variable_ids, *cmip7_model_variable_ids))
            if v != self.variable_id
        ]
        if alternate_vars:
            ilamb_kwargs["alternate_vars"] = alternate_vars

        diagnostic_version = ilamb_kwargs.pop("version", None)
        if diagnostic_version is not None:
            self.version = diagnostic_version

        self.ilamb_kwargs = ilamb_kwargs

        # REF stuff
        self.name = metric_name
        self.slug = self.name.lower().replace(" ", "-")

        is_land = realm == "land"

        relationship_variable_ids = tuple(ilamb_kwargs.get("relationships", {}).keys())
        other_variable_ids = (*related_variable_ids, *relationship_variable_ids)

        # Collect all variable IDs used by this diagnostic
        all_variable_ids = (*model_variable_ids, *other_variable_ids)

        # Variables that the primary diagnostic requires (not relationship vars)
        primary_variable_ids = (*model_variable_ids, *related_variable_ids)

        cmip7_related_variable_ids, cmip7_related_branded = _cmip7_names(related_variable_ids)
        cmip7_relationship_variable_ids, cmip7_relationship_branded = _cmip7_names(relationship_variable_ids)
        cmip7_primary_variable_ids = tuple(
            dict.fromkeys((*cmip7_model_variable_ids, *cmip7_related_variable_ids))
        )
        cmip7_other_branded = (*cmip7_related_branded, *cmip7_relationship_branded)
        branded_variables = tuple(dict.fromkeys((*cmip7_model_branded, *cmip7_other_branded)))

        # Of several model variables, keep only the most preferred one a model publishes
        cmip6_preference = cmip7_preference = None
        if len(model_variables) > 1:
            cmip6_preference = SelectPreferredFacet("variable_id", model_variable_ids)
            cmip7_preference = SelectPreferredFacet("branded_variable", cmip7_model_branded)

        # Create the data requirement for the dataset under test
        cmip6_requirement = _build_cmip_data_requirement(
            source_type=SourceDatasetType.CMIP6,
            filters={
                "variable_id": all_variable_ids,
                "frequency": "mon",
                "experiment_id": ("historical", "esm-hist", "land-hist"),
                "table_id": (
                    "AERmonZ",
                    "Amon",
                    "CFmon",
                    "Emon",
                    "EmonZ",
                    "LImon",
                    "Lmon",
                    "Omon",
                    "SImon",
                ),
            },
            group_by=("experiment_id", "source_id", "member_id", "grid_label"),
            primary_variable_ids=primary_variable_ids,
            relationship_variable_ids=relationship_variable_ids,
            is_land=is_land,
            related_variable_ids=related_variable_ids,
            preference=cmip6_preference,
        )

        cmip7_requirement = _build_cmip_data_requirement(
            source_type=SourceDatasetType.CMIP7,
            filters={
                "branded_variable": branded_variables,
                "frequency": "mon",
                "experiment_id": ("historical", "esm-hist", "land-hist"),
                "region": "glb",
            },
            group_by=("experiment_id", "source_id", "variant_label", "grid_label"),
            primary_variable_ids=cmip7_primary_variable_ids,
            relationship_variable_ids=cmip7_relationship_variable_ids,
            is_land=is_land,
            related_variable_ids=cmip7_related_variable_ids,
            preference=cmip7_preference,
        )

        # Observational data requirement, normally ilamb3 expects the `sources` to
        # resolve to keys in one of its data registries. If instead we find a
        # dictionary, then assume that these keys are meant to be keywords in a
        # REF data requirement.
        # obs_source names where the test data is fetched from, the registry or ESGF.
        # It does not affect the requirement below.
        filters: dict[str, tuple[str, ...]] = {}
        obs_source = None
        for _, source in sources.items():
            if isinstance(source, dict):
                obs_source = source.pop("obs_source", None)
                for key, val in source.items():
                    if key not in filters:
                        filters[key] = ()
                    filters[key] += (val,)
        obs4mips_requirement = (
            DataRequirement(
                source_type=SourceDatasetType.obs4MIPs,
                filters=(FacetFilter(facets=filters),),
                group_by=tuple(filters.keys()),
                fallback_source_types=(SourceDatasetType.obs4REF,),
            )
            if filters
            else None
        )

        data_requirements: Sequence[Sequence[DataRequirement]]
        if obs4mips_requirement is None:
            data_requirements = (
                (cmip6_requirement,),
                (cmip7_requirement,),
            )
        else:
            data_requirements = (
                (cmip6_requirement, obs4mips_requirement),
                (cmip7_requirement, obs4mips_requirement),
            )
        self.data_requirements = data_requirements

        self.facets = (
            "experiment_id",
            "source_id",
            "member_id",
            "grid_label",
            "region",
            "metric",
            "statistic",
        )

        # The CMIP7 test case fetches only the most preferred model variable,
        # so e.g. so-woa2023-surface does not download the full 3D so next to sos.
        test_variable_ids, test_branded = _cmip7_names(model_variable_ids[:1])
        self.test_data_spec = _build_test_data_spec(
            all_variable_ids=all_variable_ids,
            cmip7_variable_ids=(
                *test_variable_ids,
                *cmip7_related_variable_ids,
                *cmip7_relationship_variable_ids,
            ),
            cmip7_branded_variables=(*test_branded, *cmip7_other_branded),
            test_source_id=test_source_id,
            is_land=is_land,
            obs_filters=filters,
            obs_source=obs_source,
            test_cmip7=test_cmip7,
        )

        # Setup ILAMB data and options
        self.realm = realm
        self.region_masks = region_masks
        self.ilamb_registry = ilamb_registry
        if self.ilamb_registry is not None:
            self.ilamb_data = registry_to_collection(dataset_registry_manager[self.ilamb_registry])
        else:
            # No ILAMB registry backs this diagnostic (all references on ESGF)
            # Degrade to an empty collection with the columns downstream code expects,
            # rather than crashing on a missing registry.
            self.ilamb_data = DatasetCollection(pd.DataFrame(columns=["key", "path"]), "key")

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Run the ILAMB standard analysis.

        The REF's preparation is logged as the ``prepare-inputs`` provenance step
        (see [climate_ref_ilamb.provenance.describe_preparation]),
        and the call into ilamb3 as its ``ilamb3/run_single_block`` tool activity,
        which used the input files and the REF's Python environment
        and generated every file ilamb3 wrote to the output directory
        (see [climate_ref_ilamb.provenance]).
        """
        _set_ilamb3_options(
            dataset_registry_manager[self.region_masks] if self.region_masks is not None else None
        )
        # The rewrite below is per-execution, but the provider shares one diagnostic instance
        # across executions, so copy rather than mutate `self`.
        ilamb_kwargs = {**self.ilamb_kwargs, "sources": dict(self.ilamb_kwargs["sources"])}
        # Temporary hack of the ilamb3 inputs while we still need to refer to
        # data not yet available in obs4{MIPs,REF}. This logic allows for
        # DataRequirement filters to be added as a 'source' in the ilamb
        # configure file. If a dictionary instead of a string was found, we
        # populate an observational requirement.
        if SourceDatasetType.obs4MIPs in definition.datasets:
            # ilamb3 will expect the reference dataset dataframe to have a `key`
            # column that uniquely describes each dataset. Create one using the
            # `instance_id` and an integer and then modify the ilamb3 configure
            # so that it finds the proper data. The `#` separator keeps e.g. `obs.v1`
            # from matching the keys of `obs.v10`.
            ref_datasets = definition.datasets[SourceDatasetType.obs4MIPs].datasets
            ref_datasets = ref_datasets.reset_index()
            ref_datasets["key"] = ref_datasets["instance_id"] + "#" + ref_datasets.index.astype(str)
            source_keys = {
                entry["variable_id"]: key
                for key, entry in ilamb_kwargs["sources"].items()
                if isinstance(entry, dict) and "variable_id" in entry
            }
            for instance_id, df in ref_datasets.groupby("instance_id"):
                variable_id = df["variable_id"].unique()[0]
                source_key = source_keys.get(variable_id, variable_id)
                ilamb_kwargs["sources"][source_key] = rf"^{re.escape(str(instance_id))}#\d+$"
            # Relationship analyses (and any remaining legacy string-path sources)
            # still refer to keys in the ILAMB/obs4REF registries.
            # Keep those keys in the reference dataframe alongside the ingested obs4MIPs datasets so
            # they remain resolvable when a diagnostic mixes obs4REF and registry data.
            ref_datasets = pd.concat(
                [
                    ref_datasets,
                    self.ilamb_data.datasets,
                    registry_to_collection(dataset_registry_manager["obs4ref"]).datasets,
                ],
                ignore_index=True,
            )
        else:
            # If the data is not ingested yet but in a registry, we concat the
            # obs4REF registries to the ilamb one so that any key may be used
            # from either. Eventually (?) this can be removed.
            ref_datasets = pd.concat(
                [
                    self.ilamb_data.datasets.set_index(self.ilamb_data.slug_column),
                    registry_to_collection(dataset_registry_manager["obs4ref"]).datasets.set_index("key"),
                ]
            )
        cmip_source = _get_cmip_source_type(definition.datasets)
        model_datasets = definition.datasets[cmip_source].datasets

        # CMIP7 uses variant_label instead of member_id; ilamb3 expects member_id
        if cmip_source == SourceDatasetType.CMIP7 and "member_id" not in model_datasets.columns:
            model_datasets = model_datasets.copy()
            model_datasets["member_id"] = model_datasets["variant_label"]

        # In ilamb3, this is run with all the models that we know about to
        # create different colors. For REF this will at least make the model
        # line color not be black
        run.set_model_colors(model_datasets)

        # Run ILAMB in a single-threaded mode to avoid issues with multithreading (#394).
        # This also keeps the REF's transforms in the thread of the provenance activity they report into.
        with (
            dask.config.set(scheduler="synchronous"),
            provenance_step(definition, PREPARE_STEP, agent=provider_agent(self.provider)) as prepare,
            input_references(definition.datasets),
        ):
            inputs = describe_preparation(
                prepare,
                model_data=model_datasets,
                reference_data=ref_datasets,
                options=ilamb_kwargs,
                configuration=ilamb3.conf,
                region_masks=[registry_reference(self.region_masks, key) for key in _REGION_MASK_FILES]
                if self.region_masks is not None
                else [],
            )
            environment = self.provider.software_environment(ILAMB_TOOLS)
            with tool_activity(
                definition,
                prepare,
                ILAMB_ACTIVITY,
                # The environment's snapshot gives ilamb3's version and commit, as for the other providers;
                # without one, the version installed here, where ilamb3 runs
                tools=ILAMB_TOOLS if environment is not None else [ilamb3_version()],
                environment=environment,
                track_outputs=True,
            ) as call:
                call.used = [*inputs, f"execution:{SETUP}"]
                run.run_single_block(
                    self.slug,
                    ref_datasets,
                    model_datasets,
                    definition.output_directory,
                    **ilamb_kwargs,
                )
            # The activity has its outputs once its block ended, and is logged with the step
            derive_outputs(call, model_datasets)

    def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult:
        """
        Build the diagnostic result after running ILAMB.

        Parameters
        ----------
        definition
            The definition of the diagnostic execution

        Returns
        -------
            An execution result object
        """
        _set_ilamb3_options(
            dataset_registry_manager[self.region_masks] if self.region_masks is not None else None
        )
        # In ILAMB, scalars are saved in CSV files in the output directory. To
        # be compatible with the REF system we will need to add the metadata
        # that is associated with the execution group, called the selector.
        df = _load_csv_and_merge(definition.output_directory)
        selectors = _get_selectors(definition.datasets)

        # TODO: Fix reference data once we are using the obs4MIPs dataset
        dataset_source = self.name.split("-")[1] if "-" in self.name else "None"
        common_dimensions = {**selectors, "reference_source_id": dataset_source}
        for key, value in common_dimensions.items():
            df[key] = value
        metric_bundle = CMECMetric.model_validate(_build_cmec_bundle(df))

        # Add each png file plot to the output.
        output_bundle = CMECOutput.create_template()
        for plotfile in sorted(definition.output_directory.glob("*.png")):
            relative_path = str(definition.as_relative_path(plotfile))
            caption, figure_dimensions = _caption_from_filename(plotfile, common_dimensions)

            output_bundle[OutputCV.PLOTS.value][relative_path] = {
                OutputCV.FILENAME.value: relative_path,
                OutputCV.LONG_NAME.value: caption,
                OutputCV.DESCRIPTION.value: "",
                OutputCV.DIMENSIONS.value: figure_dimensions,
            }

        # Register the scalar CSV files and the netCDF time-trace files in the data section so
        # they are persisted with the execution outputs and captured in the regression baseline;
        # build_execution_result re-reads them to reconstruct the metrics and series.
        _register_data_outputs(output_bundle, definition)

        # Add the html page to the output
        index_html = definition.to_output_path("index.html")
        if index_html.exists():
            relative_path = str(definition.as_relative_path(index_html))
            output_bundle[OutputCV.HTML.value][relative_path] = {
                OutputCV.FILENAME.value: relative_path,
                OutputCV.LONG_NAME.value: "Results page",
                OutputCV.DESCRIPTION.value: "Page displaying scalars and plots from the ILAMB execution.",
                OutputCV.DIMENSIONS.value: common_dimensions,
            }
            output_bundle[OutputCV.INDEX.value] = relative_path

        # Add series to the output based on the time traces we find in the
        # output files
        series = _build_series(definition.output_directory, dataset_source, common_dimensions)

        provenance = build_ilamb_provenance(definition)
        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=output_bundle,
            cmec_metric_bundle=metric_bundle,
            series=series,
            provenance=provenance,
            citations=[*reference_citations(provenance), *ILAMB_CITATIONS],
        )


def _caption_from_filename(filename: Path, common_dimensions: dict[str, str]) -> tuple[str, dict[str, str]]:
    source, region, plot = filename.stem.split("_")
    if region.lower() in {"none", "nan", "<na>"}:
        region = "None"
    plot_texts = {
        "bias": "bias",
        "biasscore": "bias score",
        "cycle": "annual cycle",
        "cyclescore": "annual cycle score",
        "mean": "period mean",
        "rmse": "RMSE",
        "rmsescore": "RMSE score",
        "shift": "shift in maximum month",
        "tmax": "maxmimum month",
        "trace": "regional mean",
        "taylor": "Taylor diagram",
        "distribution": "distribution",
        "response": "response",
    }
    # Name of statistics dimension in CMEC output
    plot_statistics = {
        "bias": "Bias",
        "biasscore": "Bias score",
        "cycle": "Annual cycle",
        "cyclescore": "Annual cycle score",
        "mean": "Period Mean",
        "rmse": "RMSE",
        "rmsescore": "RMSE score",
        "shift": "Shift in maximum month",
        "tmax": "Maximum month",
        "trace": "Regional mean",
        "taylor": "Taylor diagram",
        "distribution": "Distribution",
        "response": "Response",
    }
    figure_dimensions = {
        "region": region,
    }
    plot_option = None
    # Some plots have options appended with a dash (distribution-pr, response-tas)
    if "-" in plot:
        plot, plot_option = plot.split("-", 1)

    if plot not in plot_texts:
        return "", figure_dimensions

    # Build the caption
    caption = f"The {plot_texts.get(plot)}"
    if plot_option is not None:
        caption += f" of {plot_option}"
    if source != "None":
        caption += f" for {'the reference data' if source == 'Reference' else source}"
    if region.lower() != "none":
        caption += f" over the {ilr.Regions().get_name(region)} region."

    # Use the statistic dimension to determine what is being plotted
    if plot_statistics.get(plot) is not None:
        figure_dimensions["statistic"] = plot_statistics[plot]
        if plot_option is not None:
            figure_dimensions["statistic"] += f"|{plot_option}"

    # Reference plots carry the reference identity, not a model source_id.
    if source == "Reference":
        figure_dimensions["kind"] = "reference"
        figure_dimensions["reference_source_id"] = common_dimensions.get("reference_source_id", "None")
    else:
        figure_dimensions = {**common_dimensions, **figure_dimensions}

    return caption, figure_dimensions

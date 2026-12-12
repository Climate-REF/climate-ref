from pathlib import Path
from typing import Any

import xarray as xr

from climate_ref_core.constraints import AddSupplementaryDataset, RequireContiguousTimerange
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.diagnostics import (
    DataRequirement,
    Diagnostic,
    ExecutionDefinition,
    ExecutionResult,
)
from climate_ref_core.esgf import CMIP6Request, CMIP7Request
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput
from climate_ref_core.testing import TestCase, TestDataSpecification


def calculate_annual_mean_timeseries(input_files: list[Path]) -> xr.Dataset:
    """
    Calculate the annual mean timeseries for a dataset.

    While this function is implemented here,
    in most cases the diagnostic calculation will be in the underlying benchmarking package.
    How the diagnostic is calculated is up to the provider.

    Parameters
    ----------
    input_files
        List of input files to calculate the annual mean timeseries.

        This dataset may consist of multiple data files.

    Returns
    -------
    :
        The annual mean timeseries of the dataset
    """
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    xr_ds = xr.open_mfdataset(
        input_files,
        combine="by_coords",
        chunks=None,
        decode_times=time_coder,
        data_vars="all",
        compat="no_conflicts",
    )

    # For small inputs, building a Dask graph for every year costs more than
    # the reduction. Bound the eager path by decoded size, not compressed file size.
    if xr_ds.nbytes <= 32 * 1024**2:
        xr_ds.load()

    annual_mean = xr_ds.resample(time="YS").mean()

    # Drop time_bnds before weighted mean to avoid dtype=object division error
    # (resample+mean turns datetime bounds into object arrays)
    if "time_bnds" in annual_mean:
        annual_mean = annual_mean.drop_vars("time_bnds")

    return annual_mean.weighted(xr_ds.areacella.fillna(0)).mean(dim=["lat", "lon"], keep_attrs=True)


def format_cmec_output_bundle(dataset: xr.Dataset) -> dict[str, Any]:
    """
    Create a simple CMEC output bundle for the dataset.

    Parameters
    ----------
    dataset
        Processed dataset

    Returns
    -------
        A CMEC output bundle ready to be written to disk
    """
    cmec_output = CMECOutput.create_template()

    # Register the NetCDF output to persists it from an execution.
    # The `data` section holds non-plot output files.
    cmec_output["data"]["annual_mean_timeseries"] = {
        "filename": "annual_mean_global_mean_timeseries.nc",
        "long_name": "Annual Mean Global Mean Timeseries",
        "description": "Area-weighted annual mean global mean timeseries for the input variable.",
    }

    CMECOutput.model_validate(cmec_output)

    return cmec_output


def format_cmec_metric_bundle(dataset: xr.Dataset) -> dict[str, Any]:
    """
    Create a simple CMEC diagnostic bundle for the dataset.

    Parameters
    ----------
    dataset
        Processed dataset

    Returns
    -------
        A CMEC diagnostic bundle ready to be written to disk
    """
    # TODO: Check how timeseries data are generally serialised
    #
    # Only DIMENSIONS, json_structure, and RESULTS are the keywords,
    # other keys are derived from dimensions in json_structure and
    # the values of dictionaries in DIMENSIONS with the dimension
    # names as their keys. The order of keys of RESULTS shall
    # the order of their dimensions in the json_structure

    cmec_metric = {
        "DIMENSIONS": {
            "json_structure": [
                "region",
                "metric",
                "statistic",
            ],
            "region": {"global": {}},
            "metric": {"tas": {}, "pr": {}},
            "statistic": {"rmse": {}, "mb": {}},
        },
        "RESULTS": {
            "global": {"tas": {"rmse": 0, "mb": 0}, "pr": {"rmse": 0, "mb": 0}},
        },
    }

    CMECMetric.model_validate(cmec_metric)

    return cmec_metric


class GlobalMeanTimeseries(Diagnostic):
    """
    Calculate the annual mean global mean timeseries for a dataset.

    Supports both CMIP6 and CMIP7 datasets via alternative data requirements.
    """

    name = "Global Mean Timeseries"
    slug = "global-mean-timeseries"

    # This is an "OR" condition between the two options.
    # The diagnostic can be executed if either of these data requirements are met.
    data_requirements = (
        # Option 1: CMIP6 data
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP6,
                filters=(FacetFilter(facets={"variable_id": ("tas", "rsut")}),),
                group_by=("source_id", "variable_id", "experiment_id", "variant_label"),
                constraints=(
                    RequireContiguousTimerange(group_by=("instance_id",)),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6),
                ),
            ),
        ),
        # Option 2: CMIP7 data
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP7,
                filters=(FacetFilter(facets={"variable_id": ("tas", "rsut")}),),
                group_by=("source_id", "variable_id", "experiment_id", "variant_label"),
                constraints=(
                    RequireContiguousTimerange(group_by=("instance_id",)),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7),
                ),
            ),
        ),
    )
    facets = ("source_id", "variable_id", "experiment_id", "variant_label", "region", "metric", "statistic")

    test_data_spec = TestDataSpecification(
        test_cases=(
            TestCase(
                name="default",
                description="Historical tas from ACCESS-ESM1-5 with cell areas",
                requests=(
                    CMIP6Request(
                        slug="example-tas",
                        facets={
                            "source_id": "ACCESS-ESM1-5",
                            "experiment_id": "historical",
                            "variable_id": "tas",
                            "member_id": "r1i1p1f1",
                            "table_id": "Amon",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                    CMIP6Request(
                        slug="example-areacella",
                        facets={
                            "source_id": "ACCESS-ESM1-5",
                            "experiment_id": "historical",
                            "variable_id": "areacella",
                            "member_id": "r1i1p1f1",
                            "table_id": "fx",
                        },
                    ),
                ),
            ),
            TestCase(
                name="cmip7",
                description="CMIP7 test case with historical tas from ACCESS-ESM1-6",
                requests=(
                    CMIP7Request(
                        slug="example-tas-cmip7",
                        facets={
                            "source_id": "ACCESS-ESM1-6",
                            "experiment_id": "historical",
                            "variable_id": "tas",
                            "branding_suffix": "tavg-h2m-hxy-u",
                            "variant_label": "r1i1p1f1",
                            "frequency": "mon",
                            "region": "glb",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                    CMIP7Request(
                        slug="example-areacella-cmip7",
                        facets={
                            "source_id": "ACCESS-ESM1-6",
                            "experiment_id": "historical",
                            "variable_id": "areacella",
                            "branding_suffix": "ti-u-hxy-u",
                            "variant_label": "r1i1p1f1",
                            "frequency": "fx",
                            "region": "glb",
                        },
                    ),
                ),
            ),
        ),
    )

    def _get_source_type(self, definition: ExecutionDefinition) -> SourceDatasetType:
        """Determine which source type is present in the datasets."""
        if SourceDatasetType.CMIP7 in definition.datasets:
            return SourceDatasetType.CMIP7
        return SourceDatasetType.CMIP6

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Run a diagnostic.

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        """
        source_type = self._get_source_type(definition)
        input_datasets = definition.datasets[source_type]

        result = calculate_annual_mean_timeseries(input_files=input_datasets.path.to_list())
        # Drop time_bnds to avoid xarray cftime bounds encoding regression (xarray >= 2025.11.0)
        if "time_bnds" in result:
            result = result.drop_vars("time_bnds")
        result.to_netcdf(definition.output_directory / "annual_mean_global_mean_timeseries.nc")

    def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult:
        """
        Create a result object from the output of the diagnostic.
        """
        time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
        ds = xr.open_dataset(
            definition.output_directory / "annual_mean_global_mean_timeseries.nc", decode_times=time_coder
        )

        source_type = self._get_source_type(definition)
        input_selectors = definition.datasets[source_type].selector_dict()

        cmec_metric_bundle = CMECMetric(**format_cmec_metric_bundle(ds)).prepend_dimensions(
            {
                "source_id": input_selectors["source_id"],
                "variable_id": input_selectors["variable_id"],
                "experiment_id": input_selectors["experiment_id"],
                "variant_label": input_selectors["variant_label"],
            }
        )

        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=format_cmec_output_bundle(ds),
            cmec_metric_bundle=cmec_metric_bundle,
        )

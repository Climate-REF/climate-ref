import copy
from pathlib import Path

import numpy as np
import pandas
import xarray

from climate_ref_core.catalog import Catalog
from climate_ref_core.constraints import (
    AddSupplementaryDataset,
    PartialDateTime,
    RequireTimerange,
    SelectSingleGrid,
)
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement, ExecutionDefinition
from climate_ref_core.esgf import CMIP6Request, CMIP7Request, Obs4MIPsRequest
from climate_ref_core.metric_values.typing import FileDefinition, SeriesDefinition
from climate_ref_core.pycmec.metric import CMECMetric, MetricCV
from climate_ref_core.pycmec.output import CMECOutput
from climate_ref_core.testing import TestCase, TestDataSpecification
from climate_ref_esmvaltool.diagnostics.base import ESMValToolDiagnostic, fillvalues_to_nan
from climate_ref_esmvaltool.recipe import dataframe_to_recipe
from climate_ref_esmvaltool.types import MetricBundleArgs, OutputBundleArgs, Recipe

ANNUAL_CYCLE_DIAGNOSTICS = (
    ("hus", "specific_humidity_annual_cycle"),
    ("pr", "precipitation_annual_cycle"),
    ("psl", "sea_level_pressure_annual_cycle"),
    ("tas", "near-surface_air_temperature_annual_cycle"),
    ("ua", "eastward_wind_annual_cycle"),
)

TIMESERIES_DIAGNOSTICS = (
    ("hus", "specific_humidity"),
    ("pr", "precipitation"),
    ("psl", "sea_level_pressure"),
    ("tas", "near-surface_air_temperature"),
    ("ua", "eastward_wind"),
)


def _region_to_filename(region: str) -> str:
    """Convert a region name to the format used in ESMValTool output filenames."""
    return region.replace(".", "-").replace("/", "-").replace("&", "-")


REGIONS = (
    "Arabian-Peninsula",
    "Arabian-Sea",
    "Arctic-Ocean",
    "Bay-of-Bengal",
    "C.Australia",
    "C.North-America",
    "Caribbean",
    "Central-Africa",
    "E.Antarctica",
    "E.Asia",
    "E.Australia",
    "E.C.Asia",
    "E.Europe",
    "E.North-America",
    "E.Siberia",
    "E.Southern-Africa",
    "Equatorial.Atlantic-Ocean",
    "Equatorial.Indic-Ocean",
    "Equatorial.Pacific-Ocean",
    "Greenland/Iceland",
    "Madagascar",
    "Mediterranean",
    "N.Atlantic-Ocean",
    "N.Australia",
    "N.Central-America",
    "N.E.North-America",
    "N.E.South-America",
    "N.Eastern-Africa",
    "N.Europe",
    "N.Pacific-Ocean",
    "N.South-America",
    "N.W.North-America",
    "N.W.South-America",
    "New-Zealand",
    "Russian-Arctic",
    "Russian-Far-East",
    "S.Asia",
    "S.Atlantic-Ocean",
    "S.Australia",
    "S.Central-America",
    "S.E.Asia",
    "S.E.South-America",
    "S.Eastern-Africa",
    "S.Indic-Ocean",
    "S.Pacific-Ocean",
    "S.South-America",
    "S.W.South-America",
    "Sahara",
    "South-American-Monsoon",
    "Southern-Ocean",
    "Tibetan-Plateau",
    "W.Antarctica",
    "W.C.Asia",
    "W.North-America",
    "W.Siberia",
    "W.Southern-Africa",
    "West&Central-Europe",
    "Western-Africa",
)


class RegionalHistoricalAnnualCycle(ESMValToolDiagnostic):
    """
    Plot regional historical annual cycle of climate variables.
    """

    name = "Regional historical annual cycle of climate variables"
    slug = "regional-historical-annual-cycle"
    base_recipe = "ref/recipe_ref_annual_cycle_region.yml"
    version = 3

    variables = (
        "hus",
        "pr",
        "psl",
        "tas",
        "ua",
    )

    data_requirements = (
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP6,
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": variables,
                            "experiment_id": ("historical", "esm-hist"),
                            "table_id": "Amon",
                        },
                    ),
                ),
                group_by=("source_id", "experiment_id", "member_id", "grid_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP7,
                filters=(
                    FacetFilter(
                        facets={
                            "branded_variable": (
                                "hus_tavg-p19-hxy-u",
                                "pr_tavg-u-hxy-u",
                                "psl_tavg-u-hxy-u",
                                "tas_tavg-h2m-hxy-u",
                                "ua_tavg-p19-hxy-air",
                            ),
                            "experiment_id": ("historical", "esm-hist"),
                            "frequency": "mon",
                        },
                    ),
                ),
                # CMIP7 puts variables on different grid labels (e.g. ACCESS-ESM1-6 hus on g110,
                # pr on g115), so they are grouped across grids, one grid per variable.
                group_by=("source_id", "experiment_id", "variant_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                    SelectSingleGrid(group_by=("source_id", "experiment_id", "variant_label", "variable_id")),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.obs4MIPs,
                fallback_source_types=(SourceDatasetType.obs4REF,),
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": (
                                "psl",
                                "ua",
                            ),
                            "source_id": "ERA-5",
                            "frequency": "mon",
                        },
                    ),
                ),
                group_by=("source_id",),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                ),
                # TODO: Add obs4MIPs datasets once available and working:
                #
                # obs4MIPs dataset that cannot be ingested (https://github.com/Climate-REF/climate-ref/issues/260):
                # - GPCP-V2.3: pr
                #
                # Not yet available on obs4MIPs:
                # - ERA5: hus
                # - HadCRUT5_ground_5.0.1.0-analysis: tas
            ),
        ),
    )

    test_data_spec = TestDataSpecification(
        test_cases=(
            TestCase(
                name="cmip6",
                description="Test with CMIP6 data.",
                requests=(
                    CMIP6Request(
                        slug="cmip6",
                        facets={
                            "experiment_id": ["historical"],
                            "frequency": ["fx", "mon"],
                            "source_id": "CanESM5",
                            "variable_id": ["areacella", *variables],
                        },
                        remove_ensembles=True,
                        time_span=("1980", "2009"),
                    ),
                ),
            ),
            TestCase(
                name="cmip7",
                description="Test with CMIP7 data.",
                requests=(
                    CMIP7Request(
                        slug="cmip7",
                        facets={
                            "experiment_id": ["historical"],
                            "source_id": "ACCESS-ESM1-6",
                            "variable_id": list(variables),
                            "branding_suffix": [
                                "tavg-h2m-hxy-u",
                                "tavg-p19-hxy-air",
                                "tavg-p19-hxy-u",
                                "tavg-u-hxy-u",
                            ],
                            "variant_label": "r1i1p1f1",
                            "frequency": "mon",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                        time_span=("1980-01", "2009-12"),
                    ),
                    # fx files are time-independent and thus cannot be filtered by time_span,
                    # so they are fetched separately.
                    CMIP7Request(
                        slug="cmip7-fx",
                        facets={
                            "experiment_id": ["historical"],
                            "source_id": "ACCESS-ESM1-6",
                            "variable_id": ["areacella"],
                            "branding_suffix": ["ti-u-hxy-u"],
                            "variant_label": "r1i1p1f1",
                            "frequency": "fx",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                    ),
                ),
            ),
            TestCase(
                name="obs4mips",
                description="Test with obs4MIPs data.",
                requests=(
                    Obs4MIPsRequest(
                        slug="obs4mips",
                        facets={
                            "source_id": "ERA-5",
                            "variable_id": [
                                "psl",
                                "ua",
                            ],
                        },
                        remove_ensembles=False,
                        time_span=("1980", "2009"),
                    ),
                ),
            ),
        ),
    )

    facets = ()
    files = tuple(
        FileDefinition(
            file_pattern=f"plots/{diag_name}/figures/annual_cycle_*_{_region_to_filename(region)}.png",
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean",
            },
        )
        for var_name, diag_name in ANNUAL_CYCLE_DIAGNOSTICS
        for region in REGIONS
    )
    series = tuple(
        SeriesDefinition(
            file_pattern=f"work/{diag_name}/figures/annual_cycle_*_{_region_to_filename(region)}.nc",
            sel={"dim0": 0},  # Each file holds a single dataset (its label is in the filename).
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean",
            },
            values_name=var_name,
            index_name="month_number",
            attributes=[],
        )
        for var_name, diag_name in ANNUAL_CYCLE_DIAGNOSTICS
        for region in REGIONS
    )

    @staticmethod
    def update_recipe(
        recipe: Recipe,
        input_files: dict[SourceDatasetType, pandas.DataFrame],
    ) -> None:
        """Update the recipe."""
        # Extra datasets that are not published as obs4MIPs.
        extra_datasets: dict[str, list[dict[str, str | int]]] = {
            "tas": [
                {
                    "dataset": "HadCRUT5",
                    "project": "OBS",
                    "tier": 2,
                    "type": "ground",
                    "version": "5.0.1.0-analysis",
                },
            ],
            "pr": [
                {
                    "dataset": "GPCP-V2.3",
                    "project": "obs4MIPs",
                },
            ],
            "hus": [
                {
                    "dataset": "ERA5",
                    "project": "native6",
                    "tier": 3,
                    "type": "reanaly",
                    "version": "v1",
                },
            ],
        }

        # Remove the unused regions alias.
        recipe.pop("regions")
        # Update the dataset.
        recipe.pop("datasets")
        recipe_variables = dataframe_to_recipe(next(iter(input_files.values())))
        source_type = next(iter(input_files.keys()))
        project = str(source_type).split(".")[1]
        for diagnostic_name, diagnostic in dict(recipe["diagnostics"]).items():
            for variable_group, variable in dict(diagnostic["variables"]).items():
                short_name = variable_group.split("_")[0]
                datasets = []
                if short_name in recipe_variables:
                    dataset = copy.deepcopy(recipe_variables[short_name]["additional_datasets"][0])
                    dataset.pop("timerange", None)
                    datasets.append(dataset)
                if project == "obs4MIPs" and short_name in extra_datasets:
                    datasets.extend(copy.deepcopy(extra_datasets[short_name]))
                if datasets:
                    variable["additional_datasets"] = datasets
                else:
                    # If no data is available for a diagnostic, skip it.
                    recipe["diagnostics"].pop(diagnostic_name)
                    continue
            for script_settings in diagnostic["scripts"].values():
                if project == "obs4MIPs":
                    label = "{dataset}"
                else:
                    label = "{dataset}_{ensemble}_{grid}"
                script_settings["plot_filename"] = f"{{plot_type}}_{{real_name}}_{label}_{{shape_id}}"
                for plot_settings in script_settings["plots"].values():
                    plot_settings["plot_kwargs"]["default"]["label"] = label


class RegionalHistoricalTimeSeries(RegionalHistoricalAnnualCycle):
    """
    Plot regional historical mean and anomaly of climate variables.
    """

    name = "Regional historical mean and anomaly of climate variables"
    slug = "regional-historical-timeseries"
    base_recipe = "ref/recipe_ref_timeseries_region.yml"
    version = 3

    variables = (
        "hus",
        "pr",
        "psl",
        "tas",
        "ua",
    )

    # The committed series.json scales with variables x regions x timesteps, so the full
    # variable set over all AR6 regions produced a ~12 MB blob. The cmip6 regression fixture
    # is therefore cut down on two axes that do not affect production: ``test_variables``
    # (a representative variable subset, applied via the test request below) and
    # ``test_regions`` (a few regions, applied in reduce_recipe_for_regression_fixture).
    test_variables = (
        "pr",
        "tas",
    )
    test_regions = (
        "Arctic-Ocean",
        "C.North-America",
        "Mediterranean",
    )

    data_requirements = (
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP6,
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": variables,
                            "experiment_id": ("historical", "esm-hist"),
                            "table_id": "Amon",
                        },
                    ),
                ),
                group_by=("source_id", "experiment_id", "member_id", "grid_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2014, 12),
                    ),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP7,
                filters=(
                    FacetFilter(
                        facets={
                            "branded_variable": (
                                "hus_tavg-p19-hxy-u",
                                "pr_tavg-u-hxy-u",
                                "psl_tavg-u-hxy-u",
                                "tas_tavg-h2m-hxy-u",
                                "ua_tavg-p19-hxy-air",
                            ),
                            "experiment_id": ("historical", "esm-hist"),
                            "frequency": "mon",
                            "region": "glb",
                        },
                    ),
                ),
                # CMIP7 puts variables on different grid labels (e.g. ACCESS-ESM1-6 hus on g110,
                # pr on g115), so they are grouped across grids, one grid per variable.
                group_by=("source_id", "experiment_id", "variant_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2014, 12),
                    ),
                    SelectSingleGrid(group_by=("source_id", "experiment_id", "variant_label", "variable_id")),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.obs4MIPs,
                fallback_source_types=(SourceDatasetType.obs4REF,),
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": (
                                "psl",
                                "ua",
                            ),
                            "source_id": "ERA-5",
                            "frequency": "mon",
                        },
                    ),
                ),
                group_by=("source_id",),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2014, 12),
                    ),
                ),
                # TODO: Add obs4MIPs datasets once available and working:
                #
                # obs4MIPs dataset that cannot be ingested (https://github.com/Climate-REF/climate-ref/issues/260):
                # - GPCP-V2.3: pr
                #
                # Not yet available on obs4MIPs:
                # - ERA5: hus
                # - HadCRUT5_ground_5.0.1.0-analysis: tas
            ),
        ),
    )

    test_data_spec = TestDataSpecification(
        test_cases=(
            TestCase(
                name="cmip6",
                description="Test with CMIP6 data.",
                requests=(
                    CMIP6Request(
                        slug="cmip6",
                        facets={
                            "experiment_id": ["historical"],
                            "frequency": ["fx", "mon"],
                            "source_id": "CanESM5",
                            # Subset to keep the committed series.json small; see ``test_variables``
                            # (regions are likewise reduced in reduce_recipe_for_regression_fixture).
                            "variable_id": ["areacella", *test_variables],
                        },
                        remove_ensembles=True,
                        time_span=("1980", "2014"),
                    ),
                ),
            ),
            TestCase(
                name="cmip7",
                description="Test with CMIP7 data.",
                requests=(
                    CMIP7Request(
                        slug="cmip7",
                        facets={
                            "experiment_id": ["historical"],
                            "source_id": "ACCESS-ESM1-6",
                            # Subset to keep the committed series.json small; see ``test_variables``
                            # (regions are likewise reduced in reduce_recipe_for_regression_fixture).
                            "variable_id": list(test_variables),
                            "branding_suffix": [
                                "tavg-h2m-hxy-u",
                                "tavg-u-hxy-u",
                            ],
                            "variant_label": "r1i1p1f1",
                            "frequency": "mon",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                        time_span=("1980-01", "2014-12"),
                    ),
                    # fx files are time-independent and thus cannot be filtered by time_span,
                    # so they are fetched separately.
                    CMIP7Request(
                        slug="cmip7-fx",
                        facets={
                            "experiment_id": ["historical"],
                            "source_id": "ACCESS-ESM1-6",
                            "variable_id": ["areacella"],
                            "branding_suffix": ["ti-u-hxy-u"],
                            "variant_label": "r1i1p1f1",
                            "frequency": "fx",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                    ),
                ),
            ),
            TestCase(
                name="obs4mips",
                description="Test with obs4MIPs data.",
                requests=(
                    Obs4MIPsRequest(
                        slug="obs4mips",
                        facets={
                            "source_id": "ERA-5",
                            "variable_id": [
                                "psl",
                                "ua",
                            ],
                        },
                        remove_ensembles=False,
                        time_span=("1980", "2014"),
                    ),
                ),
            ),
        ),
    )

    files = tuple(
        FileDefinition(
            file_pattern=(f"plots/{diag_name}/figures/timeseries_*_{_region_to_filename(region)}.png"),
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean",
            },
        )
        for var_name, diag_name in TIMESERIES_DIAGNOSTICS
        for region in REGIONS
    ) + tuple(
        FileDefinition(
            file_pattern=(
                f"plots/{diag_name}_anomalies/figures/timeseries_*_{_region_to_filename(region)}.png"
            ),
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean anomaly",
            },
        )
        for var_name, diag_name in TIMESERIES_DIAGNOSTICS
        for region in REGIONS
    )
    series = tuple(
        SeriesDefinition(
            file_pattern=(f"work/{diag_name}/figures/timeseries_*_{_region_to_filename(region)}.nc"),
            sel={"dim0": 0},
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean",
            },
            values_name=var_name,
            index_name="time",
            attributes=[],
        )
        for var_name, diag_name in TIMESERIES_DIAGNOSTICS
        for region in REGIONS
    ) + tuple(
        SeriesDefinition(
            file_pattern=(
                f"work/{diag_name}_anomalies/figures/timeseries_*_{_region_to_filename(region)}.nc"
            ),
            sel={"dim0": 0},
            dimensions={
                "region": region,
                "variable_id": var_name,
                "statistic": "mean anomaly",
            },
            values_name=var_name,
            index_name="time",
            attributes=[],
        )
        for var_name, diag_name in TIMESERIES_DIAGNOSTICS
        for region in REGIONS
    )

    def reduce_recipe_for_regression_fixture(
        self,
        recipe: Recipe,
        definition: ExecutionDefinition,
    ) -> None:
        """Restrict the AR6 regions to ``test_regions`` for regression-fixture runs only.

        The committed series.json has one entry per (variable, region, statistic), so the
        full 58-region set makes the bundle very large. Production runs (whose execution key
        is not a ``test-`` fixture key) are left untouched and still process all regions.
        """
        if not definition.key.startswith("test-"):
            return
        keep = list(self.test_regions)
        for preprocessor in recipe.get("preprocessors", {}).values():
            if not isinstance(preprocessor, dict):
                continue
            extract_shape = preprocessor.get("extract_shape")
            if isinstance(extract_shape, dict) and isinstance(extract_shape.get("ids"), dict):
                extract_shape["ids"]["Name"] = keep


class RegionalHistoricalTrend(ESMValToolDiagnostic):
    """
    Plot regional historical trend of climate variables.
    """

    name = "Regional historical trend of climate variables"
    slug = "regional-historical-trend"
    base_recipe = "ref/recipe_ref_trend_regions.yml"
    version = 3

    variables = (
        "hus",
        "pr",
        "psl",
        "tas",
        "ua",
    )

    data_requirements = (
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP6,
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": variables,
                            "experiment_id": ("historical", "esm-hist"),
                            "table_id": "Amon",
                        },
                    ),
                ),
                group_by=("source_id", "experiment_id", "member_id", "grid_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.CMIP7,
                filters=(
                    FacetFilter(
                        facets={
                            "branded_variable": (
                                "hus_tavg-p19-hxy-u",
                                "pr_tavg-u-hxy-u",
                                "psl_tavg-u-hxy-u",
                                "tas_tavg-h2m-hxy-u",
                                "ua_tavg-p19-hxy-air",
                            ),
                            "experiment_id": ("historical", "esm-hist"),
                            "frequency": "mon",
                        },
                    ),
                ),
                group_by=("source_id", "experiment_id", "variant_label"),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                    SelectSingleGrid(group_by=("source_id", "experiment_id", "variant_label", "variable_id")),
                    AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7),
                ),
            ),
        ),
        (
            DataRequirement(
                source_type=SourceDatasetType.obs4MIPs,
                fallback_source_types=(SourceDatasetType.obs4REF,),
                filters=(
                    FacetFilter(
                        facets={
                            "variable_id": (
                                "psl",
                                "tas",
                                "ua",
                            ),
                            "source_id": "ERA-5",
                            "frequency": "mon",
                        },
                    ),
                ),
                group_by=("source_id",),
                constraints=(
                    RequireTimerange(
                        group_by=("instance_id",),
                        start=PartialDateTime(1980, 1),
                        end=PartialDateTime(2009, 12),
                    ),
                ),
                # TODO: Add obs4MIPs datasets once available and working:
                #
                # obs4MIPs dataset that cannot be ingested (https://github.com/Climate-REF/climate-ref/issues/260):
                # - GPCP-V2.3: pr
                #
                # Not yet available on obs4MIPs:
                # - ERA5: hus, pr
                # - HadCRUT5_ground_5.0.1.0-analysis: tas
            ),
        ),
    )

    test_data_spec = TestDataSpecification(
        test_cases=(
            TestCase(
                name="cmip6",
                description="Test with CMIP6 data.",
                requests=(
                    CMIP6Request(
                        slug="cmip6",
                        facets={
                            "experiment_id": ["historical"],
                            "frequency": ["fx", "mon"],
                            "source_id": "CanESM5",
                            "variable_id": ["areacella", *variables],
                        },
                        remove_ensembles=True,
                        time_span=("1980", "2009"),
                    ),
                ),
            ),
            TestCase(
                name="cmip7",
                description="Test with CMIP7 data.",
                requests=(
                    CMIP7Request(
                        slug="cmip7",
                        facets={
                            "experiment_id": ["historical"],
                            "source_id": "UKESM1-3-LL",
                            "variable_id": list(variables),
                            "branding_suffix": [
                                "tavg-h2m-hxy-u",
                                "tavg-p19-hxy-air",
                                "tavg-p19-hxy-u",
                                "tavg-u-hxy-u",
                            ],
                            "variant_label": "r1i1p1f2",
                            "frequency": "mon",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                        time_span=("1980-01", "2009-12"),
                    ),
                    # fx files are time-independent and thus cannot be filtered by time_span,
                    # so they are fetched separately.
                    CMIP7Request(
                        slug="cmip7-fx",
                        facets={
                            "experiment_id": "historical",
                            "source_id": "UKESM1-3-LL",
                            "variable_id": ["areacella"],
                            "branding_suffix": ["ti-u-hxy-u"],
                            "variant_label": "r1i1p1f2",
                            "frequency": "fx",
                            "region": "glb",
                        },
                        remove_ensembles=True,
                    ),
                ),
            ),
            TestCase(
                name="obs4mips",
                description="Test with obs4MIPs data.",
                requests=(
                    Obs4MIPsRequest(
                        slug="obs4mips",
                        facets={
                            "source_id": "ERA-5",
                            "variable_id": [
                                "psl",
                                "tas",
                                "ua",
                            ],
                        },
                        remove_ensembles=False,
                        time_span=("1980", "2009"),
                    ),
                ),
            ),
        ),
    )

    facets = (
        "experiment_id",
        "grid_label",
        "member_id",
        "variant_label",
        "source_id",
        "variable_id",
        "region",
        "metric",
    )
    files = tuple(
        FileDefinition(
            file_pattern=f"plots/{var_name}_trends/plot/seaborn_barplot.png",
            dimensions={
                "variable_id": var_name,
                "statistic": "trend",
            },
        )
        for var_name in ("hus200", "pr", "psl", "tas", "ua200")
    ) + tuple(
        FileDefinition(
            file_pattern=f"work/{var_name}_trends/plot/seaborn_barplot.nc",
            dimensions={
                "variable_id": var_name,
                "statistic": "trend",
            },
        )
        for var_name in ("hus200", "pr", "psl", "tas", "ua200")
    )

    @staticmethod
    def update_recipe(
        recipe: Recipe,
        input_files: dict[SourceDatasetType, pandas.DataFrame],
    ) -> None:
        """Update the recipe."""
        # Extra datasets that are not published as CMIP6-style obs4MIPs.
        extra_datasets: dict[str, list[dict[str, str | int]]] = {
            "tas": [
                {
                    "dataset": "HadCRUT5",
                    "project": "OBS",
                    "tier": 2,
                    "type": "ground",
                    "version": "5.0.1.0-analysis",
                },
            ],
            "pr": [
                {
                    "dataset": "GPCP-V2.3",
                    "project": "obs4MIPs",
                },
                {
                    "dataset": "ERA5",
                    "project": "native6",
                    "type": "reanaly",
                    "tier": 3,
                    "version": "v1",
                },
            ],
            "hus": [
                {
                    "dataset": "ERA5",
                    "project": "native6",
                    "tier": 3,
                    "type": "reanaly",
                    "version": "v1",
                },
            ],
        }

        # Update the datasets.
        recipe.pop("datasets")
        recipe_variables = dataframe_to_recipe(next(iter(input_files.values())))
        source_type = next(iter(input_files.keys()))
        project = str(source_type).split(".")[1]
        for diagnostic_name, diagnostic in dict(recipe["diagnostics"]).items():
            for short_name, variable in dict(diagnostic["variables"]).items():
                datasets = []
                if short_name in recipe_variables:
                    dataset = recipe_variables[short_name]["additional_datasets"][0]
                    dataset.pop("timerange", None)
                    datasets.append(dataset)
                if project == "obs4MIPs" and short_name in extra_datasets:
                    datasets.extend(extra_datasets[short_name])
                if datasets:
                    variable["additional_datasets"] = datasets
                else:
                    # If no data is available for a diagnostic, skip it.
                    recipe["diagnostics"].pop(diagnostic_name)

        # Cropping makes Dask hold the area weights of every region in memory, about 125 GB for ERA-5.
        # It stays on for CMIP data, where the different rounding would change the results.
        if project == "obs4MIPs":
            for preprocessor in recipe["preprocessors"].values():
                preprocessor["extract_shape"]["crop"] = False

    @staticmethod
    def format_result(
        result_dir: Path,
        execution_dataset: Catalog,
        metric_args: MetricBundleArgs,
        output_args: OutputBundleArgs,
    ) -> tuple[CMECMetric, CMECOutput]:
        """Format the result."""
        metric_args[MetricCV.DIMENSIONS.value] = {
            "json_structure": ["variable_id", "region", "metric"],
            "variable_id": {},
            "region": {},
            "metric": {"trend": {}},
        }
        for file in result_dir.glob("work/*_trends/plot/seaborn_barplot.nc"):
            ds = xarray.open_dataset(file)
            dataset_collection = next(iter(execution_dataset.values()))
            for source_id in dataset_collection.source_id.unique():
                select = source_id == np.array([s.strip() for s in ds.dataset.values.astype(str).tolist()])
                # Some files hold only the extra reference datasets added in `update_recipe`.
                if not select.any():
                    continue
                selected = ds.isel(dim0=select)
                variable_id = next(iter(selected.data_vars.keys()))
                metric_args[MetricCV.DIMENSIONS.value]["variable_id"][variable_id] = {}
                metric_args[MetricCV.RESULTS.value][variable_id] = {}
                for region_value, trend_value in zip(
                    selected.shape_id.astype(str).values, fillvalues_to_nan(selected[variable_id].values)
                ):
                    region = region_value.strip()
                    trend = float(trend_value)
                    if region not in metric_args[MetricCV.DIMENSIONS.value]["region"]:
                        metric_args[MetricCV.DIMENSIONS.value]["region"][region] = {}
                    metric_args[MetricCV.RESULTS.value][variable_id][region] = {"trend": trend}

        return CMECMetric.model_validate(metric_args), CMECOutput.model_validate(output_args)

import json
import shlex
from pathlib import Path
from typing import Any

from loguru import logger

from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.diagnostics import (
    CommandLineDiagnostic,
    DataRequirement,
    ExecutionDefinition,
    ExecutionResult,
)
from climate_ref_core.esgf import CMIP6Request, CMIP7Request, RegistryRequest
from climate_ref_core.metric_values import SeriesMetricValue
from climate_ref_core.provenance import provenance_step, provider_agent, tool_activity
from climate_ref_core.pycmec.metric import remove_dimensions
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.testing import TestCase, TestDataSpecification
from climate_ref_pmp.pmp_driver import (
    PMP_RECONSTRUCTION_INPUTS,
    PMP_TOOL_PACKAGES,
    build_glob_pattern,
    build_pmp_command,
    build_pmp_provenance,
    get_model_source_type,
    pmp_activity_name,
    process_json_result,
)

# =================================================================
# PMP diagnostics support functions for the annual cycle diagnostic
# =================================================================

# CMIP7 branded variable names (from CMIP7 Data Request)
_BRANDED_VARIABLE_NAMES: dict[str, str] = {
    # Surface 2D variables
    "ts": "ts_tavg-u-hxy-u",
    "psl": "psl_tavg-u-hxy-u",
    "pr": "pr_tavg-u-hxy-u",
    "rlds": "rlds_tavg-u-hxy-u",
    "rlus": "rlus_tavg-u-hxy-u",
    "rlut": "rlut_tavg-u-hxy-u",
    "rsds": "rsds_tavg-u-hxy-u",
    "rsdt": "rsdt_tavg-u-hxy-u",
    "rsus": "rsus_tavg-u-hxy-u",
    "rsut": "rsut_tavg-u-hxy-u",
    # Near-surface height variables
    "uas": "uas_tavg-h10m-hxy-u",
    "vas": "vas_tavg-h10m-hxy-u",
    # 3D atmospheric variables on pressure levels
    "ta": "ta_tavg-p19-hxy-air",
    "ua": "ua_tavg-p19-hxy-air",
    "va": "va_tavg-p19-hxy-air",
    "zg": "zg_tavg-p19-hxy-air",
}


def make_data_requirement(
    variable_id: str,
    obs_source: str,
) -> tuple[tuple[DataRequirement, DataRequirement], ...]:
    """
    Create data requirements for the annual cycle diagnostic.

    Returns a pair of (obs, model) DataRequirement tuples for each supported
    source type (CMIP6 and CMIP7).

    Parameters
    ----------
    variable_id : str
        The variable ID to filter the data requirement.
    obs_source : str
        The observation source ID to filter the data requirement.

    Returns
    -------
    tuple[tuple[DataRequirement, DataRequirement], ...]
        A tuple of (obs, model) DataRequirement pairs, one per source type.
    """
    obs_requirement = DataRequirement(
        source_type=SourceDatasetType.PMPClimatology,
        filters=(FacetFilter(facets={"source_id": (obs_source,), "variable_id": (variable_id,)}),),
        group_by=("variable_id", "source_id"),
    )

    cmip6_filters = (
        FacetFilter(
            facets={
                "frequency": "mon",
                "table_id": "Amon",
                "experiment_id": ("amip", "historical", "esm-hist", "hist-GHG"),
                "variable_id": (variable_id,),
            }
        ),
    )

    cmip7_filters = (
        FacetFilter(
            facets={
                "branded_variable": (_BRANDED_VARIABLE_NAMES[variable_id],),
                "experiment_id": ("amip", "historical", "esm-hist", "hist-GHG"),
                "frequency": "mon",
                "region": "glb",
            }
        ),
    )

    cmip6_requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=cmip6_filters,
        group_by=("variable_id", "source_id", "experiment_id", "member_id", "grid_label"),
    )
    cmip7_requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP7,
        filters=cmip7_filters,
        group_by=("variable_id", "source_id", "experiment_id", "variant_label", "grid_label"),
    )

    return (
        (obs_requirement, cmip6_requirement),
        (obs_requirement, cmip7_requirement),
    )


# PMP reports the annual cycle as 12 values ordered January to December.
_MONTH_INDEX: tuple[int, ...] = tuple(range(1, 13))


def _extract_monthly_series(results: dict[str, Any], level: str | None) -> list[SeriesMetricValue]:
    """
    Build a monthly series for every region and statistic that carries ``CalendarMonths``.

    Parameters
    ----------
    results : dict
        The ``RESULTS`` block, keyed by region then statistic.
    level : str or None
        The pressure level of the results, for 3D variables.

    Returns
    -------
    list
        One series per region and statistic pair.
    """
    series = []

    for region, region_values in results.items():
        if not isinstance(region_values, dict):
            continue
        for statistic, statistic_values in region_values.items():
            # The region level also holds an ``attributes`` block whose leaves are strings.
            if not isinstance(statistic_values, dict):
                continue
            months = statistic_values.get("CalendarMonths")
            if months is None:
                continue

            dimensions = {"region": region, "statistic": statistic}
            if level is not None:
                dimensions["level"] = level

            series.append(
                SeriesMetricValue(
                    dimensions=dimensions,
                    values=[float(value) for value in months],
                    index=list(_MONTH_INDEX),
                    index_name="month_number",
                )
            )

    return series


def _transform_results(data: dict[str, Any]) -> tuple[dict[str, Any], list[SeriesMetricValue]]:
    """
    Transform the executions dictionary to match the expected structure.

    Parameters
    ----------
    data : dict
        The original execution dictionary.

    Returns
    -------
    tuple
        The transformed executions dictionary and the monthly series extracted from it.
    """
    # Remove the model, reference, rip dimensions
    # These are later replaced with a REF-specific naming convention
    data = remove_dimensions(data, ["model", "reference", "rip"])

    raw_level = data.get("Variable", {}).get("level")
    level = None if raw_level is None else str(int(raw_level))
    series = _extract_monthly_series(data["RESULTS"], level)

    # The monthly values are captured as series, so drop them from the scalar bundle
    for region_values in data["RESULTS"].values():
        for statistic_values in region_values.values():
            if "CalendarMonths" in statistic_values:
                statistic_values.pop("CalendarMonths")

    # Remove the "CalendarMonths" key from the nested structure in "DIMENSIONS"
    data["DIMENSIONS"]["season"].pop("CalendarMonths")

    return data, series


def transform_results_files(results_files: list[Any]) -> tuple[list[Any], list[SeriesMetricValue]]:
    """
    Transform the results files to match the expected structure.

    Parameters
    ----------
    results_files : list
        List of result files to transform.

    Returns
    -------
    tuple
        List of transformed result files and the monthly series extracted from them.

    """
    if len(results_files) == 0:
        logger.warning("No results files provided for transformation.")
        return [], []

    transformed_results_files = []
    series: list[SeriesMetricValue] = []

    for results_file in results_files:
        # Rewrite the CMEC JSON file for compatibility
        with open(results_file) as f:
            results = json.load(f)
            results_transformed, file_series = _transform_results(results)
            series.extend(file_series)

        # Get the stem (filename without extension)
        stem = results_file.stem

        # Create the new filename
        results_file_transformed = results_file.with_name(f"{stem}_transformed.json")

        with open(results_file_transformed, "w") as f:
            # Write the transformed executions back to the file
            json.dump(results_transformed, f, indent=4)
            logger.debug(f"Transformed executions written to {results_file_transformed}")

        transformed_results_files.append(results_file_transformed)

    return transformed_results_files, series


def _update_top_level_keys(combined_results: dict[str, Any], data: dict[str, Any], levels: list[str]) -> None:
    if "DIMENSIONS" not in data:
        data["DIMENSIONS"] = {}

    top_level_keys = list(data.keys())
    top_level_keys.remove("RESULTS")

    json_structure = data.get("DIMENSIONS", {}).get("json_structure", {})
    json_structure = ["level", *json_structure]

    for key in top_level_keys:
        combined_results[key] = data[key]
        if key == "Variable":
            combined_results[key]["level"] = levels
        elif key == "DIMENSIONS":
            combined_results[key]["json_structure"] = json_structure
            if "level" not in combined_results[key]:
                combined_results[key]["level"] = {}
                for level in levels:
                    combined_results[key]["level"][level] = {}


def combine_results_files(results_files: list[Any], output_directory: str | Path) -> Path:
    """
    Combine multiple results files into a single file.

    Parameters
    ----------
    results_files : list
        List of result files to combine.
    output_directory : str or Path
        Directory where the combined file will be saved.

    Returns
    -------
    Path, list[str]
        The path to the combined results file and a list of levels found in the results files.
    """
    combined_results: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}
    combined_results["RESULTS"] = {}
    levels = []

    # Ensure output_directory is a Path object
    if isinstance(output_directory, str):
        output_directory = Path(output_directory)

    last_data = None
    for file in results_files:
        with open(file) as f:
            data = json.load(f)
            last_data = data
            level_key = str(int(data["Variable"]["level"]))
            levels.append(level_key)
            logger.debug(f"Processing file: {file}, level_key: {level_key}")
            # Insert the results into the combined_results dictionary
            if level_key not in combined_results["RESULTS"]:
                combined_results["RESULTS"][level_key] = data.get("RESULTS", {})

    if last_data is not None:
        _update_top_level_keys(combined_results, last_data, levels)

    # Ensure the output directory exists
    output_directory.mkdir(parents=True, exist_ok=True)

    # Create the combined file path
    combined_file_path = output_directory / "combined_results.json"

    with open(combined_file_path, "w") as f:
        json.dump(combined_results, f, indent=4)

    # return combined_file_path, levels
    return combined_file_path


# ===================================================
# PMP diagnostics main class: annual cycle diagnostic
# ===================================================

CLIMATOLOGY_STEP = "compute-climatology"
"""Name of the provenance step that computes the model climatology."""

METRICS_STEP = "compute-metrics"
"""Name of the provenance step that compares the model climatology with the reference climatology."""

OBS_DICT_FILENAME = "obs_dict.json"
"""File in the output directory that tells PMP's metrics driver where the reference climatology is."""


def _input_paths(definition: ExecutionDefinition, source_type: SourceDatasetType | None = None) -> list[str]:
    """
    Return the paths of the input files of a source type, for provenance.

    Without a source type, the model files are returned.
    A failure is logged and gives no paths, so that provenance never fails the execution.
    """
    try:
        if source_type is None:
            source_type = get_model_source_type(definition)
        return [str(path) for path in definition.datasets[source_type].datasets["path"]]
    except Exception:
        logger.opt(exception=True).warning(f"Could not list the {source_type} input files for provenance")
        return []


def _add_climatology_outputs(
    output_bundle: CMECOutput,
    definition: ExecutionDefinition,
    plots: list[Path],
    data: list[Path],
    dimensions: dict[str, str],
) -> None:
    """
    Register the model climatologies PMP computes before comparing them with the reference

    Parameters
    ----------
    output_bundle
        Output bundle the files are added to
    definition
        Definition of the diagnostic execution
    plots
        Quick-look plots of the climatologies, one per level of a 3D variable
    data
        Climatology files, named ``..._clims.<years>.<period>.<version>.nc``
    dimensions
        Dimensions shared by every climatology
    """
    for plot in plots:
        relative_path = str(definition.as_relative_path(plot))
        # A 3D variable is plotted per level, named like ``ta-200_...``
        _, _, level = plot.name.split("_", 1)[0].partition("-")
        output_bundle.update(
            OutputCV.PLOTS.value,
            short_name=plot.name,
            dict_content={
                OutputCV.FILENAME.value: relative_path,
                OutputCV.LONG_NAME.value: "Model climatology",
                OutputCV.DESCRIPTION.value: "Annual mean and seasonal means of the model",
                OutputCV.DIMENSIONS.value: {**dimensions, "level": level} if level else dimensions,
            },
        )
    for datafile in data:
        relative_path = str(definition.as_relative_path(datafile))
        # The version after the period may itself contain dots, so count from the front
        period = datafile.name.split("_clims.", 1)[1].split(".")[1]
        # ``AC`` is the annual cycle of monthly means rather than an annual mean, so it has no season
        season = None if period == "AC" else period.lower()
        output_bundle.update(
            OutputCV.DATA.value,
            short_name=datafile.name,
            dict_content={
                OutputCV.FILENAME.value: relative_path,
                OutputCV.LONG_NAME.value: (
                    f"Model {period} climatology" if season else "Model annual cycle climatology"
                ),
                OutputCV.DESCRIPTION.value: (
                    f"{period} mean of the model" if season else "Monthly means of the model"
                ),
                OutputCV.DIMENSIONS.value: {**dimensions, "season": season} if season else dimensions,
            },
        )


class AnnualCycle(CommandLineDiagnostic):
    """
    Calculate the annual cycle for a dataset
    """

    reconstruction_inputs = PMP_RECONSTRUCTION_INPUTS

    name = "Annual Cycle"
    slug = "annual-cycle"
    facets = (
        "kind",
        "mip_id",
        "source_id",
        "member_id",
        "experiment_id",
        "variable_id",
        "reference_source_id",
        "level",
        "region",
        "statistic",
        "season",
    )
    version = 6

    _variable_obs_pairs = (
        # ERA-5 as reference dataset, spatial 2-D variables
        ("ts", "ERA-5"),
        ("uas", "ERA-5"),
        ("vas", "ERA-5"),
        ("psl", "ERA-5"),
        # ERA-5 as reference dataset, spatial 3-D variables
        ("ta", "ERA-5"),
        ("ua", "ERA-5"),
        ("va", "ERA-5"),
        ("zg", "ERA-5"),
        # Other reference datasets, spatial 2-D variables
        ("pr", "GPCP-3-3"),
        ("rlds", "CERES-EBAF-4-2"),
        ("rlus", "CERES-EBAF-4-2"),
        ("rlut", "CERES-EBAF-4-2"),
        ("rsds", "CERES-EBAF-4-2"),
        ("rsdt", "CERES-EBAF-4-2"),
        ("rsus", "CERES-EBAF-4-2"),
        ("rsut", "CERES-EBAF-4-2"),
    )

    data_requirements = tuple(
        pair
        for variable_id, obs_source in _variable_obs_pairs
        for pair in make_data_requirement(variable_id, obs_source)
    )

    test_data_spec = TestDataSpecification(
        test_cases=(
            TestCase(
                name="cmip6-ts",
                description="Test with CMIP6 ts data and ERA-5 climatology",
                requests=(
                    RegistryRequest(
                        slug="annual-cycle-era5-ts",
                        registry_name="pmp-climatology",
                        facets={"variable_id": "ts", "source_id": "ERA-5"},
                    ),
                    CMIP6Request(
                        slug="annual-cycle-cmip6-ts",
                        facets={
                            "source_id": "ACCESS-ESM1-5",
                            "experiment_id": "historical",
                            "variable_id": "ts",
                            "member_id": "r1i1p1f1",
                            "table_id": "Amon",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                ),
            ),
            TestCase(
                name="cmip6-pr",
                description="Test with CMIP6 pr data and GPCP-3-3 climatology. "
                "Produces double ITCZ pattern in the diagnostics.",
                requests=(
                    RegistryRequest(
                        slug="annual-cycle-gpcp-pr",
                        registry_name="pmp-climatology",
                        facets={"variable_id": "pr", "source_id": "GPCP-3-3"},
                    ),
                    CMIP6Request(
                        slug="annual-cycle-cmip6-pr",
                        facets={
                            "source_id": "ACCESS-ESM1-5",
                            "experiment_id": "historical",
                            "variable_id": "pr",
                            "member_id": "r1i1p1f1",
                            "table_id": "Amon",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                ),
            ),
            TestCase(
                name="cmip6-ta",
                description="Test with CMIP6 ta data and ERA-5 climatology. "
                "Exercises the 3D pressure-level path, which captures a level dimension.",
                requests=(
                    RegistryRequest(
                        slug="annual-cycle-era5-ta",
                        registry_name="pmp-climatology",
                        facets={"variable_id": "ta", "source_id": "ERA-5"},
                    ),
                    CMIP6Request(
                        slug="annual-cycle-cmip6-ta",
                        facets={
                            "source_id": "ACCESS-ESM1-5",
                            "experiment_id": "historical",
                            "variable_id": "ta",
                            "member_id": "r1i1p1f1",
                            "table_id": "Amon",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                ),
            ),
            TestCase(
                name="cmip7-ts",
                description="CMIP7 test case with historical ts from ACCESS-ESM1-6",
                requests=(
                    RegistryRequest(
                        slug="annual-cycle-era5-ts-cmip7",
                        registry_name="pmp-climatology",
                        facets={"variable_id": "ts", "source_id": "ERA-5"},
                    ),
                    CMIP7Request(
                        slug="annual-cycle-cmip7-ts",
                        facets={
                            "source_id": "ACCESS-ESM1-6",
                            "experiment_id": "historical",
                            "variable_id": "ts",
                            "branding_suffix": "tavg-u-hxy-u",
                            "variant_label": "r1i1p1f1",
                            "frequency": "mon",
                            "region": "glb",
                        },
                        time_span=("2000-01", "2014-12"),
                    ),
                ),
            ),
        ),
    )

    def __init__(self) -> None:
        self.parameter_file_1 = "pmp_param_annualcycle_1-clims.py"
        self.parameter_file_2 = "pmp_param_annualcycle_2-metrics.py"

    def build_cmds(self, definition: ExecutionDefinition) -> list[list[str]]:  # noqa: PLR0915
        """
        Build the command to run the diagnostic

        Parameters
        ----------
        definition
            Definition of the diagnostic execution

        Returns
        -------
            Command arguments to execute in the PMP environment
        """
        model_source_type = get_model_source_type(definition)
        input_datasets = definition.datasets[model_source_type]
        reference_collection = definition.datasets[SourceDatasetType.PMPClimatology]

        source_id = input_datasets["source_id"].unique()[0]
        experiment_id = input_datasets["experiment_id"].unique()[0]
        variable_id = input_datasets["variable_id"].unique()[0]
        member_id = input_datasets[
            "variant_label" if model_source_type == SourceDatasetType.CMIP7 else "member_id"
        ].unique()[0]

        model_files_raw = input_datasets.path.to_list()
        if len(model_files_raw) == 1:
            model_files = model_files_raw[0]  # If only one file, use it directly
        elif len(model_files_raw) > 1:
            model_files = build_glob_pattern(model_files_raw)  # If multiple files, build a glob pattern
        else:
            raise ValueError("No model files found")

        logger.debug("build_cmd start")

        logger.debug(f"input_datasets: {input_datasets}")
        logger.debug(f"input_datasets.keys(): {input_datasets.keys()}")

        reference_dataset_name = reference_collection["source_id"].unique()[0]
        reference_dataset_path = reference_collection.datasets.iloc[0]["path"]

        logger.debug(f"reference_dataset.datasets: {reference_collection.datasets}")
        logger.debug(f"reference_dataset_name: {reference_dataset_name}")
        logger.debug(f"reference_dataset_path: {reference_dataset_path}")

        output_directory_path = str(definition.output_directory)

        cmds = []

        # ----------------------------------------------
        # PART 1: Build the command to get climatologies
        # ----------------------------------------------
        # Model
        data_name = f"{source_id}_{experiment_id}_{member_id}"
        data_path = model_files

        # PMP stamps this into the climatology filename, which leaks into the bundle provenance.
        # Derived from the diagnostic version rather than the run date so reruns are reproducible.
        clim_version = f"v{self.version}"

        params = {
            "vars": variable_id,
            "infile": data_path,
            "outfile": f"{output_directory_path}/{variable_id}_{data_name}_clims.nc",
            "version": clim_version,
        }

        cmds.append(
            build_pmp_command(
                driver_file="pcmdi_compute_climatologies.py",
                parameter_file=self.parameter_file_1,
                **params,
            )
        )

        # --------------------------------------------------
        # PART 2: Build the command to calculate diagnostics
        # --------------------------------------------------
        # Reference
        obs_dict = {
            variable_id: {
                reference_dataset_name: {
                    "template": reference_dataset_path,
                },
                "default": reference_dataset_name,
            }
        }

        # Generate a JSON file based on the obs_dict
        with open(f"{output_directory_path}/{OBS_DICT_FILENAME}", "w") as f:
            json.dump(obs_dict, f)

        if variable_id in ["ua", "va", "ta"]:
            levels = ["200", "850"]
        elif variable_id in ["zg"]:
            levels = ["500"]
        else:
            levels = None

        variables = []
        if levels is not None:
            for level in levels:
                variable_id_with_level = f"{variable_id}-{level}"
                variables.append(variable_id_with_level)
        else:
            variables = [variable_id]

        logger.debug(f"variables: {variables}")
        logger.debug(f"levels: {levels}")

        # Build the command for each level
        params = {
            "vars": variables,
            "custom_observations": f"{output_directory_path}/{OBS_DICT_FILENAME}",
            "test_data_path": output_directory_path,
            "test_data_set": source_id,
            "realization": member_id,
            "filename_template": f"%(variable)_{data_name}_clims.198101-200512.AC.{clim_version}.nc",
            "metrics_output_path": output_directory_path,
            "cmec": "",
        }

        cmds.append(
            build_pmp_command(
                driver_file="mean_climate_driver.py",
                parameter_file=self.parameter_file_2,
                **params,
            )
        )

        logger.debug("build_cmd end")
        logger.debug(f"cmds: {cmds}")

        return cmds

    def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult:
        """
        Build a diagnostic result from the output of the PMP driver

        Parameters
        ----------
        definition
            Definition of the diagnostic execution

        Returns
        -------
            Result of the diagnostic execution
        """
        model_source_type = get_model_source_type(definition)
        input_datasets = definition.datasets[model_source_type]
        variable_id = input_datasets["variable_id"].unique()[0]

        if variable_id in ["ua", "va", "ta", "zg"]:
            variable_dir_pattern = f"{variable_id}-???"
        else:
            variable_dir_pattern = variable_id

        results_directory = definition.output_directory

        logger.debug(f"results_directory: {results_directory}")
        logger.debug(f"variable_dir_pattern: {variable_dir_pattern}")

        # Find the CMEC JSON file(s)
        results_files, series = transform_results_files(list(results_directory.glob("*_cmec.json")))

        if len(results_files) == 1:
            # If only one file, use it directly
            results_file = results_files[0]
            logger.debug(f"results_file: {results_file}")
        elif len(results_files) > 1:
            logger.info(f"More than one cmec file found: {results_files}")
            results_file = combine_results_files(results_files, definition.output_directory)
        else:
            logger.error("Unexpected case: no cmec file found")
            return ExecutionResult.build_from_failure(definition)

        # PMP writes plots and data into a per-variable subdirectory (``ts`` for 2D variables,
        # ``ta-200``/``ta-850`` for 3D pressure-level variables). Glob from the results directory
        # so the ``variable_dir_pattern`` wildcard matches every level subdir.
        # Sort so the committed output.json plot/data key order is deterministic across hosts.
        png_files = [
            definition.as_relative_path(f)
            for f in sorted(results_directory.glob(f"{variable_dir_pattern}/*.png"))
        ]
        data_files = [
            definition.as_relative_path(f)
            for f in sorted(results_directory.glob(f"{variable_dir_pattern}/*.nc"))
        ]
        # The model climatologies the first command computes are written to the top level:
        # a NetCDF file per period (spanning every level of a 3D variable)
        # and a quick-look plot of them per level.
        climatology_plots = sorted(results_directory.glob(f"{variable_dir_pattern}_*_clims.*.png"))
        climatology_data = sorted(results_directory.glob(f"{variable_id}_*_clims.*.nc"))

        # Prepare the output bundles
        cmec_output_bundle, cmec_metric_bundle = process_json_result(results_file, png_files, data_files)

        # Add missing dimensions to the output
        member_id_col = "variant_label" if model_source_type == SourceDatasetType.CMIP7 else "member_id"
        reference_collection = definition.datasets[SourceDatasetType.PMPClimatology]
        common_dimensions = {
            "source_id": input_datasets["source_id"].unique()[0],
            "member_id": input_datasets[member_id_col].unique()[0],
            "experiment_id": input_datasets["experiment_id"].unique()[0],
            "variable_id": input_datasets["variable_id"].unique()[0],
            "reference_source_id": reference_collection["source_id"].unique()[0],
        }
        _add_climatology_outputs(
            cmec_output_bundle,
            definition,
            climatology_plots,
            climatology_data,
            # A climatology is computed from the model alone, so it has no reference
            {k: v for k, v in common_dimensions.items() if k != "reference_source_id"},
        )
        cmec_metric_bundle = cmec_metric_bundle.prepend_dimensions(
            {
                # PMP scalars are model-performance scores against a reference, not reference
                # (observation) values, so every value's role is ``model``.
                "kind": "model",
                **common_dimensions,
            }
        )

        # The series carry only the dimensions PMP varies within a file, so give them the
        # same identifying dimensions the scalar bundle gets.
        series = [
            value.model_copy(update={"dimensions": {**common_dimensions, **value.dimensions}})
            for value in series
        ]

        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=cmec_output_bundle,
            cmec_metric_bundle=cmec_metric_bundle,
            series=series,
            provenance=build_pmp_provenance(definition, cmec_output_bundle, METRICS_STEP),
        )

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Run the diagnostic on the given configuration.

        Each PMP command is logged as a REF step (see [climate_ref_core.provenance]),
        with its run of the PMP driver as a ``pmp/<driver>`` tool activity
        (see [pmp_activity_name][climate_ref_pmp.pmp_driver.pmp_activity_name])
        that used the conda environment.
        ``pmp/pcmdi_compute_climatologies`` used the model files and the first parameter file,
        and ``pmp/mean_climate_driver`` used the climatology the first generated,
        the reference climatology, ``obs_dict.json`` and the second parameter file.
        ``compute-metrics`` generated ``obs_dict.json``, which the REF writes for PMP.
        Each tool activity generated every file its command wrote to the output directory.

        Parameters
        ----------
        definition : ExecutionDefinition
            The configuration to run the diagnostic on.
        """
        climatology_cmd, metrics_cmd = self.build_cmds(definition)
        agent = provider_agent(self.provider)
        parameters = f"package:{agent}/params"
        environment = self.provider.software_environment(PMP_TOOL_PACKAGES)

        with provenance_step(definition, CLIMATOLOGY_STEP, agent=agent) as step:
            step.parameters["command"] = shlex.join(climatology_cmd)
            with tool_activity(
                definition,
                step,
                pmp_activity_name(climatology_cmd),
                tools=PMP_TOOL_PACKAGES,
                environment=environment,
                track_outputs=True,
            ) as climatology:
                climatology.used = [*_input_paths(definition), f"{parameters}/{self.parameter_file_1}"]
                runs = [self.provider.run(climatology_cmd)]

        with provenance_step(definition, METRICS_STEP, agent=agent) as step:
            step.parameters["command"] = shlex.join(metrics_cmd)
            step.generated = [OBS_DICT_FILENAME]
            with tool_activity(
                definition,
                step,
                pmp_activity_name(metrics_cmd),
                tools=PMP_TOOL_PACKAGES,
                environment=environment,
                track_outputs=True,
            ) as metrics:
                metrics.used = [
                    # Relative to the output directory once the first activity's block has ended
                    *climatology.generated,
                    *_input_paths(definition, SourceDatasetType.PMPClimatology),
                    OBS_DICT_FILENAME,
                    f"{parameters}/{self.parameter_file_2}",
                ]
                runs.append(self.provider.run(metrics_cmd))
        logger.debug(f"runs: {runs}")

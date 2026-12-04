import importlib.metadata
import importlib.resources
import json
import os
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger
from rich.pretty import pretty_repr

from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    INTERMEDIATE_DATA,
    REF,
    ActivityRecord,
    ExecutionProvenance,
    ProvenanceStep,
    encode_local_name,
    read_step_log,
    software_identifier,
)
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput

#: Model source types in order of preference
MODEL_SOURCE_TYPES = (SourceDatasetType.CMIP7, SourceDatasetType.CMIP6)

# Raw PMP driver CMEC JSON that ``build_execution_result`` re-scans (via :func:`process_json_result`)
# to rebuild the bundle, but which the CMEC output bundle does not reference
PMP_RECONSTRUCTION_INPUTS: tuple[str, ...] = ("*_cmec.json",)

PMP_SOFTWARE = "pcmdi_metrics"
"""Name of PMP's Python distribution, under which it is credited in provenance documents."""

PMP_TOOL_PACKAGES = (PMP_SOFTWARE,)
"""
The tools PMP's commands run, whose versions, commits and dependencies the environment's snapshot records
(see [tool_packages][climate_ref_core.diagnostics.CommandLineDiagnostic.tool_packages]).
"""

PMP_ACTIVITY_PREFIX = "pmp/"
"""Prefix of the names of the tool activities that run PMP's drivers, such as ``pmp/enso_driver``."""

_PMP_PACKAGE_KEY = "PMP"
"""Key of PMP's own version in the ``packages`` block of PMP's provenance."""


def get_model_source_type(definition: ExecutionDefinition) -> SourceDatasetType:
    """
    Determine which model source type is present in the execution datasets.

    Parameters
    ----------
    definition
        The execution definition containing the datasets.

    Returns
    -------
    SourceDatasetType
        The model source type (CMIP7 or CMIP6).

    Raises
    ------
    KeyError
        If neither CMIP6 nor CMIP7 datasets are present.
    """
    for source_type in MODEL_SOURCE_TYPES:
        if source_type in definition.datasets:
            return source_type
    raise KeyError(f"No model datasets found. Expected one of {MODEL_SOURCE_TYPES}")


def _remove_nested_key(data: dict[str, Any], key: str) -> dict[str, Any]:
    """
    Remove a nested key from a dictionary

    Parameters
    ----------
    data
        Dictionary to remove the key from
    key
        Key to remove

    Returns
    -------
        The dictionary with the key removed
    """
    if key in data:
        data.pop(key)
    for k, v in data.items():
        if isinstance(v, dict):
            data[k] = _remove_nested_key(v, key)
    return data


def process_json_result(
    json_filename: pathlib.Path, png_files: list[pathlib.Path], data_files: list[pathlib.Path]
) -> tuple[CMECOutput, CMECMetric]:
    """
    Process a PMP JSON result into the appropriate CMEC bundles

    Parameters
    ----------
    json_filename
        Filename of the JSON file that is written out by PMP
    png_files
        List of PNG files to be included in the output
    data_files
        List of data files to be included in the output

    Returns
    -------
        tuple of CMEC output and diagnostic bundles
    """
    with open(json_filename) as fh:
        json_result = json.load(fh)

    cmec_output = CMECOutput.create_template()
    cmec_output["provenance"] = {**cmec_output["provenance"], **json_result["provenance"]}

    # Add the plots and data files
    for fname in png_files:
        cmec_output["plots"][fname.name] = {
            "filename": str(fname),
            "long_name": "Plot",
            "description": "Plot produced by the diagnostic",
        }
    for fname in data_files:
        cmec_output["data"][fname.name] = {
            "filename": str(fname),
            "long_name": "Output data",
            "description": "Data produced by the diagnostic",
        }

    cmec_metric = CMECMetric.create_template()
    cmec_metric["DIMENSIONS"] = {}
    dimensions = json_result["DIMENSIONS"]

    if "dimensions" in dimensions:  # pragma: no branch
        # Merge the contents of inner "dimensions" into the parent "DIMENSIONS"
        dimensions.update(dimensions["dimensions"])
        del dimensions["dimensions"]

    results = json_result["RESULTS"]

    cmec_metric["RESULTS"] = results
    cmec_metric["DIMENSIONS"] = dimensions

    if "provenance" in json_result:  # pragma: no branch
        cmec_metric["PROVENANCE"] = json_result["provenance"]

    logger.info(f"cmec_output: {pretty_repr(cmec_output)}")
    logger.info(f"cmec_metric: {pretty_repr(cmec_metric)}")

    return CMECOutput(**cmec_output), CMECMetric(**cmec_metric)


def pmp_versions(pmp_provenance: Mapping[str, Any] | None) -> tuple[str | None, dict[str, str]]:
    """
    Read the software versions from the provenance block PMP writes into its CMEC JSON.

    Only the ``packages`` block is read.
    Entries that are not plain versions, such as ``PMPObs``, which points at the references,
    and packages PMP could not find are left out.
    The user, host, operating system, graphics and conda platform details are never read.

    Parameters
    ----------
    pmp_provenance
        The ``provenance`` block of PMP's CMEC JSON, or of an output bundle built from it

    Returns
    -------
    :
        The version of PMP, or None if the block does not name one,
        and the versions of the other packages PMP reports, by package name
    """
    packages = (pmp_provenance or {}).get("packages")
    if not isinstance(packages, Mapping):
        return None, {}
    versions = {
        str(name): value
        for name, value in packages.items()
        if isinstance(value, str) and value and not any(char.isspace() for char in value)
    }
    return versions.pop(_PMP_PACKAGE_KEY, None), dict(sorted(versions.items()))


def pmp_activity_name(cmd: Sequence[str]) -> str:
    """
    Return the name of the tool activity that runs a PMP driver, ``pmp/<driver>``.

    The driver is the first Python script in the command, such as ``mean_climate_driver.py``,
    or ``enso_driver.py`` in ``python <path>/enso_driver.py ...``.

    Parameters
    ----------
    cmd
        The command

    Returns
    -------
    :
        ``pmp/`` followed by the driver's name without its suffix, such as ``pmp/mean_climate_driver``
    """
    driver = next((arg for arg in cmd if arg.endswith(".py")), cmd[0] if cmd else "driver")
    return f"{PMP_ACTIVITY_PREFIX}{pathlib.PurePath(driver).stem}"


def _records(steps: Sequence[ProvenanceStep]) -> list[ActivityRecord]:
    """Return the steps and their tool activities in the order they ran."""
    return [record for step in steps for record in (step, *step.activities)]


def _add_intermediate_data(provenance: ExecutionProvenance, steps: Sequence[ProvenanceStep]) -> None:
    """Type the files that one step or tool activity generated and a later one used as intermediate data."""
    generated: set[str] = set()
    for record in _records(steps):
        for path in record.used:
            if path in generated:
                provenance.add_types(path, INTERMEDIATE_DATA)
        generated.update(record.generated)


def _has_version(tools: Sequence[str]) -> bool:
    """Whether the tools name a version of PMP, which regression capture may have redacted."""
    return any(
        name == PMP_SOFTWARE and version and not version.startswith("<")
        for name, _, version in (tool.partition("==") for tool in tools)
    )


def build_pmp_provenance(
    definition: ExecutionDefinition, cmec_output: CMECOutput, metrics_step: str
) -> ExecutionProvenance | None:
    """
    Build the provenance of a PMP execution, crediting the version of PMP that ran.

    The document holds the steps in the step log.
    Each REF step that runs a PMP command made one ``pmp/<driver>`` tool activity
    (see :func:`pmp_activity_name`), associated with ``pcmdi_metrics==<version>``:
    the version the environment's snapshot found when the command ran,
    or else the one in PMP's own provenance block (see :func:`pmp_versions`).
    A log from before tool activities were logged has PMP associated with ``metrics_step`` instead.
    The versions of the libraries PMP reports are attributes of its software agent,
    named ``ref:dependency/<package>``.
    Files that an earlier activity generated and a later one used, such as the climatology
    of the annual cycle, are [INTERMEDIATE_DATA][climate_ref_core.provenance.INTERMEDIATE_DATA].

    Parameters
    ----------
    definition
        The execution definition
    cmec_output
        The output bundle built from PMP's CMEC JSON (see :func:`process_json_result`)
    metrics_step
        Name of the logged step that ran PMP's metrics driver, for logs without tool activities

    Returns
    -------
    :
        The provenance, or None if it could not be built,
        so that the default document is written and the execution does not fail
    """
    try:
        provenance = ExecutionProvenance(definition)
        steps = read_step_log(definition.output_directory)
        version, dependencies = pmp_versions(cmec_output.provenance.model_dump())
        activities = [
            activity
            for step in steps
            for activity in step.activities
            if activity.name.startswith(PMP_ACTIVITY_PREFIX)
        ]
        for activity in activities:
            if version is not None and not _has_version(activity.tools):
                tools = [tool for tool in activity.tools if tool.partition("==")[0] != PMP_SOFTWARE]
                activity.tools = [*tools, f"{PMP_SOFTWARE}=={version}"]
        for step in steps:
            provenance.add_step(step)
        _add_intermediate_data(provenance, steps)

        if version is not None and not activities:
            agent = provenance.software(f"{PMP_SOFTWARE}=={version}", credit=True)
            if metrics_step in provenance.steps:
                provenance.document.wasAssociatedWith(provenance.steps[metrics_step], agent)
            else:
                logger.debug(f"No {metrics_step!r} step was logged to associate {PMP_SOFTWARE} with")
        if dependencies:
            for name_version in sorted(provenance.ran):
                if name_version.partition("==")[0] == PMP_SOFTWARE:
                    provenance.document.agent(
                        software_identifier(name_version),
                        {
                            REF[encode_local_name(f"dependency/{name}")]: value
                            for name, value in dependencies.items()
                        },
                    )
    except Exception:
        logger.exception(
            f"Could not build the PMP provenance in {definition.output_directory}, "
            "writing the default document instead"
        )
        return None
    return provenance


def _get_resource(package: str, resource_name: str | pathlib.Path, use_resources: bool) -> str:
    """
    Get the path to a resource within the pcmdi_metric package without importing.

    Parameters
    ----------
    package: str
        Python package name if use_resources is True, otherwise the distribution name
        (the pypi package name).
    resource_name : str
        The resource path relative to the package.
    use_resources : bool
        If True, use the importlib.resources API, otherwise use importlib.metadata.

        importlib.resources is the preferred way to access resources because it handles
        packages which have been editably installed,
        but it implictly imports the package.

        Whereas `importlib.metadata` uses the package metadata to resolve the location of a resource.

    Returns
    -------
        The full path to the target resource.
    """
    if use_resources:
        resource_path = str(importlib.resources.files(package) / str(resource_name))
    else:
        distribution = importlib.metadata.distribution(package)
        resource_path = str(distribution.locate_file(pathlib.Path(package) / resource_name))
    if not pathlib.Path(resource_path).exists():
        raise FileNotFoundError(f"Resource {resource_name} not found in {package} package.")
    return str(resource_path)


def build_pmp_command(
    driver_file: str,
    parameter_file: str,
    **kwargs: str | int | float | list[str] | None,
) -> list[str]:
    """
    Run a PMP driver script via a conda environment

    This function runs a PMP driver script using a specific conda environment.
    The driver script is responsible for running the PMP diagnostics and producing output.
    The output consists of a JSON file that contains the executions of the PMP diagnostics,
    and a set of PNG and data files that are produced by the diagnostics.

    The PMP driver scripts are installed in the PMP conda environment,
    but absolute paths should be used for non-PMP scripts.

    Parameters
    ----------
    driver_file
        Filename of the PMP driver script to run
    parameter_file
        Filename of the parameter file to use
    kwargs
        Additional arguments to pass to the driver script
    """
    # Note this uses the driver script from the REF env *not* the PMP conda env
    _parameter_file = _get_resource("climate_ref_pmp.params", parameter_file, use_resources=True)

    # Run the driver script inside the PMP conda environment
    cmd = [
        driver_file,
        "-p",
        _parameter_file,
    ]

    # Loop through additional arguments if they exist
    if kwargs:  # pragma: no cover
        for key, value in kwargs.items():
            if isinstance(value, list):
                cmd.extend([f"--{key}"] + [str(v) for v in value])
            elif value:
                cmd.extend([f"--{key}", str(value)])
            else:
                cmd.extend([f"--{key}"])

    logger.info(f"PMP Command: {cmd}")

    return cmd


def build_glob_pattern(paths: list[str]) -> str:
    """
    Generate a glob pattern that matches files based on common path, prefix, and suffix.

    Generate a glob pattern that matches all files in the given list of paths,
    based on their common directory, filename prefix, and suffix.

    Parameters
    ----------
    paths : list of str
        A list of full file paths. The paths should point to actual files,
        and should have enough similarity in their structure and naming
        to extract common patterns.

    Returns
    -------
    str
        A glob pattern string that can be used with `glob.glob(pattern, recursive=True)`
        to match all the provided files and others with the same structural pattern.

    Examples
    --------
    >>> paths = [
    ...     "/home/user/data/folder1/file1.txt",
    ...     "/home/user/data/folder1/file2.txt",
    ...     "/home/user/data/folder2/file3.txt",
    ... ]
    >>> pattern = build_glob_pattern(paths)
    >>> print(pattern)
    /home/user/data/**/file*.txt
    """
    if not paths:
        raise ValueError("The path list is empty.")

    # Find the common directory path
    common_path = os.path.commonpath(paths)

    # Extract filenames and parent directories
    filenames = [os.path.basename(path) for path in paths]
    dirnames = [os.path.dirname(path) for path in paths]
    same_dir = all(d == dirnames[0] for d in dirnames)

    # Helper to find common prefix
    def common_prefix(strings: list[str]) -> str:
        if not strings:
            return ""
        prefix = strings[0]
        for s in strings[1:]:
            while not s.startswith(prefix):
                prefix = prefix[:-1]
                if not prefix:
                    break
        return prefix

    # Helper to find common suffix
    def common_suffix(strings: list[str]) -> str:
        reversed_strings = [s[::-1] for s in strings]
        reversed_suffix = common_prefix(reversed_strings)
        return reversed_suffix[::-1]

    prefix = common_prefix(filenames)
    suffix = common_suffix(filenames)

    # Use simpler pattern if all files are in the same directory
    if same_dir:
        pattern = os.path.join(dirnames[0], f"{prefix}*{suffix}")
    else:
        pattern = os.path.join(common_path, "**", f"{prefix}*{suffix}")

    return pattern

from __future__ import annotations

import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cftime
import pandas as pd
import yaml

from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.esmvaltool_reference import drs_relative_parts
from climate_ref_esmvaltool.types import Recipe

if TYPE_CHECKING:
    import pandas as pd


# Mapping from CMIP6 MIP table names to CMIP7 realm names.
# Base ESMValTool recipes use CMIP6 table names (Amon, Lmon, etc.) in the
# diagnostics/variables section. When running with CMIP7 data, these need
# to be rewritten to CMIP7 realm names (atmos, land, etc.).
CMIP6_MIP_TO_CMIP7_REALM = {
    "AERmon": "aerosol",
    "AERday": "aerosol",
    "Amon": "atmos",
    "Aday": "atmos",
    "CFmon": "atmos",
    "CFday": "atmos",
    "Emon": "land",
    "Eday": "land",
    "LImon": "landIce",
    "Lmon": "land",
    "Omon": "ocean",
    "Oday": "ocean",
    "OImon": "seaIce",
    "SImon": "seaIce",
    "SIday": "seaIce",
    "fx": "atmos",
    "Ofx": "ocean",
}

FACETS = {
    "CMIP6": {
        "activity": "activity_id",
        "dataset": "source_id",
        "ensemble": "member_id",
        "institute": "institution_id",
        "exp": "experiment_id",
        "grid": "grid_label",
        "mip": "table_id",
        "short_name": "variable_id",
    },
    "CMIP7": {
        "activity": "activity_id",
        "branding_suffix": "branding_suffix",
        "dataset": "source_id",
        "ensemble": "variant_label",
        "exp": "experiment_id",
        "frequency": "frequency",
        "grid": "grid_label",
        "institute": "institution_id",
        "mip": "realm",
        "region": "region",
        "short_name": "variable_id",
    },
    "obs4MIPs": {
        "dataset": "source_id",
        "frequency": "frequency",
        "grid": "grid_label",
        "institute": "institution_id",
        "short_name": "variable_id",
    },
}


def as_isodate(timestamp: pd.Timestamp) -> str:
    """Format a timestamp as an ISO 8601 datetime.

    For example, '2014-12-16 12:00:00' will be formatted as '20141216T120000'.

    Parameters
    ----------
    timestamp
        The timestamp to format.

    """
    return str(timestamp).replace(" ", "T").replace("-", "").replace(":", "")


def as_timerange(group: pd.DataFrame) -> str | None:
    """Format the timeranges from a dataframe as an ESMValTool timerange.

    Parameters
    ----------
    group
        The dataframe describing a single dataset.

    Returns
    -------
        A timerange.
    """
    # TODO: apply some rounding to avoid problems?
    # https://github.com/ESMValGroup/ESMValCore/issues/2048
    start_times = group.start_time.dropna()
    if start_times.empty:
        return None
    end_times = group.end_time.dropna()
    if end_times.empty:
        return None  # pragma: no cover
    return f"{as_isodate(start_times.min())}/{as_isodate(end_times.max())}"


def as_facets(
    group: pd.DataFrame,
) -> dict[str, Any]:
    """Convert a group from the datasets dataframe to ESMValTool facets.

    Parameters
    ----------
    group:
        A group of datasets representing a single instance_id.

    Returns
    -------
        A :obj:`dict` containing facet-value pairs.

    """
    facets = {}
    instance_parts = group.iloc[0].instance_id.split(".")
    project = instance_parts[0]
    facets["project"] = project
    for esmvaltool_name, ref_name in FACETS[project].items():
        if esmvaltool_name == "activity":
            # Derive activity from instance_id to match the directory structure
            # created by prepare_climate_data(). The activity_id column can
            # contain space-separated values (e.g. "C4MIP CDRMIP") but the
            # instance_id always uses only the primary activity.
            activities = group["instance_id"].apply(lambda x: x.split(".")[1]).unique().tolist()
            facets[esmvaltool_name] = activities if len(activities) > 1 else activities[0]
        else:
            if ref_name not in group:
                raise KeyError(
                    f"Column '{ref_name}' needed for ESMValTool facet '{esmvaltool_name}' "
                    f"is missing from the {project} datasets. This usually means the "
                    "catalog was built from unfinalised datasets. Regenerate it with the "
                    "complete parser (REF_CMIP7_PARSER=complete)."
                )
            values = group[ref_name].unique().tolist()
            facets[esmvaltool_name] = values if len(values) > 1 else values[0]
    timerange = as_timerange(group)
    if timerange is not None:
        facets["timerange"] = timerange
    return facets


def _iter_recipe_datasets(recipe: Recipe) -> Iterator[dict[str, Any]]:
    """Yield every dataset dict from all levels of a recipe.

    Datasets can appear at the top level (``recipe["datasets"]``),
    the diagnostic level (``diag["additional_datasets"]``), or the
    variable level (``variable["additional_datasets"]``).
    """
    yield from recipe.get("datasets", [])
    for diag in recipe.get("diagnostics", {}).values():
        yield from diag.get("additional_datasets", [])
        for var_settings in diag.get("variables", {}).values():
            if isinstance(var_settings, dict):
                yield from var_settings.get("additional_datasets", [])


def _pin_reference_mip(datasets: Iterable[dict[str, Any]], old_mip: str) -> None:
    """Pin the original CMIP6 table onto reference datasets that don't carry one.

    CMIP7 replaces the MIP table with a realm, but reference datasets (e.g. OBS,
    obs4MIPs) are still CMOR-ised the CMIP6 way and are checked against a table.
    Without this they would inherit the realm, which names no table at all.
    """
    for ds in datasets:
        if ds.get("project") != "CMIP7" and "mip" not in ds:
            ds["mip"] = old_mip


def _rewrite_variable_mip(var_settings: dict[str, Any]) -> None:
    """Rewrite the mip for a single variable from a CMIP6 table name to a CMIP7 realm.

    The variable's own reference datasets are pinned to the original table first.
    """
    old_mip = var_settings.get("mip")
    if old_mip is None or old_mip not in CMIP6_MIP_TO_CMIP7_REALM:
        return

    _pin_reference_mip(var_settings.get("additional_datasets", []), old_mip)

    var_settings["mip"] = CMIP6_MIP_TO_CMIP7_REALM[old_mip]


def _shared_variable_mip(variables: Iterable[dict[str, Any]]) -> str | None:
    """Return the CMIP6 table shared by every variable, if they agree on one.

    Reference datasets declared at the diagnostic level apply to all of the
    diagnostic's variables, so they can only be pinned to a single table when
    the variables agree. Returns ``None`` when they don't.
    """
    mips = {v.get("mip") for v in variables if isinstance(v, dict)}
    shared = {str(mip) for mip in mips if mip in CMIP6_MIP_TO_CMIP7_REALM}
    if len(shared) == 1:
        return shared.pop()
    return None


def rewrite_mip_for_cmip7(recipe: Recipe) -> None:
    """Rewrite CMIP6 MIP table names to CMIP7 realm names in a recipe.

    Base ESMValTool recipes have CMIP6 MIP table names (e.g. ``Amon``,
    ``Lmon``) hardcoded in the diagnostics/variables section. When the recipe
    uses CMIP7 data, these must be rewritten to CMIP7 realm names
    (e.g. ``atmos``, ``land``).

    Reference datasets are pinned to the original table, whether they are declared
    against a single variable or against the diagnostic as a whole.

    Parameters
    ----------
    recipe
        The recipe to update in place.
    """
    if not any(ds.get("project") == "CMIP7" for ds in _iter_recipe_datasets(recipe)):
        return

    for diag in recipe.get("diagnostics", {}).values():
        variables = list(diag.get("variables", {}).values())

        shared_mip = _shared_variable_mip(variables)
        if shared_mip is not None:
            _pin_reference_mip(diag.get("additional_datasets", []), shared_mip)

        for var_settings in variables:
            if isinstance(var_settings, dict):
                _rewrite_variable_mip(var_settings)


def dataframe_to_recipe(
    files: pd.DataFrame,
    group_by: tuple[str, ...] = ("instance_id",),
    equalize_timerange: bool = False,
) -> dict[str, Any]:
    """Convert the datasets dataframe to a recipe "variables" section.

    Parameters
    ----------
    files
        The pandas dataframe describing the input files.
    group_by
        The columns to group the input files by.
    equalize_timerange
        If True, use the timerange that is covered by all datasets.

    Returns
    -------
        A "variables" section that can be used in an ESMValTool recipe.
    """
    variables: dict[str, Any] = {}
    for _, group in files.groupby(list(group_by)):
        facets = as_facets(group)
        short_name = facets.pop("short_name")
        if short_name not in variables:
            variables[short_name] = {"additional_datasets": []}
        variables[short_name]["additional_datasets"].append(facets)

    if equalize_timerange:
        # Select a timerange covered by all datasets.
        start_times, end_times = [], []
        for variable in variables.values():
            for dataset in variable["additional_datasets"]:
                if "timerange" in dataset:
                    start, end = dataset["timerange"].split("/")
                    start_times.append(start)
                    end_times.append(end)
        timerange = f"{max(start_times)}/{min(end_times)}"
        for variable in variables.values():
            for dataset in variable["additional_datasets"]:
                if "timerange" in dataset:
                    dataset["timerange"] = timerange

    return variables


def get_child_and_parent_dataset(
    df: pd.DataFrame,
    parent_experiment: str,
    child_duration_in_years: int,
    parent_offset_in_years: int,
    parent_duration_in_years: int,
) -> list[dict[str, str | list[str]]]:
    """Retrieve the child and parent dataset in recipe format from a dataframe."""
    parent_df = df[(df.experiment_id == parent_experiment)]
    child_df = df[(df.experiment_id != parent_experiment)]

    if parent_df.empty:  # pragma: no branch
        raise ValueError(f"No dataset found for parent experiment '{parent_experiment}'")
    if child_df.empty:  # pragma: no branch
        raise ValueError(f"No dataset found for child experiment (not '{parent_experiment}')")

    # Compute the start time of the child and parent datasets using the
    # branch_time_in_parent and branch_time_in_child attributes to compute the offset.
    # This ensures that the datasets are aligned correctly in time.
    parent_attrs = parent_df.iloc[0]
    child_attrs = child_df.iloc[0]
    # branch_time_in_parent is expressed in the child's parent_time_units, which
    # can use a different reference date than the parent's own time axis
    # (e.g. AWI-CM-1-1-MR). Fall back to the parent's units if it is missing.
    parent_time_units = child_attrs.get("parent_time_units")
    if not isinstance(parent_time_units, str) or not parent_time_units.strip():
        parent_time_units = parent_attrs["time_units"]
    branch_time_in_parent = cftime.num2date(
        child_attrs["branch_time_in_parent"],
        units=parent_time_units,
        calendar=parent_attrs["calendar"],
    )
    branch_time_in_child = cftime.num2date(
        child_attrs["branch_time_in_child"],
        units=child_attrs["time_units"],
        calendar=child_attrs["calendar"],
    )
    child_start = child_df["start_time"].dropna().min()
    if isinstance(child_start, str):
        # Catalogs serialised to YAML store start_time as an ISO-like string
        # but the database returns CFDatetime objects.
        child_start = cftime.datetime.strptime(
            child_start, "%Y-%m-%d %H:%M:%S", calendar=child_attrs["calendar"]
        )
    parent_start = child_start + (branch_time_in_parent - branch_time_in_child)

    # Create the datasets for use in the recipe.
    var_name = child_attrs["variable_id"]
    child_dataset = dataframe_to_recipe(child_df)[var_name]["additional_datasets"][0]
    # The end year of the timerange is inclusive, so subtract 1.
    child_end_year = child_start.year + child_duration_in_years - 1
    child_dataset["timerange"] = f"{child_start.year:04d}/{child_end_year:04d}"

    parent_dataset = dataframe_to_recipe(parent_df)[var_name]["additional_datasets"][0]
    parent_start_year = parent_start.year + parent_offset_in_years
    parent_end_year = parent_start_year + parent_duration_in_years - 1
    parent_dataset["timerange"] = f"{parent_start_year:04d}/{parent_end_year:04d}"

    return [child_dataset, parent_dataset]


_ESMVALTOOL_COMMIT = "edddf5fbd793e8c83c56bfa73968fb8d5285eec5"
_ESMVALTOOL_VERSION = "2.15.0"  # f"2.14.0.dev65+g{_ESMVALTOOL_COMMIT[:9]}"
_ESMVALTOOL_URL = f"git+https://github.com/ESMValGroup/ESMValTool.git@{_ESMVALTOOL_COMMIT}"

_ESMVALCORE_COMMIT = "3e9a372d34ea8243e7308f309b782a8a4362d525"
_ESMVALCORE_URL = f"git+https://github.com/ESMValGroup/ESMValCore.git@{_ESMVALCORE_COMMIT}"

_RECIPES_URL = (
    f"https://raw.githubusercontent.com/ESMValGroup/ESMValTool/{_ESMVALTOOL_COMMIT}/esmvaltool/recipes/"
)
_RECIPES_REGISTRY_NAME = f"esmvaltool-recipes-v{_ESMVALTOOL_VERSION}"


def fix_annual_statistics_keep_year(recipe: Recipe) -> None:
    """Add ``keep_group_coordinates: true`` to every ``annual_statistics`` step.

    ESMValCore changed ``annual_statistics`` to remove the ``year``
    coordinate by default (``keep_group_coordinates=False``).  Several
    ESMValTool diagnostic scripts still rely on the coordinate being
    present, so we patch the recipe to preserve it.

    Remove this workaround once ESMValCore restores the old default or
    the affected diagnostic scripts are updated.

    Parameters
    ----------
    recipe
        The recipe to update in place.
    """
    for preprocessor in recipe.get("preprocessors", {}).values():
        if isinstance(preprocessor, dict) and "annual_statistics" in preprocessor:
            annual = preprocessor["annual_statistics"]
            if isinstance(annual, dict):
                annual.setdefault("keep_group_coordinates", True)
            else:
                preprocessor["annual_statistics"] = {
                    "operator": annual if isinstance(annual, str) else "mean",
                    "keep_group_coordinates": True,
                }


def load_recipe(recipe: str) -> Recipe:
    """Load a recipe.

    Parameters
    ----------
    recipe
        The name of an ESMValTool recipe.

    Returns
    -------
        The loaded recipe.
    """
    filename = dataset_registry_manager[_RECIPES_REGISTRY_NAME].fetch(recipe)

    def normalize(obj: Any) -> Any:
        # Ensure objects in the recipe are not shared.
        if isinstance(obj, dict):
            return {k: normalize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [normalize(item) for item in obj]
        return obj

    return normalize(yaml.safe_load(Path(filename).read_text(encoding="utf-8")))  # type: ignore[no-any-return]


def recipe_hash(recipe: str) -> str | None:
    """Return the hash of an ESMValTool recipe in the recipes registry, if it is listed.

    Parameters
    ----------
    recipe
        The name of an ESMValTool recipe.

    Returns
    -------
        The registry's hash of the recipe, such as a SHA256 hex digest, or None if it is not listed.
    """
    known: dict[str, str] = dataset_registry_manager[_RECIPES_REGISTRY_NAME].registry
    return known.get(recipe)


def _require_path(row: Any) -> str:
    """Return the ``path`` column of a catalog row, rejecting a row that has no usable path."""
    if not isinstance(row.path, str):  # pragma: no branch
        msg = f"Invalid path encountered in {row}"
        raise ValueError(msg)
    return row.path


def _symlink_into_tree(tgt: Path, source: str, cleaned_dirs: set[Path]) -> None:
    """Symlink ``tgt`` to ``source``, first clearing any stale symlinks in its directory.

    ``cleaned_dirs`` records the parent directories already created and swept,
    so each directory is handled at most once across a batch of links.
    """
    if tgt.parent not in cleaned_dirs:
        tgt.parent.mkdir(parents=True, exist_ok=True)

        # Remove any stale symlinks in the target directory to prevent
        # ESMValCore from finding dangling symlinks from previous runs.
        # ``exists`` follows the link, so a dangling one reads as absent.
        for existing in tgt.parent.iterdir():
            if existing.is_symlink() and not existing.exists():
                existing.unlink()
        cleaned_dirs.add(tgt.parent)

    tgt.unlink(missing_ok=True)
    tgt.symlink_to(source)


def reference_data_link(path: str) -> Path:
    """Return where an ESMValTool reference file is linked, relative to the reference data directory.

    The path from the file's project anchor onward is kept verbatim,
    so ESMValCore finds the file from its own DRS templates.
    This only reads ``path``, not the file system,
    so the link of an execution's input can be recomputed after the run.

    Parameters
    ----------
    path
        The path of the reference file.

    Raises
    ------
    ValueError
        If the file does not fit a project layout.
    """
    return Path(*drs_relative_parts(path))


def prepare_reference_data(datasets: pd.DataFrame, reference_data_dir: Path) -> dict[Path, str]:
    """Symlink solver-selected ESMValTool reference files into an ESMValCore DRS tree.

    ESMValTool reference data (``OBS``/``OBS6``, ``native6`` and non-compliant ``obs4MIPs``)
    is located by ESMValCore from its own directory templates,
    not by the ``instance_id`` layout used for model data.
    Each file already sits under one of the project anchors on disk,
    so the path from the anchor onward is replicated verbatim under ``reference_data_dir``
    (see :func:`reference_data_link`).
    The tree therefore holds exactly the selected subset and nothing else.

    Parameters
    ----------
    datasets
        The pandas dataframe describing the selected ESMValTool reference files.
    reference_data_dir
        The directory to build the reference DRS tree in.
        It mirrors the ``ESMValTool`` data root,
        so ``OBS``/``native6``/``obs4MIPs`` sit directly beneath it.

    Returns
    -------
        The links created, mapped to the files they point at.

    Raises
    ------
    ValueError
        If ``datasets`` is empty, or if a selected file does not fit a project layout,
        either of which would leave ESMValCore unable to find the data it was asked for.
    """
    if datasets.empty:
        # Building an empty tree would leave ESMValCore to fall back on its own
        # default rootpaths and run the recipe against whatever it finds there.
        msg = "The diagnostic requested ESMValTool reference data but no files were selected."
        raise ValueError(msg)

    # Start from an empty tree. A link left by an earlier run whose source still exists
    # would otherwise survive, and ESMValCore would read data this run did not select.
    if reference_data_dir.exists():
        shutil.rmtree(reference_data_dir)

    cleaned_dirs: set[Path] = set()
    links: dict[Path, str] = {}

    for row in datasets.itertuples():
        path = _require_path(row)
        tgt = reference_data_dir / reference_data_link(path)
        _symlink_into_tree(tgt, path, cleaned_dirs)
        links[tgt] = path
    return links


def climate_data_link(row: Any) -> Path:
    """Return where an input file is linked, relative to the climate data directory.

    The directory follows the dataset's ``instance_id``,
    so ESMValTool can find the data and only uses the requested data.
    This only reads ``row``, not the file system,
    so the link of an execution's input can be recomputed after the run.

    Parameters
    ----------
    row
        A row of the datasets dataframe, as given by :meth:`pandas.DataFrame.itertuples`.

    Raises
    ------
    ValueError
        If the row has no usable ``instance_id`` or ``path``.
    """
    if not isinstance(row.instance_id, str):  # pragma: no branch
        msg = f"Invalid instance_id encountered in {row}"
        raise ValueError(msg)
    path = _require_path(row)
    if row.instance_id.startswith("obs4MIPs."):
        version = row.instance_id.split(".")[-1]
        subdirs: list[str] = ["obs4MIPs", row.source_id, version]
    else:
        subdirs = row.instance_id.split(".")
    return Path(*subdirs) / Path(path).name


def prepare_climate_data(datasets: pd.DataFrame, climate_data_dir: Path) -> dict[Path, str]:
    """Symlink the input files from the Pandas dataframe into a directory tree.

    This ensures that ESMValTool can find the data and only uses the
    requested data (see :func:`climate_data_link`).

    Parameters
    ----------
    datasets
        The pandas dataframe describing the input datasets.
    climate_data_dir
        The directory where ESMValTool should look for input data.

    Returns
    -------
        The links created, mapped to the files they point at.
    """
    # Track which directories we've already cleaned to avoid redundant work
    cleaned_dirs: set[Path] = set()
    links: dict[Path, str] = {}

    for row in datasets.itertuples():
        tgt = climate_data_dir / climate_data_link(row)
        path = _require_path(row)
        _symlink_into_tree(tgt, path, cleaned_dirs)
        links[tgt] = path
    return links

"""Resolve primary and fallback collections for a diagnostic requirement."""

from collections.abc import Mapping, Sequence

import pandas as pd

from climate_ref_core.catalog import CatalogSource
from climate_ref_core.datasets import version_sort_key
from climate_ref_core.diagnostics import DataRequirement
from climate_ref_core.source_types import SourceDatasetType


def as_frame(catalog: pd.DataFrame | CatalogSource) -> pd.DataFrame:
    """
    Unwrap a catalog to the DataFrame behind it.

    Parameters
    ----------
    catalog
        Either a catalog wrapper or a plain frame.

    Returns
    -------
    :
        The catalog as a DataFrame.
    """
    return catalog if isinstance(catalog, pd.DataFrame) else catalog.to_frame()


def union_with_fallbacks(
    primary: pd.DataFrame | CatalogSource,
    fallbacks: Sequence[pd.DataFrame | CatalogSource],
    primary_type: SourceDatasetType,
) -> pd.DataFrame | CatalogSource:
    """
    Fill a reference catalog from its fallback collections.

    A dataset held by more than one collection is taken at its newest version,
    and from the primary when the versions tie.
    So publishing a dataset to obs4MIPs takes over from the obs4REF copy without any re-ingest,
    but a newer registry version is not lost to a stale published one.

    Parameters
    ----------
    primary
        The catalog the requirement asks for, which wins a version tie.
    fallbacks
        Catalogs that may stand in for it, tried in order.
    primary_type
        Source type the merged rows are delivered under.

    Returns
    -------
    :
        The primary catalog, extended with the fallback rows that win.
        The original catalog is returned untouched when nothing is added.
        The added rows carry ``activity_id`` of the primary, because that is the collection they stand in for.
        Their ``instance_id`` still names the collection they came from, so the provenance is not lost.
    """
    usable = [
        frame
        for frame in (as_frame(fallback) for fallback in fallbacks)
        if not frame.empty and "instance_id" in frame.columns
    ]
    if not usable:
        return primary

    merged = as_frame(primary)
    if len(merged) and "instance_id" not in merged.columns:
        return primary
    changed = False
    for fallback_df in usable:
        taken = newer_rows(fallback_df, merged)
        if taken.empty:
            continue
        # The rows are served as the primary's data, so they must group as the primary's data too.
        # A requirement grouping by activity_id would otherwise split its reference data in two.
        if "activity_id" in taken.columns:
            taken = taken.assign(activity_id=primary_type.name)
        if len(merged):
            replaced = _obs_dataset_key(taken["instance_id"]).dropna()
            beaten = _obs_dataset_key(merged["instance_id"]).isin(replaced)
            # Independent catalogs can share row labels. Constraints mask rows by label.
            merged = pd.concat([merged[~beaten], taken], ignore_index=True)
        else:
            merged = taken
        changed = True

    if not changed:
        return primary
    return merged


def _obs_dataset_version(instance_id: pd.Series) -> pd.Series:
    """Read the numeric version key off the end of an obs4MIPs or obs4REF ``instance_id``."""
    return instance_id.astype(str).str.rsplit(".", n=1).str[1].map(version_sort_key)


def _obs_dataset_key(instance_id: pd.Series) -> pd.Series:
    """Strip the collection prefix to be common between obs4MIPs or obs4REF"""
    # All-missing results become floats, which have no string accessor.
    dataset = instance_id.astype(str).str.split(".", n=2).str[2].astype(object)
    return dataset.str.rsplit(".", n=1).str[0]


def newer_rows(candidate: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """
    Select the newest rows of ``candidate`` that ``held`` lacks, or holds at an older version.

    Parameters
    ----------
    candidate
        Rows offered by a fallback collection.
    held
        Rows already taken, which win a version tie.

    Returns
    -------
    :
        The subset of ``candidate`` that should replace or extend ``held``.
    """
    version = _obs_dataset_version(candidate["instance_id"])
    key = _obs_dataset_key(candidate["instance_id"])
    newest = version.groupby(key.to_numpy()).transform("max")
    # An instance_id without a dataset key cannot be compared, so its rows are kept.
    latest = key.isna() | (version == newest)
    if not len(held):
        return candidate[latest]
    held_version = pd.Series(
        _obs_dataset_version(held["instance_id"]).to_numpy(),
        index=_obs_dataset_key(held["instance_id"]).to_numpy(),
    )
    held_version = held_version.groupby(level=0).max()
    current = key.map(held_version)
    return candidate[latest & (current.isna() | (version > current))]


def catalog_for_requirement(
    data_catalog: Mapping[SourceDatasetType, pd.DataFrame | CatalogSource],
    requirement: DataRequirement,
) -> pd.DataFrame | CatalogSource | None:
    """
    Resolve the catalog a requirement is solved against, folding in its declared fallbacks.

    Parameters
    ----------
    data_catalog
        Data catalogs for each source dataset type.
    requirement
        The requirement to resolve a catalog for.

    Returns
    -------
    :
        The requirement's catalog, or ``None`` when neither it nor any of its fallbacks
        has been ingested.
    """
    fallbacks = [
        data_catalog[source_type]
        for source_type in requirement.fallback_source_types
        if source_type in data_catalog
    ]
    primary = data_catalog.get(requirement.source_type)
    if not fallbacks:
        return primary
    if primary is None:
        primary = pd.DataFrame()
    return union_with_fallbacks(primary, fallbacks, requirement.source_type)

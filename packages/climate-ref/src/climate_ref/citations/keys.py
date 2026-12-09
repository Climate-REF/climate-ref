"""
Citation keys of input datasets, computed from their metadata without network access.

Each kind of dataset is cited at the granularity at which its citations are published:

- **CMIP7**: ``cmip7:<activity_id>.<institution_id>.<source_id>.<experiment_id>``,
  matching the records of the CMIP7 citation service,
  which are titled ``CMIP7.<activity>.<institution>.<source>.<experiment>``.
- **CMIP6**: ``cmip6:<activity_id>.<institution_id>.<source_id>.<experiment_id>``,
  matching the CMIP6 citation service at DKRZ.
- **obs4MIPs, obs4REF and PMP climatologies**: ``obs:<source_id>``.
  A PMP climatology has the ``source_id`` of the dataset it was computed from, so it cites that dataset.
- **ESMValTool reference data**: ``esmvaltool-obs:<project>.<source_id>``.

``activity_id`` can name several activities separated by spaces, such as ``C4MIP CDRMIP``,
and each activity publishes its own citation, so such a dataset gets one key per activity.

Reference data is often cited in its files too, by a ``doi`` or ``references`` attribute.
The parsers of these datasets read that DOI into the catalog column :data:`CITATION_DOI_COLUMN`,
and ingest stores it with the dataset's citation link
(see [climate_ref.citations.store] and [climate_ref.citations.resolve]).
"""

from collections.abc import Callable, Mapping
from typing import Any

from climate_ref_core.citations import MODEL_DATA, REFERENCE_DATA
from climate_ref_core.source_types import SourceDatasetType

__all__ = [
    "CITATION_DOI_COLUMN",
    "CMIP6_PREFIX",
    "CMIP7_PREFIX",
    "ESMVALTOOL_OBS_PREFIX",
    "OBS_PREFIX",
    "dataset_citation_keys",
]

CMIP7_PREFIX = "cmip7:"
CMIP6_PREFIX = "cmip6:"
OBS_PREFIX = "obs:"
ESMVALTOOL_OBS_PREFIX = "esmvaltool-obs:"

CITATION_DOI_COLUMN = "citation_doi"
"""
Column of a data catalog holding the DOI a file gives for its citation, or None.

The parsers of obs4MIPs, obs4REF, PMP climatology and ESMValTool reference files fill it
([read_citation_doi][climate_ref.datasets.netcdf_utils.read_citation_doi]).
It is not a column of the dataset tables: ingest stores the dataset's DOI with its citation links.
"""


def _text(value: Any) -> str | None:
    """Return a metadata value as stripped text, or None if it is missing, empty or NaN."""
    if value is None or isinstance(value, float):  # NaN from a catalog
        return None
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "<na>", "none"} else None


def _activity_keys(
    prefix: str, activity_id: Any, institution_id: Any, source_id: Any, experiment_id: Any
) -> list[str]:
    activities = (_text(activity_id) or "").split()
    rest = [_text(institution_id), _text(source_id), _text(experiment_id)]
    if not activities or any(part is None for part in rest):
        return []
    return [f"{prefix}{'.'.join([activity, *rest])}" for activity in dict.fromkeys(activities)]  # type: ignore[list-item]


def _cmip7_keys(activity_id: Any, institution_id: Any, source_id: Any, experiment_id: Any) -> list[str]:
    """
    Return the citation keys of a CMIP7 dataset, one per activity.

    Examples
    --------
    >>> _cmip7_keys("CMIP", "UKNCSP", "UKCM2-0-LL", "piControl")
    ['cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl']
    >>> _cmip7_keys("C4MIP CDRMIP", "CSIRO", "ACCESS-ESM1-6", "esm-flat10")
    ['cmip7:C4MIP.CSIRO.ACCESS-ESM1-6.esm-flat10', 'cmip7:CDRMIP.CSIRO.ACCESS-ESM1-6.esm-flat10']
    >>> _cmip7_keys(None, "UKNCSP", "UKCM2-0-LL", "piControl")
    []
    """
    return _activity_keys(CMIP7_PREFIX, activity_id, institution_id, source_id, experiment_id)


def _cmip6_keys(activity_id: Any, institution_id: Any, source_id: Any, experiment_id: Any) -> list[str]:
    """
    Return the citation keys of a CMIP6 dataset, one per activity.

    Examples
    --------
    >>> _cmip6_keys("C4MIP CDRMIP", "MPI-M", "MPI-ESM1-2-LR", "esm-1pctCO2")
    ['cmip6:C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2', 'cmip6:CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2']
    """
    return _activity_keys(CMIP6_PREFIX, activity_id, institution_id, source_id, experiment_id)


def _obs_key(source_id: Any) -> list[str]:
    """
    Return the citation key of an obs4MIPs, obs4REF or PMP climatology dataset.

    Examples
    --------
    >>> _obs_key("HadISST-1-1")
    ['obs:HadISST-1-1']
    """
    source = _text(source_id)
    return [f"{OBS_PREFIX}{source}"] if source else []


def _esmvaltool_reference_key(project: Any, source_id: Any) -> list[str]:
    """
    Return the citation key of an ESMValTool reference dataset.

    Examples
    --------
    >>> _esmvaltool_reference_key("OBS6", "ERA5")
    ['esmvaltool-obs:OBS6.ERA5']
    """
    project, source = _text(project), _text(source_id)
    return [f"{ESMVALTOOL_OBS_PREFIX}{project}.{source}"] if project and source else []


def _model_keys(compute: Callable[..., list[str]]) -> Callable[[Mapping[str, Any]], list[str]]:
    def keys(metadata: Mapping[str, Any]) -> list[str]:
        return compute(
            metadata.get("activity_id"),
            metadata.get("institution_id"),
            metadata.get("source_id"),
            metadata.get("experiment_id"),
        )

    return keys


def _obs_keys(metadata: Mapping[str, Any]) -> list[str]:
    return _obs_key(metadata.get("source_id"))


def _esmvaltool_keys(metadata: Mapping[str, Any]) -> list[str]:
    return _esmvaltool_reference_key(metadata.get("project"), metadata.get("source_id"))


_DATASET_KEYS: dict[SourceDatasetType, tuple[str, Callable[[Mapping[str, Any]], list[str]]]] = {
    SourceDatasetType.CMIP7: (MODEL_DATA, _model_keys(_cmip7_keys)),
    SourceDatasetType.CMIP6: (MODEL_DATA, _model_keys(_cmip6_keys)),
    SourceDatasetType.obs4MIPs: (REFERENCE_DATA, _obs_keys),
    SourceDatasetType.obs4REF: (REFERENCE_DATA, _obs_keys),
    SourceDatasetType.PMPClimatology: (REFERENCE_DATA, _obs_keys),
    SourceDatasetType.ESMValToolReference: (REFERENCE_DATA, _esmvaltool_keys),
}


def dataset_citation_keys(
    dataset_type: SourceDatasetType | str, metadata: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """
    Return the citation keys of a dataset, with the kind of each.

    Parameters
    ----------
    dataset_type
        The type of the dataset
    metadata
        The dataset's metadata, such as a row of the data catalog or the columns of its database row

    Returns
    -------
    :
        ``(key, kind)`` pairs, empty if the metadata lacks what a key needs

    Examples
    --------
    >>> dataset_citation_keys(
    ...     SourceDatasetType.CMIP7,
    ...     {
    ...         "activity_id": "CMIP",
    ...         "institution_id": "UKNCSP",
    ...         "source_id": "UKCM2-0-LL",
    ...         "experiment_id": "piControl",
    ...     },
    ... )
    [('cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl', 'model-data')]
    """
    entry = _DATASET_KEYS.get(SourceDatasetType(dataset_type))
    if entry is None:
        return []
    kind, compute = entry
    return [(key, kind) for key in compute(metadata)]

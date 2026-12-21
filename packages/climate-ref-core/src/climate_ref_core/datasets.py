"""
Dataset filtering and version selection.

The catalog classes that used to live here moved to :mod:`climate_ref_core.catalog`.
Importing them from this module still works but emits a ``DeprecationWarning``.
The aliases will be removed in climate-ref-core 0.23.0.
"""

import re
import warnings
from collections.abc import Sequence
from typing import Any

import pandas as pd
from attrs import field, frozen

from climate_ref_core.catalog._model import _clean_facets

# Import and re-export from source_types for backward compatibility
from climate_ref_core.source_types import Selector, SourceDatasetType

__all__ = [
    "FacetFilter",
    "Selector",
    "SourceDatasetType",
    "select_latest_version",
    "version_sort_key",
]

_PUBLIC_REPLACEMENT = "Import {target} from climate_ref_core.catalog instead."
_MOVED_TO_CATALOG: dict[str, tuple[str, str]] = {
    "Catalog": ("Catalog", _PUBLIC_REPLACEMENT),
    "DatasetCollection": ("DatasetCollection", _PUBLIC_REPLACEMENT),
    "ExecutionDatasetCollection": ("Catalog", _PUBLIC_REPLACEMENT),
    "sort_selector": ("sort_selector", "DatasetCollection sorts its selector on construction."),
}


def __getattr__(name: str) -> Any:
    if name not in _MOVED_TO_CATALOG:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from climate_ref_core.catalog import _model  # noqa: PLC0415

    target, advice = _MOVED_TO_CATALOG[name]
    warnings.warn(
        f"climate_ref_core.datasets.{name} is deprecated and will be removed in climate-ref-core 0.23.0. "
        + advice.format(target=target),
        DeprecationWarning,
        stacklevel=2,
    )
    return getattr(_model, target)


_VERSION_NUMERIC_RE = re.compile(r"^v(\d+)$")


def version_sort_key(version: object) -> int:
    """
    Return a numeric ordering key for a dataset version string.

    Handles the ``vYYYYMMDD`` and ``vN`` forms by comparing the integer value after the leading ``v``
    (so ``v10`` > ``v2``, unlike lexicographic ordering).
    Non-conforming or missing values sort lowest (``-1``).
    """
    match = _VERSION_NUMERIC_RE.match(str(version))
    return int(match.group(1)) if match else -1


def select_latest_version(
    datasets: pd.DataFrame,
    *,
    version_column: str = "version",
    group_by: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Return only the rows belonging to the numerically-latest dataset version.

    Versions are compared with :func:`version_sort_key`,
    so ``v10`` is preferred over ``v2`` and ``vYYYYMMDD`` forms order chronologically.
    When ``group_by`` columns are given the latest version is chosen independently within each group.
    """
    version_key = datasets[version_column].map(version_sort_key)
    if group_by is None:
        is_latest = version_key == version_key.max()
    else:
        max_version_key = version_key.groupby(
            [datasets[column] for column in group_by], sort=False
        ).transform("max")
        is_latest = version_key == max_version_key
    return datasets[is_latest]


@frozen
class FacetFilter:
    """
    A filter to apply to a data catalog of datasets.
    """

    facets: dict[str, tuple[str, ...]] = field(converter=_clean_facets)
    """
    Filters to apply to the data catalog.

    The keys are the metadata fields to filter on, and the values are the values to filter on.
    The result will only contain datasets where for all fields,
    the value of the field is one of the given values.
    """

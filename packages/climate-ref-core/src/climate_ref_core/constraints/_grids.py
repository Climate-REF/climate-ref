"""Constraints that choose between the grids a variable is published on."""

import re
from typing import Protocol, runtime_checkable

import pandas as pd
from attrs import field, frozen

from climate_ref_core.constraints._base import ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import (
    drop_rows,
    iter_subgroups,
    not_preferred,
    to_tuple,
    with_unique_labels,
)

_RESOLUTION_KM_RE = re.compile(r"\s*([0-9.]+)\s*km\s*")


@runtime_checkable
class GridPreference(Protocol):
    """
    A rule for choosing one grid when a variable is published on several.

    CMIP7 grids are described by the
    [Essential Model Documentation](https://github.com/WCRP-CMIP/Essential-Model-Documentation),
    which has a [grid viewer](https://emd.wcrp-cmip.org/docs/grid_viewer/horizontal/).
    A native grid is likely the one that is not regular lat/lon.
    """

    def choose(self, grids: pd.DataFrame, data_catalog: pd.DataFrame) -> str:
        """
        Choose the grid to keep.

        Parameters
        ----------
        grids
            The candidate grids, one row per ``grid_label``.
            Each row holds the facets of the first dataset on that grid.
        data_catalog
            The data catalog of datasets

        Returns
        -------
        :
            The ``grid_label`` of the chosen grid
        """
        ...


@frozen
class PreferNativeGrid:
    """
    Prefer the native grid, then the finest resolution.

    The CMIP6 native grid ``gn`` comes first, then the finest ``nominal_resolution``.

    CMIP7 grid labels carry no meaning, so for CMIP7 this picks the finest ``nominal_resolution``.
    Resolutions that are missing or not given in km sort last,
    and the grid label breaks any remaining tie.
    """

    def choose(self, grids: pd.DataFrame, data_catalog: pd.DataFrame) -> str:
        """
        Choose the native or finest grid.
        """
        resolutions = (
            grids["nominal_resolution"]
            if "nominal_resolution" in grids.columns
            else pd.Series(None, index=grids.index)
        )

        def sort_key(row: int) -> tuple[bool, float, str]:
            label = str(grids["grid_label"].iloc[row])
            match = _RESOLUTION_KM_RE.fullmatch(str(resolutions.iloc[row]))
            resolution = float(match.group(1)) if match else float("inf")
            return (label != "gn", resolution, label)

        return str(grids["grid_label"].iloc[min(range(len(grids)), key=sort_key)])


@frozen
class SelectSingleGrid(ExplainingConstraint):
    """
    Keep a single grid per variable within each group.

    A model may publish one variable on several grids, such as its native grid and a regridded copy.
    A group that spans realms cannot be split by ``grid_label``,
    because CMIP7 labels each realm's grid separately, so this constraint drops the extra copies instead.

    The ``preference`` decides which grid is kept (:class:`PreferNativeGrid` by default).
    """

    group_by: tuple[str, ...] = field(converter=to_tuple)
    """The facets defining each variable of a model, within which a single grid is kept."""

    preference: GridPreference = field(factory=PreferNativeGrid)
    """The rule that chooses which grid to keep."""

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report the grids dropped from each group."""
        if group.empty or "grid_label" not in group.columns:
            return ConstraintResult(group)

        dropped = []
        reasons = []
        for selector, subgroup in iter_subgroups(with_unique_labels(group), self.group_by, dropna=False):
            grids = subgroup.dropna(subset=["grid_label"]).drop_duplicates("grid_label")
            if len(grids) <= 1:
                continue
            preferred = self.preference.choose(grids, data_catalog)
            others = subgroup.loc[~subgroup["grid_label"].isin([preferred]), "grid_label"]
            dropped.append(others.index)
            reasons.append(not_preferred(selector, "grid_label", preferred, others))
        return drop_rows(group, dropped, reasons)

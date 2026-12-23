"""Constraints that keep or drop datasets by their facet values."""

from typing import Literal

import pandas as pd
from attrs import field, frozen
from loguru import logger

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import to_tuple, to_tuple_dict


@frozen
class RequireFacets(ExplainingConstraint):
    """
    A constraint that requires datasets to have certain facet values.
    """

    dimension: str
    """The name of the facet to filter on."""

    required_facets: tuple[str, ...] = field(converter=to_tuple)
    "The required facet values."

    operator: Literal["all", "any"] = "all"
    """Whether all or any of the required facets must be present."""

    group_by: tuple[str, ...] | None = field(converter=to_tuple, default=None)
    """
    The facets to group the datasets by.

    Each group created by `group_by` must contain at least one dataset where the
    value of the given dimension is in the list of required facet values.

    For example, if there are multiple models and variables in the selection,
    `group_by` can be used to make sure that only those models are selected that
    provide all required variables.

    Datasets with a missing value in `group_by` form a group of their own.
    """

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report missing facet values even when other subgroups survive."""
        # A subgroup can share row labels with another after a constraint adds files.
        rows = group if group.index.is_unique else group.reset_index(drop=True)
        select = None
        reasons = []
        groups = (
            rows.groupby(list(self.group_by), observed=True, dropna=False) if self.group_by else [((), rows)]
        )
        for key, subgroup in groups:
            available = subgroup[self.dimension].values
            missing = tuple(value for value in self.required_facets if value not in available)
            satisfied = not missing if self.operator == "all" else len(missing) < len(self.required_facets)
            if satisfied:
                continue
            selector = tuple(zip(self.group_by or (), map(str, key), strict=True))
            reasons.append(
                ConstraintFailure(
                    "missing_facets",
                    selector,
                    {"dimension": self.dimension, "operator": self.operator, "missing": missing},
                )
            )
            if select is None:
                select = pd.Series(True, index=rows.index)
            select.loc[subgroup.index] = False
        return ConstraintResult(group if select is None else group.iloc[select.to_numpy()], tuple(reasons))


@frozen
class IgnoreFacets:
    """
    A constraint that ignores certain facet values.

    Datasets with these facet values are removed from the selection.
    """

    facets: dict[str, str | tuple[str, ...]] = field(converter=to_tuple_dict)
    """The facet values to ignore."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Filter out datasets with the ignored facets.
        """
        mask = group[list(self.facets)].isin(self.facets).all(axis="columns")
        if mask.any():
            logger.debug(f"Ignoring files {', '.join(group.loc[mask, 'path'])} becauseof {self}")
        return group[~mask]


@frozen
class SelectPreferredFacet:
    """
    Keep only the most preferred of several interchangeable facet values.

    Some diagnostics accept one of several variables, e.g. sea surface temperature as ``tos``
    or as the top level of ``thetao``.
    When a model publishes more than one of them,
    only the datasets of the first value in ``preference`` that is present are kept.
    Datasets whose ``dimension`` is not listed in ``preference`` (cell measures, other variables)
    are never removed.
    """

    dimension: str
    """The facet the preference is about, e.g. ``variable_id`` or ``branded_variable``."""

    preference: tuple[str, ...] = field(converter=to_tuple)
    """The interchangeable facet values, most preferred first."""

    group_by: tuple[str, ...] | None = field(converter=to_tuple, default=None)
    """
    The facets defining each subgroup within which one value is chosen.

    By default the choice is made once for the whole group.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Drop the datasets of the less preferred values.
        """
        if group.empty or self.dimension not in group.columns:
            return group

        keep = pd.Series(True, index=group.index)
        subgroups = [group] if not self.group_by else (g for _, g in group.groupby(list(self.group_by)))
        for subgroup in subgroups:
            values = subgroup[self.dimension]
            chosen = next((value for value in self.preference if (values == value).any()), None)
            if chosen is None:
                continue
            dropped = values.isin(self.preference) & (values != chosen)
            if dropped.any():
                logger.debug(
                    f"Using {self.dimension}={chosen!r} and dropping {sorted(set(values[dropped]))} "
                    f"because of {self}"
                )
            keep.loc[subgroup.index[dropped]] = False
        return group[keep]

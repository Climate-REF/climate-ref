"""Constraints that keep or drop datasets by their facet values."""

from typing import Literal

import pandas as pd
from attrs import field, frozen

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import (
    drop_rows,
    iter_subgroups,
    not_preferred,
    to_tuple,
    to_tuple_dict,
    with_unique_labels,
)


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
        dropped = []
        reasons = []
        for selector, subgroup in iter_subgroups(with_unique_labels(group), self.group_by, dropna=False):
            available = subgroup[self.dimension].values
            missing = tuple(value for value in self.required_facets if value not in available)
            satisfied = not missing if self.operator == "all" else len(missing) < len(self.required_facets)
            if satisfied:
                continue
            reasons.append(
                ConstraintFailure(
                    "missing_facets",
                    selector,
                    {"dimension": self.dimension, "operator": self.operator, "missing": missing},
                )
            )
            dropped.append(subgroup.index)
        return drop_rows(group, dropped, reasons)


@frozen
class IgnoreFacets(ExplainingConstraint):
    """
    A constraint that ignores certain facet values.

    Datasets with these facet values are removed from the selection.
    """

    facets: dict[str, str | tuple[str, ...]] = field(converter=to_tuple_dict)
    """The facet values to ignore."""

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report each ignored combination of facet values."""
        facets = group[list(self.facets)]
        mask = facets.isin(self.facets).all(axis="columns")
        reasons = tuple(
            ConstraintFailure("ignored_facets", tuple(zip(self.facets, map(str, values), strict=True)))
            for values in facets[mask].drop_duplicates().itertuples(index=False, name=None)
        )
        return ConstraintResult(group[~mask], reasons)


@frozen
class SelectPreferredFacet(ExplainingConstraint):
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

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report the less preferred values dropped from each subgroup."""
        if group.empty or self.dimension not in group.columns:
            return ConstraintResult(group)

        dropped = []
        reasons = []
        for selector, subgroup in iter_subgroups(with_unique_labels(group), self.group_by):
            values = subgroup[self.dimension]
            chosen = next((value for value in self.preference if (values == value).any()), None)
            if chosen is None:
                continue
            others = values[values.isin(self.preference) & (values != chosen)]
            if not others.empty:
                dropped.append(others.index)
                reasons.append(not_preferred(selector, self.dimension, chosen, others))
        return drop_rows(group, dropped, reasons)

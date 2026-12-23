"""Constraints that choose between ensemble members."""

import pandas as pd
from attrs import field, frozen

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import (
    drop_rows,
    iter_subgroups,
    member_sort_key,
    not_preferred,
    to_tuple,
    with_unique_labels,
)


@frozen
class SelectFirstMember(ExplainingConstraint):
    """
    Keep a single ensemble member per group.

    Within each group defined by ``group_by``, only the datasets belonging to a single
    ensemble member are retained: the member with the lowest CMIP indices (``r1i1p1f1``
    when present, see :func:`member_sort_key`).

    Some diagnostic scripts expect exactly one member per model and error when given
    several (e.g. ``None or too many matching files``). The REF otherwise passes every
    ingested member of a model into a single execution, so this constraint reduces each
    model to one representative member.
    """

    member_facet: str = "member_id"
    """The facet identifying the ensemble member (``member_id`` for CMIP6, ``variant_label`` for CMIP7)."""

    group_by: tuple[str, ...] = field(converter=to_tuple, default=("source_id",))
    """The facets defining each model within which a single member is kept."""

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report the other members, and any rows without a value for every facet in ``group_by``."""
        if group.empty or self.member_facet not in group.columns:
            return ConstraintResult(group)

        rows = with_unique_labels(group)
        dropped = []
        reasons = []
        ungrouped = rows[list(self.group_by)].isna().any(axis="columns")
        if ungrouped.any():
            dropped.append(rows.index[ungrouped])
            reasons.append(ConstraintFailure("missing_group_keys", details={"group_by": self.group_by}))
        for selector, subgroup in iter_subgroups(rows, self.group_by):
            members = subgroup[self.member_facet]
            if members.isna().all():
                # No member information to select on; keep the subgroup unchanged.
                continue
            first = min(members.dropna().unique(), key=member_sort_key)
            others = members[~members.isin([first])]
            if not others.empty:
                dropped.append(others.index)
                reasons.append(not_preferred(selector, self.member_facet, first, others))
        return drop_rows(group, dropped, reasons)

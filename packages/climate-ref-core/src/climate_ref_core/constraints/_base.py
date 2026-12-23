"""The constraint interfaces and the functions that run a constraint."""

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

import pandas as pd
from attrs import field, frozen
from loguru import logger

from climate_ref_core.constraints._rules import check_rows
from climate_ref_core.source_types import Selector


@runtime_checkable
class GroupConstraint(Protocol):
    """
    An operation to perform on a group of datasets resulting in a new group of datasets.

    This is applied to a group of datasets representing the inputs to a potential diagnostic execution.

    If the operation results in an empty group, the constraint is considered not satisfied.
    The group must satisfy all constraints to be processed.

    A constraint may keep rows, drop rows, or add rows copied from the data catalog.
    It must not change a value or row label, add a column, make up a row or repeat a file.
    The REF checks this each time a constraint runs and raises `ConstraintRuleError` if a rule is broken.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Perform an operation on the group of datasets.

        A new group of datasets should be returned if modifications are required,
        and the input group should not be modified. If no modifications are required,
        return the input group unchanged.
        Return an empty frame when no rows satisfy the constraint.

        Parameters
        ----------
        group
            A group of datasets that is being validated.
        data_catalog
            The data catalog of datasets

        Returns
        -------
        :
            The updated group of datasets
        """
        ...


@frozen
class ConstraintFailure:
    """Evidence for one rejected subgroup, relative to the original group selector."""

    code: str
    selector: Selector = ()
    details: dict[str, object] = field(factory=dict)


@frozen
class ConstraintResult:
    """Rows to pass to the next constraint and reasons for any rejections."""

    remaining: pd.DataFrame
    reasons: tuple[ConstraintFailure, ...] = ()


class ExplainingConstraint(ABC):
    """Implement one operation for discovery and callers that only need a frame."""

    __slots__ = ()

    @abstractmethod
    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Return surviving rows and any failures without mutating the input."""
        ...

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """Keep the original GroupConstraint interface for direct callers."""
        return self.apply_with_reasons(group, data_catalog).remaining


def evaluate_constraint(
    constraint: GroupConstraint, group: pd.DataFrame, data_catalog: pd.DataFrame
) -> ConstraintResult:
    """
    Run a constraint once and check that it followed the rules in `GroupConstraint`.

    Raises
    ------
    ConstraintRuleError
        If the constraint changed a value or row label, added a column, made up a row or repeated a file
    """
    # From pandas 3, editing a shallow copy in place leaves the original alone.
    inputs = group.copy(deep=False), data_catalog.copy(deep=False)
    # A subclass that overrides apply must not be bypassed.
    if isinstance(constraint, ExplainingConstraint) and type(constraint).apply is ExplainingConstraint.apply:
        result = constraint.apply_with_reasons(*inputs)
    else:
        result = ConstraintResult(constraint.apply(*inputs))
    check_rows(type(constraint).__name__, group, data_catalog, result.remaining)
    return result


def apply_constraint(
    dataframe: pd.DataFrame,
    constraint: GroupConstraint,
    data_catalog: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Apply a constraint to a group of datasets

    Parameters
    ----------
    dataframe:
        The group of datasets to apply the constraint to.
    constraint
        The constraint to apply.
    data_catalog
        The data catalog of all datasets.

    Returns
    -------
    :
        The updated group of datasets or None if the constraint was not satisfied

    Raises
    ------
    ConstraintRuleError
        If the constraint changed a value or row label, added a column, made up a row or repeated a file
    """
    updated_group = evaluate_constraint(constraint, dataframe, data_catalog).remaining
    if updated_group.empty:
        logger.debug(
            "Constraint {} not satisfied for {} rows",
            constraint,
            len(dataframe),
        )
        return None

    return updated_group

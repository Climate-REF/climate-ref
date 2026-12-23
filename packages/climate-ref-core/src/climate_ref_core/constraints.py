"""
Dataset selection constraints
"""

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping
from functools import total_ordering
from itertools import accumulate
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd
from attrs import field, frozen
from loguru import logger

from climate_ref_core._constraint_rules import check_rows, file_columns
from climate_ref_core.datasets import SourceDatasetType, select_latest_version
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


def _to_tuple(value: str | tuple[str, ...] | None) -> tuple[str, ...]:
    """
    Normalize value to a tuple of strings.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _to_tuple_dict(value: dict[str, str | tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """
    Normalize value to a dict of tuples of strings.
    """
    return {k: _to_tuple(v) for k, v in value.items()}


@frozen
class RequireFacets(ExplainingConstraint):
    """
    A constraint that requires datasets to have certain facet values.
    """

    dimension: str
    """The name of the facet to filter on."""

    required_facets: tuple[str, ...] = field(converter=_to_tuple)
    "The required facet values."

    operator: Literal["all", "any"] = "all"
    """Whether all or any of the required facets must be present."""

    group_by: tuple[str, ...] | None = field(converter=_to_tuple, default=None)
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

    facets: dict[str, str | tuple[str, ...]] = field(converter=_to_tuple_dict)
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
class AddSupplementaryDataset:
    """
    Include e.g. a cell measure or ancillary variable in the selection.
    """

    supplementary_facets: Mapping[str, str | tuple[str, ...]]
    """
    Facets describing the supplementary dataset.
    """

    matching_facets: tuple[str, ...]
    """
    Facets that must match with datasets in the selection.
    """

    optional_matching_facets: tuple[str, ...]
    """
    Select only the best matching datasets based on similarity with these facets.
    """

    def apply(
        self,
        group: pd.DataFrame,
        data_catalog: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Add a supplementary dataset to the group.
        """
        supplementary_facets: defaultdict[str, tuple[str, ...]] = defaultdict(tuple)
        for facet, values in self.supplementary_facets.items():
            supplementary_facets[facet] = values if isinstance(values, tuple) else (values,)

        for facet in self.matching_facets:
            values = tuple(group[facet].unique())
            supplementary_facets[facet] += values

        mask = data_catalog[list(supplementary_facets)].isin(supplementary_facets).all(axis="columns")
        supplementary_group = data_catalog[mask]
        if not supplementary_group.empty:
            # Save the original index and reset to a unique RangeIndex.
            # The data catalog index can contain duplicate labels (e.g. multiple
            # file entries for the same dataset) which causes pandas ``|=`` to
            # fail with "cannot reindex on an axis with duplicate labels".
            original_index = supplementary_group.index.copy()
            supplementary_group = supplementary_group.reset_index(drop=True)

            matching_facets = list(self.matching_facets)
            facets = matching_facets + list(self.optional_matching_facets)
            datasets = group[facets].drop_duplicates()
            select = pd.Series(False, index=supplementary_group.index)
            for i in range(len(datasets)):
                dataset = datasets.iloc[i]
                # Restrict the supplementary datasets to those that match the main dataset.
                supplementaries = supplementary_group[
                    (supplementary_group[matching_facets] == dataset[matching_facets]).all(axis="columns")
                ]
                if not supplementaries.empty:
                    # Select the best matching supplementary dataset based on the optional matching facets.
                    scores = (supplementaries[facets] == dataset).sum(axis="columns")
                    supplementaries = supplementaries[scores == scores.max()]
                    if "version" in supplementaries.columns:
                        # Select the latest version if there are multiple matches.
                        supplementaries = select_latest_version(supplementaries)
                    # Catalog order can change between solves, so break ties on the facet values.
                    first_supplementary_dataset = min(
                        supplementaries[facets].drop_duplicates().itertuples(index=False, name=None),
                        key=lambda values: [_member_sort_key(value) for value in values],
                    )
                    select |= (supplementaries[facets] == first_supplementary_dataset).all(axis="columns")

            supplementary_group = supplementary_group[select]
            # Restore the original index so downstream concatenation is consistent
            supplementary_group.index = original_index[list(select)]

        files = file_columns(group, supplementary_group)
        if "path" in files:
            selected = pd.MultiIndex.from_frame(group[files])
            supplementary_group = supplementary_group[
                ~pd.MultiIndex.from_frame(supplementary_group[files]).isin(selected)
            ]

        if supplementary_group.empty:
            return group
        # Drop all-NA columns before concat as the default behaviour will change in pandas 3
        return pd.concat(
            [
                group.dropna(axis="columns", how="all"),
                supplementary_group.dropna(axis="columns", how="all"),
            ]
        )

    @classmethod
    def from_defaults(
        cls,
        variable: str,
        source_type: SourceDatasetType,
    ) -> Self:
        """
        Include e.g. a cell measure or ancillary variable in the selection.

        The constraint is created using the defaults for the source_type.

        Parameters
        ----------
        variable:
            The name of the variable to add.
        source_type:
            The source_type of the variable to add.

        Returns
        -------
        :
            A constraint to include a supplementary variable.

        """
        kwargs: dict[SourceDatasetType, dict[str, tuple[str, ...]]] = {
            SourceDatasetType.CMIP6: {
                "matching_facets": (
                    "source_id",
                    "grid_label",
                ),
                "optional_matching_facets": (
                    "table_id",
                    "experiment_id",
                    "member_id",
                    "version",
                ),
            },
            SourceDatasetType.CMIP7: {
                "matching_facets": (
                    "source_id",
                    "grid_label",
                ),
                "optional_matching_facets": (
                    "experiment_id",
                    "variant_label",  # CMIP7 uses variant_label instead of member_id
                ),
            },
        }
        variable_facet: dict[SourceDatasetType, str] = {
            SourceDatasetType.CMIP6: "variable_id",
            SourceDatasetType.CMIP7: "variable_id",
        }

        supplementary_facets = {variable_facet[source_type]: variable}
        source_kwargs = kwargs[source_type]
        return cls(
            supplementary_facets,
            matching_facets=source_kwargs["matching_facets"],
            optional_matching_facets=source_kwargs["optional_matching_facets"],
        )


@frozen
@total_ordering
class PartialDateTime:  # noqa: PLW1641
    """
    A partial datetime object that can be used to compare datetimes.

    Only the specified fields are used for comparison.
    """

    year: int | None = None
    month: int | None = None
    day: int | None = None
    hour: int | None = None
    minute: int | None = None
    second: int | None = None

    @property
    def _attrs(self) -> dict[str, int]:
        """The attributes that are set."""
        return {
            a: v
            for a in self.__slots__  # type: ignore[attr-defined]
            if not a.startswith("_") and (v := getattr(self, a)) is not None
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(f'{a}={v}' for a, v in self._attrs.items())})"

    def __eq__(self, other: object) -> bool:
        # Use duck typing to support both datetime.datetime and cftime.datetime
        for attr, value in self._attrs.items():
            other_value = getattr(other, attr, None)
            if other_value is None:
                msg = (
                    f"Cannot compare PartialDateTime: object {other} of type "
                    f"{type(other)} has no attribute '{attr}'"
                )
                raise TypeError(msg)
            if value != other_value:
                return False
        return True

    def __lt__(self, other: object) -> bool:
        # Use duck typing to support both datetime.datetime and cftime.datetime
        for attr, value in self._attrs.items():
            other_value = getattr(other, attr, None)
            if other_value is None:
                msg = (
                    f"Cannot compare PartialDateTime: object {other} of type "
                    f"{type(other)} has no attribute '{attr}'"
                )
                raise TypeError(msg)
            if value != other_value:
                return value < other_value  # type: ignore[no-any-return]
        return False


@frozen
class RequireTimerange(ExplainingConstraint):
    """
    A constraint that requires datasets to have a specific timerange.

    Specify the start and/or end of the required timerange using a precision
    that matches the frequency of the datasets.

    For example, to ensure that datasets at monthly frequency cover the period
    from 2000 to 2010, use start=PartialDateTime(year=2000, month=1) and
    end=PartialDateTime(year=2010, month=12).
    """

    group_by: tuple[str, ...]
    """
    The fields to group the datasets by. Groups that do not cover the timerange
    will be removed.
    """

    start: PartialDateTime | None = None
    """
    The start time of the required timerange. If None, no start time is required.
    """

    end: PartialDateTime | None = None
    """
    The end time of the required timerange. If None, no end time is required.
    """

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Check the requested bounds and continuity for each time series."""
        return _check_timeranges(group, self.group_by, self.start, self.end)


@frozen
class RequireContiguousTimerange(ExplainingConstraint):
    """Require each time series to have a contiguous timerange."""

    group_by: tuple[str, ...]
    """Fields identifying a time series."""

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report calendar conflicts and gaps between consecutive files."""
        return _check_timeranges(group, self.group_by)


# Allow a monthly step, but reject a missing month.
_MAX_GAP = pd.Timedelta(days=45)


def _check_timeranges(
    group: pd.DataFrame,
    group_by: tuple[str, ...],
    start: PartialDateTime | None = None,
    end: PartialDateTime | None = None,
) -> ConstraintResult:
    # Labels can repeat after adding supplementary files. Keep the caller's original labels.
    rows = group if group.index.is_unique else group.reset_index(drop=True)
    dated = rows.dropna(subset=["start_time", "end_time"])
    columns = ["start_time", "end_time"]
    if "calendar" in dated:
        columns.append("calendar")
    select = None
    reasons = []
    for key, series in dated.groupby(list(group_by), observed=True)[columns]:
        selector = tuple(zip(group_by, map(str, key), strict=True))
        failures = _time_failures(series, selector, start, end)
        if failures:
            reasons.extend(failures)
            if select is None:
                select = pd.Series(True, index=rows.index)
            select.loc[series.index] = False

    remaining = group if select is None else group.iloc[select.to_numpy()]
    return ConstraintResult(remaining, tuple(reasons))


def _time_failures(
    series: pd.DataFrame, selector: Selector, start: PartialDateTime | None, end: PartialDateTime | None
) -> list[ConstraintFailure]:
    # Incompatible cftime dates cannot safely be ordered, even to check bounds.
    if len(series) > 1 and "calendar" in series:
        calendars = series["calendar"].dropna().unique()
        if len(calendars) > 1:
            return [ConstraintFailure("mixed_calendars", selector, {"calendars": tuple(sorted(calendars))})]

    failures = []
    if start is not None and (first := series["start_time"].min()) > start:
        failures.append(
            ConstraintFailure("late_start", selector, {"required": start._attrs, "actual": str(first)})
        )
    if end is not None and (last := series["end_time"].max()) < end:
        failures.append(
            ConstraintFailure("early_end", selector, {"required": end._attrs, "actual": str(last)})
        )
    if failures or len(series) < 2:  # noqa: PLR2004
        return failures

    ordered = series.sort_values("start_time", kind="stable")
    starts, ends = ordered["start_time"], ordered["end_time"]
    # One file can span later ones, so measure from the latest end so far.
    try:
        covered = pd.Series(list(accumulate(ends, max)))
        gaps = starts.values[1:] - covered.values[:-1]  # type: ignore[operator]
    except TypeError:
        # Preserve the date-only comparison for cftime objects without calendar metadata.
        starts, ends = (pd.to_datetime(dates.astype(str)) for dates in (starts, ends))
        covered = ends.cummax()
        gaps = starts.values[1:] - covered.values[:-1]  # type: ignore[operator]
    for i in np.flatnonzero(gaps > _MAX_GAP):
        failures.append(
            ConstraintFailure(
                "time_gap",
                selector,
                {
                    "previous_end": str(covered.iloc[i]),
                    "next_start": str(starts.iloc[i + 1]),
                    "max_gap_days": _MAX_GAP.days,
                },
            )
        )
    return failures


@frozen
class RequireOverlappingTimerange(ExplainingConstraint):
    """Require a common time interval across all time series."""

    group_by: tuple[str, ...]
    """Fields identifying each time series."""

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report the limiting dates when the intersection has no duration."""
        dated = group.dropna(subset=["start_time", "end_time"])
        if len(dated) < 2:  # noqa: PLR2004
            return ConstraintResult(group)

        series = dated.groupby(list(self.group_by), observed=True)
        if not series.ngroups:
            missing = ConstraintFailure("missing_group_keys", details={"group_by": self.group_by})
            return ConstraintResult(group.iloc[:0], (missing,))
        starts = series["start_time"].min()
        ends = series["end_time"].max()
        try:
            latest, earliest = starts.max(), ends.min()
            overlaps = latest < earliest
        except TypeError:
            # cftime objects from different calendars may not be directly comparable.
            latest, earliest = starts.apply(str).max(), ends.apply(str).min()
            overlaps = latest < earliest
        if overlaps:
            return ConstraintResult(group)
        reason = ConstraintFailure(
            "no_overlap",
            details={"latest_start": str(latest), "earliest_end": str(earliest)},
        )
        return ConstraintResult(group.iloc[:0], (reason,))


@frozen
class AddParentDataset:
    """
    Include a dataset's parent in the selection.
    """

    parent_facet_map: dict[str, str]
    """
    Mapping from child to parent facets.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Include a dataset's parent in the selection.

        """
        all_parent_facets = sorted({*self.parent_facet_map.keys(), *self.parent_facet_map.values()})

        # Remove datasets that do not have all parent facets set.
        valid_group = group[all_parent_facets].dropna(axis="index")

        # Add the parent datasets from the data catalog.
        select = pd.Series(False, index=data_catalog.index)
        select.loc[valid_group.index] = True
        for _, child_dataset in valid_group.groupby(all_parent_facets):
            child_facets = {facet: child_dataset[facet].unique().tolist() for facet in all_parent_facets}
            parent_facets = {
                parent_facet: child_facets[child_facet]
                for parent_facet, child_facet in self.parent_facet_map.items()
            }
            parent_dataset = data_catalog[
                data_catalog[list(parent_facets)].isin(parent_facets).all(axis="columns")
            ]
            if parent_dataset.empty:
                # Drop the child dataset if no parent dataset is found.
                logger.debug(
                    f"Constraint {self} not satisfied because no parent dataset found for "
                    f"{', '.join(f'{k}={v}' for k, v in child_facets.items())}"
                )
                select.loc[child_dataset.index] = False
            else:
                # Add the latest version of the dataset to the selection.
                parent_dataset = select_latest_version(parent_dataset)
                select.loc[parent_dataset.index] = True

        return data_catalog[select]

    @classmethod
    def from_defaults(
        cls,
        source_type: SourceDatasetType,
    ) -> Self:
        """
        Include a dataset's parent in the selection.

        The constraint is created using the defaults for the source_type.

        Parameters
        ----------
        source_type:
            The source_type of the variable to add.

        Returns
        -------
        :
            A constraint to include a dataset's parent in the selection.

        """
        parent_facet_options = {
            SourceDatasetType.CMIP6: {
                "source_id": "parent_source_id",
                "experiment_id": "parent_experiment_id",
                "variant_label": "parent_variant_label",
                "table_id": "table_id",
                "variable_id": "variable_id",
                "grid_label": "grid_label",
            },
            SourceDatasetType.CMIP7: {
                "source_id": "parent_source_id",
                "experiment_id": "parent_experiment_id",
                "variant_label": "parent_variant_label",
                "variable_id": "variable_id",
                "branding_suffix": "branding_suffix",
                "frequency": "frequency",
                "region": "region",
                "grid_label": "grid_label",
            },
        }
        return cls(parent_facet_map=parent_facet_options[source_type])


_MEMBER_RE = re.compile(r"r(\d+)i(\d+)p(\d+)f(\d+)")


def _member_sort_key(member: str) -> tuple[int, tuple[int, ...] | str]:
    """
    Sort key that orders CMIP ensemble members numerically.

    Members matching ``r<r>i<i>p<p>f<f>`` sort first, ordered by their numeric
    (realization, initialization, physics, forcing) indices, so ``r1i1p1f1`` precedes
    both ``r2i1p1f1`` and ``r10i1p1f1``. Members that do not match sort afterwards by
    their raw string, keeping the ordering deterministic.
    """
    match = _MEMBER_RE.fullmatch(str(member))
    if match:
        return (0, tuple(int(value) for value in match.groups()))
    return (1, str(member))


@frozen
class SelectFirstMember:
    """
    Keep a single ensemble member per group.

    Within each group defined by ``group_by``, only the datasets belonging to a single
    ensemble member are retained: the member with the lowest CMIP indices (``r1i1p1f1``
    when present, see :func:`_member_sort_key`).

    Some diagnostic scripts expect exactly one member per model and error when given
    several (e.g. ``None or too many matching files``). The REF otherwise passes every
    ingested member of a model into a single execution, so this constraint reduces each
    model to one representative member.
    """

    member_facet: str = "member_id"
    """The facet identifying the ensemble member (``member_id`` for CMIP6, ``variant_label`` for CMIP7)."""

    group_by: tuple[str, ...] = field(converter=_to_tuple, default=("source_id",))
    """The facets defining each model within which a single member is kept."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only the first ensemble member within each group.
        """
        if group.empty or self.member_facet not in group.columns:
            return group

        keep = pd.Series(False, index=group.index)
        for _, subgroup in group.groupby(list(self.group_by)):
            members = subgroup[self.member_facet].dropna().unique()
            if len(members) == 0:
                # No member information to select on; keep the subgroup unchanged.
                keep.loc[subgroup.index] = True
                continue
            first = min(members, key=_member_sort_key)
            keep.loc[subgroup.index[subgroup[self.member_facet] == first]] = True
        return group[keep]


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

    preference: tuple[str, ...] = field(converter=_to_tuple)
    """The interchangeable facet values, most preferred first."""

    group_by: tuple[str, ...] | None = field(converter=_to_tuple, default=None)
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
class SelectSingleGrid:
    """
    Keep a single grid per variable within each group.

    A model may publish one variable on several grids, such as its native grid and a regridded copy.
    A group that spans realms cannot be split by ``grid_label``,
    because CMIP7 labels each realm's grid separately, so this constraint drops the extra copies instead.

    The ``preference`` decides which grid is kept (:class:`PreferNativeGrid` by default).
    """

    group_by: tuple[str, ...] = field(converter=_to_tuple)
    """The facets defining each variable of a model, within which a single grid is kept."""

    preference: GridPreference = field(factory=PreferNativeGrid)
    """The rule that chooses which grid to keep."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only the preferred grid within each group.
        """
        if group.empty or "grid_label" not in group.columns:
            return group

        keep = pd.Series(False, index=group.index)
        for _, subgroup in group.groupby(list(self.group_by), dropna=False):
            grids = subgroup.dropna(subset=["grid_label"]).drop_duplicates("grid_label")
            if len(grids) <= 1:
                keep.loc[subgroup.index] = True
                continue
            preferred = self.preference.choose(grids, data_catalog)
            keep.loc[subgroup.index[subgroup["grid_label"] == preferred]] = True
        return group[keep]

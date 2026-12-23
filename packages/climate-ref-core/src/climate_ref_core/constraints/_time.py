"""Constraints on the time range that datasets cover."""

from functools import total_ordering
from itertools import accumulate

import numpy as np
import pandas as pd
from attrs import frozen

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.source_types import Selector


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

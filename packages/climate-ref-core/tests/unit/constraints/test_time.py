import operator
from collections.abc import Callable
from datetime import datetime

import cftime
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from climate_ref_core.constraints import (
    PartialDateTime,
    RequireContiguousTimerange,
    RequireOverlappingTimerange,
    RequireTimerange,
)

COLUMNS = "variable_id start_time end_time"
CALENDAR_COLUMNS = "variable_id calendar start_time end_time"


def late_start(actual, variable_id="tas", **required):
    return (
        "late_start",
        {"variable_id": variable_id},
        {"required": required, "actual": f"{actual} 00:00:00"},
    )


def early_end(actual, variable_id="tas", **required):
    return ("early_end", {"variable_id": variable_id}, {"required": required, "actual": f"{actual} 00:00:00"})


def time_gap(previous_end, next_start, variable_id="tas"):
    return (
        "time_gap",
        {"variable_id": variable_id},
        {
            "previous_end": f"{previous_end} 00:00:00",
            "next_start": f"{next_start} 00:00:00",
            "max_gap_days": 45,
        },
    )


def mixed_calendars(*calendars):
    return ("mixed_calendars", {"variable_id": "tas"}, {"calendars": calendars})


def no_overlap(latest_start, earliest_end):
    details = {"latest_start": f"{latest_start} 00:00:00", "earliest_end": f"{earliest_end} 00:00:00"}
    return ("no_overlap", {}, details)


# Continuity rules shared by both constraints that need a contiguous series.
CONTIGUITY_CASES = [
    pytest.param(COLUMNS, [], [], [], id="nothing"),
    pytest.param(COLUMNS, ["tas 2000-01-16 2000-12-16"], [0], [], id="one file"),
    pytest.param(
        COLUMNS,
        ["tas 2001-01-16 2001-12-16", "tas 2000-01-16 2000-12-16"],
        [0, 1],
        [],
        id="files out of order",
    ),
    pytest.param(
        COLUMNS, ["tas 0500-01-16 0599-12-15", "tas 0600-01-16 0699-12-16"], [0, 1], [], id="monthly step"
    ),
    pytest.param(
        COLUMNS, ["tas 2000-01-01 2001-06-30", "tas 2001-01-01 2001-12-31"], [0, 1], [], id="files overlap"
    ),
    pytest.param(
        COLUMNS,
        ["tas 2000-01-16 2000-12-16", "tas 2003-01-16 2003-12-16", "pr 2000-01-16 2003-12-16"],
        [2],
        [time_gap("2000-12-16", "2003-01-16")],
        id="only the series with a gap is dropped",
    ),
    pytest.param(
        COLUMNS,
        ["tas 2000-01-16 2000-12-16", "areacella - -", "tas 2001-01-16 2001-12-16", "tas - 2001-12-16"],
        [0, 1, 2, 3],
        [],
        id="rows without both dates are ignored",
    ),
    pytest.param(
        COLUMNS,
        ["- 2000-01-16 2000-12-16", "- 2003-01-16 2003-12-16"],
        [0, 1],
        [],
        id="rows without a variable",
    ),
    pytest.param(
        CALENDAR_COLUMNS,
        ["tas 360_day 2000-01-01 2000-12-30", "tas 360_day 2001-01-01 2001-12-30"],
        [0, 1],
        [],
        id="cftime",
    ),
    pytest.param(
        CALENDAR_COLUMNS,
        ["tas noleap 2000-01-01 2000-12-31", "tas noleap 2003-01-01 2003-12-31"],
        [],
        [time_gap("2000-12-31", "2003-01-01")],
        id="cftime gap",
    ),
    pytest.param(
        CALENDAR_COLUMNS,
        ["tas noleap 2000-01-01 2000-12-31", "tas 360_day 2001-01-01 2001-12-30"],
        [],
        [mixed_calendars("360_day", "noleap")],
        id="mixed calendars in a series",
    ),
    pytest.param(
        CALENDAR_COLUMNS,
        ["tas noleap 2000-01-01 2000-12-31", "pr 360_day 2000-01-01 2000-12-30"],
        [0, 1],
        [],
        id="one calendar per series",
    ),
    *(
        pytest.param(
            CALENDAR_COLUMNS,
            [f"tas {name} 2000-01-01 2000-12-31", f"tas {alias} 2001-01-01 2001-12-31"],
            [0, 1],
            [],
            id=f"{alias} is {name}",
        )
        for name, alias in [("noleap", "365_day"), ("all_leap", "366_day"), ("standard", "gregorian")]
    ),
    pytest.param(
        CALENDAR_COLUMNS,
        ["tas noleap 2000-01-01 2000-12-31", "tas 365_day 2003-01-01 2003-12-31"],
        [],
        [time_gap("2000-12-31", "2003-01-01")],
        id="gap between two names for one calendar",
    ),
]


@pytest.mark.parametrize("constraint_type", [RequireTimerange, RequireContiguousTimerange])
@pytest.mark.parametrize("columns, rows, kept, reasons", CONTIGUITY_CASES)
def test_contiguity(check, constraint_type, columns, rows, kept, reasons):
    check(constraint_type(group_by=("variable_id",)), columns, rows, kept, reasons)


class TestRequireTimerange:
    @pytest.mark.parametrize(
        "columns, start, end, rows, kept, reasons",
        [
            pytest.param(COLUMNS, {"year": 2000}, {"year": 2001}, [], [], [], id="nothing"),
            pytest.param(
                COLUMNS,
                {"year": 2000, "month": 1},
                {"year": 2000, "month": 12},
                ["tas 2000-01-16 2000-12-16"],
                [0],
                [],
                id="exact bounds",
            ),
            pytest.param(
                COLUMNS, {"year": 2000}, None, ["tas 1990-01-01 1995-01-01"], [0], [], id="only a start"
            ),
            pytest.param(
                COLUMNS, None, {"year": 2000}, ["tas 2005-01-01 2010-01-01"], [0], [], id="only an end"
            ),
            pytest.param(
                COLUMNS,
                {"year": 2000, "month": 1},
                None,
                ["tas 2000-02-16 2000-12-16"],
                [],
                [late_start("2000-02-16", year=2000, month=1)],
                id="starts late",
            ),
            pytest.param(
                COLUMNS,
                None,
                {"year": 2001, "month": 1},
                ["tas 2000-01-16 2000-12-16"],
                [],
                [early_end("2000-12-16", year=2001, month=1)],
                id="ends early",
            ),
            pytest.param(
                COLUMNS,
                {"year": 2000},
                {"year": 2003},
                ["tas 2001-01-01 2001-02-01", "tas 2002-01-01 2002-02-01"],
                [],
                [late_start("2001-01-01", year=2000), early_end("2002-02-01", year=2003)],
                id="both bounds missed, gaps not checked",
            ),
            pytest.param(
                COLUMNS,
                {"year": 2000},
                {"year": 2001},
                ["pr 2000-01-01 2000-12-31", "tas 2000-01-01 2000-12-31", "tas 2001-01-01 2001-12-31"],
                [1, 2],
                [early_end("2000-12-31", variable_id="pr", year=2001)],
                id="covered by several files",
            ),
            pytest.param(
                COLUMNS,
                {"year": 2000},
                {"year": 2003},
                ["tas 2000-01-01 2000-12-31", "tas 2003-01-01 2003-12-31"],
                [],
                [time_gap("2000-12-31", "2003-01-01")],
                id="gap inside the bounds",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                {"year": 2000, "month": 1},
                {"year": 2001, "month": 12},
                ["tas 360_day 2000-01-16 2001-12-16", "pr noleap 2002-01-01 2002-12-31"],
                [0],
                [late_start("2002-01-01", variable_id="pr", year=2000, month=1)],
                id="cftime",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                {"year": 2000},
                None,
                ["tas noleap 2001-01-01 2001-12-31", "tas 360_day 2002-01-01 2002-12-30"],
                [],
                [mixed_calendars("360_day", "noleap")],
                id="bounds not checked for mixed calendars",
            ),
        ],
    )
    def test_bounds(self, check, columns, start, end, rows, kept, reasons):
        constraint = RequireTimerange(
            group_by=("variable_id",),
            start=start and PartialDateTime(**start),
            end=end and PartialDateTime(**end),
        )
        check(constraint, columns, rows, kept, reasons)


class TestRequireOverlappingTimerange:
    @pytest.mark.parametrize(
        "columns, rows, passes, reasons",
        [
            pytest.param(COLUMNS, [], True, [], id="nothing"),
            pytest.param(COLUMNS, ["tas 2000-01-01 2001-01-01"], True, [], id="one file"),
            pytest.param(
                COLUMNS, ["tas 2000-01-01 2000-12-31", "tas 2005-01-01 2005-12-31"], True, [], id="one series"
            ),
            pytest.param(
                COLUMNS,
                ["tas 2000-01-16 2001-12-16", "tas 2001-01-16 2002-12-16", "pr 2002-01-16 2014-12-16"],
                True,
                [],
                id="overlaps the last file of a series",
            ),
            pytest.param(
                COLUMNS,
                ["tas 2000-01-01 2001-12-31", "pr 2002-01-01 2002-12-31"],
                False,
                [no_overlap("2002-01-01", "2001-12-31")],
                id="no overlap",
            ),
            pytest.param(
                COLUMNS,
                ["tas 2000-01-01 2001-01-01", "pr 2001-01-01 2002-01-01"],
                False,
                [no_overlap("2001-01-01", "2001-01-01")],
                id="touching",
            ),
            pytest.param(
                COLUMNS,
                ["tas 2000-01-01 2005-01-01", "pr 2001-01-01 2002-01-01", "psl 2003-01-01 2005-01-01"],
                False,
                [no_overlap("2003-01-01", "2002-01-01")],
                id="pairs overlap but not all three",
            ),
            pytest.param(
                COLUMNS,
                ["tas 2000-01-01 2001-12-31", "pr 2001-01-01 2002-12-31", "areacella - -"],
                True,
                [],
                id="rows without dates are ignored",
            ),
            pytest.param(
                COLUMNS,
                ["- 2000-01-01 2001-12-31", "- 2005-01-01 2006-12-31"],
                False,
                [("missing_group_keys", {}, {"group_by": ("variable_id",)})],
                id="nothing to group by",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                ["tas 360_day 2000-01-01 2001-12-30", "pr 360_day 2000-06-01 2002-12-30"],
                True,
                [],
                id="cftime",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                ["tas noleap 2000-01-01 2001-12-31", "pr noleap 2003-01-01 2004-12-31"],
                False,
                [no_overlap("2003-01-01", "2001-12-31")],
                id="cftime without overlap",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                ["tas 360_day 2000-01-01 2002-12-30", "pr noleap 2000-01-01 2002-12-31"],
                True,
                [],
                id="different calendars",
            ),
            pytest.param(
                CALENDAR_COLUMNS,
                ["tas 360_day 2000-01-01 2001-12-30", "pr noleap 2003-01-01 2004-12-31"],
                False,
                [no_overlap("2003-01-01", "2001-12-30")],
                id="different calendars without overlap",
            ),
        ],
    )
    def test_apply(self, check, columns, rows, passes, reasons):
        kept = range(len(rows)) if passes else []
        check(RequireOverlappingTimerange(("variable_id",)), columns, rows, kept, reasons)


class TestPartialDateTime:
    @pytest.mark.parametrize(
        "pdt, dt, expected",
        [
            (PartialDateTime(year=2000), datetime(2000, 1, 1), True),
            (PartialDateTime(year=2000), datetime(1999, 12, 31), False),
            (PartialDateTime(year=2000, month=6), datetime(2000, 6, 15), True),
            (PartialDateTime(year=2000, month=6), datetime(2000, 5, 31), False),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 15), True),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 14), False),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 12), True),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 11), False),
        ],
    )
    def test_eq(self, pdt: PartialDateTime, dt: datetime, expected: bool) -> None:
        assert (pdt == dt) == expected

    @pytest.mark.parametrize(
        "pdt, dt, expected",
        [
            (PartialDateTime(year=2000), datetime(1999, 1, 1), False),
            (PartialDateTime(year=2000), datetime(2000, 12, 1), False),
            (PartialDateTime(year=2000), datetime(2001, 12, 31), True),
            (PartialDateTime(year=2000, month=6), datetime(2000, 6, 15), False),
            (PartialDateTime(year=2000, month=6), datetime(1999, 7, 15), False),
            (PartialDateTime(year=2000, month=6), datetime(2000, 7, 31), True),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 14), False),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 16), True),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 12), False),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 13), True),
        ],
    )
    def test_lt(self, pdt: PartialDateTime, dt: datetime, expected: bool) -> None:
        assert (pdt < dt) == expected

    def test_repr_shows_only_the_fields_that_are_set(self):
        assert repr(PartialDateTime(year=2000, day=3)) == "PartialDateTime(year=2000, day=3)"

    def test_gt(self):
        assert (PartialDateTime(year=2000, month=2) > datetime(2000, 1, 1)) == True  # noqa: E712

    @pytest.mark.parametrize("op", [operator.eq, operator.lt, operator.gt])
    def test_not_implemented(self, op: Callable) -> None:
        with pytest.raises(TypeError):
            assert op(PartialDateTime(year=2000), object())

    def test_eq_cftime(self) -> None:
        """PartialDateTime compares correctly with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2000, 6, 15, calendar="360_day")
        assert PartialDateTime(year=2000, month=6) == dt
        assert not (PartialDateTime(year=2001) == dt)

    def test_lt_cftime(self) -> None:
        """PartialDateTime less-than works with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2001, 3, 1, calendar="noleap")
        assert PartialDateTime(year=2000) < dt
        assert not (PartialDateTime(year=2002) < dt)

    def test_gt_cftime(self) -> None:
        """PartialDateTime greater-than works with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2000, 1, 1, calendar="standard")
        assert PartialDateTime(year=2000, month=2) > dt


@pytest.mark.parametrize("constraint_type", [RequireTimerange, RequireContiguousTimerange])
def test_gap_reasons_are_chronological_and_preserve_unrelated_rows(constraint_type):
    rows = pd.DataFrame(
        {
            "member": ["1", "1", "1", "2", "1"],
            "variable": ["tas"] * 5,
            "start_time": pd.to_datetime(["2003-01-01", "2000-01-01", "2001-01-01", "2000-01-01", None]),
            "end_time": pd.to_datetime(["2003-02-01", "2000-02-01", "2001-02-01", "2003-02-01", None]),
        },
        index=[7, 7, 7, 7, 7],
    )
    constraint = constraint_type(group_by=("variable", "member"))
    result = constraint.apply_with_reasons(rows, rows)
    assert_frame_equal(result.remaining, rows.iloc[3:])
    assert_frame_equal(constraint.apply(rows, rows), result.remaining)
    first, second = result.reasons
    assert first.code == second.code == "time_gap"
    assert first.selector == second.selector == (("variable", "tas"), ("member", "1"))
    assert first.details == {
        "previous_end": "2000-02-01 00:00:00",
        "next_start": "2001-01-01 00:00:00",
        "max_gap_days": 45,
    }
    assert second.details["previous_end"] == "2001-02-01 00:00:00"
    assert second.details["next_start"] == "2003-01-01 00:00:00"


@pytest.mark.parametrize("days", [45, 46])
def test_continuity_tolerance_uses_native_calendar(days):
    end = cftime.Datetime360Day(2000, 2, 30)
    start = end + pd.Timedelta(days=days)
    rows = pd.DataFrame({"variable": ["pr", "pr"], "start_time": [end, start], "end_time": [end, start]})
    result = RequireContiguousTimerange(("variable",)).apply_with_reasons(rows, rows)
    if days == 45:
        assert not result.reasons
        assert_frame_equal(result.remaining, rows)
    else:
        assert result.remaining.empty
        assert result.reasons[0].details["previous_end"] == "2000-02-30 00:00:00"


def test_gap_with_different_date_types_uses_the_original_boundaries():
    rows = pd.DataFrame(
        {
            "variable": ["tas", "tas"],
            "start_time": pd.to_datetime(["2000-01-01", "2002-01-01"]),
            "end_time": [cftime.DatetimeNoLeap(2000, 12, 31), cftime.DatetimeNoLeap(2002, 12, 31)],
        }
    )
    result = RequireContiguousTimerange(("variable",)).apply_with_reasons(rows, rows)
    (reason,) = result.reasons
    assert reason.code == "time_gap"
    assert reason.details["previous_end"] == "2000-12-31 00:00:00"
    assert reason.details["next_start"] == "2002-01-01 00:00:00"


def _spanning_series(end_calendars, last_start):
    def dates(values, calendars):
        if calendars is None:
            return [pd.Timestamp(*value) for value in values]
        return [cftime.datetime(*value, calendar=name) for value, name in zip(values, calendars)]

    return pd.DataFrame(
        {
            "source_id": "A",
            "start_time": dates([(2000, 1, 1), (2005, 1, 1), last_start], end_calendars and ["noleap"] * 3),
            "end_time": dates([(2020, 12, 31), (2006, 12, 31), (2030, 12, 30)], end_calendars),
        }
    )


@pytest.mark.parametrize(
    "end_calendars",
    [None, ["noleap"] * 3, ["noleap", "standard", "standard"]],
    ids=["datetime", "cftime", "undeclared mixed end calendars"],
)
def test_file_inside_a_longer_file_is_not_a_gap(end_calendars):
    constraint = RequireContiguousTimerange(group_by=("source_id",))

    contiguous = _spanning_series(end_calendars, (2021, 1, 1))
    result = constraint.apply_with_reasons(contiguous, contiguous)
    assert len(result.remaining) == 3
    assert result.reasons == ()

    broken = _spanning_series(end_calendars, (2022, 1, 1))
    result = constraint.apply_with_reasons(broken, broken)
    assert result.remaining.empty
    (reason,) = result.reasons
    assert reason.code == "time_gap"
    assert reason.details["previous_end"].startswith("2020-12-31")
    assert reason.details["next_start"].startswith("2022-01-01")

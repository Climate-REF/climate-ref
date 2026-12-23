"""Helpers for writing constraint tests as tables of cases."""

from datetime import datetime

import cftime
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from climate_ref_core.constraints._base import evaluate_constraint

TIMES = ("start_time", "end_time")


def _date(value, calendar):
    if value is None:
        return None
    date = datetime.fromisoformat(value)
    if calendar is None:
        return date
    return cftime.datetime(date.year, date.month, date.day, date.hour, calendar=calendar)


def _make_catalog(columns, rows, dtype):
    """
    Build a catalog with one file per row.

    Columns and rows are strings separated by spaces, and ``-`` is a missing value.
    Dates use cftime if the row has a calendar.
    """
    columns = columns.split()
    values = [[None if value == "-" else value for value in row.split()] for row in rows]
    frame = pd.DataFrame(values, columns=columns, dtype=dtype)
    for column in TIMES:
        if column in columns:
            calendars = frame["calendar"] if "calendar" in columns else [None] * len(frame)
            dates = [
                _date(*(None if pd.isna(value) else value for value in pair))
                for pair in zip(frame[column], calendars)
            ]
            frame[column] = pd.Series(dates, dtype=None if dates else "object")
    frame["path"] = [f"{i}.nc" for i in range(len(frame))]
    return frame


def _same_missing(frame):
    """Write every missing text value as None, because adding rows can turn None into NaN."""
    text = [column for column in frame if frame[column].dtype == object]
    return frame.assign(**{column: frame[column].where(frame[column].notna(), None) for column in text})


@pytest.fixture(params=[None, "object", "string"], ids=["default", "object", "nullable"])
def make_catalog(request):
    """Build catalogs with each kind of text column pandas has, which differ in how missing values compare."""
    return lambda columns, rows: _make_catalog(columns, rows, request.param)


@pytest.fixture(params=[False, True], ids=["unique labels", "one label"])
def check(request, make_catalog):
    """
    Run a constraint and check the rows it returns and the reasons it gives.

    Each case runs with unique row labels, and again with every row sharing one label.
    """

    def run(constraint, columns, rows, kept, reasons=(), group=None):  # noqa: PLR0913
        """
        Compare the result with catalog rows, given by position.

        Reasons are ``(code, selector, details)``.
        The group is the whole catalog unless its positions are given.
        """
        catalog = make_catalog(columns, rows)
        if request.param:
            catalog.index = [0] * len(catalog)
        original = catalog.copy()
        selected = catalog if group is None else catalog.iloc[group]

        # This also checks that the constraint only returned unchanged catalog rows.
        result = evaluate_constraint(constraint, selected, catalog)

        assert_frame_equal(
            _same_missing(result.remaining), _same_missing(original.iloc[kept]), check_index_type=False
        )
        # A missing value is written differently for each kind of text column.
        actual = [
            (r.code, {k: "missing" if v in ("nan", "<NA>") else v for k, v in r.selector}, r.details)
            for r in result.reasons
        ]
        assert actual == list(reasons)
        assert_frame_equal(constraint.apply(selected, catalog), result.remaining)
        assert_frame_equal(catalog, original)

    return run

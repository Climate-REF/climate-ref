"""Decode the date columns shared by stored catalogs and dataset adapters."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import cftime
import pandas as pd
from loguru import logger


def _is_na(value: Any) -> bool:
    """Check if a value is NA/NaN/None, safely handling all types."""
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_cftime_dates(
    dt_str: pd.Series[str],
    calendar: pd.Series[str] | str = "standard",
) -> pd.Series:
    """
    Parse date strings to cftime.datetime objects

    Parameters
    ----------
    dt_str
        Series of date strings in "YYYY-MM-DD" or "YYYY-MM-DD HH:MM:SS" format
    calendar
        Calendar name(s). Either a single string applied to all rows,
        or a Series with per-row calendar values.
    """
    # regex to parse a iso formatted date string with optional time component
    _DATE_RE = re.compile(
        r"^(\d{4})-(\d{2})-(\d{2})"
        r"(?:\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?)?"
        r"$"
    )

    def _inner(date_value: object, cal_value: object) -> cftime.datetime | None:
        # Resolve calendar, defaulting to "standard" for missing/NA values
        cal = cal_value if isinstance(cal_value, str) and cal_value else "standard"

        # Pass through cftime objects unchanged
        if isinstance(date_value, cftime.datetime):
            return date_value

        if _is_na(date_value):
            return None

        # Convert any date-like value (str, pd.Timestamp, datetime) to string for regex parsing
        date_str = date_value if isinstance(date_value, str) else str(date_value)

        return parse(date_str, cal)

    @lru_cache(maxsize=4096)
    def parse(date_str: str, cal: str) -> cftime.datetime | None:
        # Parse using regex as strptime doesn't support all calendar types
        m = _DATE_RE.match(date_str.strip())
        if not m:
            logger.error(f"Failed to parse date string: {date_str}")
            return None

        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hour = int(m.group(4)) if m.group(4) else 0
        minute = int(m.group(5)) if m.group(5) else 0
        second = int(m.group(6)) if m.group(6) else 0
        microsecond = 0
        if m.group(7):
            frac = m.group(7).ljust(6, "0")[:6]
            microsecond = int(frac)

        try:
            return cftime.datetime(year, month, day, hour, minute, second, microsecond, calendar=cal)
        except ValueError:
            logger.error(f"Failed to create cftime date from: {date_str} (calendar={cal})")
            return None

    # Determine per-row calendar values
    if isinstance(calendar, str):
        calendars = [calendar] * len(dt_str)
    else:
        calendars = list(calendar)

    return pd.Series(
        [_inner(dt, cal) for dt, cal in zip(dt_str, calendars)],
        index=dt_str.index,
        dtype="object",
    )


def coerce_catalog_times(catalog: pd.DataFrame, *, strict: bool = False) -> pd.DataFrame:
    """
    Coerce a catalog's stored ``start_time``/``end_time`` strings to cftime objects.

    A no-op when the catalog has no ``start_time`` column (dataset-level catalogs). Each of
    ``start_time``/``end_time`` is coerced independently, so a catalog with only one of the two
    columns present does not raise a ``KeyError``. Each row's ``calendar`` is used when present,
    otherwise ``"standard"``. Mutates and returns ``catalog``. In strict mode reject
    malformed stored dates so a time constraint cannot mistake them for undated files.
    """
    if "start_time" in catalog.columns or "end_time" in catalog.columns:
        cal = catalog["calendar"] if "calendar" in catalog.columns else "standard"
        for column in ("start_time", "end_time"):
            if column in catalog.columns:
                parsed = parse_cftime_dates(catalog[column], cal)
                if strict and (catalog[column].notna() & parsed.isna()).any():
                    raise ValueError(f"Invalid {column} for the declared calendar")
                catalog[column] = parsed
    return catalog

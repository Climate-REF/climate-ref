"""Helpers shared by the constraint modules."""

import re
from collections.abc import Iterable, Iterator

import pandas as pd

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult
from climate_ref_core.source_types import Selector


def to_tuple(value: str | tuple[str, ...] | None) -> tuple[str, ...]:
    """
    Normalize value to a tuple of strings.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def to_tuple_dict(value: dict[str, str | tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """
    Normalize value to a dict of tuples of strings.
    """
    return {k: to_tuple(v) for k, v in value.items()}


_MEMBER_RE = re.compile(r"r(\d+)i(\d+)p(\d+)f(\d+)")


def member_sort_key(member: str) -> tuple[int, tuple[int, ...] | str]:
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


def with_unique_labels(group: pd.DataFrame) -> pd.DataFrame:
    """
    Relabel the rows if any share a label, as they can after a constraint adds files.
    """
    return group if group.index.is_unique else group.reset_index(drop=True)


def drop_rows(
    group: pd.DataFrame, dropped: list[pd.Index], reasons: Iterable[ConstraintFailure]
) -> ConstraintResult:
    """
    Drop rows by their label in `with_unique_labels`, keeping the original labels of the rest.
    """
    if not dropped:
        return ConstraintResult(group, tuple(reasons))
    labels = group.index if group.index.is_unique else pd.RangeIndex(len(group))
    mask = labels.isin(dropped[0].append(dropped[1:]))
    return ConstraintResult(group.iloc[~mask], tuple(reasons))


def iter_subgroups(
    rows: pd.DataFrame, group_by: tuple[str, ...] | None, dropna: bool = True
) -> Iterator[tuple[Selector, pd.DataFrame]]:
    """
    Split rows by facet, or yield them all with an empty selector if there is nothing to group by.
    """
    if not group_by:
        yield (), rows
        return
    for key, subgroup in rows.groupby(list(group_by), observed=True, dropna=dropna):
        yield tuple(zip(group_by, map(str, key), strict=True)), subgroup


def not_preferred(selector: Selector, dimension: str, selected: str, dropped: pd.Series) -> ConstraintFailure:
    """
    Explain that a subgroup kept one facet value and dropped the others.
    """
    values = tuple(sorted(map(str, dropped.unique()), key=member_sort_key))
    return ConstraintFailure(
        "not_preferred", selector, {"dimension": dimension, "selected": selected, "dropped": values}
    )

"""Helpers shared by the constraint modules."""

import re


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

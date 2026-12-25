"""Check that a constraint only returned rows it was given."""

from collections.abc import Hashable

import pandas as pd

from climate_ref_core.exceptions import ConstraintRuleError

type _Row = tuple[Hashable, ...]


def file_columns(*frames: pd.DataFrame) -> list[str]:
    """Columns shared by every frame that identify a file."""
    return [column for column in ("instance_id", "path") if all(column in frame for frame in frames)]


def row_values(frame: pd.DataFrame, columns: list[str]) -> list[_Row]:
    """List each row with values comparable across dtypes, with every missing value or column as None."""
    if not columns:
        return [()] * len(frame)
    by_column: list[list[Hashable]] = []
    for name in columns:
        if name not in frame:
            by_column.append([None] * len(frame))
            continue
        column = frame[name]
        values = column.tolist()
        missing = column.isna()
        if missing.any():
            values = [None if absent else value for value, absent in zip(values, missing)]
        by_column.append([value if isinstance(value, Hashable) else repr(value) for value in values])
    return list(zip(*by_column))


def _labelled_rows(frame: pd.DataFrame, columns: list[str]) -> list[tuple[Hashable, _Row]]:
    """Pair row labels with the values of each row."""
    return list(zip(frame.index, row_values(frame, columns), strict=True))


def _unchanged(rows: pd.DataFrame, source: pd.DataFrame) -> bool:
    """Compare rows with the source rows that share their labels. A column with no data may be missing."""
    if len(rows) == 0:
        return True
    if rows.index.equals(source.index):
        expected = source
    elif rows.index.isin(source.index).all():
        expected = source.loc[rows.index]
    else:
        return False
    dropped = [column for column in expected.columns if column not in rows.columns]
    if dropped:
        if not expected[dropped].isna().all(axis=None):
            return False
        expected = expected.drop(columns=dropped)
    return rows.equals(expected)


def _matches_by_label(group: pd.DataFrame, data_catalog: pd.DataFrame, result: pd.DataFrame) -> bool:
    """Confirm the common case cheaply. False only means that a full comparison is needed."""
    if not (group.index.is_unique and data_catalog.index.is_unique and result.index.is_unique):
        return False
    kept = result.index.isin(group.index)
    if kept.all():
        return _unchanged(result, group)
    return _unchanged(result[kept], group) and _unchanged(result[~kept], data_catalog)


def _explain(row: _Row, sources: list[_Row], columns: list[str], identity: list[str]) -> str:
    """Say whether a row was relabelled, edited or made up."""
    values = dict(zip(columns, row))
    file = ", ".join(str(values[column]) for column in identity) or str(row)
    if row in sources:
        return f"changed the row label of {file}"
    for source in sources:
        original = dict(zip(columns, source))
        if identity and all(original[column] == values[column] for column in identity):
            changed = [column for column in columns if original[column] != values[column]]
            return f"changed {changed} for {file}"
    return f"returned a row that is not in the data catalog: {file}"


def _check_repeated_files(name: str, group: pd.DataFrame, result: pd.DataFrame) -> None:
    """Raise if the constraint added a file that was already selected."""
    files = file_columns(group, result)
    if "path" not in files:
        return
    repeated = result.duplicated(files)
    if repeated.any() and not group.duplicated(files).any():
        path = result.loc[repeated.to_numpy(), "path"].iloc[0]
        raise ConstraintRuleError(f"{name} returned the same file more than once: {path}")


def _check_sources(name: str, group: pd.DataFrame, data_catalog: pd.DataFrame, result: pd.DataFrame) -> None:
    """Raise if any row differs from every row in the group and the data catalog."""
    columns = list(dict.fromkeys([*group.columns, *data_catalog.columns]))
    added = [column for column in result.columns if column not in columns]
    if added:
        raise ConstraintRuleError(f"{name} added columns that are not in the data catalog: {added}")

    group_rows = _labelled_rows(group, columns)
    known = set(group_rows)
    returned = _labelled_rows(result, columns)
    new = [position for position, row in enumerate(returned) if row not in known]
    if not new:
        return

    # Compare only the catalog rows for the same files, because a catalog can hold millions.
    identity = file_columns(result, data_catalog)
    candidates = data_catalog
    for column in identity:
        candidates = candidates[candidates[column].isin(result[column].iloc[new])]
    catalog_rows = _labelled_rows(candidates, columns)
    known.update(catalog_rows)
    for position in new:
        if returned[position] not in known:
            sources = [row for _, row in [*group_rows, *catalog_rows]]
            reason = _explain(returned[position][1], sources, columns, identity)
            raise ConstraintRuleError(f"{name} {reason}")


def check_rows(name: str, group: pd.DataFrame, data_catalog: pd.DataFrame, result: object) -> None:
    """
    Raise if a constraint returned anything other than unchanged rows from its inputs.

    Parameters
    ----------
    name
        Name of the constraint, used in the error
    group
        The group the constraint was given
    data_catalog
        The data catalog the constraint was given
    result
        What the constraint returned

    Raises
    ------
    ConstraintRuleError
        If the constraint changed a value or row label, added a column, made up a row or repeated a file
    """
    if not isinstance(result, pd.DataFrame):
        raise ConstraintRuleError(f"{name} must return a DataFrame, not {type(result).__name__}")
    # DataFrame.empty is also true when every column was dropped.
    if len(result) == 0:
        return
    if len(result.columns) == 0:
        raise ConstraintRuleError(f"{name} removed every column")
    if not _matches_by_label(group, data_catalog, result):
        _check_sources(name, group, data_catalog, result)
    _check_repeated_files(name, group, result)

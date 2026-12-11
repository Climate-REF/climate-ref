"""
Paging helpers for the ``Select`` statements the builders return.
"""

from typing import Any

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

AnySelect = Select[*tuple[Any, ...]]
"""A ``Select`` over any number of columns of any type."""


def count(session: Session, stmt: AnySelect) -> int:
    """Count the rows ``stmt`` returns, ignoring any ordering, offset and limit. Used for ``total_count``."""
    return session.execute(
        select(func.count()).select_from(stmt.order_by(None).limit(None).offset(None).subquery())
    ).scalar_one()


def paginate[*Ts](stmt: Select[*Ts], offset: int, limit: int | None) -> Select[*Ts]:
    """Apply ``offset``/``limit`` to a ``Select``, leaving it untouched when neither is set."""
    if limit is not None:
        return stmt.offset(offset).limit(limit)
    if offset:
        return stmt.offset(offset)
    return stmt

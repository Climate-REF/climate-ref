"""Database intent for CLI commands, available before lazy database access."""

from collections.abc import Callable
from enum import StrEnum
from functools import wraps
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class Access(StrEnum):
    """How a command may use the REF database."""

    READ_ONLY = "Read-only"
    READ_WRITE = "Read-write"
    MAINTENANCE = "Maintenance"


def _declare(access: Access) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorate(callback: Callable[P, R]) -> Callable[P, R]:
        @wraps(callback)
        def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
            ctx: Any = args[0] if args else kwargs["ctx"]
            ctx.obj.access = access
            return callback(*args, **kwargs)

        invoke.database_access = access  # type: ignore[attr-defined]
        return invoke

    return decorate


read_only = _declare(Access.READ_ONLY)
read_write = _declare(Access.READ_WRITE)
maintenance = _declare(Access.MAINTENANCE)

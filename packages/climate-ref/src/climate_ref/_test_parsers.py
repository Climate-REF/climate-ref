"""Picklable catalog parsers for process-pool tests.

Keep this module lightweight. Spawned workers import it by name and do not
need pytest, the CLI or the provider fixtures.
"""

import os
from pathlib import Path
from typing import Any


def catalog_stub_parser(file: str, **kwargs: Any) -> dict[str, Any]:
    """Return trivial valid metadata for ``file`` without opening it."""
    return {"path": file, "name": Path(file).name}


def catalog_reject_txt_parser(file: str, **kwargs: Any) -> dict[str, Any]:
    """Like :func:`catalog_stub_parser` but marks ``.txt`` files invalid."""
    if file.endswith(".txt"):
        return {"INVALID_ASSET": file, "TRACEBACK": "not a netCDF file"}
    return {"path": file, "name": Path(file).name}


def catalog_pid_parser(file: str, **kwargs: Any) -> dict[str, Any]:
    """Record the PID of the process that parsed ``file`` (proves out-of-process runs)."""
    return {"path": file, "pid": os.getpid()}

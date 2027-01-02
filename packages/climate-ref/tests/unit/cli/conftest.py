import fcntl
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pytest

from climate_ref.database import Database


@pytest.fixture
def hold_lock() -> Callable[[Path], AbstractContextManager[None]]:
    """Hold a lock file from another process, because POSIX locks never conflict within one process."""

    @contextmanager
    def _hold_lock(path: Path) -> Iterator[None]:
        holder = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-c",
                "import fcntl, sys; f = open(sys.argv[1], 'a+'); fcntl.lockf(f, fcntl.LOCK_EX); "
                "print('held', flush=True); sys.stdin.read()",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "held"
            yield
        finally:
            holder.communicate()

    return _hold_lock


@pytest.fixture
def lock_events(mocker) -> list[str]:
    """Record the order in which a command locks, opens, closes and unlocks."""
    events: list[str] = []
    lockf, from_config, close = fcntl.lockf, Database.from_config, Database.close

    def _lockf(file, operation):
        events.append("unlock" if operation == fcntl.LOCK_UN else "lock")
        return lockf(file, operation)

    def _from_config(*args, **kwargs):
        events.append("open")
        return from_config(*args, **kwargs)

    def _close(self):
        events.append("close")
        close(self)

    mocker.patch("climate_ref.cli._utils.fcntl.lockf", _lockf)
    mocker.patch.object(Database, "from_config", _from_config)
    mocker.patch.object(Database, "close", _close)
    return events

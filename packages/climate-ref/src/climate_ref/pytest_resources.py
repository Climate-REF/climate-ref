"""Opt-in CI resource report for a single xdist worker.

The controller survives a worker crash. Samples cover the whole runner cgroup
and the controller's process tree, including their baselines. They are not
incremental allocations or exact kernel peaks for an individual test.
"""

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import pytest

from climate_ref_core import resources

_GIB = 1024**3
_WARNING = 0.85
_PROGRESS_SECONDS = 60
_EVENTS = ("max", "oom", "oom_kill")


def _events(group: Path | None) -> dict[str, int]:
    if group is None:
        return {}
    text = resources._read_cgroup_text(group / "memory.events") or ""
    counters = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key in _EVENTS and value.isdecimal():
            counters[key] = int(value)
    return counters


def _written_bytes(group: Path | None) -> int | None:
    """Sum cgroup v2 block writes across devices when IO accounting is enabled."""
    if group is None:
        return None
    text = resources._read_cgroup_text(group / "io.stat") or ""
    values = [field.removeprefix("wbytes=") for field in text.split() if field.startswith("wbytes=")]
    if not values or not all(value.isdecimal() for value in values):
        return None
    return sum(map(int, values))


@dataclass
class _Result:
    nodeid: str
    limit_bytes: int | None
    outcome: str = "interrupted"
    seconds: float = 0
    cgroup_peak_bytes: int | None = None
    tree_peak_bytes: int | None = None
    written_bytes: int | None = None
    events: dict[str, int] = field(default_factory=dict)

    def memory(self) -> str:
        peak = self.cgroup_peak_bytes
        if peak is None:
            if self.tree_peak_bytes is not None:
                return f"{self.tree_peak_bytes / _GIB:.2f} GiB (tree RSS)"
            return "unavailable"
        if not self.limit_bytes:
            return f"{peak / _GIB:.2f} GiB"
        return f"{peak / _GIB:.2f} / {self.limit_bytes / _GIB:g} GiB ({peak / self.limit_bytes:.0%})"


class _Worker:
    # Controller events arrive asynchronously. Send counter boundaries with
    # the setup and teardown reports before xdist serializes them.
    def __init__(self) -> None:
        self.group = resources._cgroup_directory()

    def pytest_runtest_logstart(self) -> None:
        self.before = _events(self.group)
        self.writes_before = _written_bytes(self.group)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "setup":
            vars(report)["ref_memory_before"] = self.before
            vars(report)["ref_writes_before"] = self.writes_before
        elif report.when == "teardown":
            vars(report)["ref_memory_after"] = _events(self.group)
            vars(report)["ref_writes_after"] = _written_bytes(self.group)


class _Monitor:
    def __init__(self, config: pytest.Config, output: Path) -> None:
        self.terminal = config.pluginmanager.get_plugin("terminalreporter")
        self.output = output
        self.group = resources._cgroup_directory()
        self.limit = resources._read_cgroup_int(self.group / "memory.max") if self.group else None
        self.results: list[_Result] = []
        self.active: _Result | None = None
        self.warned = False
        self.before = _events(self.group)
        self.after: dict[str, int] | None = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def pytest_sessionstart(self) -> None:
        self.output.write_text("")
        self.thread.start()

    def _log(self, message: str) -> None:
        if self.terminal:
            self.terminal.ensure_newline()
            self.terminal.write_line(message.replace("\r", " ").replace("\n", " "))

    def _monitor(self) -> None:
        while not self.stop.wait(1):
            with self.lock:
                if self.active:
                    self._sample(self.active)

    def _sample(self, result: _Result) -> None:
        result.seconds = time.monotonic() - self.started
        rss = resources._proc_tree_rss()
        if rss is not None:
            result.tree_peak_bytes = max(result.tree_peak_bytes or 0, rss)
        current = resources._read_cgroup_int(self.group / "memory.current") if self.group else None
        if current is not None:
            result.cgroup_peak_bytes = max(result.cgroup_peak_bytes or 0, current)
        if current and self.limit and current >= _WARNING * self.limit and not self.warned:
            self.warned = True
            self._log(f"::warning::{result.nodeid} runner memory reached {result.memory()}")
        if result.seconds >= self.next_progress:
            self.next_progress += _PROGRESS_SECONDS
            status = f"{result.nodeid} running for {result.seconds:.0f}s, peak {result.memory()}"
            if current is not None and self.limit:
                free = max(0, self.limit - current)
                status += f", now {current / _GIB:.2f} GiB, {free / _GIB:.2f} GiB headroom"
            self._log(status)

    def pytest_runtest_logstart(self, nodeid: str) -> None:
        with self.lock:
            self.started = time.monotonic()
            self.duration = 0.0
            self.next_progress = _PROGRESS_SECONDS
            self.warned = False
            self.after = None
            self.writes_before = _written_bytes(self.group)
            self.writes_after: int | None = None
            self.active = _Result(nodeid, self.limit)
            self._sample(self.active)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if self.active is None:
            return
        self.duration += report.duration
        if report.when == "setup":
            self.writes_before = vars(report).get("ref_writes_before")
            self.before = vars(report).get("ref_memory_before", self.before)
        elif report.when == "teardown":
            self.writes_after = vars(report).get("ref_writes_after")
            self.after = vars(report).get("ref_memory_after")
        if self.active.outcome != "failed" and (report.when == "call" or not report.passed):
            self.active.outcome = report.outcome

    @pytest.hookimpl(optionalhook=True)
    def pytest_handlecrashitem(self, crashitem: str, report: pytest.TestReport) -> None:
        # xdist synthesizes a failure without sending logfinish for a dead worker.
        if self.active and self.active.nodeid == crashitem:
            self.active.outcome = "crashed"
            report.longrepr = f"{report.longrepr}\n{self._finish()}"

    def pytest_runtest_logfinish(self) -> None:
        self._finish()

    def _finish(self) -> str:
        with self.lock:
            result = self.active
            if result is None:
                return ""
            self.active = None
            self._sample(result)
            # Queued xdist events can arrive in a burst. Prefer the worker's
            # setup, call and teardown durations when all phases completed.
            if self.after is not None:
                result.seconds = self.duration
            # On a crash there is no teardown. The controller can still read
            # the shared cgroup before xdist launches the replacement.
            after = self.after if self.after is not None else _events(self.group)
            result.events = {k: after[k] - v for k, v in self.before.items() if k in after and after[k] >= v}
            writes = self.writes_after if self.after is not None else _written_bytes(self.group)
            if self.writes_before is not None and writes is not None and writes >= self.writes_before:
                result.written_bytes = writes - self.writes_before
            self.before = after
        self.results.append(result)
        with self.output.open("a") as stream:
            print(json.dumps(asdict(result)), file=stream)
        detail = f"Runner peak {result.memory()}, memory.events delta {result.events or 'unavailable'}"
        if result.events.get("oom_kill"):
            self._log(f"::warning::OOM kill in runner during {result.nodeid}. {detail}")
        return detail

    def pytest_sessionfinish(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        self._finish()
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(summary).open("a") as stream:
                print("### Test resources\n", file=stream)
                print(
                    "Up to 20 tests, OOM kills and failures first, then highest sampled runner memory. "
                    "Block writes cover the container and may lag test boundaries.\n",
                    file=stream,
                )
                print("| Test | Outcome | Seconds | Runner peak / limit | Writes | OOM kills |", file=stream)
                print("|---|---|---:|---:|---:|---:|", file=stream)
                ranked = sorted(
                    self.results,
                    key=lambda r: (
                        r.events.get("oom_kill", 0),
                        r.outcome in ("crashed", "failed"),
                        r.cgroup_peak_bytes or r.tree_peak_bytes or 0,
                    ),
                    reverse=True,
                )
                for row in ranked[:20]:
                    written = "—" if row.written_bytes is None else f"{row.written_bytes / _GIB:.2f} GiB"
                    name = escape(row.nodeid).replace("|", "&#124;").replace("\n", " ")
                    print(
                        f"| <code>{name}</code> | {row.outcome} | {row.seconds:.1f} "
                        f"| {row.memory()} | {written} | {row.events.get('oom_kill', '—')} |",
                        file=stream,
                    )


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    """Collect worker counter snapshots and monitor a single worker from the controller."""
    if hasattr(config, "workerinput"):
        config.pluginmanager.register(_Worker())
        return
    if config.getoption("numprocesses", default=None) != 1:
        raise pytest.UsageError("The CI resource report requires -n 1")
    config.pluginmanager.register(_Monitor(config, Path("test-resources.jsonl")))

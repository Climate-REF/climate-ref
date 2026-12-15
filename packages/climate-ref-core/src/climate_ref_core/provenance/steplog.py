"""Recording an execution's steps, tool activities and callbacks in a step log while it runs."""

from __future__ import annotations

import datetime
import json
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any

import attrs
from loguru import logger

from climate_ref_core.provenance.identifiers import (
    _ref_distribution,
    _ref_version,
    _without_directory,
    provider_agent,
    ref_label,
    software_name,
)
from climate_ref_core.provenance.vocabulary import ActivityName, OutputFile, Parameter, RunRecordKey
from climate_ref_core.software_environment import (
    ENVIRONMENT_FILE,
    SoftwareEnvironment,
    _record_environment,
    _ref_commits,
)

if TYPE_CHECKING:
    from climate_ref_core.datasets import SourceDatasetType
    from climate_ref_core.diagnostics import ExecutionDefinition

__all__ = [
    "ActivityRecord",
    "ProvenanceStep",
    "ToolActivity",
    "callback_activity",
    "calling_activity",
    "clear_step_log",
    "current_step",
    "execute_step",
    "input_paths",
    "iter_activity_records",
    "json_compatible",
    "log_provenance_failure",
    "note_used",
    "provenance_step",
    "read_step_log",
    "start_run",
    "tool_activity",
    "utc_now",
]


def log_provenance_failure(message: str) -> None:
    """Log a failure to record provenance or citations as a warning, with the current exception."""
    logger.opt(exception=True, depth=1).warning(message)


def utc_now() -> str:
    """Return the current time in UTC as an ISO 8601 string with seconds."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def input_paths(
    definition: ExecutionDefinition, source_types: Iterable[SourceDatasetType] | None = None
) -> list[str]:
    """
    Return the paths of an execution's input files.

    Parameters
    ----------
    definition
        The execution
    source_types
        The source types whose files to return, or None for every source type
    """
    selected = None if source_types is None else set(source_types)
    return [
        str(path)
        for source_type, collection in definition.datasets.items()
        if selected is None or source_type in selected
        for path in collection.datasets.get("path", ())
    ]


def _pairs(values: Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    """Convert ``(generated, used)`` pairs read from JSON as lists to tuples."""
    return [(generated, used) for generated, used in values]


@attrs.define
class ActivityRecord:
    """What a logged activity, a REF step or a call into a tool, did."""

    name: str
    """Name of the activity, such as ``run-provider`` or ``ilamb3/run_single_block``."""

    started: str = attrs.field(factory=utc_now)
    """When the activity started, as an ISO 8601 time."""

    ended: str = ""
    """When the activity ended, as an ISO 8601 time, or empty while it runs."""

    tools: list[str] = attrs.field(factory=list)
    """Tools the activity ran, as ``name==version``, e.g. ``ilamb3==2026.6.15``."""

    commits: dict[str, str] = attrs.field(factory=dict)
    """Git commits of the software, by name."""

    used: list[str] = attrs.field(factory=list)
    """Input file paths, paths relative to the output directory, or portable references."""

    generated: list[str] = attrs.field(factory=list)
    """Paths of the files the activity wrote, relative to the output directory."""

    derivations: list[tuple[str, str]] = attrs.field(factory=list, converter=_pairs)
    """``(generated, used)`` pairs, for outputs that come from specific inputs."""

    parameters: dict[str, Any] = attrs.field(factory=dict)
    """Settings of the activity, such as the command line it ran, by name."""

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Any:
        """Read a logged record, ignoring unknown fields."""
        known = {field.name for field in attrs.fields(cls)}
        return cls(**{key: value for key, value in record.items() if key in known})


def _tool_activities(values: Iterable[Any]) -> list[ToolActivity]:
    """Convert activities read from JSON as mappings to tool activities."""
    return [
        value if isinstance(value, ToolActivity) else ToolActivity.from_record(value)
        for value in values
        if isinstance(value, ToolActivity | Mapping)
    ]


@attrs.define
class ToolActivity(ActivityRecord):
    """A call the REF made into a tool, such as a PMP driver or ilamb3's ``run_single_block``."""

    environment: str = ""
    """Reference of the software environment the tool ran in, or empty if it is unknown."""

    activities: list[ToolActivity] = attrs.field(factory=list, converter=_tool_activities)
    """Calls the tool made back into the REF, such as the transforms ilamb3 runs."""


@attrs.define
class ProvenanceStep(ActivityRecord):
    """One thing the REF did during an execution."""

    agent: str = attrs.field(kw_only=True)
    """The wrapper package that did it, as ``name==version``."""

    ref_version: str = attrs.field(factory=_ref_version)
    """Version of climate-ref that ran the step."""

    produces_data: bool = True
    """False for steps that only repackage results, whose software is not cited."""

    settings: dict[str, dict[str, Any]] = attrs.field(factory=dict)
    """Settings the step prepared that are not files, by name, with their attributes."""

    activities: list[ToolActivity] = attrs.field(factory=list, converter=_tool_activities)
    """The calls the step made into tools, in order."""


current_step: ContextVar[ActivityRecord | None] = ContextVar("current_step", default=None)
"""The step, tool activity or callback running in this context, for called code to report into."""


def _iter_files(directory: Path) -> Iterator[Path]:
    """Yield every file below a directory, including symlinks, without following symlinked directories."""
    for parent, _, filenames in directory.walk():
        for filename in filenames:
            yield parent / filename


def _file_states(directory: Path) -> dict[str, tuple[int, int]]:
    """Return the size and modification time of every regular file below ``directory``, by relative path."""
    if not directory.is_dir():
        return {}
    states = {}
    for path in _iter_files(directory):
        if path.is_symlink():
            continue
        stat = path.stat()
        states[path.relative_to(directory).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return states


def _states_before(output: Path, name: str, track_outputs: bool) -> dict[str, tuple[int, int]] | None:
    """Return the file states before a block, or None if outputs are not tracked or cannot be listed."""
    if not track_outputs:
        return None
    try:
        return _file_states(output)
    except OSError:
        log_provenance_failure(
            f"Could not list the files in {output} before {name!r}, so its outputs are not tracked"
        )
        return None


def _step_commits(agent: str) -> dict[str, str]:
    """Return the git commits of a step's wrapper and of climate-ref."""
    commits = _ref_commits([software_name(agent)])
    commit = _ref_commits([_ref_distribution()[0]])
    if commit:
        commits["climate-ref"] = next(iter(commit.values()))
    return commits


@contextmanager
def provenance_step(
    definition: ExecutionDefinition, name: str, *, agent: str, track_outputs: bool = False
) -> Iterator[ProvenanceStep]:
    """
    Log a step the REF performs to the :data:`OutputFile.STEP_LOG`.

    Nothing is logged if the block raises.

    Parameters
    ----------
    definition
        The execution the step belongs to
    name
        Name of the step, such as ``run-provider``
    agent
        The wrapper package that performs the step, as ``name==version``
    track_outputs
        Whether to record every file the block creates or changes in the output directory as generated

    Yields
    ------
    :
        The step, for the block to fill in
    """
    output = definition.output_directory
    before = _states_before(output, name, track_outputs)
    step = ProvenanceStep(name=name, agent=agent)
    try:
        step.commits = _step_commits(agent)
    except Exception:
        log_provenance_failure(f"Could not read the git commits for the {name!r} step")
    token = current_step.set(step)
    try:
        yield step
    finally:
        current_step.reset(token)
    try:
        _finish_step(step, output, before)
        _append_record(output, attrs.asdict(step))
    except Exception:
        log_provenance_failure(f"Could not record the provenance of the {name!r} step")


def _append_record(output: Path, record: Mapping[str, Any]) -> None:
    """Append a record to the output directory's :data:`OutputFile.STEP_LOG`."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / OutputFile.STEP_LOG).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


@contextmanager
def execute_step(definition: ExecutionDefinition) -> Iterator[None]:
    """
    Log an ``execute`` step for the block, unless it logged a step itself.

    The step uses every input file and generates every file the block created or changed.

    Parameters
    ----------
    definition
        The execution
    """
    output = definition.output_directory
    before = _states_before(output, ActivityName.EXECUTE, True)
    started = utc_now()
    yield
    try:
        if read_step_log(output):
            return
        agent = provider_agent(definition.diagnostic.provider)
        step = ProvenanceStep(
            name=ActivityName.EXECUTE, agent=agent, started=started, used=input_paths(definition)
        )
        step.commits = _step_commits(agent)
        _finish_step(step, output, before)
        _append_record(output, attrs.asdict(step))
    except Exception:
        log_provenance_failure(f"Could not record the provenance of the {ActivityName.EXECUTE.value!r} step")


def _tool_versions(
    tools: Sequence[str], environment: SoftwareEnvironment | None
) -> tuple[list[str], dict[str, str]]:
    """Complete tools named without a version from the environment, with their commits."""
    versions = []
    commits = {}
    for tool in tools:
        name, separator, version = tool.partition("==")
        if not separator and environment is not None:
            version = environment.version(name) or ""
        versions.append(f"{name}=={version}" if version else name)
        commit = environment.commits.get(name) if environment is not None else None
        if commit:
            commits[name] = commit
    return versions, commits


@contextmanager
def tool_activity(  # noqa: PLR0913
    definition: ExecutionDefinition,
    step: ProvenanceStep,
    name: str,
    *,
    tools: Sequence[str] = (),
    environment: SoftwareEnvironment | None = None,
    track_outputs: bool = False,
) -> Iterator[ToolActivity]:
    """
    Log a call into a tool as an activity of the step that makes it.

    Nothing is added if the block raises.

    Parameters
    ----------
    definition
        The execution
    step
        The REF step that makes the call
    name
        Name of the activity, such as ``pmp/mean_climate_driver``
    tools
        The tools that run, as ``name==version``,
        or by name alone to take the version and the commit from ``environment``
    environment
        Snapshot of the environment the tool runs in
    track_outputs
        Whether to record every file the block creates or changes in the output directory as generated

    Yields
    ------
    :
        The activity, for the block to fill in
    """
    output = definition.output_directory
    activity = ToolActivity(name=name)
    try:
        activity.tools, activity.commits = _tool_versions(tools, environment)
        if environment is not None:
            _record_environment(output, environment)
            activity.environment = environment.reference
    except Exception:
        log_provenance_failure(f"Could not record the environment of {name!r}")
    before = _states_before(output, name, track_outputs)
    token = current_step.set(activity)
    try:
        yield activity
    finally:
        current_step.reset(token)
    try:
        _finish_step(activity, output, before)
        for callback in activity.activities:
            _finish_step(callback, output, None)
        step.activities.append(activity)
    except Exception:
        log_provenance_failure(f"Could not record the provenance of {name!r}")


_calling_activity: ContextVar[ToolActivity | None] = ContextVar("_calling_activity", default=None)
"""The tool activity that called the running callback."""


def json_compatible(value: Any) -> Any:
    """Return a value as JSON holds it, with sorted keys and other values as their ``str()``."""
    return json.loads(
        json.dumps(dict(value) if isinstance(value, Mapping) else value, default=str, sort_keys=True)
    )


def _callback_record(
    call: ToolActivity, name: str, tools: Sequence[str], settings: Mapping[str, Any] | None
) -> ToolActivity:
    """Return the callback of a tool activity, adding it on its first run, with ``settings`` added."""
    label = ref_label(name)
    record = next((activity for activity in call.activities if activity.name == label), None)
    if record is None:
        record = ToolActivity(name=label, tools=list(tools))
        call.activities.append(record)
    if settings is not None:
        entries = record.parameters.setdefault(Parameter.CALLBACK_SETTINGS, [])
        entry = json_compatible(settings)
        if entry not in entries:
            entries.append(entry)
    return record


@contextmanager
def callback_activity(
    name: str, *, tools: Sequence[str], settings: Mapping[str, Any] | None = None
) -> Iterator[ToolActivity | None]:
    """
    Log a call that the running tool activity made back into the REF, such as a transform.

    Repeated calls of the same name are recorded as one activity,
    whose :data:`Parameter.CALLBACK_SETTINGS` parameter lists the distinct ``settings``.
    Outside a tool activity nothing is recorded.

    Parameters
    ----------
    name
        Name of the REF code that was called, such as a transform's name
    tools
        The REF wrappers whose code runs, as ``name==version``
    settings
        Settings of this run, or None to record none

    Yields
    ------
    :
        The callback, or None if nothing is recorded
    """
    running = current_step.get()
    call = running if isinstance(running, ToolActivity) else None
    record = None
    if call is not None:
        try:
            record = _callback_record(call, name, tools, settings)
        except Exception:
            log_provenance_failure(f"Could not record the {name!r} callback in the provenance")
    if record is None:
        yield None
        return
    step_token, call_token = current_step.set(record), _calling_activity.set(call)
    try:
        yield record
    finally:
        current_step.reset(step_token)
        _calling_activity.reset(call_token)
        record.ended = utc_now()


def calling_activity() -> ToolActivity | None:
    """Return the tool activity that called the running callback, or None outside a callback."""
    return _calling_activity.get()


def note_used(reference: str, *, caller: bool = False) -> None:
    """
    Record that the running step or activity used a file.

    Parameters
    ----------
    reference
        The file, such as a portable reference
    caller
        Whether the tool activity that called the running callback used it too
    """
    for record in (current_step.get(), calling_activity() if caller else None):
        if record is not None and reference not in record.used:
            record.used.append(reference)


_UNTRACKED = frozenset({OutputFile.STEP_LOG, ENVIRONMENT_FILE})
"""Files the REF writes to the output directory to record provenance."""


def _map_strings(value: Any, function: Callable[[str], str]) -> Any:
    """Apply ``function`` to every string in a value read from JSON, including mapping keys."""
    if isinstance(value, str):
        return function(value)
    if isinstance(value, Mapping):
        return {function(str(key)): _map_strings(item, function) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_map_strings(item, function) for item in value]
    return value


def _finish_step(step: ActivityRecord, output: Path, before: dict[str, tuple[int, int]] | None) -> None:
    """Set the end time and changed files of a step or tool activity, with paths relative to ``output``."""
    step.ended = step.ended or utc_now()
    if before is not None:
        after = _file_states(output)
        changed = [
            path for path, state in after.items() if before.get(path) != state and path not in _UNTRACKED
        ]
        step.generated += [path for path in changed if path not in step.generated]

    def relative(text: str) -> str:
        return _without_directory(text, output)

    step.used = [relative(path) for path in step.used]
    step.generated = list(dict.fromkeys(relative(path) for path in step.generated))
    step.derivations = [(relative(generated), relative(used)) for generated, used in step.derivations]
    step.parameters = {key: _map_strings(value, relative) for key, value in step.parameters.items()}


def start_run(output_directory: Path, output_fragment: str | None = None) -> uuid.UUID:
    """
    Start a new run, writing its UUID and output fragment as the first line of the step log.

    Parameters
    ----------
    output_directory
        The execution's output directory
    output_fragment
        The execution's output fragment, or None if it is unknown

    Returns
    -------
    :
        The run UUID
    """
    run = uuid.uuid4()
    record: dict[str, str] = {RunRecordKey.RUN: str(run)}
    if output_fragment is not None:
        record[RunRecordKey.OUTPUT_FRAGMENT] = output_fragment
    try:
        _append_record(output_directory, record)
    except Exception:
        log_provenance_failure(f"Could not record the run UUID in {output_directory}")
    return run


def _is_run_record(record: object) -> bool:
    """Whether a parsed line of the step log is the run record rather than a step."""
    return isinstance(record, dict) and RunRecordKey.RUN in record and "name" not in record


def _read_records(output_directory: Path) -> list[Any]:
    """Parse the lines of the :data:`OutputFile.STEP_LOG`, skipping lines that are not JSON."""
    log = output_directory / OutputFile.STEP_LOG
    if not log.exists():
        return []
    records = []
    for number, line in enumerate(log.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            logger.warning(f"Skipping line {number} of {log}, which is not JSON")
    return records


def _read_run_record(output_directory: Path) -> dict[str, Any]:
    """Read the run record of the :data:`OutputFile.STEP_LOG`, or an empty record if there is none."""
    return next((dict(record) for record in _read_records(output_directory) if _is_run_record(record)), {})


def clear_step_log(output_directory: Path) -> None:
    """
    Remove an output directory's :data:`OutputFile.STEP_LOG`.

    Parameters
    ----------
    output_directory
        The execution's output directory
    """
    try:
        (output_directory / OutputFile.STEP_LOG).unlink(missing_ok=True)
    except Exception:
        log_provenance_failure(f"Could not remove the provenance step log in {output_directory}")


def read_step_log(output_directory: Path) -> list[ProvenanceStep]:
    """Read the steps of an output directory's :data:`OutputFile.STEP_LOG`, in the order they were logged."""
    return [
        ProvenanceStep.from_record(record)
        for record in _read_records(output_directory)
        if not _is_run_record(record)
    ]


def iter_activity_records(steps: Iterable[ProvenanceStep]) -> Iterator[ActivityRecord]:
    """Yield steps, each followed by its tool activities and their callbacks."""

    def tool_records(activity: ToolActivity) -> Iterator[ActivityRecord]:
        yield activity
        for callback in activity.activities:
            yield from tool_records(callback)

    for step in steps:
        yield step
        for activity in step.activities:
            yield from tool_records(activity)

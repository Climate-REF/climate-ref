"""
The step log: what an execution's steps, tool activities and callbacks did, recorded while it runs.

Steps are appended to the output directory's step log
([STEP_LOG][climate_ref_core.provenance.STEP_LOG]) as they end,
after the run record that [start_run][climate_ref_core.provenance.start_run] writes,
and the PROV document is built from the log when the result is built
(see [ExecutionProvenance][climate_ref_core.provenance.ExecutionProvenance]).

Import these from [climate_ref_core.provenance], where they are documented.
"""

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
from climate_ref_core.provenance.vocabulary import (
    _EXECUTE_STEP,
    _RUN_FRAGMENT,
    _RUN_RECORD,
    CALLBACK_SETTINGS,
    STEP_LOG,
)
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
    """
    Log a failure to record provenance or citations, with the exception being handled, as a warning.

    Provenance and citations never fail an execution, so a failure to record them is a warning, not an error.
    Call it from an ``except`` block.

    Parameters
    ----------
    message
        What could not be done
    """
    logger.opt(exception=True, depth=1).warning(message)


def utc_now() -> str:
    """Return the current time in UTC as an ISO 8601 string with seconds."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def input_paths(
    definition: ExecutionDefinition, source_types: Iterable[SourceDatasetType] | None = None
) -> list[str]:
    """
    Return the paths of an execution's input files, as the dataset catalog names them.

    Parameters
    ----------
    definition
        The execution
    source_types
        The source types whose files to return, or None for every source type

    Returns
    -------
    :
        The paths, in the order of the execution's datasets
    """
    selected = None if source_types is None else set(source_types)
    return [
        str(path)
        for source_type, collection in definition.datasets.items()
        if selected is None or source_type in selected
        for path in collection.datasets.get("path", ())
    ]


def _pairs(values: Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    """Convert ``(generated, used)`` pairs read from JSON, where they are lists, to tuples."""
    return [(generated, used) for generated, used in values]


@attrs.define
class ActivityRecord:
    """
    What a logged activity did.

    It is a step of the REF (:class:`ProvenanceStep`) or a call into a tool (:class:`ToolActivity`).
    """

    name: str
    """Name of the activity, such as ``run-provider`` or ``ilamb3/run_single_block``."""

    started: str = attrs.field(factory=utc_now)
    """When the activity started, as an ISO 8601 time."""

    ended: str = ""
    """When the activity ended, as an ISO 8601 time, or empty while it runs."""

    tools: list[str] = attrs.field(factory=list)
    """Tools the activity ran, as ``name==version``, e.g. ``ilamb3==2026.6.15``."""

    commits: dict[str, str] = attrs.field(factory=dict)
    """
    Git commits of the software, by name (the part of ``name==version`` before ``==``).

    Software of the activity with a commit gets it as ``ref:git_commit``,
    and, when the commit ends in ``-dirty``, ``ref:git_dirty``.
    A REF step records the commits of its wrapper and of climate-ref, when they are installed from git
    (see [distribution_commit][climate_ref_core.software_environment.distribution_commit]).
    The commit of a tool whose version is unknown can be recorded too, for the provider to use.
    """

    used: list[str] = attrs.field(factory=list)
    """
    Input file paths, paths relative to the output directory,
    ``registry:``, ``package:``, ``software:`` and ``cache:`` references,
    or ``execution:<name>`` for settings a step prepared (see :data:`EXECUTION_REFERENCE`).
    """

    generated: list[str] = attrs.field(factory=list)
    """Paths of the files the activity wrote, relative to the output directory."""

    derivations: list[tuple[str, str]] = attrs.field(factory=list, converter=_pairs)
    """``(generated, used)`` pairs, for outputs that come from specific inputs."""

    parameters: dict[str, Any] = attrs.field(factory=dict)
    """
    Settings of the activity, such as the command line it ran, by name.

    Each is the attribute ``ref-param:<name>`` (:data:`PARAMETER`) of the activity:
    a string as it is, and any other value that JSON can hold, such as a mapping,
    as JSON (:func:`json_value`).
    """

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> Any:
        """
        Read a logged record, ignoring fields this version does not know.

        Parameters
        ----------
        record
            One parsed line of the step log, or one activity of a step

        Returns
        -------
        :
            The record
        """
        known = {field.name for field in attrs.fields(cls)}
        return cls(**{key: value for key, value in record.items() if key in known})


def _tool_activities(values: Iterable[Any]) -> list[ToolActivity]:
    """Convert the activities of a step or a tool activity, read from JSON as mappings, to tool activities."""
    return [
        value if isinstance(value, ToolActivity) else ToolActivity.from_record(value)
        for value in values
        if isinstance(value, ToolActivity | Mapping)
    ]


@attrs.define
class ToolActivity(ActivityRecord):
    """
    One call the REF made into a tool, such as a PMP driver or ilamb3's ``run_single_block``.

    It is logged inside the REF step that made the call (:func:`tool_activity`),
    and becomes the activity ``ref-activity:<name>``, labelled ``<name>``,
    associated with its tools and started by the step.
    """

    environment: str = ""
    """
    Reference of the software environment the tool ran in, such as ``software:conda/<environment>``,
    or empty if it is unknown (see [climate_ref_core.software_environment]).
    """

    activities: list[ToolActivity] = attrs.field(factory=list, converter=_tool_activities)
    """
    The calls the tool made back into the REF, such as the transforms ilamb3 runs
    (see :func:`callback_activity`).

    Each is an activity of type ``ref:Callback`` (:data:`CALLBACK`), started by this one,
    whose ``tools`` are the REF wrappers whose code ran.
    """


@attrs.define
class ProvenanceStep(ActivityRecord):
    """One thing the REF did during an execution."""

    agent: str = attrs.field(kw_only=True)
    """The wrapper package that did it, as ``name==version``."""

    ref_version: str = attrs.field(factory=_ref_version)
    """Version of climate-ref that ran the step."""

    produces_data: bool = True
    """
    False for steps that only repackage results.

    Their software is not credited in citations,
    unless no step of the execution produced data (see :attr:`ExecutionProvenance.cited`).
    """

    settings: dict[str, dict[str, Any]] = attrs.field(factory=dict)
    """
    Settings the step prepared that are not files, by name, with their attributes.

    Each is the entity ``ref-execution:<name>``, a ``ref:Settings`` (:data:`SETTINGS`) generated by the step,
    which its tool activities name in their ``used`` as ``execution:<name>``.
    Its attributes are ``ref-param:<name>``, with values as in :attr:`ActivityRecord.parameters`.
    """

    activities: list[ToolActivity] = attrs.field(factory=list, converter=_tool_activities)
    """The calls the step made into tools, in order (see :func:`tool_activity`)."""


current_step: ContextVar[ActivityRecord | None] = ContextVar("current_step", default=None)
"""
The step, tool activity or callback whose block is running in this context,
set by :func:`provenance_step`, :func:`tool_activity` and :func:`callback_activity`.

Code that the activity calls, such as a transform run inside a provider's library,
can add what it used or how it was configured to it,
without being passed the activity.
"""


def _iter_files(directory: Path) -> Iterator[Path]:
    """
    Yield every file below a directory, symlinks to files included, without following symlinked directories.

    A symlink is listed as a file even if it dangles.

    Parameters
    ----------
    directory
        The directory
    """
    for parent, _, filenames in directory.walk():
        for filename in filenames:
            yield parent / filename


def _file_states(directory: Path) -> dict[str, tuple[int, int]]:
    """
    Return the size and modification time of every regular file under ``directory``.

    Symlinks, which point at inputs rather than at something the execution wrote, are skipped,
    and symlinked directories are not followed.
    Keys are POSIX paths relative to ``directory``.
    """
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
    """
    Return the file states before a tracked block, or None if outputs are not tracked.

    If the files cannot be listed, outputs are not tracked either,
    rather than every file present afterwards counting as generated.
    """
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
    """Return the git commits of a step's wrapper and of climate-ref, by the names their agents have."""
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
    Log a step the REF performs, for the execution's PROV document.

    The block fills in what the step used and generated, the settings it prepared,
    and the calls it made into tools (:func:`tool_activity`).
    Nothing is logged if it raises.
    With ``track_outputs``, every file the block creates or changes counts as generated,
    for tools that report no lineage of their own.
    While the block runs, the step is :data:`current_step`.
    Paths under the output directory are stored relative to it,
    so the log stays valid when reingest or a regression replay moves the directory.

    The step records the git commits of its wrapper and of climate-ref
    when they are installed from git (:attr:`ProvenanceStep.commits`).
    The step is appended to :data:`STEP_LOG` in the output directory.
    A failure to record the step is logged as a warning and does not fail the block.

    Parameters
    ----------
    definition
        The execution the step belongs to
    name
        Name of the step, such as ``run-provider``
    agent
        The wrapper package that performs the step, as ``name==version`` (see :func:`provider_agent`)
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
    """Append a record, a finished step or the run record, to the output directory's :data:`STEP_LOG`."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / STEP_LOG).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


@contextmanager
def execute_step(definition: ExecutionDefinition) -> Iterator[None]:
    """
    Log the ``execute`` step after the block, if the block logged no step itself.

    [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run] runs ``execute`` inside it,
    so that the outputs of a diagnostic that logs no steps, such as one that computes in Python,
    are still linked to its inputs.
    The step used every input file of the execution and generated every file the block created or changed,
    each of which derives from every input file.
    A diagnostic that logs its own steps, such as a command line diagnostic or ILAMB, keeps only those.
    The step's agent is the diagnostic's wrapper package (:func:`provider_agent`).
    Nothing is logged if the block raises, and a failure to log is logged and does not fail the execution.

    Parameters
    ----------
    definition
        The execution
    """
    output = definition.output_directory
    before = _states_before(output, _EXECUTE_STEP, True)
    started = utc_now()
    yield
    try:
        if read_step_log(output):
            return
        agent = provider_agent(definition.diagnostic.provider)
        step = ProvenanceStep(name=_EXECUTE_STEP, agent=agent, started=started, used=input_paths(definition))
        step.commits = _step_commits(agent)
        _finish_step(step, output, before)
        _append_record(output, attrs.asdict(step))
    except Exception:
        log_provenance_failure(f"Could not record the provenance of the {_EXECUTE_STEP!r} step")


def _tool_versions(
    tools: Sequence[str], environment: SoftwareEnvironment | None
) -> tuple[list[str], dict[str, str]]:
    """Complete tools named without a version from the environment, with the commits it records."""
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
    Log a call the REF makes into a tool, as an activity of the step that makes it.

    The block fills in what the call used, generated and derived.
    While it runs, the activity is :data:`current_step`, so code the tool calls back into,
    such as the REF's transforms, reports into it.
    When the block ends, the activity is added to the step's :attr:`ProvenanceStep.activities`;
    nothing is added if it raises.
    The environment, if given, is written to the output directory's
    [ENVIRONMENT_FILE][climate_ref_core.software_environment.ENVIRONMENT_FILE]
    and named by the activity, so a document built elsewhere can still describe it.
    A failure to record any of this is logged as a warning and does not fail the block.

    Parameters
    ----------
    definition
        The execution
    step
        The REF step that makes the call, which starts the activity
        (``wasStartedBy``, with the step as the starter)
    name
        Name of the activity, such as ``pmp/mean_climate_driver`` or ``ilamb3/run_single_block``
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
"""The tool activity that called the running callback back (see :func:`callback_activity`)."""


def json_compatible(value: Any) -> Any:
    """
    Return a value as JSON holds it, such as a mapping of settings to record.

    A mapping becomes a dict with sorted keys, and values JSON cannot hold are their ``str()``,
    so the result compares equal to the same value read back from the step log.

    Parameters
    ----------
    value
        The value
    """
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
        entries = record.parameters.setdefault(CALLBACK_SETTINGS, [])
        entry = json_compatible(settings)
        if entry not in entries:
            entries.append(entry)
    return record


@contextmanager
def callback_activity(
    name: str, *, tools: Sequence[str], settings: Mapping[str, Any] | None = None
) -> Iterator[ToolActivity | None]:
    """
    Log a call that a running tool made back into the REF, such as a transform ilamb3 runs.

    The callback is ``ref/<name>`` (:func:`ref_label`) in the running tool activity's
    :attr:`ToolActivity.activities`, an activity of type ``ref:Callback`` (:data:`CALLBACK`)
    associated with ``tools`` and started by the tool activity.
    A tool may call the same code many times, such as a transform on the reference and on every model,
    so the runs of a name are one activity, whose :data:`CALLBACK_SETTINGS` parameter lists the distinct
    ``settings`` it ran with, and which ends when its last run ends.
    While the block runs, the callback is :data:`current_step`, so what it reads is recorded on it,
    and the tool activity is :func:`calling_activity`, so it can be told what it gets back
    (see :func:`note_used`).
    Outside a tool activity nothing is recorded,
    and a failure to record is logged as a warning and does not fail the block.

    Parameters
    ----------
    name
        Name of the REF code that was called, such as a transform's name
    tools
        The REF wrappers whose code runs, as ``name==version``
    settings
        Settings of this run, held as JSON (:func:`json_compatible`), or None to record none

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
    """Return the tool activity that called the running callback back, or None outside a callback."""
    return _calling_activity.get()


def note_used(reference: str, *, caller: bool = False) -> None:
    """
    Record that the running step or activity (:data:`current_step`) used a file.

    Outside a step or activity this does nothing.

    Parameters
    ----------
    reference
        The file, such as a portable reference (``cache:<cache>/<file>``)
    caller
        Whether the tool activity that called the running callback (:func:`calling_activity`) used it too,
        as when the callback returns the file's data to the tool
    """
    for record in (current_step.get(), calling_activity() if caller else None):
        if record is not None and reference not in record.used:
            record.used.append(reference)


_UNTRACKED = frozenset({STEP_LOG, ENVIRONMENT_FILE})
"""Files the REF writes into the output directory to record provenance, which no step generated."""


def _map_strings(value: Any, function: Callable[[str], str]) -> Any:
    """Apply ``function`` to every string in a value read from JSON, keys of mappings included."""
    if isinstance(value, str):
        return function(value)
    if isinstance(value, Mapping):
        return {function(str(key)): _map_strings(item, function) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_map_strings(item, function) for item in value]
    return value


def _finish_step(step: ActivityRecord, output: Path, before: dict[str, tuple[int, int]] | None) -> None:
    """
    Complete a step or tool activity after its block ran.

    Sets its end time, unless it already has one, as a callback that ended before the call did,
    adds the files that changed since ``before`` when that is given,
    and makes paths under ``output`` relative to it.
    """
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
    Mint the UUID of a new run and write the run record as the first line of the :data:`STEP_LOG`.

    [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run] calls this right after
    :func:`clear_step_log`.
    The run UUID scopes the identifiers of the execution (see :func:`execution_namespaces`).
    The output fragment tells a build in another fragment, such as a reingest, that it rebuilds the result
    (see :attr:`ExecutionProvenance.build_step`).
    A failure to write the record is logged,
    and the document then derives the run UUID from the output fragment.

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
    record = {_RUN_RECORD: str(run)}
    if output_fragment is not None:
        record[_RUN_FRAGMENT] = output_fragment
    try:
        _append_record(output_directory, record)
    except Exception:
        log_provenance_failure(f"Could not record the run UUID in {output_directory}")
    return run


def _is_run_record(record: object) -> bool:
    """Whether a parsed line of the step log is the run record rather than a step."""
    return isinstance(record, dict) and _RUN_RECORD in record and "name" not in record


def _read_records(output_directory: Path) -> list[Any]:
    """
    Parse the lines of an output directory's :data:`STEP_LOG`, or return none if there is no log.

    A line that is not JSON, such as one cut short when a worker was killed while writing it,
    is skipped with a warning, so that the other steps are kept.
    """
    log = output_directory / STEP_LOG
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
    """
    Read the run record that :func:`start_run` logged.

    Parameters
    ----------
    output_directory
        The execution's output directory

    Returns
    -------
    :
        The record, or an empty one for a log without one,
        such as one written by calling ``execute`` without
        [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run]
    """
    return next((dict(record) for record in _read_records(output_directory) if _is_run_record(record)), {})


def clear_step_log(output_directory: Path) -> None:
    """
    Remove an output directory's :data:`STEP_LOG`, so that a new run starts with an empty log.

    Steps are appended to the log, so a run into a directory that still holds an earlier run's log,
    such as a rerun of a test case without cleaning or a retry into the same folder,
    would otherwise add the earlier run's steps to its document.
    [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run] calls this before executing;
    code that calls ``execute`` directly should call it first too.
    Building a result from an existing directory (reingest, regression replay) must not call it,
    because the log is what the document is built from.
    A failure to remove the log is logged as a warning and does not fail the run.

    Parameters
    ----------
    output_directory
        The execution's output directory
    """
    try:
        (output_directory / STEP_LOG).unlink(missing_ok=True)
    except Exception:
        log_provenance_failure(f"Could not remove the provenance step log in {output_directory}")


def read_step_log(output_directory: Path) -> list[ProvenanceStep]:
    """
    Read the steps in an output directory's :data:`STEP_LOG`, without its run record.

    Parameters
    ----------
    output_directory
        The execution's output directory

    Returns
    -------
    :
        The logged steps, in the order they were logged, or none if there is no log
    """
    return [
        ProvenanceStep.from_record(record)
        for record in _read_records(output_directory)
        if not _is_run_record(record)
    ]


def iter_activity_records(steps: Iterable[ProvenanceStep]) -> Iterator[ActivityRecord]:
    """
    Yield logged steps with their tool activities and callbacks, in the order they started.

    Each step is followed by its tool activities, and each tool activity by its callbacks.

    Parameters
    ----------
    steps
        The steps, such as those :func:`read_step_log` read
    """

    def tool_records(activity: ToolActivity) -> Iterator[ActivityRecord]:
        yield activity
        for callback in activity.activities:
            yield from tool_records(callback)

    for step in steps:
        yield step
        for activity in step.activities:
            yield from tool_records(activity)

"""
Capture of regression baselines from a diagnostic execution.

Capture operates on the **native set** of an execution (:func:`native_output_files`):
the files its bundles name plus its diagnostic's reconstruction inputs,
not everything the execution wrote.
Logs and other run artefacts change from run to run, so they are left out of the baseline.
Files that :meth:`~climate_ref_core.diagnostics.Diagnostic.build_execution_result` derives
from the native set (:data:`DERIVED_OUTPUT_FILES`) are left out too, because a replay rebuilds them.

It produces two things:

- the small **committed bundle**
  (``series.json`` / ``diagnostic.json`` / ``output.json``)
  written into the test case ``regression/`` directory,
  sanitised text-only for portability and tracked in git
- a **native snapshot**: a ``{relpath: NativeEntry}`` map recording the sha256 digest
  and size of every persisted native file, for the manifest and the object store.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from climate_ref_core.citations import CITATIONS_FILE
from climate_ref_core.output_files import (
    PROVENANCE_ARTEFACT_KEYS,
    PlaceholderMap,
    copy_output_file,
    referenced_output_files,
)
from climate_ref_core.paths import safe_path
from climate_ref_core.provenance import (
    COMMIT_PLACEHOLDER,
    ENVIRONMENT_PLACEHOLDER,
    FRAGMENT_PLACEHOLDER,
    PROVENANCE_DOCUMENT,
    RUN_FRAGMENT,
    RUN_RECORD,
    STEP_LOG,
    TIME_PLACEHOLDER,
    UUID_PLACEHOLDER,
)
from climate_ref_core.software_environment import ENVIRONMENT_FILE

from ._quantise import round_floats
from .manifest import (
    COMMITTED_BUNDLE_FILES,
    NativeEntry,
    compute_committed_digests,
    sha256_file,
)

if TYPE_CHECKING:
    from climate_ref_core.diagnostics import ExecutionResult
    from climate_ref_core.regression.store import NativeStore


# Canonical JSON serialisation applied to every committed-bundle file.
_COMMITTED_JSON_DUMP_KWARGS: dict[str, object] = {
    "indent": 2,
    "sort_keys": True,
    "allow_nan": False,
    "ensure_ascii": False,
}

# CMEC provenance lives in the metric bundle's uppercase ``PROVENANCE`` block and the
# output bundle's lowercase ``provenance`` block; series.json never carries one.
_PROVENANCE_BLOCK_KEYS: frozenset[str] = frozenset({"PROVENANCE", "provenance"})

# Redacted to stable placeholders so committed bundles are machine-independent.
_REDACTED_PROVENANCE_FIELDS: dict[str, str] = {
    "userId": "<USER>",
    "date": "<DATE>",
}

# ``platform`` sub-block fields, redacted so a baseline is portable across hosts and OSes
# (a ``Darwin`` mint must match a ``Linux`` CI execute).
_REDACTED_PROVENANCE_PLATFORM_FIELDS: dict[str, str] = {
    "Name": "<HOSTNAME>",
    "Version": "<HOST_VERSION>",
    "OS": "<OS>",
}

# ``conda`` sub-block fields, redacted for the same reason
# (an ``osx-64`` mint must match a ``linux-64`` CI execute).
_REDACTED_PROVENANCE_CONDA_FIELDS: dict[str, str] = {
    "Platform": "<CONDA_PLATFORM>",
}

DERIVED_OUTPUT_FILES: frozenset[str] = frozenset({PROVENANCE_DOCUMENT, CITATIONS_FILE})
"""
Files, relative to the output directory, that building the result derives from other outputs.

The native set leaves them out, because a replay rebuilds them from the files it does hold.
"""

MACHINE_SPECIFIC_FILES: frozenset[str] = frozenset({ENVIRONMENT_FILE})
"""
Files, relative to the output directory, that describe the machine an execution ran on.

The snapshot of the software environments lists every installed package, which differs between machines,
so the native set leaves it out, and a replay builds a document whose environments have no attributes.
"""

# Step-log fields that change on every run, redacted so that the native digests are deterministic.
_REDACTED_STEP_LOG_FIELDS: dict[str, str] = {
    "started": TIME_PLACEHOLDER,
    "ended": TIME_PLACEHOLDER,
    "environment": ENVIRONMENT_PLACEHOLDER,
    RUN_RECORD: UUID_PLACEHOLDER,
    RUN_FRAGMENT: FRAGMENT_PLACEHOLDER,
}

_VERSION_PLACEHOLDER = "<VERSION>"
"""Written over software versions in a captured step log, so that a release does not change native digests."""

# The output bundle's lowercase provenance block, the only place provenance artefact keys live.
_OUTPUT_PROVENANCE_KEY = "provenance"
OUTPUT_BUNDLE_FILENAME = "output.json"
"""Committed bundle file whose provenance block may hold REF provenance artefact keys."""

_SOURCE_DIR_PLACEHOLDER = "<SOURCE_DIR>"

# Matches the machine-specific prefix before ``/packages/climate-ref-<pkg>/`` in in-repo paths.
# Checkout-agnostic, so Linux and macOS checkouts redact to identical bytes.
_SOURCE_PATH_RE = re.compile(r'(?:/[^\s"]*?)/packages/(climate-ref-[A-Za-z0-9_.-]+/)')


def _redact_source_paths(text: str) -> str:
    """Redact the checkout-root prefix of in-repo package paths (e.g. a provenance ``commandLine``)."""
    return _SOURCE_PATH_RE.sub(rf"{_SOURCE_DIR_PLACEHOLDER}/packages/\1", text)


def _redact_fields(block: dict[str, object], fields: dict[str, str]) -> bool:
    """Overwrite each present ``fields`` key in ``block`` with its placeholder; return if changed."""
    changed = False
    for field, placeholder in fields.items():
        if field in block and block[field] != placeholder:
            block[field] = placeholder
            changed = True
    return changed


def _redact_provenance_fields(obj: object) -> bool:
    """
    Redact the declared provenance fields in every CMEC provenance block of ``obj`` in place.

    Walks the parsed bundle and, for each ``PROVENANCE`` / ``provenance`` block,
    overwrites the fields in :data:`_REDACTED_PROVENANCE_FIELDS` with their placeholders,
    the host fields in :data:`_REDACTED_PROVENANCE_PLATFORM_FIELDS` inside its nested ``platform``,
    and the fields in :data:`_REDACTED_PROVENANCE_CONDA_FIELDS` inside its nested ``conda``.

    Returns
    -------
    :
        ``True`` if any field was changed.
    """
    changed = False
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in _PROVENANCE_BLOCK_KEYS and isinstance(value, dict):
                changed |= _redact_fields(value, _REDACTED_PROVENANCE_FIELDS)
                platform = value.get("platform")
                if isinstance(platform, dict):
                    changed |= _redact_fields(platform, _REDACTED_PROVENANCE_PLATFORM_FIELDS)
                conda = value.get("conda")
                if isinstance(conda, dict):
                    changed |= _redact_fields(conda, _REDACTED_PROVENANCE_CONDA_FIELDS)
            elif _redact_provenance_fields(value):
                changed = True
    elif isinstance(obj, list):
        for item in obj:
            if _redact_provenance_fields(item):
                changed = True
    return changed


def strip_provenance_artefact_keys(bundle: object) -> bool:
    """
    Remove the REF provenance artefact keys from an output bundle's ``provenance`` block, in place.

    Only the keys in :data:`~climate_ref_core.output_files.PROVENANCE_ARTEFACT_KEYS`
    (such as ``prov_document``) are removed, and only from the top-level ``provenance`` block.
    Committed baselines leave them out, and comparisons drop them from the regenerated bundle,
    both through this function so the two sides cannot drift.
    The keys name files the framework always writes under fixed names,
    which :func:`~climate_ref_core.output_files.referenced_output_files` and dedicated tests check.
    Keeping them out of baselines means adding a new artefact key does not rewrite every committed bundle.

    Parameters
    ----------
    bundle
        A parsed output bundle; anything else is left unchanged.

    Returns
    -------
    :
        ``True`` if any key was removed.
    """
    if not isinstance(bundle, dict):
        return False
    block = bundle.get(_OUTPUT_PROVENANCE_KEY)
    if not isinstance(block, dict):
        return False
    removed = [key for key in PROVENANCE_ARTEFACT_KEYS if key in block]
    for key in removed:
        del block[key]
    return bool(removed)


def _redact_version(name_version: str) -> str:
    """Replace the version of a ``name==version`` string with a placeholder."""
    name, separator, _ = name_version.partition("==")
    return f"{name}=={_VERSION_PLACEHOLDER}" if separator else name_version


def _redact_step_record(record: dict[str, object]) -> None:
    """Redact the run-specific fields of one step or tool activity of a step log, in place."""
    _redact_fields(record, _REDACTED_STEP_LOG_FIELDS)
    if "ref_version" in record:
        record["ref_version"] = _VERSION_PLACEHOLDER
    if isinstance(record.get("agent"), str):
        record["agent"] = _redact_version(str(record["agent"]))
    for key in ("tools", "callbacks"):
        values = record.get(key)
        if isinstance(values, list):
            record[key] = [_redact_version(value) if isinstance(value, str) else value for value in values]
    commits = record.get("commits")
    if isinstance(commits, dict):
        record["commits"] = dict.fromkeys(commits, COMMIT_PLACEHOLDER)
    activities = record.get("activities")
    if isinstance(activities, list):
        for activity in activities:
            if isinstance(activity, dict):
                _redact_step_record(activity)


def redact_step_log(path: Path) -> None:
    """
    Redact the run-specific fields of every step in a provenance step log, in place.

    The step times change on every run, so they are replaced with
    [TIME_PLACEHOLDER][climate_ref_core.provenance.TIME_PLACEHOLDER],
    as :func:`_redact_provenance_fields` does for the dates in CMEC provenance blocks.
    The run UUID is new on every run, so it is replaced with
    [UUID_PLACEHOLDER][climate_ref_core.provenance.UUID_PLACEHOLDER],
    and a document built from the redacted log derives it from the execution instead;
    the run's output fragment is replaced with
    [FRAGMENT_PLACEHOLDER][climate_ref_core.provenance.FRAGMENT_PLACEHOLDER].
    The versions of climate-ref, the wrapper package (``agent``), the tools and the callbacks
    change with every release, so they are replaced with ``<VERSION>``, the git commits with
    [COMMIT_PLACEHOLDER][climate_ref_core.provenance.COMMIT_PLACEHOLDER],
    and the environments of tool activities, whose names change with their lock files, with
    [ENVIRONMENT_PLACEHOLDER][climate_ref_core.provenance.ENVIRONMENT_PLACEHOLDER].
    Tool activities nested in a step are redacted the same way.
    A document built from the redacted log has activities without times, versions, commits or environments.

    Parameters
    ----------
    path
        The step log ([STEP_LOG][climate_ref_core.provenance.STEP_LOG]).
    """
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if isinstance(record, dict):
            _redact_step_record(record)
        lines.append(json.dumps(record, sort_keys=True) + "\n")
    path.write_text("".join(lines), encoding="utf-8")


def _canonicalise_committed_bundle(regression_dir: Path) -> None:
    """
    Rewrite every committed JSON file into its portable, reproducible canonical form, in place.

    For each file in :data:`COMMITTED_BUNDLE_FILES` that is present:
    round floats to a stable precision (:func:`~climate_ref_core.regression._quantise.round_floats`),
    redact host/user CMEC provenance (:func:`_redact_provenance_fields`),
    drop the REF provenance artefact keys from ``output.json`` (:func:`strip_provenance_artefact_keys`),
    re-serialise with :data:`_COMMITTED_JSON_DUMP_KWARGS`,
    then redact the checkout-root prefix of in-repo command-line paths (:func:`_redact_source_paths`).

    The same transform runs on every file so the committed files are deterministic
    regardless of how the diagnostic originally serialised them,
    and a mint and a replay on different machines produce identical bytes.

    Parameters
    ----------
    regression_dir
        The test case ``regression/`` directory holding the committed bundle.
    """
    for filename in COMMITTED_BUNDLE_FILES:
        path = regression_dir / filename
        if not path.exists():
            continue
        data = round_floats(json.loads(path.read_text(encoding="utf-8")))
        _redact_provenance_fields(data)
        if filename == OUTPUT_BUNDLE_FILENAME:
            strip_provenance_artefact_keys(data)
        # Terminate with a newline so the committed bytes match the manifest serialisation
        # (Manifest.save) and satisfy POSIX/end-of-file-fixer conventions.
        serialised = json.dumps(data, **_COMMITTED_JSON_DUMP_KWARGS) + "\n"  # type: ignore[arg-type]
        # Text pass: the paths live inside string values, not their own JSON fields.
        path.write_text(_redact_source_paths(serialised), encoding="utf-8")


def write_committed_bundle(
    source_dir: Path,
    regression_dir: Path,
    *,
    placeholders: PlaceholderMap,
) -> dict[str, str]:
    """
    Write the sanitised committed CMEC bundle into ``regression_dir``.

    Copies each committed artefact present in ``source_dir`` into ``regression_dir``,
    rewrites absolute paths to portable placeholders in place
    (:meth:`~climate_ref_core.output_files.PlaceholderMap.sanitise`),
    then canonicalises every committed JSON file -- rounding floats and redacting host/user CMEC
    provenance into a deterministic on-disk form (:func:`_canonicalise_committed_bundle`).
    When a committed artefact is absent from ``source_dir``,
    any stale copy left in ``regression_dir`` from a previous capture is removed so it is not re-digested.

    Parameters
    ----------
    source_dir
        Directory holding the freshly persisted CMEC artefacts (the per-execution
        results directory).
    regression_dir
        The destination ``regression/`` directory (created if needed).
    placeholders
        The placeholder map for this execution, already bound to the output directory via
        :meth:`~climate_ref_core.output_files.PlaceholderMap.with_output`. Its absolute paths are
        rewritten to portable ``<TOKEN>`` placeholders in the copied bundle.

    Returns
    -------
    :
        The committed digests ``{filename: sha256}`` of the bytes just written,
        suitable for :attr:`Manifest.committed`.

    Raises
    ------
    ValueError
        If ``placeholders`` is not bound to an output directory.
        An unbound map would leave execution-specific output paths in the committed bundle
        and digest those machine-specific bytes.
    """
    if not placeholders.is_output_bound:
        raise ValueError(
            "placeholders must be bound to an output directory via with_output() "
            "before writing a committed bundle"
        )

    regression_dir.mkdir(parents=True, exist_ok=True)

    for filename in COMMITTED_BUNDLE_FILES:
        source = source_dir / filename
        dest = regression_dir / filename
        if source.exists():
            shutil.copy(source, dest)
        else:
            # Drop a stale copy from a previous capture so it is not re-digested.
            dest.unlink(missing_ok=True)

    placeholders.sanitise(regression_dir)
    # Canonicalise every committed file (round floats, redact provenance, re-dump deterministically)
    # before digesting, so the recorded digests are over the stable, portable bytes. Placeholder
    # substitution only rewrites path strings, so its order relative to canonicalisation is immaterial.
    _canonicalise_committed_bundle(regression_dir)
    return compute_committed_digests(regression_dir)


def native_output_files(
    output_directory: Path,
    result: ExecutionResult,
    reconstruction_inputs: tuple[str, ...] = (),
) -> list[Path]:
    """
    List the files a regression baseline stores for an execution.

    These are the files named by its bundles (:func:`~climate_ref_core.output_files.referenced_output_files`)
    and any files matching its diagnostic's
    :attr:`~climate_ref_core.diagnostics.Diagnostic.reconstruction_inputs`,
    which :meth:`~climate_ref_core.diagnostics.Diagnostic.build_execution_result` re-scans,
    so a replay can rebuild the bundle from the stored files alone.
    Files the build derives from these (:data:`DERIVED_OUTPUT_FILES`)
    and files that describe the machine (:data:`MACHINE_SPECIFIC_FILES`) are left out.

    Parameters
    ----------
    output_directory
        The execution's output directory.
    result
        The successful execution result.
    reconstruction_inputs
        Globs relative to ``output_directory`` (see :meth:`pathlib.Path.glob`).
        Directories they match are skipped.

    Returns
    -------
    :
        The files, relative to ``output_directory``, without duplicates.
    """
    files = referenced_output_files(output_directory, result)
    for glob in reconstruction_inputs:
        files.extend(
            match.relative_to(output_directory)
            for match in sorted(output_directory.glob(glob))
            if match.is_file()
        )
    left_out = DERIVED_OUTPUT_FILES | MACHINE_SPECIFIC_FILES
    return [file for file in dict.fromkeys(files) if file.as_posix() not in left_out]


def copy_native_outputs(
    output_directory: Path,
    destination: Path,
    result: ExecutionResult,
    reconstruction_inputs: tuple[str, ...] = (),
) -> list[Path]:
    """
    Copy the files a regression baseline stores (:func:`native_output_files`) into ``destination``.

    A copied provenance step log has its run-specific fields redacted (:func:`redact_step_log`),
    so that the stored files are the same for every run.

    Returns
    -------
    :
        The copied files, relative to both directories.
    """
    files = native_output_files(output_directory, result, reconstruction_inputs)
    for relpath in files:
        copy_output_file(output_directory, destination, ".", relpath)
        if relpath.as_posix() == STEP_LOG:
            redact_step_log(destination / relpath)
    return files


def build_native_snapshot(base_dir: Path, relpaths: list[Path]) -> dict[str, NativeEntry]:
    """
    Record a sha256 + size snapshot of each persisted native file.

    Parameters
    ----------
    base_dir
        The per-execution results directory the relpaths are resolved against.
    relpaths
        The persisted files (relative to ``base_dir``), e.g. the return value of
        :func:`copy_native_outputs`.

    Returns
    -------
    :
        Mapping of POSIX relpath -> :class:`NativeEntry` for every persisted file.
    """
    entries: dict[str, NativeEntry] = {}
    for relpath in relpaths:
        path = base_dir / relpath
        entries[relpath.as_posix()] = NativeEntry(sha256=sha256_file(path), size=path.stat().st_size)
    return entries


def materialise_native(native: dict[str, NativeEntry], store: NativeStore, dest: Path) -> None:
    """
    Materialise a native snapshot from a store into a destination directory.

    For each ``(relpath, entry)`` the blob is fetched from ``store`` (keyed by its
    sha256 digest) to ``dest / relpath``, creating parent directories as needed.

    Parameters
    ----------
    native
        Mapping of relpath -> :class:`NativeEntry` (from a manifest).
    store
        A content-addressed :class:`~climate_ref_core.regression.store.NativeStore`.
    dest
        The destination directory the snapshot is materialised into.
    """
    for relpath, entry in native.items():
        # Defend against path traversal: a hand-edited or hostile manifest could
        # carry an absolute path or one with '..' components that escapes dest.
        target = safe_path(relpath, dest, label="native path")
        target.parent.mkdir(parents=True, exist_ok=True)
        store.fetch(entry.sha256, target)

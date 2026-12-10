"""
Provenance of ESMValTool executions.

ESMValTool writes a W3C PROV-XML document next to every output it produces,
which records the input files, the preprocessing and diagnostic tasks and the recipe behind each output.
These records are imported into the execution's PROV document
(see [climate_ref_core.provenance.ExecutionProvenance]),
with their identifiers renamed to the REF's and their absolute paths removed,
so that an output of the execution derives from the REF's input datasets through ESMValTool's own tasks.

ESMValTool reads its inputs through links in the output directory (:data:`CLIMATE_DATA_DIR` and
:data:`REFERENCE_DATA_DIR`), and its records name the links.
Each link to an input file is renamed to the input file's identifier (:func:`staged_file_table`),
so ESMValTool's attributes of the file, such as its netCDF attributes, are recorded on the input file.

The parts of ESMValTool's records are found by record type and relations where possible
(:func:`_native_parts`), rather than by the exact form of ESMValTool's identifiers,
so that the import keeps working if ESMValTool improves its format;
identifiers that are globally meaningful, such as handles and UUIDs, are kept as they are.
"""

from __future__ import annotations

import html
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import attrs
from prov.constants import PROV, PROV_ATTR_STARTER, PROV_LABEL, PROV_TYPE
from prov.identifier import QualifiedName
from prov.model import (
    ProvActivity,
    ProvAgent,
    ProvDerivation,
    ProvDocument,
    ProvEntity,
    ProvGeneration,
    ProvRecord,
    ProvStart,
)

from climate_ref_core.citations import (
    METHOD,
    CitationEntry,
    merge_citations,
    parse_citations,
    without_esgf_data,
)
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.provenance import (
    HANDLE,
    RUN_PROVIDER_STEP,
    ExecutionProvenance,
    copy_records,
    deduplicated,
    encode_local_name,
    read_step_log,
    software_identifier,
)
from climate_ref_esmvaltool.recipe import climate_data_link, reference_data_link

if TYPE_CHECKING:
    from climate_ref_core.diagnostics import ExecutionDefinition

__all__ = [
    "CITATION_GLOBS",
    "CLIMATE_DATA_DIR",
    "ESMVALCORE",
    "ESMVALTOOL",
    "ESMVALTOOL_CITATIONS",
    "ESMVALTOOL_RUN",
    "PROVENANCE_GLOBS",
    "REFERENCE_DATA_DIR",
    "import_esmvaltool_provenance",
    "native_tracking_ids",
    "read_esmvaltool_citations",
    "read_esmvaltool_provenance",
    "read_esmvaltool_versions",
    "staged_file_table",
]

_ESMVALTOOL_URI = "https://www.esmvaltool.org/"
"""
Base of the namespaces ESMValTool uses in its PROV documents, such as ``<base>file``.

Namespaces are recognised by :func:`_esmvaltool_kind`, which also accepts ``http``, no ``www``
and a trailing slash.
"""

ESMVALTOOL = "esmvaltool"
"""Name of ESMValTool's software agent, ``software:esmvaltool==<version>``."""

ESMVALCORE = "esmvalcore"
"""Name of ESMValCore's software agent, ``software:esmvalcore==<version>``."""

ESMVALTOOL_CITATIONS: tuple[CitationEntry, ...] = (
    # Righi and others, 2020: ESMValTool v2.0, technical overview
    CitationEntry.from_doi("10.5194/gmd-13-1179-2020", METHOD),
    # ESMValTool and ESMValCore on Zenodo, which ESMValTool's documentation and ESMValCore's CITATION.cff
    # ask to cite with the version used: the concept DOIs, from which the release that ran is found
    CitationEntry.for_software(ESMVALTOOL, doi="10.5281/zenodo.3401363"),
    CitationEntry.for_software(ESMVALCORE, doi="10.5281/zenodo.3387139"),
)
"""
What every ESMValTool execution cites besides what ESMValTool reports: the paper describing ESMValTool
and the software DOIs of ESMValTool and ESMValCore (see [climate_ref_core.citations]).
"""

_MAIN_LOGS = ("run/main_log.txt", "run/main_log_debug.txt")
"""Logs, relative to an ESMValTool session directory, that state the versions of ESMValCore and ESMValTool."""

_ESMVALTOOL_NAMESPACE = re.compile(r"^https?://(?:www\.)?esmvaltool\.org/(?P<kind>[^/#]+)/?$")

_HANDLE_URIS = frozenset({HANDLE.uri, "http://hdl.handle.net/"})
"""Namespace URIs of handles, whose identifiers are kept as ``hdl:`` (:data:`HANDLE`)."""

# The "Package versions" block ESMValCore logs when a run starts, such as "INFO [1] ESMValCore: 2.15.0"
_PACKAGE_VERSIONS = "Package versions"
_PACKAGE_VERSION = re.compile(r"\b(ESMValCore|ESMValTool): (\S+)[ \t]*$", re.MULTILINE)

_SESSION_DIRECTORIES = frozenset({"preproc", "work", "plots", "run"})
"""Directories of an ESMValTool session, which a relative file path that starts with one is below."""

PROVENANCE_GLOBS = ("work/**/*_provenance.xml", "plots/**/*_provenance.xml")
"""Globs, relative to an ESMValTool session directory, matching the PROV documents ESMValTool writes."""

CITATION_GLOBS = ("work/**/*_citation.bibtex", "plots/**/*_citation.bibtex")
"""Globs, relative to an ESMValTool session directory, matching the BibTeX files ESMValTool writes."""

CLIMATE_DATA_DIR = "climate_data"
"""Directory, relative to the output directory, that model and obs4MIPs input files are linked into."""

REFERENCE_DATA_DIR = "reference_data"
"""Directory, relative to the output directory, that selected ESMValTool reference files are linked into."""

ESMVALTOOL_RUN = "esmvaltool/run"
"""
Name of the tool activity that stands for ESMValTool's run of the recipe, ``ref-activity:esmvaltool/run``.

The ``run-provider`` step logs it (see
[tool_activity_name][climate_ref_esmvaltool.diagnostics.base.ESMValToolDiagnostic.tool_activity_name]),
and ESMValTool's own run is renamed to it on import, so the two are one activity.
It is also the activity's label.
Tasks are ``ref-activity:esmvaltool/task/<task name>``.
"""

_TRACKING_ID = "tracking_id"
"""ESMValTool's ``attribute:`` name of a file's netCDF ``tracking_id``."""

# A ``prov:id`` or ``prov:ref`` attribute, split into its prefix and its local part
_QUALIFIED_NAME_ATTRIBUTE = re.compile(r'(\sprov:(?:id|ref)=")([^":]*):([^"]*)"')


def _staged_input_links(datasets: ExecutionDatasetCollection) -> dict[str, str]:
    """
    Return where each input file of an execution is linked for ESMValTool to read it.

    This is what :meth:`~climate_ref_esmvaltool.diagnostics.base.ESMValToolDiagnostic.build_cmd`
    creates (see [climate_ref_esmvaltool.recipe.prepare_climate_data] and
    [climate_ref_esmvaltool.recipe.prepare_reference_data]),
    computed from the datasets alone, without touching the file system.

    Parameters
    ----------
    datasets
        The input datasets of the execution

    Returns
    -------
    :
        Link paths, as POSIX paths relative to the output directory, mapped to the input file paths
    """
    links: dict[str, str] = {}
    for source_type, collection in datasets.items():
        for row in collection.datasets.itertuples():
            if source_type == SourceDatasetType.ESMValToolReference:
                link = Path(REFERENCE_DATA_DIR) / reference_data_link(str(row.path))
            else:
                link = Path(CLIMATE_DATA_DIR) / climate_data_link(row)
            links[link.as_posix()] = str(row.path)
    return links


def _encode_identifiers(xml: str) -> str:
    """
    Percent-encode the local parts of the identifiers in an ESMValTool PROV-XML document.

    ESMValTool names files by their absolute path, which may contain spaces,
    for example in the activity directory of a CMIP6 dataset with two activities.
    The prov library rejects such identifiers, so they are encoded the way
    [climate_ref_core.provenance.ExecutionProvenance] encodes its own before the document is read.
    :func:`_rename_esmvaltool_identifiers` decodes them again.
    """

    def encode(match: re.Match[str]) -> str:
        attribute, prefix, local = match.groups()
        return f'{attribute}{prefix}:{encode_local_name(html.unescape(local))}"'

    return _QUALIFIED_NAME_ATTRIBUTE.sub(encode, xml)


def _esmvaltool_kind(identifier: Any) -> str | None:
    """
    Return the kind of an identifier in one of ESMValTool's namespaces, such as ``file`` or ``task``.

    Parameters
    ----------
    identifier
        A qualified name, or any other value

    Returns
    -------
    :
        The last part of the namespace URI ``https://www.esmvaltool.org/<kind>``,
        or None if ``identifier`` is not in one of ESMValTool's namespaces
    """
    if not isinstance(identifier, QualifiedName):
        return None
    match = _ESMVALTOOL_NAMESPACE.match(identifier.namespace.uri)
    return match.group("kind") if match else None


def _local(identifier: QualifiedName) -> str:
    """Return the local part of an identifier, decoded (see :func:`_encode_identifiers`)."""
    return unquote(identifier.localpart)


def _global_identifier(identifier: QualifiedName) -> QualifiedName | None:
    """
    Return the REF's form of a handle, or None if the identifier is not one.

    A handle, in a handle namespace or as a ``file:`` named ``hdl:<handle>``, is ``hdl:<handle>``,
    so that it merges with the REF's own identifiers of input files.
    """
    local = _local(identifier)
    if identifier.namespace.uri in _HANDLE_URIS:
        return HANDLE[encode_local_name(local)]
    if _esmvaltool_kind(identifier) == "file" and local.startswith("hdl:"):
        return HANDLE[encode_local_name(local.removeprefix("hdl:"))]
    return None


def _map_identifiers(document: ProvDocument, mapping: Callable[[Any], Any]) -> ProvDocument:
    """Return a copy of ``document`` with every identifier in its records passed through ``mapping``."""
    mapped = ProvDocument()
    for namespace in document.namespaces:
        mapped.add_namespace(namespace)
    copy_records(document, mapped, mapping, rename_extra=False)
    return mapped


def _resolve_relative_path(path: str, session_dir: Path) -> Path:
    """
    Return the absolute path of a file that ESMValTool named by a relative path.

    The path is looked up below the session directory, the output directory and the staged directories,
    in that order. A path found in none of them is below the session directory
    if it starts with one of its directories (``preproc``, ``work``, ...),
    and below the output directory if not.
    """
    output = session_dir.parent.parent
    for base in (session_dir, output, output / CLIMATE_DATA_DIR, output / REFERENCE_DATA_DIR):
        if os.path.lexists(base / path):
            return base / path
    return (session_dir if PurePosixPath(path).parts[0] in _SESSION_DIRECTORIES else output) / path


def _absolute_file_identifiers(document: ProvDocument, session_dir: Path) -> ProvDocument:
    """Name the files ESMValTool named by relative paths by their absolute paths, as it does today."""

    def absolute(value: Any) -> Any:
        if _esmvaltool_kind(value) != "file":
            return value
        local = _local(value)
        if not local or local.startswith(("/", "hdl:")):
            return value
        return value.namespace[encode_local_name(str(_resolve_relative_path(local, session_dir)))]

    # A file may be named only in relations, so those are checked too
    relative = any(
        absolute(value) != value
        for record in document.get_records()
        for value in (record.identifier, *(value for _, value in record.formal_attributes))
        if value is not None
    )
    return _map_identifiers(document, absolute) if relative else document


def read_esmvaltool_provenance(session_dir: Path) -> ProvDocument | None:
    """
    Read and merge the PROV documents of an ESMValTool run.

    Each output's document repeats the records of the inputs and tasks it shares with other outputs,
    so records are merged by identifier and repeated relations are removed.
    Files named by a path relative to the session are named by their absolute path,
    as ESMValTool names them today, so the rest of the import sees one form.

    Parameters
    ----------
    session_dir
        The ESMValTool session directory, which holds ``work`` and ``plots``

    Returns
    -------
    :
        The merged document, or None if the run wrote no PROV documents

    Raises
    ------
    Exception
        If a PROV document cannot be read
    """
    files = sorted({path for glob in PROVENANCE_GLOBS for path in session_dir.glob(glob) if path.is_file()})
    if not files:
        return None
    merged = ProvDocument()
    for file in files:
        content = _encode_identifiers(file.read_text(encoding="utf-8"))
        merged.update(ProvDocument.deserialize(content=content, format="xml"))
    return deduplicated(_absolute_file_identifiers(merged, session_dir))


def read_esmvaltool_citations(session_dir: Path) -> list[CitationEntry]:
    """
    Read the references ESMValTool reports for the outputs of a run.

    ESMValTool writes a BibTeX file next to every output, with the ESMValTool paper,
    the references of the recipe and its diagnostics, and the input datasets.
    The entries of all of them are merged, and the entries of ESGF data are left out,
    because the REF cites its input datasets itself.
    Entries are cited as methods.

    Parameters
    ----------
    session_dir
        The ESMValTool session directory, which holds ``work`` and ``plots``

    Returns
    -------
    :
        The entries, without repeats
    """
    files = sorted({path for glob in CITATION_GLOBS for path in session_dir.glob(glob) if path.is_file()})
    entries = [entry for file in files for entry in parse_citations(file.read_text(encoding="utf-8"), METHOD)]
    return merge_citations(without_esgf_data(entries))


def read_esmvaltool_versions(session_dir: Path) -> dict[str, str]:
    """
    Read the versions of ESMValCore and ESMValTool that a run states in its log.

    ESMValCore logs them in a "Package versions" block when the run starts,
    in ``run/main_log.txt`` and ``run/main_log_debug.txt`` (:data:`_MAIN_LOGS`).

    Parameters
    ----------
    session_dir
        The ESMValTool session directory

    Returns
    -------
    :
        :data:`ESMVALCORE` and :data:`ESMVALTOOL` mapped to their versions, for those the log states
    """
    for name in _MAIN_LOGS:
        log = session_dir / name
        if not log.is_file():
            continue
        with log.open(encoding="utf-8", errors="replace") as stream:
            head = stream.read(1 << 16)
        start = head.find(_PACKAGE_VERSIONS)
        if start < 0:
            continue
        versions: dict[str, str] = {}
        for package, version in _PACKAGE_VERSION.findall(head[start : start + 2000]):
            versions.setdefault(package.lower(), version)
        if versions:
            return versions
    return {}


def _relative_to_output(path: str, output_directory: Path) -> str | None:
    """Return a path relative to the output directory, or None if it is not below it."""
    prefix = f"{output_directory}/"
    return path.removeprefix(prefix) if path.startswith(prefix) else None


def _file_paths(native: ProvDocument) -> dict[QualifiedName, str]:
    """Return ESMValTool's identifiers of files named by an absolute path mapped to the paths."""
    return {
        record.identifier: _local(record.identifier)
        for record in native.get_records(ProvEntity)
        if _esmvaltool_kind(record.identifier) == "file" and _local(record.identifier).startswith("/")
    }


def _types(record: ProvRecord) -> set[Any]:
    return set(record.get_attribute(PROV_TYPE))


def _name_version(identifier: QualifiedName) -> tuple[str, str] | None:
    """Split a local part ``name==version`` into its name, in lowercase, and version."""
    name, separator, version = _local(identifier).partition("==")
    return (name.lower(), version) if separator and name and version else None


@attrs.frozen
class _NativeParts:
    """The parts of ESMValTool's records, found by record type and relations (see :func:`_native_parts`)."""

    runs: frozenset[QualifiedName]
    """Activities that stand for ESMValTool's run of the recipe."""

    tasks: frozenset[QualifiedName]
    """Activities that stand for ESMValTool's tasks."""

    preprocessing: frozenset[QualifiedName]
    """Tasks that only preprocessed data, a subset of :attr:`tasks`."""

    software: dict[QualifiedName, str]
    """Software agents, as ``name==version``, by their identifier in ESMValTool's records."""

    versions: dict[str, str]
    """Versions of ESMValCore and ESMValTool, by name, as ESMValTool's records state them."""

    authors: frozenset[QualifiedName]
    """Agents for the authors of the recipe and diagnostics, which are people."""

    projects: frozenset[QualifiedName]
    """Agents for the projects that funded the recipe and diagnostics, which are organisations."""


def _generated_by(native: ProvDocument) -> dict[QualifiedName, set[QualifiedName]]:
    """Return the entities each activity generated, through generations and derivations."""
    generated: dict[QualifiedName, set[QualifiedName]] = {}
    for generation in native.get_records(ProvGeneration):
        entity, activity = (value for _, value in generation.formal_attributes[:2])
        if activity is not None:
            generated.setdefault(activity, set()).add(entity)
    for derivation in native.get_records(ProvDerivation):
        entity, _, activity = (value for _, value in derivation.formal_attributes[:3])
        if activity is not None:
            generated.setdefault(activity, set()).add(entity)
    return generated


def _native_parts(native: ProvDocument) -> _NativeParts:
    """
    Find the parts of ESMValTool's records by record type, relations and namespace.

    - The run is an activity in ESMValTool's ``software`` namespace, which is how ESMValTool records it today,
      or an activity that started another (``wasStartedBy``), as ESMValTool's run starts its tasks.
      Every other activity is a task.
    - A task is a preprocessing task if everything it generated carries preprocessor settings
      (attributes in ESMValTool's ``preprocessor`` namespace).
    - Software agents are agents typed ``prov:SoftwareAgent`` or in ESMValTool's ``software`` namespace,
      named ``name==version``.
    - ESMValTool names its run ``esmvaltool==<version>``, with the version of ESMValCore,
      so a run activity of that name gives ESMValCore's version;
      a software agent's name is taken as it is.
    - Agents in ESMValTool's ``author`` namespace, or typed ``prov:Person``, are authors,
      and agents in its ``project`` namespace are projects.

    Parameters
    ----------
    native
        A document read by :func:`read_esmvaltool_provenance`
    """
    activities = {record.identifier: record for record in native.get_records(ProvActivity)}
    starters = {
        value
        for relation in native.get_records(ProvStart)
        for key, value in relation.formal_attributes
        if key == PROV_ATTR_STARTER and value in activities
    }
    runs = {
        identifier
        for identifier in activities
        if _esmvaltool_kind(identifier) == "software" or identifier in starters
    }
    tasks = set(activities) - runs

    entities = {record.identifier: record for record in native.get_records(ProvEntity)}
    generated = _generated_by(native)

    def preprocessed(entity: QualifiedName) -> bool:
        record = entities.get(entity)
        return record is not None and any(
            _esmvaltool_kind(key) == "preprocessor" for key, _ in record.extra_attributes
        )

    preprocessing = {
        task for task in tasks if generated.get(task) and all(map(preprocessed, generated[task]))
    }

    versions: dict[str, str] = {}
    for identifier in runs:
        parsed = _name_version(identifier) if _esmvaltool_kind(identifier) == "software" else None
        if parsed is not None:
            name, version = parsed
            versions.setdefault(ESMVALCORE if name == ESMVALTOOL else name, version)
    software: dict[QualifiedName, str] = {}
    authors, projects = set(), set()
    for agent in native.get_records(ProvAgent):
        kind = _esmvaltool_kind(agent.identifier)
        parsed = _name_version(agent.identifier)
        if parsed is not None and (kind == "software" or PROV["SoftwareAgent"] in _types(agent)):
            software[agent.identifier] = "==".join(parsed)
            versions.setdefault(*parsed)
        elif kind == "author" or PROV["Person"] in _types(agent):
            authors.add(agent.identifier)
        elif kind == "project":
            projects.add(agent.identifier)
    return _NativeParts(
        runs=frozenset(runs),
        tasks=frozenset(tasks),
        preprocessing=frozenset(preprocessing),
        software=software,
        versions=versions,
        authors=frozenset(authors),
        projects=frozenset(projects),
    )


def _rename_esmvaltool_identifiers(
    provenance: ExecutionProvenance,
    staged: Mapping[str, str] | None = None,
    parts: _NativeParts | None = None,
) -> Callable[[Any], Any]:
    """
    Rename ESMValTool's identifiers to the REF's, and drop absolute paths.

    - ESMValTool's run becomes ``ref-activity:esmvaltool/run`` (:data:`ESMVALTOOL_RUN`),
      the tool activity the ``run-provider`` step logged, whatever ESMValTool named it,
      and its tasks, ``task:<name>``, ``ref-activity:esmvaltool/task/<name>``
      (see [activity_id][climate_ref_core.provenance.ExecutionProvenance.activity_id]);
      a task in another of ESMValTool's namespaces becomes ``ref-activity:esmvaltool/<kind>/<name>``,
      and one in a namespace of its own, such as a ``urn:uuid:``, keeps its identifier.
    - Handles are kept, as ``hdl:``, since they mean the same outside the run.
    - A staged file, a link to an input file, becomes the input file's identifier
      (see :func:`staged_file_table`).
    - Other files and the recipe become references to the files they name
      ([ExecutionProvenance.reference][climate_ref_core.provenance.ExecutionProvenance.reference]),
      so outputs match the files the bundles name, and the recipe matches the output of ``write-recipe``.
    - Software agents become ``software:<name>==<version>``, so they merge with the REF's.
    - Preprocessors become ``ref-execution:esmvaltool/preprocessor/<name>``.
    - Other identifiers keep their namespace.
    - Strings have every known absolute directory replaced
      ([ExecutionProvenance.relative][climate_ref_core.provenance.ExecutionProvenance.relative]).

    Parameters
    ----------
    provenance
        The execution's provenance the records are imported into
    staged
        Staged files, relative to the output directory, mapped to the input files they link to
    parts
        The parts of the records (see :func:`_native_parts`), which tell the run and the software agents.
        Without them, ESMValTool's ``software`` namespace names the run, as it does today.

    Returns
    -------
    :
        A function to pass to
        [ExecutionProvenance.import_native][climate_ref_core.provenance.ExecutionProvenance.import_native]
    """
    staged = staged or {}
    run = provenance.activity_id(ESMVALTOOL_RUN)
    mapping: dict[QualifiedName, QualifiedName] = {}
    if parts is not None:
        mapping.update(dict.fromkeys(parts.runs, run))
        for task in parts.tasks:
            kind = _esmvaltool_kind(task)
            if kind is not None:
                mapping[task] = provenance.activity_id(f"esmvaltool/{kind}/{_local(task)}")
        mapping.update({identifier: software_identifier(name) for identifier, name in parts.software.items()})

    renamers: dict[str, Callable[[str], QualifiedName]] = {
        "file": provenance.reference,
        "recipe": provenance.reference,
        "task": lambda local: provenance.activity_id(f"esmvaltool/task/{local}"),
        "preprocessor": lambda local: provenance.execution_id(f"esmvaltool/preprocessor/{local}"),
        "software": lambda _: run,
    }

    def rename_identifier(value: QualifiedName) -> QualifiedName:
        found = mapping.get(value)
        if found is None:
            found = _global_identifier(value)
        if found is not None:
            return found
        local = _local(value)
        kind = _esmvaltool_kind(value)
        if kind == "file":
            relative = _relative_to_output(local, provenance.output_directory)
            source = staged.get(relative) if relative is not None else None
            if source is not None and source in provenance.input_files:
                return provenance.input_files[source]
        renamer = renamers.get(kind) if kind is not None else None
        return renamer(local) if renamer is not None else value.namespace[encode_local_name(local)]

    def rename(value: Any) -> Any:
        if isinstance(value, QualifiedName):
            return rename_identifier(value)
        if isinstance(value, str):
            return provenance.relative(value)
        return value

    return rename


def _esmvaltool_software(
    provenance: ExecutionProvenance, parts: _NativeParts, session_dir: Path | None = None
) -> dict[str, tuple[str | None, str | None]]:
    """
    Return the versions and git commits of ESMValTool and ESMValCore that the run used.

    - The ``run-provider`` step logs the ``esmvaltool/run`` tool activity with the tools it ran
      and their pinned commits
      (see [describe_run][climate_ref_esmvaltool.diagnostics.base.ESMValToolDiagnostic.describe_run]).
    - Otherwise the versions are those the run's log states (:func:`read_esmvaltool_versions`),
    - or else those ESMValTool's records state (:func:`_native_parts`):
      ESMValCore's from the run, and ESMValTool's only if the records name it,
      since ESMValTool names its run after ESMValCore's version.

    Commits come only from the step log: a run that logged none claims none.

    Parameters
    ----------
    provenance
        The execution's provenance, whose step log is read
    parts
        The parts of ESMValTool's records
    session_dir
        The ESMValTool session directory, whose log is read

    Returns
    -------
    :
        :data:`ESMVALTOOL` and :data:`ESMVALCORE` mapped to their version and commit, each None if unknown
    """
    logged: dict[str, str] = {}
    commits: dict[str, str] = {}
    for step in read_step_log(provenance.output_directory):
        if step.name != RUN_PROVIDER_STEP:
            continue
        for record in step.activities:
            if record.name != ESMVALTOOL_RUN:
                continue
            for tool in record.tools:
                tool_name, _, tool_version = tool.partition("==")
                if tool_name in (ESMVALTOOL, ESMVALCORE):
                    logged.setdefault(tool_name, tool_version)
            commits.update(
                {name: commit for name, commit in record.commits.items() if name in (ESMVALTOOL, ESMVALCORE)}
            )
    sources: list[Mapping[str, str]] = [logged]
    if not {ESMVALTOOL, ESMVALCORE} <= set(logged) and session_dir is not None:
        sources.append(read_esmvaltool_versions(session_dir))
    sources.append(parts.versions)

    software: dict[str, tuple[str | None, str | None]] = {}
    for name in (ESMVALTOOL, ESMVALCORE):
        version = next((source[name] for source in sources if source.get(name)), None)
        software[name] = (version, commits.get(name))
    return software


def _add_missing_type(
    provenance: ExecutionProvenance, identifier: QualifiedName, type_: QualifiedName
) -> None:
    """Type an agent, unless it already has the type."""
    present = {value for record in provenance.document.get_record(identifier) for value in _types(record)}
    if type_ not in present:
        provenance.document.agent(identifier, {PROV_TYPE: type_})


def _add_label(provenance: ExecutionProvenance, identifier: QualifiedName, label: str) -> None:
    """Label an activity, unless it already has a label."""
    records = provenance.document.get_record(identifier)
    if not any(record.get_attribute(PROV_LABEL) for record in records):
        provenance.document.activity(identifier, other_attributes={PROV_LABEL: label})


def _add_implied_generation_and_usage(
    provenance: ExecutionProvenance, native: ProvDocument, rename: Callable[[Any], Any]
) -> None:
    """
    State the generation and usage that each of ESMValTool's derivations with an activity implies.

    A derivation ``wasDerivedFrom(e2, e1, a)`` means that ``a`` used ``e1`` and generated ``e2``
    (PROV-CONSTRAINTS Definition 4 and Inference 11), which ESMValTool does not state otherwise.
    Derivations without an activity imply neither, and add nothing.
    """
    for derivation in native.get_records(ProvDerivation):
        generated, used, activity = (rename(value) for _, value in derivation.formal_attributes[:3])
        if not isinstance(activity, QualifiedName):
            continue
        if isinstance(generated, QualifiedName):
            provenance.document.wasGeneratedBy(generated, activity)
        if isinstance(used, QualifiedName):
            provenance.document.used(activity, used)


def import_esmvaltool_provenance(
    provenance: ExecutionProvenance,
    native: ProvDocument,
    staged: Mapping[str, str] | None = None,
    session_dir: Path | None = None,
) -> None:
    """
    Import ESMValTool's records, and link its run to the plan and the REF step that started it.

    The parts of the records are found by :func:`_native_parts` and renamed by
    :func:`_rename_esmvaltool_identifiers`.
    ESMValTool and ESMValCore are credited as ``esmvaltool==<version>`` and ``esmvalcore==<version>``,
    or by name alone when the version is unknown,
    each with its ``ref:git_commit`` when the step log records one (see :func:`_esmvaltool_software`).
    ESMValTool's run, ``ref-activity:esmvaltool/run``, is the tool activity the ``run-provider`` step logged,
    which used the conda environment; it is associated with both and the plan,
    labelled :data:`ESMVALTOOL_RUN` unless ESMValTool labelled it,
    and was started by the ``run-provider`` step when the step log holds one.
    Each task is labelled with ESMValTool's name of it, such as ``tcre/calculate``,
    unless ESMValTool labelled it,
    and is associated, without a plan, with ESMValCore, which runs every task,
    and with ESMValTool, whose diagnostic scripts the tasks other than preprocessing run.
    Authors are ``prov:Person`` and projects ``prov:Organization``.

    ESMValTool records the tasks' outputs by derivations that name the task, without stating that the task
    generated the output and used the source.
    PROV implies both (PROV-CONSTRAINTS Definition 4 and Inference 11),
    and they are added (:func:`_add_implied_generation_and_usage`),
    so that ESMValTool's records have the generations and usages the REF's own records state,
    for readers that do not draw PROV's inferences.

    Parameters
    ----------
    provenance
        The execution's provenance
    native
        A document read by :func:`read_esmvaltool_provenance`
    staged
        Staged files mapped to the input files they link to (see :func:`staged_file_table`)
    session_dir
        The ESMValTool session directory, whose log states the versions that ran
    """
    parts = _native_parts(native)
    rename = _rename_esmvaltool_identifiers(provenance, staged, parts)
    provenance.import_native(native, rename)
    _add_implied_generation_and_usage(provenance, native, rename)

    agents = {
        name: provenance.software(f"{name}=={version}" if version else name, credit=True, commit=commit)
        for name, (version, commit) in _esmvaltool_software(provenance, parts, session_dir).items()
    }
    for task in sorted(parts.tasks, key=str):
        identifier = rename(task)
        _add_label(provenance, identifier, _local(task))
        names = (ESMVALCORE,) if task in parts.preprocessing else (ESMVALCORE, ESMVALTOOL)
        for name in names:
            provenance.document.wasAssociatedWith(identifier, agents[name])
    for author in parts.authors:
        _add_missing_type(provenance, rename(author), PROV["Person"])
    for project in parts.projects:
        _add_missing_type(provenance, rename(project), PROV["Organization"])
    for run in sorted({rename(run) for run in parts.runs}, key=str):
        _add_label(provenance, run, ESMVALTOOL_RUN)
        for agent in agents.values():
            provenance.document.wasAssociatedWith(run, agent, provenance.plan)
        if RUN_PROVIDER_STEP in provenance.steps:
            provenance.document.wasStartedBy(run, starter=provenance.steps[RUN_PROVIDER_STEP])


def _read_staged_links(output_directory: Path) -> dict[str, dict[str, str]]:
    """
    Read the links staging left in an output directory.

    Parameters
    ----------
    output_directory
        The execution's output directory

    Returns
    -------
    :
        For each of :data:`CLIMATE_DATA_DIR` and :data:`REFERENCE_DATA_DIR` that exists,
        its link paths, as POSIX paths relative to the output directory,
        mapped to the paths the links point at
    """
    trees: dict[str, dict[str, str]] = {}
    for tree in (CLIMATE_DATA_DIR, REFERENCE_DATA_DIR):
        directory = output_directory / tree
        if not directory.is_dir():
            continue
        links = trees[tree] = {}
        # Links are not followed, so a link to a file, even a dangling one, is listed as a file
        for parent, _, filenames in directory.walk():
            for link in (parent / filename for filename in filenames):
                if link.is_symlink():
                    target = os.path.normpath(link.parent / link.readlink())
                    links[link.relative_to(output_directory).as_posix()] = target
    return trees


def _staged_inputs(definition: ExecutionDefinition) -> dict[str, str]:
    """
    Return where each input file of an execution was linked for ESMValTool to read it.

    The links are read from the staged directories (:func:`_read_staged_links`),
    because the paths staging chose depend on the code that ran, such as how instance ids were built.
    A directory that is gone, as in a regression replay, is recomputed from the definition
    (:func:`_staged_input_links`).

    Parameters
    ----------
    definition
        The execution

    Returns
    -------
    :
        Link paths, as POSIX paths relative to the output directory, mapped to the paths they point at
    """
    on_disk = _read_staged_links(definition.output_directory)
    links = {
        link: path
        for link, path in _staged_input_links(definition.datasets).items()
        if link.partition("/")[0] not in on_disk
    }
    for tree_links in on_disk.values():
        links.update(tree_links)
    return links


def staged_file_table(definition: ExecutionDefinition, native: ProvDocument | None) -> dict[str, str]:
    """
    Return the staged files that are input files of the execution, mapped to those input files.

    The links are found by :func:`_staged_inputs`.
    A staged file that ESMValTool's records name but that matches no link,
    as when the links are gone and staging would choose another path today,
    is the input file of the same name, if no other input file has that name.
    Links to files that are not inputs of the execution are left out.

    Parameters
    ----------
    definition
        The execution
    native
        A document read by :func:`read_esmvaltool_provenance`, or None

    Returns
    -------
    :
        Staged files, as POSIX paths relative to the output directory, mapped to input file paths
    """
    inputs = set(_staged_input_links(definition.datasets).values())
    table = {link: path for link, path in _staged_inputs(definition).items() if path in inputs}
    by_name: dict[str, list[str]] = {}
    for path in sorted(inputs):
        by_name.setdefault(Path(path).name, []).append(path)
    for path in _file_paths(native).values() if native is not None else ():
        relative = _relative_to_output(path, definition.output_directory)
        if relative is None or relative in table:
            continue
        if relative.partition("/")[0] not in (CLIMATE_DATA_DIR, REFERENCE_DATA_DIR):
            continue
        candidates = by_name.get(Path(relative).name, [])
        if len(candidates) == 1:
            table[relative] = candidates[0]
    return table


def native_tracking_ids(
    definition: ExecutionDefinition, native: ProvDocument, staged: Mapping[str, str]
) -> dict[str, str]:
    """
    Return the tracking ids ESMValTool recorded for the staged input files.

    ESMValTool records the netCDF attributes of the files it reads, ``tracking_id`` among them,
    so CMIP6 and CMIP7 input files whose dataset row has no tracking id can still be named by their handle
    when the file itself is not at hand, as in a regression replay.
    The tracking ids of other files are returned too, but do not name them
    (see [input_file_identifiers][climate_ref_core.provenance.input_file_identifiers]).
    They are read before the execution's document is built, so that no identifier changes afterwards.

    Parameters
    ----------
    definition
        The execution
    native
        A document read by :func:`read_esmvaltool_provenance`
    staged
        Staged files mapped to the input files they link to (see :func:`staged_file_table`)

    Returns
    -------
    :
        Input file paths mapped to their tracking ids
    """
    tracking_ids = {}
    paths = _file_paths(native)
    for record in native.get_records(ProvEntity):
        path = paths.get(record.identifier) if record.identifier is not None else None
        relative = _relative_to_output(path, definition.output_directory) if path is not None else None
        if relative is None or relative not in staged:
            continue
        for key, value in record.extra_attributes:
            if (
                _esmvaltool_kind(key) == "attribute"
                and key.localpart == _TRACKING_ID
                and isinstance(value, str)
            ):
                tracking_ids[staged[relative]] = value
    return tracking_ids

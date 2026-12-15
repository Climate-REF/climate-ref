"""
Import of the PROV documents and citations ESMValTool writes into an execution's provenance.

ESMValTool's records are renamed to the REF's identifiers and stripped of absolute paths,
so that the execution's outputs derive from the REF's input datasets through ESMValTool's tasks.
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
    ActivityName,
    ExecutionProvenance,
    Ns,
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
    "read_esmvaltool_citations",
    "read_esmvaltool_provenance",
    "read_esmvaltool_versions",
    "staged_file_table",
]

_ESMVALTOOL_URI = "https://www.esmvaltool.org/"
"""Base of the namespaces ESMValTool uses in its PROV documents."""

ESMVALTOOL = "esmvaltool"
"""Name of ESMValTool's software agent."""

ESMVALCORE = "esmvalcore"
"""Name of ESMValCore's software agent."""

ESMVALTOOL_CITATIONS: tuple[CitationEntry, ...] = (
    # Righi et al., 2020: ESMValTool v2.0, technical overview
    CitationEntry.from_doi("10.5194/gmd-13-1179-2020", METHOD),
    # Zenodo concept DOIs of ESMValTool and ESMValCore
    CitationEntry.for_software(ESMVALTOOL, doi="10.5281/zenodo.3401363"),
    CitationEntry.for_software(ESMVALCORE, doi="10.5281/zenodo.3387139"),
)
"""Citations of every ESMValTool execution besides those ESMValTool reports."""

_MAIN_LOGS = ("run/main_log.txt", "run/main_log_debug.txt")
"""Logs, relative to an ESMValTool session directory, that state the versions of ESMValCore and ESMValTool."""

_ESMVALTOOL_NAMESPACE = re.compile(r"^https?://(?:www\.)?esmvaltool\.org/(?P<kind>[^/#]+)/?$")

_HANDLE_URIS = frozenset({Ns.HANDLE.uri, "http://hdl.handle.net/"})
"""Namespace URIs of handles."""

# Header of the block of package versions ESMValCore logs at the start of a run
_PACKAGE_VERSIONS = "Package versions"
_PACKAGE_VERSION = re.compile(r"\b(ESMValCore|ESMValTool): (\S+)[ \t]*$", re.MULTILINE)

_SESSION_DIRECTORIES = frozenset({"preproc", "work", "plots", "run"})
"""Top-level directories of an ESMValTool session."""

PROVENANCE_GLOBS = ("work/**/*_provenance.xml", "plots/**/*_provenance.xml")
"""Globs, relative to an ESMValTool session directory, matching the PROV documents ESMValTool writes."""

CITATION_GLOBS = ("work/**/*_citation.bibtex", "plots/**/*_citation.bibtex")
"""Globs, relative to an ESMValTool session directory, matching the BibTeX files ESMValTool writes."""

CLIMATE_DATA_DIR = "climate_data"
"""Directory, relative to the output directory, that model and obs4MIPs input files are linked into."""

REFERENCE_DATA_DIR = "reference_data"
"""Directory, relative to the output directory, that ESMValTool reference files are linked into."""

ESMVALTOOL_RUN = "esmvaltool/run"
"""Name of the tool activity of ESMValTool's run of the recipe."""

# A ``prov:id`` or ``prov:ref`` attribute, split into its prefix and its local part
_QUALIFIED_NAME_ATTRIBUTE = re.compile(r'(\sprov:(?:id|ref)=")([^":]*):([^"]*)"')


def _staged_input_links(datasets: ExecutionDatasetCollection) -> dict[str, str]:
    """
    Return where each input file of an execution is linked for ESMValTool, without touching the file system.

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
    """Percent-encode the local parts of the identifiers in an ESMValTool PROV-XML document."""

    def encode(match: re.Match[str]) -> str:
        attribute, prefix, local = match.groups()
        return f'{attribute}{prefix}:{encode_local_name(html.unescape(local))}"'

    return _QUALIFIED_NAME_ATTRIBUTE.sub(encode, xml)


def _esmvaltool_kind(identifier: Any) -> str | None:
    """Return the kind of an identifier in ESMValTool's namespaces, such as ``file`` or ``task``, or None."""
    if not isinstance(identifier, QualifiedName):
        return None
    match = _ESMVALTOOL_NAMESPACE.match(identifier.namespace.uri)
    return match.group("kind") if match else None


def _local(identifier: QualifiedName) -> str:
    """Return the decoded local part of an identifier."""
    return unquote(identifier.localpart)


def _global_identifier(identifier: QualifiedName) -> QualifiedName | None:
    """Return a handle identifier as ``hdl:<handle>``, or None if the identifier is not a handle."""
    local = _local(identifier)
    if identifier.namespace.uri in _HANDLE_URIS:
        return Ns.HANDLE[encode_local_name(local)]
    if _esmvaltool_kind(identifier) == "file" and local.startswith("hdl:"):
        return Ns.HANDLE[encode_local_name(local.removeprefix("hdl:"))]
    return None


def _map_identifiers(document: ProvDocument, mapping: Callable[[Any], Any]) -> ProvDocument:
    """Return a copy of ``document`` with every identifier passed through ``mapping``."""
    mapped = ProvDocument()
    for namespace in document.namespaces:
        mapped.add_namespace(namespace)
    copy_records(document, mapped, mapping, rename_extra=False)
    return mapped


def _resolve_relative_path(path: str, session_dir: Path) -> Path:
    """Return the absolute path of a file that ESMValTool named by a relative path."""
    output = session_dir.parent.parent
    for base in (session_dir, output, output / CLIMATE_DATA_DIR, output / REFERENCE_DATA_DIR):
        if os.path.lexists(base / path):
            return base / path
    return (session_dir if PurePosixPath(path).parts[0] in _SESSION_DIRECTORIES else output) / path


def _absolute_file_identifiers(document: ProvDocument, session_dir: Path) -> ProvDocument:
    """Replace relative file paths in ESMValTool's identifiers with absolute paths."""

    def absolute(value: Any) -> Any:
        if _esmvaltool_kind(value) != "file":
            return value
        local = _local(value)
        if not local or local.startswith(("/", "hdl:")):
            return value
        return value.namespace[encode_local_name(str(_resolve_relative_path(local, session_dir)))]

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

    Parameters
    ----------
    session_dir
        The ESMValTool session directory

    Returns
    -------
    :
        The merged document, or None if the run wrote no PROV documents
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
    Read the references ESMValTool reports for the outputs of a run, without ESGF data.

    Parameters
    ----------
    session_dir
        The ESMValTool session directory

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
    Read the versions of ESMValCore and ESMValTool from the log of a run.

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
    """Return ESMValTool's identifiers of files named by an absolute path, mapped to the paths."""
    return {
        record.identifier: _local(record.identifier)
        for record in native.get_records(ProvEntity)
        if _esmvaltool_kind(record.identifier) == "file" and _local(record.identifier).startswith("/")
    }


def _types(record: ProvRecord) -> set[Any]:
    return set(record.get_attribute(PROV_TYPE))


def _name_version(identifier: QualifiedName) -> tuple[str, str] | None:
    """Split a local part ``name==version`` into its lowercase name and version."""
    name, separator, version = _local(identifier).partition("==")
    return (name.lower(), version) if separator and name and version else None


@attrs.frozen
class _NativeParts:
    """The parts of ESMValTool's records (see :func:`_native_parts`)."""

    runs: frozenset[QualifiedName]
    """Activities of ESMValTool's run of the recipe."""

    tasks: frozenset[QualifiedName]
    """Activities of ESMValTool's tasks."""

    preprocessing: frozenset[QualifiedName]
    """Tasks that only preprocessed data."""

    software: dict[QualifiedName, str]
    """Software agents, as ``name==version``, by their identifier."""

    versions: dict[str, str]
    """Versions of ESMValCore and ESMValTool, by name."""

    authors: frozenset[QualifiedName]
    """Agents of the authors of the recipe and diagnostics."""

    projects: frozenset[QualifiedName]
    """Agents of the projects that funded the recipe and diagnostics."""


def _generated_by(native: ProvDocument) -> dict[QualifiedName, set[QualifiedName]]:
    """Return the entities each activity generated."""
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
    Find the run, tasks, software, authors and projects in ESMValTool's records.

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
    Return a function that renames ESMValTool's identifiers to the REF's and drops absolute paths.

    Parameters
    ----------
    provenance
        The execution's provenance the records are imported into
    staged
        Staged files, relative to the output directory, mapped to the input files they link to
    parts
        The parts of the records, or None to identify the run by its namespace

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

    Versions are taken from the step log, the run's log or ESMValTool's records, in that order,
    and commits from the step log only.

    Parameters
    ----------
    provenance
        The execution's provenance
    parts
        The parts of ESMValTool's records
    session_dir
        The ESMValTool session directory

    Returns
    -------
    :
        :data:`ESMVALTOOL` and :data:`ESMVALCORE` mapped to their version and commit, each None if unknown
    """
    logged: dict[str, str] = {}
    commits: dict[str, str] = {}
    for step in read_step_log(provenance.output_directory):
        if step.name != ActivityName.RUN_PROVIDER:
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
    """Add a type to an agent, unless it already has it."""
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
    """Add the generation and usage implied by each of ESMValTool's derivations with an activity."""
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
    Import ESMValTool's records, with its software, and link its run to the plan and the REF step.

    Parameters
    ----------
    provenance
        The execution's provenance
    native
        A document read by :func:`read_esmvaltool_provenance`
    staged
        Staged files mapped to the input files they link to (see :func:`staged_file_table`)
    session_dir
        The ESMValTool session directory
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
        if ActivityName.RUN_PROVIDER in provenance.steps:
            provenance.document.wasStartedBy(run, starter=provenance.steps[ActivityName.RUN_PROVIDER])


def _read_staged_links(output_directory: Path) -> dict[str, dict[str, str]]:
    """
    Read the links in the staged input directories of an output directory.

    Parameters
    ----------
    output_directory
        The execution's output directory

    Returns
    -------
    :
        For each staged directory that exists, its link paths relative to the output directory,
        mapped to the paths the links point at
    """
    trees: dict[str, dict[str, str]] = {}
    for tree in (CLIMATE_DATA_DIR, REFERENCE_DATA_DIR):
        directory = output_directory / tree
        if not directory.is_dir():
            continue
        links = trees[tree] = {}
        for parent, _, filenames in directory.walk():
            for link in (parent / filename for filename in filenames):
                if link.is_symlink():
                    target = os.path.normpath(link.parent / link.readlink())
                    links[link.relative_to(output_directory).as_posix()] = target
    return trees


def _staged_inputs(definition: ExecutionDefinition) -> dict[str, str]:
    """
    Return where each input file of an execution was linked for ESMValTool.

    Links are read from disk, or computed from the definition if their directory is gone.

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

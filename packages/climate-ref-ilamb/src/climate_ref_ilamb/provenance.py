"""
Provenance and citations of ILAMB executions.

Records the REF's preparation step, the call into ilamb3, the REF transforms ilamb3 calls back into,
the provenance of cached files, and the BibTeX of the reference files.
"""

from __future__ import annotations

import importlib.metadata
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any

import attrs
import pandas as pd
import xarray as xr
from loguru import logger
from prov.constants import PROV_LABEL, PROV_TYPE
from prov.identifier import QualifiedName
from prov.model import ProvDocument

from climate_ref_core.citations import (
    METHOD,
    REFERENCE_DATA,
    CitationEntry,
    merge_citations,
    parse_citations,
)
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    CACHE,
    CACHE_REFERENCE,
    CALLBACK_SETTINGS,
    CITATION_ATTRIBUTE,
    EXECUTION_REFERENCE,
    PARAMETER,
    REF,
    SHARED_NAMESPACES,
    ExecutionProvenance,
    ProvenanceStep,
    ToolActivity,
    attribute_value,
    build_provenance,
    cache_reference,
    callback_activity,
    encode_local_name,
    input_file_identifiers,
    input_paths,
    iter_activity_records,
    json_compatible,
    log_provenance_failure,
    note_used,
    portable_identifier,
    portable_path,
    ref_label,
    software_attributes,
    software_identifier,
    utc_now,
)
from climate_ref_core.providers import data_roots

__all__ = [
    "ILAMB_ACTIVITY",
    "ILAMB_CITATIONS",
    "ILAMB_TOOLS",
    "PREPARE_STEP",
    "SETUP",
    "build_ilamb_provenance",
    "derive_outputs",
    "describe_preparation",
    "ilamb3_version",
    "input_references",
    "note_cache_used",
    "reference_citations",
    "source_files",
    "transform_activity",
    "write_cache_provenance",
]

PREPARE_STEP = "prepare-inputs"
"""Name of the REF step that prepares ilamb3's inputs and options."""

ILAMB_ACTIVITY = "ilamb3/run_single_block"
"""Name of the tool activity of one call into ilamb3's ``run_single_block``."""

ILAMB_TOOLS = ("ilamb3",)
"""Python packages the ilamb3 call runs."""

ILAMB_CITATIONS: tuple[CitationEntry, ...] = (
    # Collier et al., 2018: The International Land Model Benchmarking (ILAMB) System
    CitationEntry.from_doi("10.1029/2018MS001354", METHOD),
    # Zenodo concept DOI of ilamb3
    CitationEntry.for_software(ILAMB_TOOLS[0], doi="10.5281/zenodo.23890985"),
)
"""Citations of every ILAMB execution besides its reference data."""

SETUP = "ilamb/setup"
"""Name of the settings the preparation step generates."""

_REFERENCE_SOURCE = "Reference"
"""Name ilamb3 gives the files it writes about the reference data alone, such as ``Reference.nc``."""

_WRAPPER = "climate-ref-ilamb"
"""Name of the REF's ILAMB wrapper package."""

_CACHE_PROVENANCE_SUFFIX = ".prov.json"
"""Suffix of the PROV-JSON document written next to a cached file."""

_REFERENCES_ATTRIBUTE = "references"
"""Global netCDF attribute holding the BibTeX of an ILAMB reference file."""

_SETTINGS_PARAMETER = CALLBACK_SETTINGS
"""Parameter of a transform's activity that lists the distinct settings it ran with."""


@attrs.define
class _ExecutionInputs:
    """The inputs of an execution, as needed by the transforms running inside it."""

    identifiers: Mapping[str, QualifiedName]
    """Input file paths mapped to their identifiers."""

    file_groups: list[list[str]] = attrs.field(factory=list)
    """The files ilamb3 opens together as one dataset, one list for each reference source."""

    cached_from: dict[str, list[str]] = attrs.field(factory=dict)
    """``cache:`` references of the cached files the execution read, mapped to the files they come from."""


_execution_inputs: ContextVar[_ExecutionInputs | None] = ContextVar("_execution_inputs", default=None)
"""The inputs of the running execution, set by :func:`input_references`."""


def _wrapper_version() -> str:
    """Return the REF's ILAMB wrapper, as ``name==version``."""
    return f"{_WRAPPER}=={importlib.metadata.version(_WRAPPER)}"


def ilamb3_version() -> str:
    """Return the installed ilamb3, as ``name==version``."""
    return f"ilamb3=={importlib.metadata.version('ilamb3')}"


@contextmanager
def input_references(datasets: ExecutionDatasetCollection) -> Iterator[None]:
    """
    Make the references of an execution's input files available to the transforms running in the block.

    Parameters
    ----------
    datasets
        The input datasets of the execution
    """
    try:
        references: Mapping[str, QualifiedName] = input_file_identifiers(datasets)
    except Exception:
        log_provenance_failure("Could not list the input files for provenance")
        references = {}
    token = _execution_inputs.set(_ExecutionInputs(references))
    try:
        yield
    finally:
        _execution_inputs.reset(token)


def _portable_reference(path: str) -> str | None:
    """
    Return the portable reference of a file of a data registry or a REF cache, or None if it is neither.

    Parameters
    ----------
    path
        Absolute path of the file
    """
    return portable_path(path, data_roots())


def _source_identifier(path: str) -> QualifiedName | None:
    """
    Return the portable identifier of an input or registry file, or None if it has none.

    Parameters
    ----------
    path
        Absolute path of the file
    """
    inputs = _execution_inputs.get()
    references = inputs.identifiers if inputs is not None else {}
    if path in references:
        return references[path]
    reference = _portable_reference(path)
    return portable_identifier(reference) if reference is not None else None


@contextmanager
def transform_activity(name: str, settings: Mapping[str, Any]) -> Iterator[None]:
    """
    Record a REF transform that ilamb3 runs as a callback of the running ilamb3 call.

    Parameters
    ----------
    name
        Name the transform is registered under in ilamb3
    settings
        The transform's settings and what it did
    """
    with callback_activity(name, tools=[_wrapper_version()], settings=settings):
        yield


def note_cache_used(reference: str, sources: Iterable[str]) -> None:
    """
    Record that the running transform and ilamb3 call read a cached file.

    Parameters
    ----------
    reference
        The cached file, as ``cache:<cache>/<file>``
    sources
        Absolute paths of the files the cached file was made from
    """
    note_used(reference, caller=True)
    inputs = _execution_inputs.get()
    if inputs is not None:
        inputs.cached_from[reference] = sorted(set(sources))


def _note_file_groups(groups: Iterable[Sequence[str]]) -> None:
    """
    Record which files ilamb3 opens together as one dataset.

    Parameters
    ----------
    groups
        The files of each reference source
    """
    inputs = _execution_inputs.get()
    if inputs is not None:
        inputs.file_groups.extend(sorted(group) for group in groups if group)


def source_files(path: str) -> list[str]:
    """
    Return every file of the dataset that ``path`` was opened with by ilamb3.

    Parameters
    ----------
    path
        A file of the dataset, such as its ``encoding["source"]``

    Returns
    -------
    :
        The files of the dataset, sorted, or ``[path]`` if no recorded group holds it
    """
    inputs = _execution_inputs.get()
    for group in inputs.file_groups if inputs is not None else ():
        if path in group:
            return list(group)
    return [path]


def _cache_provenance_path(cache_file: Path) -> Path:
    """Return the path of the PROV-JSON document of a cached file."""
    return cache_file.with_name(f"{cache_file.name}{_CACHE_PROVENANCE_SUFFIX}")


def write_cache_provenance(  # noqa: PLR0913
    cache_file: Path,
    *,
    cache_name: str,
    transform: str,
    sources: Iterable[str],
    attributes: Mapping[str, str | int | float],
    started: str,
) -> None:
    """
    Write the PROV-JSON document of a cached file next to it, logging rather than raising failures.

    Parameters
    ----------
    cache_file
        The cached file
    cache_name
        Name of the cache directory (see [climate_ref_core.data.resolve_cache_dir])
    transform
        Name of the transform that computed the file
    sources
        Absolute paths of the files the cached file was computed from
    attributes
        Settings of the computation, such as the target resolution
    started
        When the computation started, as an ISO 8601 time
    """
    try:
        document = ProvDocument()
        for namespace in SHARED_NAMESPACES:
            document.add_namespace(namespace)
        reference = cache_reference(cache_name, cache_file.name)
        identifier = portable_identifier(reference)
        if identifier is None:  # pragma: no cover
            raise ValueError(f"{reference!r} is not a portable reference")

        file_attributes: list[tuple[Any, Any]] = [(PROV_TYPE, REF["CachedFile"])]
        file_attributes += [
            (PARAMETER[encode_local_name(key)], attribute_value(value))
            for key, value in sorted(attributes.items())
        ]
        source_identifiers = []
        for source in sorted(set(sources)):
            found = _source_identifier(source)
            if found is None:
                file_attributes.append((REF["source_file"], Path(source).name))
            else:
                source_identifiers.append(found)
        entity = document.entity(identifier, file_attributes)
        activity = document.activity(
            CACHE[encode_local_name(f"{cache_name}/{cache_file.name}/activity")],
            started,
            utc_now(),
            {PROV_LABEL: ref_label(transform), REF["transform"]: transform},
        )
        document.wasGeneratedBy(entity, activity)
        for software in (_wrapper_version(), ilamb3_version()):
            agent = document.agent(software_identifier(software), software_attributes(software))
            document.wasAssociatedWith(activity, agent)
        for found in source_identifiers:
            document.used(activity, found)
            document.wasDerivedFrom(entity, found, activity)

        path = _cache_provenance_path(cache_file)
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(document.serialize(format="json", indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except Exception:
        log_provenance_failure(f"Could not write the provenance of the cached file {cache_file}")


def _lookup(reference_data: pd.DataFrame, key: str) -> list[str]:
    """Find the files of a source key, or of keys matching it as a regular expression."""
    if key in reference_data.index:
        return [str(path) for path in reference_data.loc[[key], "path"]]
    try:
        matches = reference_data.index.astype(str).str.contains(key, regex=True)
    except (re.error, ValueError):
        return []
    return sorted(str(path) for path in reference_data[matches]["path"])


def _reference_file_groups(reference_data: pd.DataFrame, sources: Mapping[str, Any]) -> list[list[str]]:
    """
    Return the files of each source key.

    Parameters
    ----------
    reference_data
        The reference dataframe passed to ilamb3, with a ``key`` index or column and a ``path`` column
    sources
        Variables mapped to their source keys, as in ilamb3's ``sources`` and ``relationships`` options

    Returns
    -------
    :
        The files of each key that matches any, in the order of ``sources``
    """
    if reference_data.index.name != "key":
        reference_data = reference_data.set_index("key")
    groups = [_lookup(reference_data, key) for key in sources.values() if isinstance(key, str)]
    return [group for group in groups if group]


def _resolve_reference_files(
    reference_data: pd.DataFrame, sources: Mapping[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """
    Find the reference files of the configured sources.

    Parameters
    ----------
    reference_data
        The reference dataframe passed to ilamb3, with a ``key`` index or column and a ``path`` column
    sources
        Variables mapped to their source keys, as in ilamb3's ``sources`` and ``relationships`` options

    Returns
    -------
    :
        The paths of the files found, and the sources that matched no file, mapped to their keys
    """
    if reference_data.index.name != "key":
        reference_data = reference_data.set_index("key")
    files: list[str] = []
    unresolved: dict[str, Any] = {}
    for variable, key in sources.items():
        found = _lookup(reference_data, key) if isinstance(key, str) else []
        if found:
            files.extend(path for path in found if path not in files)
        else:
            unresolved[str(variable)] = key
    return files, unresolved


def describe_preparation(  # noqa: PLR0913
    step: ProvenanceStep,
    *,
    model_data: pd.DataFrame,
    reference_data: pd.DataFrame,
    options: Mapping[str, Any],
    configuration: Mapping[str, Any],
    region_masks: Iterable[str] = (),
) -> list[str]:
    """
    Record the settings of the ``prepare-inputs`` step, and return the files ilamb3 will read.

    Parameters
    ----------
    step
        The step
    model_data
        The model dataframe passed to ilamb3, with a ``path`` column
    reference_data
        The reference dataframe passed to ilamb3
    options
        The options passed to ilamb3's ``run_single_block``
    configuration
        ilamb3's global configuration
    region_masks
        References to the region mask files ilamb3 loaded

    Returns
    -------
    :
        The model files, the reference files and the region masks, as far as they could be found
    """
    inputs: list[str] = []
    try:
        setup: dict[str, Any] = {}
        inputs += dict.fromkeys(str(path) for path in model_data["path"])
        for kind in ("source", "relationship"):
            keys = options.get(f"{kind}s") or {}
            files, unresolved = _resolve_reference_files(reference_data, keys)
            _note_file_groups(_reference_file_groups(reference_data, keys))
            inputs += [path for path in files if path not in inputs]
            if unresolved:
                setup[f"unresolved_{kind}s"] = json_compatible(unresolved)
        inputs += [mask for mask in region_masks if mask not in inputs]
        setup["options"] = json_compatible(options)
        setup["configuration"] = json_compatible(configuration)
        step.settings[SETUP] = setup
    except Exception:
        log_provenance_failure("Could not describe the ILAMB preparation for provenance")
    return inputs


def _model_files_by_source(model_data: pd.DataFrame) -> dict[str, list[str]]:
    """
    Return the model files of each ``source_id``, or none if they cannot be grouped.

    Parameters
    ----------
    model_data
        The model dataframe passed to ilamb3, with ``source_id`` and ``path`` columns
    """
    try:
        return {
            str(source): [str(path) for path in rows["path"]]
            for source, rows in model_data.groupby("source_id", sort=True)
        }
    except Exception:
        log_provenance_failure("Could not group the model files by source for provenance")
        return {}


def _output_derivations(
    activity: ToolActivity,
    model_files: Mapping[str, Sequence[str]],
    cached_from: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, str]]:
    """
    Return the inputs each file ilamb3 wrote derives from, based on its name.

    Parameters
    ----------
    activity
        The finished ``ilamb3/run_single_block`` activity
    model_files
        The model files of each source
    cached_from
        ``cache:`` references mapped to the files the cached file was made from

    Returns
    -------
    :
        ``(generated, used)`` pairs for every generated file
    """
    used = _without_cached_sources(activity.used, cached_from or {})
    files = [path for path in used if not path.startswith(EXECUTION_REFERENCE)]
    models = {path for paths in model_files.values() for path in paths}
    reference = [path for path in files if path not in models]
    # Longest first, so that a source whose name starts with another's is matched as itself
    sources = sorted(model_files, key=len, reverse=True)

    def shows(name: str, source: str) -> bool:
        return name == source or name.startswith((f"{source}_", f"{source}."))

    derivations = []
    for generated in activity.generated:
        name = PurePosixPath(generated).name
        if shows(name, _REFERENCE_SOURCE):
            inputs = reference
        else:
            source = next((source for source in sources if shows(name, source)), None)
            inputs = [*model_files[source], *reference] if source is not None else files
        derivations += [(generated, used) for used in inputs]
    return derivations


def _without_cached_sources(used: Sequence[str], cached_from: Mapping[str, Sequence[str]]) -> list[str]:
    """Return what an activity used, without the sources of the cached files it used."""
    replaced = {path for reference in used for path in cached_from.get(reference, ())}
    return [path for path in used if path not in replaced]


def _read_references(path: str) -> str | None:
    """Return the BibTeX in a netCDF file's ``references`` attribute, or None."""
    if not path.endswith(".nc") or not Path(path).is_file():
        return None
    try:
        with xr.open_dataset(path, decode_times=False, decode_cf=False) as dataset:
            value = dataset.attrs.get(_REFERENCES_ATTRIBUTE)
    except Exception:
        logger.opt(exception=True).debug(f"Could not read the references of {path}")
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _import_cache_provenance(provenance: ExecutionProvenance, reference: str) -> bool:
    """
    Import the PROV-JSON document of a cached file, if there is one.

    Parameters
    ----------
    provenance
        The execution's provenance
    reference
        The cached file, as ``cache:<cache>/<file>``

    Returns
    -------
    :
        Whether a document was imported
    """
    cache_name, _, filename = reference.removeprefix(CACHE_REFERENCE).partition("/")
    # Only plain names, so that a reference cannot point outside the cache
    if not cache_name or not filename or {cache_name, filename} & {".", ".."} or "/" in filename:
        return False
    path = _cache_provenance_path(resolve_cache_dir(cache_name) / filename)
    if not path.is_file():
        logger.debug(f"No provenance was recorded for the cached file {reference}")
        return False
    native = ProvDocument.deserialize(source=path, format="json")
    provenance.import_native(
        native, lambda value: provenance.relative(value) if isinstance(value, str) else value
    )
    return True


def derive_outputs(activity: ToolActivity, model_data: pd.DataFrame) -> None:
    """
    Set the derivations of a finished ``ilamb3/run_single_block`` activity.

    Parameters
    ----------
    activity
        The activity, after its block ended
    model_data
        The model dataframe passed to ilamb3
    """
    try:
        inputs = _execution_inputs.get()
        used = _without_cached_sources(activity.used, inputs.cached_from if inputs is not None else {})
        activity.derivations = _output_derivations(
            attrs.evolve(activity, used=used), _model_files_by_source(model_data)
        )
        activity.used = used
    except Exception:
        log_provenance_failure("Could not tell which inputs the ILAMB outputs come from")


def _add_cached_files_and_references(
    provenance: ExecutionProvenance, steps: Sequence[ProvenanceStep]
) -> None:
    """Add the provenance of the cached files the activities used, and the BibTeX of the reference files."""
    records = list(iter_activity_records(steps))
    cached = dict.fromkeys(
        used for record in records for used in record.used if used.startswith(CACHE_REFERENCE)
    )
    for reference in cached:
        _import_cache_provenance(provenance, reference)

    models = set(input_paths(provenance.definition, (SourceDatasetType.CMIP6, SourceDatasetType.CMIP7)))
    for record in records:
        if not isinstance(record, ToolActivity):
            continue
        for used in record.used:
            if used in models:
                continue
            bibtex = _read_references(used)
            if bibtex is not None:
                provenance.document.entity(provenance.reference(used), {CITATION_ATTRIBUTE: bibtex})


def build_ilamb_provenance(definition: ExecutionDefinition) -> ExecutionProvenance | None:
    """
    Build the provenance of an ILAMB execution.

    Parameters
    ----------
    definition
        The execution definition

    Returns
    -------
    :
        The provenance, or None if it could not be built
    """
    return build_provenance(definition, extend=_add_cached_files_and_references)


def reference_citations(provenance: ExecutionProvenance | None) -> list[CitationEntry]:
    """
    Return citations of the reference files recorded in the provenance, or none on failure.

    Parameters
    ----------
    provenance
        The execution's provenance, or None if it could not be built

    Returns
    -------
    :
        The entries, without repeats
    """
    if provenance is None:
        return []
    try:
        texts = sorted(
            {
                str(value)
                for record in provenance.document.get_records()
                for key, value in record.extra_attributes
                if key == CITATION_ATTRIBUTE
            }
        )
        return merge_citations(entry for text in texts for entry in parse_citations(text, REFERENCE_DATA))
    except Exception:
        log_provenance_failure("Could not read the references of the ILAMB reference files")
        return []

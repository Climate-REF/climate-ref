"""
Provenance of ILAMB executions.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import attrs
import pandas as pd
import xarray as xr
from loguru import logger
from prov.constants import PROV_LABEL, PROV_TYPE
from prov.identifier import QualifiedName
from prov.model import ProvAgent, ProvAttribution, ProvDocument

from climate_ref_core.citations import REFERENCE_DATA, CitationEntry, merge_citations, parse_citations
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    CACHE,
    CITATION_ATTRIBUTE,
    ESGF,
    EXECUTION_REFERENCE,
    HANDLE,
    INTERMEDIATE_DATA,
    PARAMETER,
    REF,
    REGISTRY,
    SCHEMA,
    SOFTWARE,
    ExecutionProvenance,
    ProvenanceStep,
    ToolActivity,
    current_identifier,
    current_step,
    encode_local_name,
    input_file_identifiers,
    portable_identifier,
    read_step_log,
    ref_label,
    software_attributes,
    software_identifier,
    utc_now,
)

PREPARE_STEP = "prepare-inputs"
"""Name of the REF step that prepares ilamb3's inputs and options, ``ref/prepare-inputs``."""

ILAMB_ACTIVITY = "ilamb3/run_single_block"
"""Name of the tool activity of one call into ilamb3's ``run_single_block``."""

SETUP = "ilamb/setup"
"""Name of the settings the preparation generated, ``ref-execution:ilamb/setup``."""

REFERENCE_SOURCE = "Reference"
"""Name ilamb3 gives the files it writes about the reference data alone, such as ``Reference.nc``."""

WRAPPER = "climate-ref-ilamb"
"""Name of the REF's ILAMB wrapper package."""

REGISTRY_NAMES = ("ilamb-test", "ilamb", "obs4ref")
"""
Registries whose files ILAMB reads as references, named in provenance by their registry keys.

``ilamb-regions`` shares its directory with ``ilamb``, so its files are found under ``ilamb``.
"""

CACHE_PROVENANCE_SUFFIX = ".prov.json"
"""Suffix added to the name of a cached file to name the PROV-JSON document of how it was made."""

REFERENCES_ATTRIBUTE = "references"
"""Global netCDF attribute in which ILAMB reference files carry the BibTeX of their sources."""

SETTINGS_PARAMETER = "settings"
"""Parameter of a transform's activity: the distinct settings it ran with (:func:`transform_activity`)."""

TRANSFORMS_PARAMETER = "transforms"
"""
Parameter in which older step logs recorded, on the ilamb3 call,
the settings of the REF transforms that ran in it, by transform name (see :func:`upgrade_step`).
"""

_LEGACY_TRANSFORM_PREFIX = "transform."
"""Prefix of the parameters in which older step logs recorded each transform, as a JSON string."""

_CACHE_PREFIX = "cache:"


@attrs.define
class _ExecutionInputs:
    """What the transforms running inside an execution need to know about its inputs."""

    identifiers: Mapping[str, QualifiedName]
    """
    Input file paths mapped to their identifiers
    (see [input_file_identifiers][climate_ref_core.provenance.input_file_identifiers]).
    """

    file_groups: list[list[str]] = attrs.field(factory=list)
    """
    The files ilamb3 opens together as one dataset, one list for each reference source
    (see :func:`note_file_groups`).
    """

    cached_from: dict[str, list[str]] = attrs.field(factory=dict)
    """``cache:`` references of the cached files the execution read, mapped to the files they come from."""


_execution_inputs: ContextVar[_ExecutionInputs | None] = ContextVar("_execution_inputs", default=None)
"""The inputs of the running execution, set by :func:`input_references`."""

_calling_activity: ContextVar[ToolActivity | None] = ContextVar("_calling_activity", default=None)
"""The ilamb3 call that the running transform's activity was started by (see :func:`transform_activity`)."""


def wrapper_version() -> str:
    """Return the REF's ILAMB wrapper, as ``name==version``."""
    return f"{WRAPPER}=={importlib.metadata.version(WRAPPER)}"


def ilamb3_version() -> str:
    """Return the installed ilamb3, as ``name==version``."""
    return f"ilamb3=={importlib.metadata.version('ilamb3')}"


def registry_roots() -> dict[str, str]:
    """
    Return the directories of the registries ILAMB reads, mapped to their ``registry:`` references.

    Registries that are not registered, such as ``obs4ref`` without the climate-ref application,
    are left out.
    Keys and values end with ``/``.
    """
    roots = {}
    for name in REGISTRY_NAMES:
        try:
            directory = Path(dataset_registry_manager[name].abspath)  # type: ignore[attr-defined]
        except KeyError:
            continue
        roots[f"{directory}/"] = f"registry:{name}/"
    return roots


@contextmanager
def input_references(datasets: ExecutionDatasetCollection) -> Iterator[None]:
    """
    Make the references of an execution's input files known to the transforms running inside it.

    A failure to list them is logged, and :func:`source_identifier` then knows registry files only.
    While the block runs, the preparation records which files ilamb3 opens together
    (:func:`note_file_groups`), and the transforms which cached files they read (:func:`note_cache_used`).

    Parameters
    ----------
    datasets
        The input datasets of the execution
    """
    try:
        references: Mapping[str, QualifiedName] = input_file_identifiers(datasets)
    except Exception:
        logger.opt(exception=True).warning("Could not list the input files for provenance")
        references = {}
    token = _execution_inputs.set(_ExecutionInputs(references))
    try:
        yield
    finally:
        _execution_inputs.reset(token)


def portable_reference(path: str) -> str | None:
    """
    Return the ``registry:<name>/<key>`` reference of a file of an ILAMB registry, or None if it is not one.

    Parameters
    ----------
    path
        Absolute path of the file
    """
    for root, reference in sorted(registry_roots().items(), key=lambda item: len(item[0]), reverse=True):
        if path.startswith(root):
            return reference + path.removeprefix(root)
    return None


def source_identifier(path: str) -> QualifiedName | None:
    """
    Return the identifier of a file that is the same on every machine, or None if there is none.

    Input files of the running execution (see :func:`input_references`) have the identifiers
    the execution's document gives them, and files of an ILAMB registry are ``registry:<name>/<key>``
    (:func:`portable_reference`).

    Parameters
    ----------
    path
        Absolute path of the file
    """
    inputs = _execution_inputs.get()
    references = inputs.identifiers if inputs is not None else {}
    if path in references:
        return references[path]
    reference = portable_reference(path)
    return portable_identifier(reference) if reference is not None else None


def _transform_record(call: ToolActivity, name: str, settings: Mapping[str, Any]) -> ToolActivity:
    """Return the activity of a transform in an ilamb3 call, adding it on its first run, with ``settings``."""
    label = ref_label(name)
    record = next((activity for activity in call.activities if activity.name == label), None)
    if record is None:
        record = ToolActivity(name=label, tools=[wrapper_version()])
        call.activities.append(record)
    entries = record.parameters.setdefault(SETTINGS_PARAMETER, [])
    entry = json.loads(json.dumps(settings, sort_keys=True, default=str))
    if entry not in entries:
        entries.append(entry)
    return record


@contextmanager
def transform_activity(name: str, settings: Mapping[str, Any]) -> Iterator[None]:
    """
    Record a REF transform that ilamb3 runs as an activity of its own, while the block runs.

    The activity is ``ref/<name>``, a call that the running ilamb3 call made back into the REF
    (see [ToolActivity.activities][climate_ref_core.provenance.ToolActivity.activities]):
    it is associated with the REF's ILAMB wrapper and started by the ilamb3 call.
    ilamb3 runs a transform on the reference and on every model, so its runs are one activity,
    whose ``settings`` parameter (:data:`SETTINGS_PARAMETER`) lists the distinct settings it ran with,
    and which ends when its last run ends.
    While the block runs, the activity is [current_step][climate_ref_core.provenance.current_step],
    so what the transform reads, such as a cached file, is recorded on it.
    Outside an ilamb3 call nothing is recorded, and a failure is logged, so that a transform never fails.

    Parameters
    ----------
    name
        Name the transform is registered under in ilamb3
    settings
        The transform's settings and what it did
    """
    running = current_step.get()
    call = running if isinstance(running, ToolActivity) else None
    record = None
    if call is not None:
        try:
            record = _transform_record(call, name, settings)
        except Exception:
            logger.opt(exception=True).warning(f"Could not record the {name!r} transform in the provenance")
    if record is None:
        yield
        return
    tokens = current_step.set(record), _calling_activity.set(call)
    try:
        yield
    finally:
        current_step.reset(tokens[0])
        _calling_activity.reset(tokens[1])
        record.ended = utc_now()


def note_used(reference: str) -> None:
    """
    Record that the running activity used a file, such as a ``cache:`` reference.

    Outside an activity this does nothing.

    Parameters
    ----------
    reference
        The file, as a portable reference
    """
    step = current_step.get()
    if step is not None and reference not in step.used:
        step.used.append(reference)


def note_cache_used(reference: str, sources: Iterable[str]) -> None:
    """
    Record that the running activity read a cached file instead of the files it was made from.

    The activity uses the cached file (:func:`note_used`), and so does the ilamb3 call that started it,
    which gets the cached data (see :func:`transform_activity`).
    The call does not use the files the cached file was made from, which the cached file's own record uses,
    and its outputs derive from the cached file rather than from those files (:func:`derive_outputs`).

    Parameters
    ----------
    reference
        The cached file, as ``cache:<cache>/<file>``
    sources
        Absolute paths of the files the cached file was made from
    """
    note_used(reference)
    call = _calling_activity.get()
    if call is not None and reference not in call.used:
        call.used.append(reference)
    inputs = _execution_inputs.get()
    if inputs is not None:
        inputs.cached_from[reference] = sorted(set(sources))


def note_file_groups(groups: Iterable[Sequence[str]]) -> None:
    """
    Record which files ilamb3 opens together as one dataset, for :func:`source_files`.

    Outside :func:`input_references` this does nothing.

    Parameters
    ----------
    groups
        The files of each reference source, as ilamb3 finds them (see :func:`reference_file_groups`)
    """
    inputs = _execution_inputs.get()
    if inputs is not None:
        inputs.file_groups.extend(sorted(group) for group in groups if group)


def source_files(path: str) -> list[str]:
    """
    Return every file of the dataset that ``path`` was opened with.

    ilamb3 opens a reference source of several files as one dataset (``open_mfdataset``),
    whose ``encoding["source"]`` names its first file only.
    Inside an execution the files the preparation recorded (:func:`note_file_groups`) give the others.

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


def cache_provenance_path(cache_file: Path) -> Path:
    """Return the path of the PROV-JSON document that records how a cached file was made."""
    return cache_file.with_name(f"{cache_file.name}{CACHE_PROVENANCE_SUFFIX}")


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
    Write the PROV-JSON document of a cached file next to it.

    The document holds the cached file ``cache:<cache_name>/<file>``, which is
    [INTERMEDIATE_DATA][climate_ref_core.provenance.INTERMEDIATE_DATA],
    with ``attributes`` as ``ref-param:<name>``,
    the activity that computed it, ``ref-cache:<cache_name>/<file>/activity``,
    labelled ``ref/<transform>`` (see
    [ref_label][climate_ref_core.provenance.ref_label]) with the transform in ``ref:transform``,
    associated with the REF's ILAMB wrapper and ilamb3,
    and the source files it was derived from.
    The cached file is shared by the executions that read it, so its activity is named after the file,
    not after the execution that happened to compute it.
    Sources are named by :func:`source_identifier`.
    Sources without a portable reference are named by their file name only, in ``ref:source_file``,
    so that no absolute path is written.
    The document is written atomically, and a failure is logged rather than raised.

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
        Settings of the computation, such as the target resolution, stored on the cached file
    started
        When the computation started, as an ISO 8601 time
    """
    try:
        document = ProvDocument()
        for namespace in (REF, PARAMETER, SCHEMA, SOFTWARE, ESGF, REGISTRY, HANDLE, CACHE):
            document.add_namespace(namespace)
        reference = f"{_CACHE_PREFIX}{cache_name}/{cache_file.name}"
        identifier = portable_identifier(reference)
        if identifier is None:  # pragma: no cover
            raise ValueError(f"{reference!r} is not a portable reference")

        file_attributes: list[tuple[Any, Any]] = [
            (PROV_TYPE, REF["CachedFile"]),
            (PROV_TYPE, INTERMEDIATE_DATA),
        ]
        file_attributes += [
            (PARAMETER[encode_local_name(key)], value) for key, value in sorted(attributes.items())
        ]
        source_identifiers = []
        for source in sorted(set(sources)):
            found = source_identifier(source)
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
        for software in (wrapper_version(), ilamb3_version()):
            agent = document.agent(software_identifier(software), software_attributes(software))
            document.wasAssociatedWith(activity, agent)
        for found in source_identifiers:
            document.used(activity, found)
            document.wasDerivedFrom(entity, found, activity)

        path = cache_provenance_path(cache_file)
        tmp_path = path.with_name(f"{path.name}.tmp")
        tmp_path.write_text(document.serialize(format="json", indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except Exception:
        logger.opt(exception=True).warning(f"Could not write the provenance of the cached file {cache_file}")


def _lookup(reference_data: pd.DataFrame, key: str) -> list[str]:
    """
    Find the files of a source key the way ilamb3 does, without looking on disk.

    The key is either a key of the reference dataframe or a regular expression matching keys.
    """
    if key in reference_data.index:
        return [str(path) for path in reference_data.loc[[key], "path"]]
    try:
        matches = reference_data.index.astype(str).str.contains(key, regex=True)
    except (re.error, ValueError):
        # Not a valid regular expression, which pandas may raise as either
        return []
    return sorted(str(path) for path in reference_data[matches]["path"])


def reference_file_groups(reference_data: pd.DataFrame, sources: Mapping[str, Any]) -> list[list[str]]:
    """
    Return the files of each source key, as ilamb3 opens them together.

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


def resolve_reference_files(
    reference_data: pd.DataFrame, sources: Mapping[str, Any]
) -> tuple[list[str], dict[str, str]]:
    """
    Find the reference files that ilamb3 reads for the configured sources.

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
    unresolved: dict[str, str] = {}
    for variable, key in sources.items():
        found = _lookup(reference_data, key) if isinstance(key, str) else []
        if found:
            files.extend(path for path in found if path not in files)
        else:
            unresolved[str(variable)] = key if isinstance(key, str) else json.dumps(key, sort_keys=True)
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
    Record the settings the ``prepare-inputs`` step prepared, and return the files ilamb3 will read.

    The settings are ``ilamb/setup`` (:data:`SETUP`, see
    [ProvenanceStep.settings][climate_ref_core.provenance.ProvenanceStep.settings]):
    the options passed to ilamb3, transforms included, and ilamb3's global configuration
    in ``options`` and ``configuration``,
    and the sources and relationships that resolve to no file (:func:`resolve_reference_files`),
    by variable, in ``unresolved_sources`` and ``unresolved_relationships``.
    Each is JSON in the document.
    A failure is logged, so that provenance never fails the execution.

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
        The model files, the reference files the sources and relationships resolve to, and the region masks,
        or as many of them as could be found
    """
    inputs: list[str] = []
    try:
        setup: dict[str, Any] = {}
        inputs += dict.fromkeys(str(path) for path in model_data["path"])
        for kind in ("source", "relationship"):
            keys = options.get(f"{kind}s") or {}
            files, unresolved = resolve_reference_files(reference_data, keys)
            note_file_groups(reference_file_groups(reference_data, keys))
            inputs += [path for path in files if path not in inputs]
            if unresolved:
                setup[f"unresolved_{kind}s"] = unresolved
        inputs += [mask for mask in region_masks if mask not in inputs]
        setup["options"] = _as_json(options)
        setup["configuration"] = _as_json(configuration)
        step.settings[SETUP] = setup
    except Exception:
        logger.opt(exception=True).warning("Could not describe the ILAMB preparation for provenance")
    return inputs


def _as_json(value: Mapping[str, Any]) -> Any:
    """Return a mapping as JSON can hold it, with values JSON cannot hold as their ``str()``."""
    return json.loads(json.dumps(dict(value), default=str, sort_keys=True))


def upgrade_step(step: ProvenanceStep) -> None:
    """
    Convert, in place, what older step logs recorded in the forms the document now uses.

    Older logs recorded the transforms on the ilamb3 call rather than as activities of their own
    (see :func:`transform_activity`): in its ``transforms`` parameter (:data:`TRANSFORMS_PARAMETER`),
    or before that each as a ``transform.<name>`` parameter holding a JSON string;
    they become activities associated with the step's wrapper.
    They also recorded the setup's options and configuration as JSON strings,
    and each unresolved source or relationship as ``source.<variable>`` or ``relationship.<variable>``.
    Values that are not valid JSON are kept as they are.

    Parameters
    ----------
    step
        A step read from the log, with its tool activities
    """
    for record in (step, *step.activities):
        legacy = [key for key in record.parameters if key.startswith(_LEGACY_TRANSFORM_PREFIX)]
        for key in legacy:
            parsed = _parsed(record.parameters[key])
            if isinstance(parsed, list):
                transforms = record.parameters.setdefault(TRANSFORMS_PARAMETER, {})
                transforms[key.removeprefix(_LEGACY_TRANSFORM_PREFIX)] = parsed
                del record.parameters[key]
    for call in step.activities:
        transforms = call.parameters.get(TRANSFORMS_PARAMETER)
        if not isinstance(transforms, dict):
            continue
        del call.parameters[TRANSFORMS_PARAMETER]
        for name, entries in transforms.items():
            call.activities.append(
                ToolActivity(
                    name=ref_label(name),
                    started=call.started,
                    ended=call.ended,
                    tools=[step.agent],
                    parameters={SETTINGS_PARAMETER: entries},
                )
            )
    setup = step.settings.get(SETUP)
    if setup is None:
        return
    for key in ("options", "configuration"):
        parsed = _parsed(setup.get(key))
        if isinstance(parsed, dict):
            setup[key] = parsed
    for kind in ("source", "relationship"):
        for key in [key for key in setup if key.startswith(f"{kind}.")]:
            setup.setdefault(f"unresolved_{kind}s", {})[key.removeprefix(f"{kind}.")] = setup.pop(key)


def _parsed(value: Any) -> Any:
    """Parse a JSON string, or return None if ``value`` is not one."""
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except ValueError:
        return None


def model_files_by_source(model_data: pd.DataFrame) -> dict[str, list[str]]:
    """
    Return the model files of each source, by the name ilamb3 gives the source in its file names.

    The REF sets ilamb3's ``model_name_facets`` to ``source_id``, so a source is named by its ``source_id``.
    A failure is logged and gives no sources, so that outputs derive from every input.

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
        logger.opt(exception=True).warning("Could not group the model files by source for provenance")
        return {}


def output_derivations(
    activity: ToolActivity,
    model_files: Mapping[str, Sequence[str]],
    cached_from: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, str]]:
    """
    Tell which inputs each file ilamb3 wrote comes from, by its name.

    ilamb3 names its outputs after what they show:

    - ``Reference.nc`` and ``Reference_<region>_<plot>.png`` show the reference data alone,
      so they derive from the reference files, cached files and region masks the activity used;
    - ``<source>.nc``, ``<source>.csv`` and ``<source>_<region>_<plot>.png`` compare one model source
      with the reference, so they derive from that source's model files and the reference side;
    - other files, such as the Taylor diagrams (``None_<region>_taylor.png``), ``index.html`` and logs,
      derive from every file the activity used.

    Settings the activity used (``execution:``) are not files, and nothing derives from them.
    A cached file the activity used stands in for the files it was made from,
    so outputs derive from the cached file, and through its own provenance from those files.

    Parameters
    ----------
    activity
        The finished ``ilamb3/run_single_block`` activity, with what it used and generated
    model_files
        The model files of each source (see :func:`model_files_by_source`)
    cached_from
        ``cache:`` references mapped to the files the cached file was made from (see :func:`note_cache_used`)

    Returns
    -------
    :
        ``(generated, used)`` pairs for every generated file
    """
    cached_from = cached_from or {}
    replaced = {path for reference in activity.used for path in cached_from.get(reference, ())}
    files = [
        path for path in activity.used if not path.startswith(EXECUTION_REFERENCE) and path not in replaced
    ]
    models = {path for paths in model_files.values() for path in paths}
    reference = [path for path in files if path not in models]
    # Longest first, so that a source whose name starts with another's is matched as itself
    sources = sorted(model_files, key=len, reverse=True)

    def shows(name: str, source: str) -> bool:
        return name == source or name.startswith((f"{source}_", f"{source}."))

    derivations = []
    for generated in activity.generated:
        name = PurePosixPath(generated).name
        if shows(name, REFERENCE_SOURCE):
            inputs = reference
        else:
            source = next((source for source in sources if shows(name, source)), None)
            inputs = [*model_files[source], *reference] if source is not None else files
        derivations += [(generated, used) for used in inputs]
    return derivations


def _read_references(path: str) -> str | None:
    """Return the BibTeX in a netCDF file's ``references`` attribute, or None."""
    if not path.endswith(".nc") or not Path(path).is_file():
        return None
    try:
        with xr.open_dataset(path, decode_times=False, decode_cf=False) as dataset:
            value = dataset.attrs.get(REFERENCES_ATTRIBUTE)
    except Exception:
        logger.opt(exception=True).debug(f"Could not read the references of {path}")
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _prefix_activity_labels(content: str) -> str:
    """
    Label the activities of a cache's PROV-JSON document ``ref/<name>``, as new documents are.

    Documents written before the REF's activities were labelled so
    are read as they are and relabelled on import, without rewriting the file.
    """
    data = json.loads(content)

    def prefix(label: Any) -> Any:
        if isinstance(label, str):
            return ref_label(label)
        if isinstance(label, list):
            return [prefix(item) for item in label]
        if isinstance(label, dict) and isinstance(label.get("$"), str):
            return {**label, "$": ref_label(label["$"])}
        return label

    for activity in (data.get("activity") or {}).values():
        if isinstance(activity, dict) and "prov:label" in activity:
            activity["prov:label"] = prefix(activity["prov:label"])
    return json.dumps(data)


_LEGACY_CACHE_PARAMETERS = frozenset({"variable_id", "resolution", "cache_version"})
"""Settings of a cached file that older documents recorded in :data:`~climate_ref_core.provenance.REF`."""


def _upgrade_cache_document(native: ProvDocument) -> ProvDocument:
    """
    Return a cache's document with what older documents recorded in the forms new ones use.

    Older documents named things in earlier namespaces, such as the cached file as ``ref:cache/…``
    (see [current_identifier][climate_ref_core.provenance.current_identifier]),
    recorded the settings of the cached file as ``ref:<name>`` rather than ``ref-param:<name>``,
    and the wrapper that wrote it in ``ref:wrapper`` or as an attribution,
    which only repeat that the activity that made it was associated with the wrapper,
    and gave software agents no name and version attributes.
    """
    current = current_identifier
    upgraded = ProvDocument()
    for namespace in (REF, PARAMETER, SCHEMA, SOFTWARE, CACHE):
        upgraded.add_namespace(namespace)
    for record in native.get_records():
        if isinstance(record, ProvAttribution):
            continue
        identifier = current(record.identifier) if record.identifier else None
        attributes = []
        for legacy_key, legacy_value in record.extra_attributes:
            key, value = current(legacy_key), current(legacy_value)
            if key == REF["wrapper"]:
                continue
            if key.namespace == REF and key.localpart in _LEGACY_CACHE_PARAMETERS:
                attributes.append((PARAMETER[key.localpart], value))
            else:
                attributes.append((key, value))
        if isinstance(record, ProvAgent) and record.identifier.namespace == SOFTWARE:
            if not record.get_attribute(SCHEMA["name"]):
                attributes += software_attributes(unquote(record.identifier.localpart))
        upgraded.new_record(
            record.get_type(),
            identifier,
            [(key, current(value)) for key, value in record.formal_attributes if value is not None],
            attributes,
        )
    return upgraded


def import_cache_provenance(provenance: ExecutionProvenance, reference: str) -> bool:
    """
    Import the PROV-JSON document of a cached file, if it was written.

    Activities of documents written before the REF's activities were labelled ``ref/<name>``
    get the prefix on import, and older documents get the attributes new ones have
    (:func:`_upgrade_cache_document`).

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
    cache_name, _, filename = reference.removeprefix(_CACHE_PREFIX).partition("/")
    # Only plain names, so that a reference cannot point outside the cache
    if not cache_name or not filename or {cache_name, filename} & {".", ".."} or "/" in filename:
        return False
    path = cache_provenance_path(resolve_cache_dir(cache_name) / filename)
    if not path.is_file():
        logger.debug(f"No provenance was recorded for the cached file {reference}")
        return False
    content = _prefix_activity_labels(path.read_text(encoding="utf-8"))
    native = _upgrade_cache_document(ProvDocument.deserialize(content=content, format="json"))
    provenance.import_native(
        native, lambda value: provenance.relative(value) if isinstance(value, str) else value
    )
    # Documents written before cached files were typed by their role
    provenance.add_types(reference, INTERMEDIATE_DATA)
    return True


def _model_files(datasets: ExecutionDatasetCollection) -> set[str]:
    """Return the paths of the model input files."""
    return {
        str(path)
        for source_type, collection in datasets.items()
        if source_type in (SourceDatasetType.CMIP6, SourceDatasetType.CMIP7)
        for path in collection.datasets.get("path", ())
    }


def derive_outputs(activity: ToolActivity, model_data: pd.DataFrame) -> None:
    """
    Set the derivations of a finished ``ilamb3/run_single_block`` activity (:func:`output_derivations`).

    Inside :func:`input_references`, the cached files the activity read stand in for the files they were made
    from (:func:`note_cache_used`): the activity no longer uses those files, and nothing derives from them.

    A failure is logged, and the outputs then derive from every file the activity used.

    Parameters
    ----------
    activity
        The activity, after its block ended
    model_data
        The model dataframe passed to ilamb3
    """
    try:
        inputs = _execution_inputs.get()
        cached_from = inputs.cached_from if inputs is not None else {}
        activity.derivations = output_derivations(activity, model_files_by_source(model_data), cached_from)
        replaced = {path for reference in activity.used for path in cached_from.get(reference, ())}
        activity.used = [path for path in activity.used if path not in replaced]
    except Exception:
        logger.opt(exception=True).warning("Could not tell which inputs the ILAMB outputs come from")


def build_ilamb_provenance(definition: ExecutionDefinition) -> ExecutionProvenance | None:
    """
    Build the provenance of an ILAMB execution.

    The document holds the steps in the step log with their tool activities,
    in the forms new logs record them (:func:`upgrade_step`),
    the records of every cached file an activity used (:func:`import_cache_provenance`),
    and the BibTeX of every reference file the ilamb3 activities used,
    from the file's ``references`` attribute, as the attribute ``dcterms:bibliographicCitation`` of the file.
    Reference files that are no longer on disk are left without it.

    Parameters
    ----------
    definition
        The execution definition

    Returns
    -------
    :
        The provenance, or None if it could not be built,
        so that the default document is written and the execution does not fail
    """
    try:
        provenance = ExecutionProvenance(definition)
        steps = read_step_log(definition.output_directory)
        for step in steps:
            upgrade_step(step)
            provenance.add_step(step)
        records = [record for step in steps for record in (step, *step.activities)]

        cached = dict.fromkeys(
            used for record in records for used in record.used if used.startswith(_CACHE_PREFIX)
        )
        for reference in cached:
            import_cache_provenance(provenance, reference)

        models = _model_files(definition.datasets)
        for record in records:
            if not isinstance(record, ToolActivity):
                continue
            for used in record.used:
                if used in models:
                    continue
                bibtex = _read_references(used)
                if bibtex is not None:
                    provenance.document.entity(provenance.reference(used), {CITATION_ATTRIBUTE: bibtex})
    except Exception:
        logger.exception(
            f"Could not build the ILAMB provenance in {definition.output_directory}, "
            "writing the default document instead"
        )
        return None
    return provenance


def reference_citations(provenance: ExecutionProvenance | None) -> list[CitationEntry]:
    """
    Return the BibTeX of the reference files an ILAMB execution used, to cite them as reference data.

    These files are read from ILAMB's registries rather than ingested as datasets,
    so the REF cannot cite them from its database.
    :func:`build_ilamb_provenance` records their BibTeX on the file entities
    as ``dcterms:bibliographicCitation``.
    A failure is logged, and the execution is cited without them.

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
        logger.exception("Could not read the references of the ILAMB reference files")
        return []

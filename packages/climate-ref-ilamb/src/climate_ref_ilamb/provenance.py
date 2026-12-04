"""
Provenance of ILAMB executions.

ilamb3 reports no lineage of its own, so an execution's document shows what the REF sees from outside:

- one REF step, ``ref/prepare-inputs`` (:data:`PREPARE_STEP`), that resolves the model and reference files,
  builds the data frames and ilamb3's options and loads the region masks.
  It writes nothing to disk, so it generated the settings it prepared,
  ``ref-execution:ilamb/setup`` (:data:`SETUP`), with ilamb3's options and configuration as attributes;
- one tool activity per call into ilamb3, ``ref-activity:ilamb3/run_single_block`` (:data:`ILAMB_ACTIVITY`),
  associated with ``ilamb3==<version>``, informed by the preparation,
  that used the setup, the input files, the region masks and the REF's Python environment,
  and generated every file in the output directory.
  ilamb3's file names tell which inputs an output comes from (:func:`output_derivations`).

The REF's own transforms run inside ilamb3,
on the synchronous dask scheduler in the thread that runs the call,
so they report into the running tool activity ([climate_ref_core.provenance.current_step]):
each is a ``ref:transform.<name>`` attribute of the activity, and the activity is associated with the REF's
ILAMB wrapper in the role ``ref:Callback``, so the document shows that ilamb3 ran REF code.
They are not recorded on the preparation, which ran before ilamb3 read any data.
A transform that caches what it computes writes the provenance of the cached file next to it
(:func:`write_cache_provenance`), and the activity names the cached file as ``cache:<cache>/<file>``.
When the result is built, those records are imported (:func:`build_ilamb_provenance`),
so an activity that read the cache still shows how the cached file was made,
by the activity ``ref:cache/<cache>/<file>/activity``, which outlives the execution.
Cached files are [INTERMEDIATE_DATA][climate_ref_core.provenance.INTERMEDIATE_DATA].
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

import pandas as pd
import xarray as xr
from loguru import logger
from prov.constants import PROV, PROV_LABEL, PROV_TYPE
from prov.identifier import QualifiedName
from prov.model import ProvDocument

from climate_ref_core.citations import REFERENCE_DATA, CitationEntry, merge_citations, parse_citations
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    ESGF,
    EXECUTION_REFERENCE,
    HANDLE,
    INTERMEDIATE_DATA,
    REF,
    REGISTRY,
    SOFTWARE,
    ExecutionProvenance,
    ProvenanceStep,
    ToolActivity,
    current_step,
    encode_local_name,
    input_file_identifiers,
    portable_identifier,
    read_step_log,
    ref_label,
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

_CACHE_PREFIX = "cache:"

_input_references: ContextVar[Mapping[str, QualifiedName] | None] = ContextVar(
    "_input_references", default=None
)
"""
Input file paths of the running execution mapped to their identifiers
(see [input_file_identifiers][climate_ref_core.provenance.input_file_identifiers]).
"""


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

    Parameters
    ----------
    datasets
        The input datasets of the execution
    """
    try:
        references: Mapping[str, QualifiedName] | None = input_file_identifiers(datasets)
    except Exception:
        logger.opt(exception=True).warning("Could not list the input files for provenance")
        references = None
    token = _input_references.set(references)
    try:
        yield
    finally:
        _input_references.reset(token)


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
    references = _input_references.get() or {}
    if path in references:
        return references[path]
    reference = portable_reference(path)
    return portable_identifier(reference) if reference is not None else None


def note_transform(name: str, settings: Mapping[str, Any]) -> None:
    """
    Record that a REF transform ran in the running activity, under the parameter ``transform.<name>``.

    The parameter holds the distinct settings the transform ran with, as a JSON list,
    since ilamb3 runs a transform on the reference and on every model.
    When the running activity is a tool activity, the REF's ILAMB wrapper is added to its
    [callbacks][climate_ref_core.provenance.ToolActivity.callbacks], as the code ilamb3 called.
    Outside an activity this does nothing, and a failure is logged, so that a transform never fails.

    Parameters
    ----------
    name
        Name the transform is registered under in ilamb3
    settings
        The transform's settings and what it did
    """
    step = current_step.get()
    if step is None:
        return
    try:
        key = f"transform.{name}"
        entries = json.loads(step.parameters.get(key, "[]"))
        entry = json.loads(json.dumps(settings, sort_keys=True, default=str))
        if entry not in entries:
            entries.append(entry)
        step.parameters[key] = json.dumps(entries, sort_keys=True)
        if isinstance(step, ToolActivity) and wrapper_version() not in step.callbacks:
            step.callbacks.append(wrapper_version())
    except Exception:
        logger.opt(exception=True).warning(f"Could not record the {name!r} transform in the provenance")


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
    with ``attributes`` and the REF's ILAMB wrapper that wrote it in ``ref:wrapper``,
    the activity that computed it, ``ref:cache/<cache_name>/<file>/activity``,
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
        for namespace in (REF, SOFTWARE, ESGF, REGISTRY, HANDLE):
            document.add_namespace(namespace)
        reference = f"{_CACHE_PREFIX}{cache_name}/{cache_file.name}"
        identifier = portable_identifier(reference)
        if identifier is None:  # pragma: no cover
            raise ValueError(f"{reference!r} is not a portable reference")

        file_attributes: list[tuple[Any, Any]] = [
            (PROV_TYPE, REF["CachedFile"]),
            (PROV_TYPE, INTERMEDIATE_DATA),
        ]
        file_attributes += [(REF[key], value) for key, value in sorted(attributes.items())]
        file_attributes.append((REF["wrapper"], wrapper_version()))
        source_identifiers = []
        for source in sorted(set(sources)):
            found = source_identifier(source)
            if found is None:
                file_attributes.append((REF["source_file"], Path(source).name))
            else:
                source_identifiers.append(found)
        entity = document.entity(identifier, file_attributes)
        activity = document.activity(
            REF[encode_local_name(f"cache/{cache_name}/{cache_file.name}/activity")],
            started,
            utc_now(),
            {PROV_LABEL: ref_label(transform), REF["transform"]: transform},
        )
        document.wasGeneratedBy(entity, activity)
        for software in (wrapper_version(), ilamb3_version()):
            agent = document.agent(software_identifier(software), {PROV_TYPE: PROV["SoftwareAgent"]})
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
    as JSON in ``options`` and ``configuration``,
    and each source that resolves to no file (:func:`resolve_reference_files`) as ``source.<variable>``,
    and each such relationship as ``relationship.<variable>``.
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
        setup: dict[str, str] = {}
        inputs += dict.fromkeys(str(path) for path in model_data["path"])
        for kind in ("source", "relationship"):
            files, unresolved = resolve_reference_files(reference_data, options.get(f"{kind}s") or {})
            inputs += [path for path in files if path not in inputs]
            for variable, key in unresolved.items():
                setup[f"{kind}.{variable}"] = key
        inputs += [mask for mask in region_masks if mask not in inputs]
        setup["options"] = json.dumps(dict(options), default=str, sort_keys=True)
        setup["configuration"] = json.dumps(dict(configuration), default=str, sort_keys=True)
        step.settings[SETUP] = setup
    except Exception:
        logger.opt(exception=True).warning("Could not describe the ILAMB preparation for provenance")
    return inputs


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
    activity: ToolActivity, model_files: Mapping[str, Sequence[str]]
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

    Parameters
    ----------
    activity
        The finished ``ilamb3/run_single_block`` activity, with what it used and generated
    model_files
        The model files of each source (see :func:`model_files_by_source`)

    Returns
    -------
    :
        ``(generated, used)`` pairs for every generated file
    """
    files = [path for path in activity.used if not path.startswith(EXECUTION_REFERENCE)]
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


def import_cache_provenance(provenance: ExecutionProvenance, reference: str) -> bool:
    """
    Import the PROV-JSON document of a cached file, if it was written.

    Activities of documents written before the REF's activities were labelled ``ref/<name>``
    get the prefix on import.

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
    native = ProvDocument.deserialize(content=content, format="json")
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

    A failure is logged, and the outputs then derive from every file the activity used.

    Parameters
    ----------
    activity
        The activity, after its block ended
    model_data
        The model dataframe passed to ilamb3
    """
    try:
        activity.derivations = output_derivations(activity, model_files_by_source(model_data))
    except Exception:
        logger.opt(exception=True).warning("Could not tell which inputs the ILAMB outputs come from")


def build_ilamb_provenance(definition: ExecutionDefinition) -> ExecutionProvenance | None:
    """
    Build the provenance of an ILAMB execution.

    The document holds the steps in the step log with their tool activities,
    the records of every cached file an activity used (:func:`import_cache_provenance`),
    and the BibTeX of every reference file the ilamb3 activities used,
    from the file's ``references`` attribute, as the attribute ``ref:references`` of the file.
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
                    provenance.document.entity(
                        provenance.reference(used), {REF[REFERENCES_ATTRIBUTE]: bibtex}
                    )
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
    :func:`build_ilamb_provenance` records their BibTeX on the file entities as ``ref:references``.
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
                if key == REF[REFERENCES_ATTRIBUTE]
            }
        )
        return merge_citations(entry for text in texts for entry in parse_citations(text, REFERENCE_DATA))
    except Exception:
        logger.exception("Could not read the references of the ILAMB reference files")
        return []

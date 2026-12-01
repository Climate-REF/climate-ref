"""
Provenance of ILAMB executions.

ilamb3 reports no lineage of its own, so an execution's document shows what the REF sees from outside:
one ``ilamb-analysis`` step that used the model files and the reference files of the configured sources,
ran ``ilamb3==<version>`` with the recorded options and generated every file in the output directory.

The REF's own transforms run inside ilamb3,
on the synchronous dask scheduler in the thread that runs the step,
so they report into the running step ([climate_ref_core.provenance.current_step]).
A transform that caches what it computes writes the provenance of the cached file next to it
(:func:`write_cache_provenance`), and the step names the cached file as ``cache:<cache>/<file>``.
When the result is built, those records are imported (:func:`build_ilamb_provenance`),
so a step that read the cache still shows how the cached file was made.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import pandas as pd
import xarray as xr
from loguru import logger
from prov.constants import PROV, PROV_TYPE
from prov.model import ProvDocument

from climate_ref_core.citations import REFERENCE_DATA, CitationEntry, merge_citations, parse_citations
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    DATASET,
    REF,
    SOFTWARE,
    STEP_LOG,
    ExecutionProvenance,
    ProvenanceStep,
    current_step,
    portable_identifier,
    software_identifier,
    utc_now,
)

ANALYSIS_STEP = "ilamb-analysis"
"""Name of the provenance step that runs ilamb3's analysis."""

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
_DATASET_PREFIX = "ref-dataset:"

_input_references: ContextVar[Mapping[str, str] | None] = ContextVar("_input_references", default=None)
"""Input file paths of the running execution mapped to their ``ref-dataset:<slug>/<file>`` references."""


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


def _dataset_references(datasets: ExecutionDatasetCollection) -> dict[str, str]:
    """Map every input file path to its ``ref-dataset:<slug>/<file>`` reference."""
    references = {}
    for collection in datasets.values():
        for slug, rows in collection.datasets.groupby(collection.slug_column):
            for path in rows.get("path", ()):
                references[str(path)] = f"{_DATASET_PREFIX}{slug}/{Path(path).name}"
    return references


@contextmanager
def input_references(datasets: ExecutionDatasetCollection) -> Iterator[None]:
    """
    Make the references of an execution's input files known to the transforms running inside it.

    A failure to list them is logged, and :func:`portable_reference` then knows registry files only.

    Parameters
    ----------
    datasets
        The input datasets of the execution
    """
    try:
        references: Mapping[str, str] | None = _dataset_references(datasets)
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
    Return a reference to a file that is the same on every machine, or None if there is none.

    Input files of the running execution (see :func:`input_references`) become
    ``ref-dataset:<slug>/<file>``, and files of an ILAMB registry ``registry:<name>/<key>``.

    Parameters
    ----------
    path
        Absolute path of the file
    """
    references = _input_references.get() or {}
    if path in references:
        return references[path]
    for root, reference in sorted(registry_roots().items(), key=lambda item: len(item[0]), reverse=True):
        if path.startswith(root):
            return reference + path.removeprefix(root)
    return None


def note_transform(name: str, settings: Mapping[str, Any]) -> None:
    """
    Record that a transform ran in the running step, under the parameter ``transform.<name>``.

    The parameter holds the distinct settings the transform ran with, as a JSON list,
    since ilamb3 runs a transform on the reference and on every model.
    Outside a step this does nothing, and a failure is logged, so that a transform never fails.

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
    except Exception:
        logger.opt(exception=True).warning(f"Could not record the {name!r} transform in the provenance")


def note_used(reference: str) -> None:
    """
    Record that the running step used a file, such as a ``cache:`` reference.

    Outside a step this does nothing.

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

    The document holds the cached file ``cache:<cache_name>/<file>``,
    with ``attributes`` and the REF's ILAMB wrapper that wrote it in ``ref:wrapper``,
    the activity that computed it, associated with the REF's ILAMB wrapper and ilamb3,
    and the source files it was derived from.
    Sources are named by :func:`portable_reference`.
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
        for namespace in (REF, SOFTWARE, DATASET):
            document.add_namespace(namespace)
        reference = f"{_CACHE_PREFIX}{cache_name}/{cache_file.name}"
        identifier = portable_identifier(reference)
        activity_identifier = portable_identifier(f"{reference}/{transform}")
        if identifier is None or activity_identifier is None:  # pragma: no cover
            raise ValueError(f"{reference!r} is not a portable reference")

        file_attributes: list[tuple[Any, Any]] = [(PROV_TYPE, REF["CachedFile"])]
        file_attributes += [(REF[key], value) for key, value in sorted(attributes.items())]
        file_attributes.append((REF["wrapper"], wrapper_version()))
        source_identifiers = []
        for source in sorted(set(sources)):
            portable = portable_reference(source)
            source_identifier = portable_identifier(portable) if portable else None
            if source_identifier is None:
                file_attributes.append((REF["source_file"], Path(source).name))
            else:
                source_identifiers.append(source_identifier)
        entity = document.entity(identifier, file_attributes)
        activity = document.activity(
            activity_identifier,
            started,
            utc_now(),
            {REF["transform"]: transform},
        )
        document.wasGeneratedBy(entity, activity)
        for software in (wrapper_version(), ilamb3_version()):
            agent = document.agent(software_identifier(software), {PROV_TYPE: PROV["SoftwareAgent"]})
            document.wasAssociatedWith(activity, agent)
        for source_identifier in source_identifiers:
            document.used(activity, source_identifier)
            document.wasDerivedFrom(entity, source_identifier, activity)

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


def describe_analysis(  # noqa: PLR0913
    step: ProvenanceStep,
    *,
    model_data: pd.DataFrame,
    reference_data: pd.DataFrame,
    options: Mapping[str, Any],
    configuration: Mapping[str, Any],
    region_masks: Iterable[str] = (),
) -> None:
    """
    Fill in what the ``ilamb-analysis`` step uses and how it is configured.

    The step used the model files, the reference files the sources and relationships resolve to
    (:func:`resolve_reference_files`) and the region masks.
    A source that resolves to no file is recorded as the parameter ``source.<variable>``,
    and a relationship as ``relationship.<variable>``.
    The options passed to ilamb3, transforms included, and ilamb3's global configuration
    are recorded as JSON in the parameters ``options`` and ``configuration``.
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
    """
    try:
        step.tools = [ilamb3_version()]
        step.used = list(dict.fromkeys(str(path) for path in model_data["path"]))
        for kind in ("source", "relationship"):
            files, unresolved = resolve_reference_files(reference_data, options.get(f"{kind}s") or {})
            step.used += [path for path in files if path not in step.used]
            for variable, key in unresolved.items():
                step.parameters[f"{kind}.{variable}"] = key
        step.used += [mask for mask in region_masks if mask not in step.used]
        step.parameters["options"] = json.dumps(dict(options), default=str, sort_keys=True)
        step.parameters["configuration"] = json.dumps(dict(configuration), default=str, sort_keys=True)
    except Exception:
        logger.opt(exception=True).warning("Could not describe the ILAMB analysis for provenance")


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


def import_cache_provenance(provenance: ExecutionProvenance, reference: str) -> bool:
    """
    Import the PROV-JSON document of a cached file, if it was written.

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
    native = ProvDocument.deserialize(content=path.read_text(encoding="utf-8"), format="json")
    provenance.import_native(
        native, lambda value: provenance.relative(value) if isinstance(value, str) else value
    )
    return True


def _model_files(datasets: ExecutionDatasetCollection) -> set[str]:
    """Return the paths of the model input files."""
    return {
        str(path)
        for source_type, collection in datasets.items()
        if source_type in (SourceDatasetType.CMIP6, SourceDatasetType.CMIP7)
        for path in collection.datasets.get("path", ())
    }


def build_ilamb_provenance(definition: ExecutionDefinition) -> ExecutionProvenance | None:
    """
    Build the provenance of an ILAMB execution.

    The document holds the steps in the step log,
    the records of every cached file a step used (:func:`import_cache_provenance`),
    and the BibTeX of every reference file the analysis used,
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
        log = definition.output_directory / STEP_LOG
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        steps = [ProvenanceStep.from_record(json.loads(line)) for line in lines if line.strip()]
        for step in steps:
            provenance.add_step(step)

        cached = dict.fromkeys(used for step in steps for used in step.used if used.startswith(_CACHE_PREFIX))
        for reference in cached:
            import_cache_provenance(provenance, reference)

        models = _model_files(definition.datasets)
        for step in steps:
            if step.name != ANALYSIS_STEP:
                continue
            for used in step.used:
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

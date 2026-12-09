"""
Identifiers and attribute values of the REF's PROV documents.

The identifiers of software agents, diagnostics, runs and input datasets and their files,
the portable references that name files outside the output directory the same way in every execution,
and the values of the attributes the REF writes, such as JSON.

Import these from [climate_ref_core.provenance], where they are documented.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import attrs
from loguru import logger
from prov.constants import PROV, PROV_TYPE
from prov.identifier import Namespace, QualifiedName
from prov.model import Literal

from climate_ref_core.provenance.vocabulary import (
    _ACTIVITY_PREFIX,
    _ENTITY_PREFIX,
    _ESGF_SOURCE_TYPES,
    _EXECUTION_URI,
    _HANDLE_SOURCE_TYPES,
    _NAMESPACE_REFERENCES,
    _REF_LABEL_PREFIX,
    CACHE_REFERENCE,
    DIAGNOSTIC,
    EXECUTION_PREFIX,
    HANDLE,
    RDF_JSON,
    SCHEMA,
    SOFTWARE,
    VERSION_PLACEHOLDER,
)

if TYPE_CHECKING:
    from climate_ref_core.providers import DiagnosticProvider

__all__ = [
    "ExecutionNamespaces",
    "attribute_value",
    "cache_reference",
    "encode_local_name",
    "execution_namespaces",
    "input_file_identifiers",
    "json_value",
    "package_reference",
    "portable_identifier",
    "portable_path",
    "provider_agent",
    "ref_agent",
    "ref_label",
    "registry_reference",
    "run_of_namespace",
    "software_attributes",
    "software_identifier",
    "software_name",
]


def encode_local_name(text: str) -> str:
    """
    Percent-encode a local name.

    CMIP6 activity ids and ESMValTool author ids contain spaces,
    which are not valid in a qualified name or an IRI.
    """
    return quote(text, safe="/.=+-_~")


def _ref_distribution() -> tuple[str, str]:
    """
    Return the distribution of the REF that is installed, and its version.

    It is climate-ref, or climate-ref-core on a worker without climate-ref.
    """
    try:
        return "climate-ref", importlib.metadata.version("climate-ref")
    except importlib.metadata.PackageNotFoundError:
        return "climate-ref-core", importlib.metadata.version("climate-ref-core")


def _ref_version() -> str:
    """Return the installed version of climate-ref, or of climate-ref-core on a worker without it."""
    return _ref_distribution()[1]


def ref_agent(version: str | None = None) -> str:
    """
    Return the REF's software agent, ``climate-ref==<version>``.

    Parameters
    ----------
    version
        The version that ran, such as a step's :attr:`ProvenanceStep.ref_version`,
        or None for the installed one
    """
    return f"climate-ref=={_ref_version() if version is None else version}"


def provider_agent(provider: DiagnosticProvider) -> str:
    """Return the REF wrapper package of a provider, as ``name==version``."""
    return f"climate-ref-{provider.slug}=={provider.version}"


def software_name(name_version: str) -> str:
    """
    Return the name of software given as ``name==version``, or as its name alone.

    It is the key of the software's commit in :attr:`ActivityRecord.commits`.
    """
    return name_version.partition("==")[0]


def software_identifier(name_version: str) -> QualifiedName:
    """
    Return the identifier of a software agent.

    Parameters
    ----------
    name_version
        The software, as ``name==version``
    """
    return SOFTWARE[encode_local_name(name_version)]


def software_attributes(name_version: str) -> list[tuple[QualifiedName, Any]]:
    """
    Return the attributes of a software agent: its type, name and version.

    The name and version are stated as ``schema:name`` and ``schema:softwareVersion``,
    so that readers do not have to parse them out of the identifier.
    A version that is unknown or redacted (:data:`VERSION_PLACEHOLDER`) is left out.

    Parameters
    ----------
    name_version
        The software, as ``name==version``, or its name alone if its version is unknown
    """
    name, _, version = name_version.partition("==")
    attributes: list[tuple[QualifiedName, Any]] = [(PROV_TYPE, PROV["SoftwareAgent"]), (SCHEMA["name"], name)]
    if version and version != VERSION_PLACEHOLDER:
        attributes.append((SCHEMA["softwareVersion"], version))
    return attributes


def json_value(value: Any, *, default: Callable[[Any], Any] = str) -> Literal:
    """
    Return a value as a JSON attribute value, typed ``rdf:JSON`` (:data:`RDF_JSON`).

    Keys are sorted, so the same value always gives the same text.
    Every JSON attribute value of the REF is written this way, so they are all formatted alike.

    Parameters
    ----------
    value
        The value, such as a mapping or a list
    default
        Converts values JSON cannot hold, as in :func:`json.dumps`;
        by default they are written as their ``str()``
    """
    return Literal(json.dumps(value, sort_keys=True, default=default), RDF_JSON)


def attribute_value(value: Any) -> Any:
    """
    Return a logged value as an attribute value.

    A string is kept as it is, and anything else is JSON (:func:`json_value`).

    Parameters
    ----------
    value
        A string, or a value read from JSON, such as a mapping or a list
    """
    return value if isinstance(value, str) else json_value(value)


def _diagnostic_identifier(provider: str, diagnostic: str, version: int | str) -> QualifiedName:
    """
    Return the identifier of a diagnostic version, the plan its executions follow.

    Parameters
    ----------
    provider
        Slug of the provider
    diagnostic
        Slug of the diagnostic
    version
        Version of the diagnostic

    Returns
    -------
    :
        ``ref-diagnostic:<provider>/<diagnostic>@<version>`` (see :data:`DIAGNOSTIC`)
    """
    return DIAGNOSTIC[f"{encode_local_name(provider)}/{encode_local_name(diagnostic)}@{version}"]


def _derived_run_uuid(output_fragment: str) -> uuid.UUID:
    """
    Return the UUID of a run that logged none, derived from its output fragment.

    Step logs without a run record, such as those redacted for regression baselines
    or written by calling ``execute`` without [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run],
    get ``uuid5(NAMESPACE_URL, "https://climate-ref.org/id/execution/<output fragment>")``,
    so that building the same execution again gives the same identifiers.
    Output fragments are unique only within a deployment,
    so two deployments may derive the same UUID for different executions.

    Parameters
    ----------
    output_fragment
        The execution's output fragment
    """
    return uuid.uuid5(uuid.NAMESPACE_URL, f"{_EXECUTION_URI}{output_fragment}")


def _as_uuid(text: object) -> uuid.UUID | None:
    """Parse a logged UUID, or return None for an empty or redacted one."""
    try:
        return uuid.UUID(str(text)) if isinstance(text, str) else None
    except ValueError:
        return None


@attrs.frozen
class ExecutionNamespaces:
    """The namespaces of one run of an execution (see :func:`execution_namespaces`)."""

    execution: Namespace
    """``ref-execution``: what belongs to the run and is neither an activity nor a file."""

    activity: Namespace
    """``ref-activity``: the run's activities."""

    entity: Namespace
    """``ref-entity``: the run's files, by their path in the output directory."""


def execution_namespaces(run: uuid.UUID | str) -> ExecutionNamespaces:
    """
    Return the namespaces of a run, which its document declares.

    | Prefix          | URI                                                     |
    | --------------- | ------------------------------------------------------- |
    | ``ref-execution`` | ``https://climate-ref.org/id/execution/<run uuid>/``          |
    | ``ref-activity``  | ``https://climate-ref.org/id/execution/<run uuid>/activity/`` |
    | ``ref-entity``    | ``https://climate-ref.org/id/execution/<run uuid>/entity/``   |

    They depend on the run UUID alone, not on the deployment,
    so documents of different executions and deployments can be combined.

    Parameters
    ----------
    run
        The run UUID
    """
    base = f"{_EXECUTION_URI}{run}/"
    return ExecutionNamespaces(
        execution=Namespace(EXECUTION_PREFIX, base),
        activity=Namespace(_ACTIVITY_PREFIX, f"{base}activity/"),
        entity=Namespace(_ENTITY_PREFIX, f"{base}entity/"),
    )


def run_of_namespace(uri: str) -> str | None:
    """
    Return the run UUID of a ``ref-execution`` namespace URI, or None if it is not one.

    Parameters
    ----------
    uri
        A namespace URI, such as ``https://climate-ref.org/id/execution/<run uuid>/``
    """
    if not uri.startswith(_EXECUTION_URI):
        return None
    local = uri.removeprefix(_EXECUTION_URI).rstrip("/")
    run = _as_uuid(local) if "/" not in local else None
    return str(run) if run is not None else None


def portable_identifier(reference: str) -> QualifiedName | None:
    """
    Return the identifier of a portable reference to a file outside the output directory.

    The identifiers are the same in every execution's document,
    so records written outside an execution, such as the provenance of a cached file,
    can name the files they share with it.

    Parameters
    ----------
    reference
        A ``registry:``, ``esgf:``, ``hdl:``, ``software:``, ``cache:`` or ``package:`` reference,
        which is a qualified name in :data:`REGISTRY`, :data:`ESGF`, :data:`HANDLE`, :data:`SOFTWARE`,
        :data:`CACHE` or :data:`PACKAGE`

    Returns
    -------
    :
        The identifier, or None if ``reference`` is not a portable reference
    """
    for prefix, namespace in _NAMESPACE_REFERENCES.items():
        if reference.startswith(prefix):
            return namespace[encode_local_name(reference.removeprefix(prefix))]
    return None


def _dataset_reference(source_type: str, slug: str, instance_id: str | None = None) -> str:
    """
    Return the portable reference of an input dataset.

    :func:`portable_identifier` turns it into the dataset's identifier.

    Parameters
    ----------
    source_type
        Value of the dataset's source type, such as ``cmip6``
    slug
        The dataset's slug
    instance_id
        The dataset's ESGF ``instance_id``, if it differs from the slug

    Returns
    -------
    :
        ``esgf:<instance_id>`` for a source type published on ESGF (:data:`_ESGF_SOURCE_TYPES`),
        otherwise ``registry:<source type>/<slug>``.
        An obs4REF dataset, whose ``instance_id`` starts with ``obs4REF.``, is not on ESGF
        even when it stands in for obs4MIPs data, so it is ``registry:obs4ref/<slug>``.
    """
    if (instance_id or slug).partition(".")[0] == "obs4REF":
        source_type = "obs4ref"
    if source_type in _ESGF_SOURCE_TYPES:
        return f"esgf:{instance_id or slug}"
    return registry_reference(source_type, slug)


def registry_reference(registry: str, key: str = "") -> str:
    """
    Return the portable reference of a file the REF reads from a data registry.

    Parameters
    ----------
    registry
        Name of the registry, or the source type of a dataset that is not on ESGF
    key
        The file's key in the registry, or empty for the registry's root, ``registry:<registry>/``

    Returns
    -------
    :
        ``registry:<registry>/<key>``, which :func:`portable_identifier` turns into an identifier
        in :data:`REGISTRY`
    """
    return f"registry:{registry}/{key}"


def cache_reference(cache: str, file: str = "") -> str:
    """
    Return the portable reference of a file the REF derived and cached for other executions.

    Parameters
    ----------
    cache
        Name of the cache directory (see [climate_ref_core.data.resolve_cache_dir])
    file
        The file's path in the cache, or empty for the cache's root, ``cache:<cache>/``

    Returns
    -------
    :
        ``cache:<cache>/<file>``, which :func:`portable_identifier` turns into an identifier in :data:`CACHE`
    """
    return f"{CACHE_REFERENCE}{cache}/{file}"


def package_reference(name_version: str, file: str = "") -> str:
    """
    Return the portable reference of a file that ships with a Python package, such as a parameter file.

    Parameters
    ----------
    name_version
        The package, as ``name==version`` (see :func:`provider_agent`)
    file
        The file's path in the package, or empty for the package's root, ``package:<name>==<version>/``

    Returns
    -------
    :
        ``package:<name>==<version>/<file>``, which :func:`portable_identifier` turns into an identifier
        in :data:`PACKAGE`
    """
    return f"package:{name_version}/{file}"


def portable_path(path: str, roots: Mapping[str, str]) -> str | None:
    """
    Return the portable reference of a path below one of ``roots``.

    The longest root the path starts with is replaced,
    so that a directory nested in another is matched as itself.

    Parameters
    ----------
    path
        An absolute path
    roots
        Absolute directories, ending with ``/``, mapped to the references that replace them,
        such as those of [provenance_roots][climate_ref_core.providers.DiagnosticProvider.provenance_roots]

    Returns
    -------
    :
        The reference, or None if the path is below none of ``roots``
    """
    for root, reference in sorted(roots.items(), key=lambda item: len(item[0]), reverse=True):
        if path.startswith(root):
            return reference + path.removeprefix(root)
    return None


def _file_handle(tracking_id: object) -> str | None:
    """
    Return the handle in a file's ``tracking_id``, without its ``hdl:`` prefix.

    Parameters
    ----------
    tracking_id
        The tracking id, which may be missing or not a handle

    Returns
    -------
    :
        The handle, or None if ``tracking_id`` is not a ``hdl:`` string
    """
    if not isinstance(tracking_id, str) or not tracking_id.strip().startswith("hdl:"):
        return None
    handle = tracking_id.strip().removeprefix("hdl:").strip()
    return handle or None


@attrs.frozen
class _InputDataset:
    """An input dataset of an execution, with the identifiers of the dataset and its files."""

    source_type: str
    """Value of the dataset's source type."""

    slug: str
    """The dataset's slug."""

    reference: str
    """The dataset's portable reference (see :func:`_dataset_reference`)."""

    files: dict[str, QualifiedName]
    """Paths of the dataset's files mapped to their identifiers."""

    @property
    def identifier(self) -> QualifiedName:
        """Identifier of the dataset."""
        identifier = portable_identifier(self.reference)
        if identifier is None:  # pragma: no cover
            raise ValueError(f"{self.reference!r} is not a portable reference")
        return identifier


def _read_tracking_id(path: str) -> str | None:
    """
    Read the ``tracking_id`` global attribute of a netCDF file.

    Only the file's header is read.
    A file that is missing or cannot be read, as on another machine when a result is rebuilt,
    has none; nothing is raised.

    Parameters
    ----------
    path
        Path of the file

    Returns
    -------
    :
        The tracking id as written, or None if the file has none or cannot be read
    """
    try:
        import netCDF4  # noqa: PLC0415

        if not Path(path).is_file():
            return None
        with netCDF4.Dataset(path) as ds:
            value = getattr(ds, "tracking_id", None)
    except Exception:
        logger.debug(f"Could not read the tracking id of {path}")
        return None
    return value if isinstance(value, str) else None


def _file_identifier(
    source_type: str, reference: str, path: str, tracking_id: object, tracking_ids: Mapping[str, str]
) -> QualifiedName | None:
    """
    Return the identifier of an input file (see :func:`_input_datasets`).

    Parameters
    ----------
    source_type
        Value of the dataset's source type
    reference
        The dataset's portable reference
    path
        Path of the file
    tracking_id
        The file's ``tracking_id`` from its dataset row, which may be missing
    tracking_ids
        Tracking ids of input files, by path, for files whose row has none
    """
    handle = None
    if source_type in _HANDLE_SOURCE_TYPES and reference.startswith("esgf:"):
        if not isinstance(tracking_id, str) or not tracking_id.strip():
            # Only for rows without one, so that the file is opened only when needed
            tracking_id = tracking_ids.get(path) or _read_tracking_id(path)
        handle = _file_handle(tracking_id)
    if handle:
        return HANDLE[encode_local_name(handle)]
    return portable_identifier(f"{reference}/{Path(path).name}")


def _input_datasets(datasets: Any, tracking_ids: Mapping[str, str] | None = None) -> list[_InputDataset]:
    """
    Identify the input datasets of an execution and their files.

    A CMIP6 or CMIP7 file whose ``tracking_id`` is a handle is ``hdl:<handle>``:
    these handles are registered and name the file.
    The tracking id comes from the dataset's ``tracking_id`` column,
    or for a row without one from ``tracking_ids``, such as those a provider read from its records,
    or else from the file itself (:func:`_read_tracking_id`).
    Other files, including those of obs4MIPs, whose handles are mostly not registered,
    and those whose tracking id cannot be found, such as a file missing where the result is rebuilt,
    are the dataset's reference followed by ``/<file name>``.

    Parameters
    ----------
    datasets
        The execution's [ExecutionDatasetCollection][climate_ref_core.datasets.ExecutionDatasetCollection]
    tracking_ids
        Tracking ids of input files, by path, for files whose row has none

    Returns
    -------
    :
        The datasets
    """
    tracking_ids = tracking_ids or {}
    found = []
    for source_type, collection in datasets.items():
        source = str(source_type.value)
        frame = collection.datasets
        for slug, rows in frame.groupby(collection.slug_column):
            instance_ids = rows["instance_id"].dropna().tolist() if "instance_id" in rows else []
            instance_id = str(instance_ids[0]) if instance_ids else None
            reference = _dataset_reference(source, str(slug), instance_id)
            files: dict[str, QualifiedName] = {}
            column = rows["tracking_id"] if "tracking_id" in rows else [None] * len(rows)
            for path, tracking_id in zip(rows.get("path", ()), column):
                identifier = _file_identifier(source, reference, str(path), tracking_id, tracking_ids)
                if identifier is not None:  # pragma: no branch
                    files[str(path)] = identifier
            found.append(_InputDataset(source, str(slug), reference, files))
    return found


def input_file_identifiers(datasets: Any) -> dict[str, QualifiedName]:
    """
    Return the identifiers of an execution's input files, as the execution's document names them.

    Parameters
    ----------
    datasets
        The execution's [ExecutionDatasetCollection][climate_ref_core.datasets.ExecutionDatasetCollection]

    Returns
    -------
    :
        Input file paths mapped to their identifiers: ``hdl:<handle>`` for a CMIP6 or CMIP7 file
        whose ``tracking_id`` is a handle, otherwise its dataset's reference followed by ``/<file name>``
        (see :func:`_input_datasets`)
    """
    return {
        path: identifier
        for dataset in _input_datasets(datasets)
        for path, identifier in dataset.files.items()
    }


def _without_directory(text: str, directory: Path) -> str:
    """
    Remove a directory from the paths in ``text``.

    Paths below it become relative to it, and the directory itself becomes ``.``,
    for example in a command line that names the output directory as an argument.
    """
    text = text.replace(f"{directory}/", "")
    # Only where the directory ends, so that a sibling such as ``<directory>2`` is kept
    return re.sub(rf"{re.escape(str(directory))}(?![\w.-])", ".", text)


def ref_label(name: str) -> str:
    """
    Return the label of an activity the REF performs, ``ref/<name>``.

    The step log and :attr:`ExecutionProvenance.steps` keep the bare name;
    the label and the activity's identifier, ``ref-activity:ref/<name>``, have the prefix.
    A name that already has the prefix is returned as it is.

    Parameters
    ----------
    name
        Name of the activity, such as ``run-provider``
    """
    return name if name.startswith(_REF_LABEL_PREFIX) else f"{_REF_LABEL_PREFIX}{name}"

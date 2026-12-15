"""Identifiers and attribute values of the REF's PROV documents."""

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
    EXECUTION_URI,
    Attribute,
    Datatype,
    NamespacePrefix,
    Ns,
    Placeholder,
    ReferencePrefix,
)

if TYPE_CHECKING:
    from climate_ref_core.providers import DiagnosticProvider

_ESGF_SOURCE_TYPES = frozenset({"cmip6", "cmip7", "obs4mips"})
"""Source types whose datasets are published on ESGF."""

_HANDLE_SOURCE_TYPES = frozenset({"cmip6", "cmip7"})
"""Source types whose files are identified by their handle."""

_REF_LABEL_PREFIX = "ref/"
"""Prefix of the labels of the activities the REF performs, such as ``ref/run-provider``."""

_NAMESPACE_REFERENCES: dict[ReferencePrefix, Namespace] = {
    ReferencePrefix.REGISTRY: Ns.REGISTRY,
    ReferencePrefix.ESGF: Ns.ESGF,
    ReferencePrefix.HANDLE: Ns.HANDLE,
    ReferencePrefix.SOFTWARE: Ns.SOFTWARE,
    ReferencePrefix.CACHE: Ns.CACHE,
    ReferencePrefix.PACKAGE: Ns.PACKAGE,
}
"""Prefixes of portable references, mapped to the namespaces of their identifiers."""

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
    """Percent-encode a local name, such as one containing spaces."""
    return quote(text, safe="/.=+-_~")


def _ref_distribution() -> tuple[str, str]:
    """Return the installed REF distribution (climate-ref, else climate-ref-core) and its version."""
    try:
        return "climate-ref", importlib.metadata.version("climate-ref")
    except importlib.metadata.PackageNotFoundError:
        return "climate-ref-core", importlib.metadata.version("climate-ref-core")


def _ref_version() -> str:
    """Return the installed version of climate-ref, or of climate-ref-core without it."""
    return _ref_distribution()[1]


def ref_agent(version: str | None = None) -> str:
    """
    Return the REF's software agent, ``climate-ref==<version>``.

    Parameters
    ----------
    version
        The version, or None for the installed one
    """
    return f"climate-ref=={_ref_version() if version is None else version}"


def provider_agent(provider: DiagnosticProvider) -> str:
    """Return the REF wrapper package of a provider, as ``name==version``."""
    return f"climate-ref-{provider.slug}=={provider.version}"


def software_name(name_version: str) -> str:
    """Return the name of software given as ``name==version``, or as its name alone."""
    return name_version.partition("==")[0]


def software_identifier(name_version: str) -> QualifiedName:
    """
    Return the identifier of a software agent.

    Parameters
    ----------
    name_version
        The software, as ``name==version``
    """
    return Ns.SOFTWARE[encode_local_name(name_version)]


def software_attributes(name_version: str) -> list[tuple[QualifiedName, Any]]:
    """
    Return the type, ``ref:software_name`` and ``ref:software_version`` of a software agent.

    Parameters
    ----------
    name_version
        The software, as ``name==version``, or its name alone if its version is unknown
    """
    name, _, version = name_version.partition("==")
    attributes: list[tuple[QualifiedName, Any]] = [
        (PROV_TYPE, PROV["SoftwareAgent"]),
        (Attribute.SOFTWARE_NAME, name),
    ]
    if version and version != Placeholder.VERSION:
        attributes.append((Attribute.SOFTWARE_VERSION, version))
    return attributes


def json_value(value: Any, *, default: Callable[[Any], Any] = str) -> Literal:
    """
    Return a value as a JSON attribute value with sorted keys, typed ``rdf:JSON``.

    Parameters
    ----------
    value
        The value, such as a mapping or a list
    default
        Converts values JSON cannot hold, as in :func:`json.dumps`
    """
    return Literal(json.dumps(value, sort_keys=True, default=default), Datatype.JSON)


def attribute_value(value: Any) -> Any:
    """Return a string as it is and any other value as JSON (:func:`json_value`)."""
    return value if isinstance(value, str) else json_value(value)


def _diagnostic_identifier(provider: str, diagnostic: str, version: int | str) -> QualifiedName:
    """Return the identifier of a diagnostic version, ``ref-diagnostic:<provider>/<diagnostic>@<version>``."""
    return Ns.DIAGNOSTIC[f"{encode_local_name(provider)}/{encode_local_name(diagnostic)}@{version}"]


def _derived_run_uuid(output_fragment: str) -> uuid.UUID:
    """Return a run UUID derived from the output fragment, for step logs without a run record."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"{EXECUTION_URI}{output_fragment}")


def _as_uuid(text: object) -> uuid.UUID | None:
    """Parse a UUID, or return None for an empty or redacted one."""
    try:
        return uuid.UUID(str(text)) if isinstance(text, str) else None
    except ValueError:
        return None


@attrs.frozen
class ExecutionNamespaces:
    """The namespaces of one run of an execution (see :func:`execution_namespaces`)."""

    execution: Namespace
    """Records of the run that are neither activities nor files."""

    activity: Namespace
    """``ref-activity``: the run's activities."""

    entity: Namespace
    """The run's files, by their path in the output directory."""


def execution_namespaces(run: uuid.UUID | str) -> ExecutionNamespaces:
    """
    Return the ``ref-execution``, ``ref-activity`` and ``ref-entity`` namespaces of a run.

    Parameters
    ----------
    run
        The run UUID
    """
    base = f"{EXECUTION_URI}{run}/"
    return ExecutionNamespaces(
        execution=Namespace(NamespacePrefix.EXECUTION, base),
        activity=Namespace(NamespacePrefix.ACTIVITY, f"{base}activity/"),
        entity=Namespace(NamespacePrefix.ENTITY, f"{base}entity/"),
    )


def run_of_namespace(uri: str) -> str | None:
    """Return the run UUID of a ``ref-execution`` namespace URI, or None if it is not one."""
    if not uri.startswith(EXECUTION_URI):
        return None
    local = uri.removeprefix(EXECUTION_URI).rstrip("/")
    run = _as_uuid(local) if "/" not in local else None
    return str(run) if run is not None else None


def portable_identifier(reference: str) -> QualifiedName | None:
    """
    Return the identifier of a portable reference, or None if ``reference`` is not one.

    Portable references name files outside the output directory the same way in every execution,
    such as ``esgf:<instance_id>/<file>`` or ``cache:<cache>/<file>``.
    """
    for prefix, namespace in _NAMESPACE_REFERENCES.items():
        if reference.startswith(prefix):
            return namespace[encode_local_name(reference.removeprefix(prefix))]
    return None


def _dataset_reference(source_type: str, slug: str, instance_id: str | None = None) -> str:
    """
    Return the portable reference of an input dataset.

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
        ``esgf:<instance_id>`` for datasets published on ESGF, otherwise ``registry:<source type>/<slug>``
    """
    if (instance_id or slug).partition(".")[0] == "obs4REF":
        source_type = "obs4ref"
    if source_type in _ESGF_SOURCE_TYPES:
        return f"{ReferencePrefix.ESGF}{instance_id or slug}"
    return registry_reference(source_type, slug)


def registry_reference(registry: str, key: str = "") -> str:
    """
    Return the portable reference of a file in a data registry, ``registry:<registry>/<key>``.

    Parameters
    ----------
    registry
        Name of the registry, or the source type of a dataset that is not on ESGF
    key
        The file's key in the registry, or empty for the registry's root
    """
    return f"{ReferencePrefix.REGISTRY}{registry}/{key}"


def cache_reference(cache: str, file: str = "") -> str:
    """
    Return the portable reference of a cached file, ``cache:<cache>/<file>``.

    Parameters
    ----------
    cache
        Name of the cache directory (see [climate_ref_core.data.resolve_cache_dir])
    file
        The file's path in the cache, or empty for the cache's root
    """
    return f"{ReferencePrefix.CACHE}{cache}/{file}"


def package_reference(name_version: str, file: str = "") -> str:
    """
    Return the portable reference of a file in a Python package, ``package:<name>==<version>/<file>``.

    Parameters
    ----------
    name_version
        The package, as ``name==version``
    file
        The file's path in the package, or empty for the package's root
    """
    return f"{ReferencePrefix.PACKAGE}{name_version}/{file}"


def portable_path(path: str, roots: Mapping[str, str]) -> str | None:
    """
    Return the portable reference of a path, replacing the longest of ``roots`` it starts with.

    Parameters
    ----------
    path
        An absolute path
    roots
        Absolute directories, ending with ``/``, mapped to their references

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
    """Return the handle in a ``tracking_id`` without its ``hdl:`` prefix, or None if it is not a handle."""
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
    """The dataset's portable reference."""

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
    """Read the ``tracking_id`` attribute of a netCDF file, or None if it has none or cannot be read."""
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
    source_type: str, reference: str, path: str, tracking_id: object
) -> QualifiedName | None:
    """
    Return the identifier of an input file: its handle if it has one, else its path in the dataset.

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
    """
    handle = None
    if source_type in _HANDLE_SOURCE_TYPES and reference.startswith(ReferencePrefix.ESGF):
        if not isinstance(tracking_id, str) or not tracking_id.strip():
            # Only for rows without one, so that the file is opened only when needed
            tracking_id = _read_tracking_id(path)
        handle = _file_handle(tracking_id)
    if handle:
        return Ns.HANDLE[encode_local_name(handle)]
    return portable_identifier(f"{reference}/{Path(path).name}")


def _input_datasets(datasets: Any) -> list[_InputDataset]:
    """
    Identify the input datasets of an execution and their files.

    Parameters
    ----------
    datasets
        The execution's [ExecutionDatasetCollection][climate_ref_core.datasets.ExecutionDatasetCollection]
    """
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
                identifier = _file_identifier(source, reference, str(path), tracking_id)
                if identifier is not None:  # pragma: no branch
                    files[str(path)] = identifier
            found.append(_InputDataset(source, str(slug), reference, files))
    return found


def input_file_identifiers(datasets: Any) -> dict[str, QualifiedName]:
    """
    Return the identifiers of an execution's input files.

    Parameters
    ----------
    datasets
        The execution's [ExecutionDatasetCollection][climate_ref_core.datasets.ExecutionDatasetCollection]

    Returns
    -------
    :
        Input file paths mapped to their identifiers
    """
    return {
        path: identifier
        for dataset in _input_datasets(datasets)
        for path, identifier in dataset.files.items()
    }


def _without_directory(text: str, directory: Path) -> str:
    """Make paths in ``text`` relative to ``directory``, and replace the directory itself with ``.``."""
    text = text.replace(f"{directory}/", "")
    # Not where the directory continues, such as a sibling ``<directory>2``
    return re.sub(rf"{re.escape(str(directory))}(?![\w.-])", ".", text)


def ref_label(name: str) -> str:
    """Return the label of an activity the REF performs, ``ref/<name>``."""
    return name if name.startswith(_REF_LABEL_PREFIX) else f"{_REF_LABEL_PREFIX}{name}"

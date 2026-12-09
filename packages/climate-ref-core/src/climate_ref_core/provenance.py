"""
W3C PROV documents that record how the outputs of an execution were made.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import attrs
from loguru import logger
from prov.constants import PROV, PROV_LABEL, PROV_ROLE, PROV_TYPE
from prov.identifier import Namespace, QualifiedName
from prov.model import (
    Literal,
    ProvAssociation,
    ProvAttribution,
    ProvCommunication,
    ProvDerivation,
    ProvDocument,
    ProvElement,
    ProvEntity,
    ProvGeneration,
    ProvMembership,
    ProvRecord,
    ProvRelation,
    ProvSpecialization,
    ProvStart,
    ProvUsage,
)

from climate_ref_core.software_environment import (
    _DIRTY_SUFFIX,
    ENVIRONMENT_FILE,
    SoftwareEnvironment,
    _read_environments,
    _record_environment,
    _ref_commits,
)

if TYPE_CHECKING:
    from climate_ref_core.datasets import SourceDatasetType
    from climate_ref_core.diagnostics import ExecutionDefinition
    from climate_ref_core.providers import DiagnosticProvider
    from climate_ref_core.pycmec.output import CMECOutput

__all__ = [
    "CACHE",
    "CACHE_REFERENCE",
    "CALLBACK",
    "CALLBACK_SETTINGS",
    "CITATION_ATTRIBUTE",
    "DATASET_TYPE",
    "DCTERMS",
    "DIAGNOSTIC",
    "ENVIRONMENT_ROLE",
    "ESGF",
    "EXECUTION_PREFIX",
    "EXECUTION_REFERENCE",
    "FIGURE",
    "HANDLE",
    "ID_URI",
    "INPUT_DATA",
    "INTERMEDIATE_DATA",
    "PACKAGE",
    "PARAMETER",
    "PROVENANCE_DOCUMENT",
    "RDF_JSON",
    "REF",
    "REGISTRY",
    "RESULT_DATA",
    "RUN_PROVIDER_STEP",
    "SCHEMA",
    "SETTINGS",
    "SHARED_NAMESPACES",
    "SOFTWARE",
    "SOFTWARE_ENVIRONMENT",
    "STEP_LOG",
    "VERSION_PLACEHOLDER",
    "ActivityRecord",
    "ExecutionNamespaces",
    "ExecutionProvenance",
    "ProvenanceStep",
    "ToolActivity",
    "attribute_value",
    "build_provenance",
    "cache_reference",
    "callback_activity",
    "calling_activity",
    "clear_step_log",
    "copy_records",
    "current_step",
    "deduplicated",
    "encode_local_name",
    "execute_step",
    "execution_namespaces",
    "input_file_identifiers",
    "input_paths",
    "iter_activity_records",
    "json_compatible",
    "json_value",
    "lineage",
    "log_provenance_failure",
    "note_used",
    "package_reference",
    "portable_identifier",
    "portable_path",
    "provenance_step",
    "provider_agent",
    "read_step_log",
    "ref_agent",
    "ref_label",
    "registry_reference",
    "run_of_namespace",
    "software_attributes",
    "software_identifier",
    "software_name",
    "start_run",
    "tool_activity",
    "utc_now",
]

REF = Namespace("ref", "https://climate-ref.org/ns#")
"""
Vocabulary of the REF's own types and attributes, such as ``ref:Dataset`` and ``ref:InputData``,
whose terms are fixed (free-form settings are in :data:`PARAMETER`).

It is a hash namespace, so one page at ``https://climate-ref.org/ns`` can define every term at its anchor.
Things the REF names, rather than terms, are in namespaces below :data:`ID_URI`.
"""

ID_URI = "https://climate-ref.org/id/"
"""
Base of the namespaces of the things the REF names, such as software, datasets, diagnostics and runs.

These are identifiers, not addresses to fetch.
Keeping them below one path lets a single rule on the web server explain them all.
"""
PARAMETER = Namespace("ref-param", "https://climate-ref.org/ns/param#")
"""
Settings that steps and tools report, such as ``ref-param:command``,
kept apart from the fixed terms of :data:`REF`.

The names are chosen by the code that reports them (:attr:`ActivityRecord.parameters`,
:attr:`ProvenanceStep.settings`), so they are not a fixed vocabulary.
Like :data:`REF`, it is a hash namespace.
"""

SCHEMA = Namespace("schema", "https://schema.org/")
"""schema.org, for the name and version of software agents (see :func:`software_attributes`)."""

DCTERMS = Namespace("dcterms", "http://purl.org/dc/terms/")
"""Dublin Core terms, such as the title of a diagnostic and the BibTeX of a reference file."""

CITATION_ATTRIBUTE = DCTERMS["bibliographicCitation"]
"""Attribute holding the BibTeX of an input file's sources, such as an ILAMB reference file's."""

RDF_JSON = Namespace("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#")["JSON"]
"""Datatype of the attribute values that hold JSON (see :func:`json_value`)."""

SOFTWARE = Namespace("software", f"{ID_URI}software/")
"""
Software agents, identified as ``name==version``,
software environments, ``software:conda/<environment>`` and ``software:python/<hash>``
(see [climate_ref_core.software_environment]),
and files of installed software, such as ``software:conda/<environment>/bin/<file>``.
"""

ESGF = Namespace("esgf", f"{ID_URI}esgf/")
"""
Datasets published on ESGF (CMIP6, CMIP7, obs4MIPs), identified by their ``instance_id``.

This is a namespace of identifiers, not a resolver: its URIs name datasets, but are not meant to be fetched.
Files of these datasets without a handle are ``esgf:<instance_id>/<file name>``.
"""

REGISTRY = Namespace("registry", f"{ID_URI}registry/")
"""
Data the REF serves from its data registries rather than from ESGF.

Datasets of other source types are ``registry:<source type>/<slug>`` and their files
``registry:<source type>/<slug>/<file name>``, and files read from a registry directly
are ``registry:<registry>/<key>``.
Like :data:`ESGF`, this is a namespace of identifiers, not a resolver.
"""

HANDLE = Namespace("hdl", "https://hdl.handle.net/")
"""Files with a ``tracking_id``, identified by its handle without the ``hdl:`` prefix."""

DIAGNOSTIC = Namespace("ref-diagnostic", f"{ID_URI}diagnostic/")
"""
Diagnostics, the plans that executions follow, as ``<provider>/<diagnostic>@<version>``.

The namespace does not depend on the execution,
so the documents of every execution of a diagnostic version name the same plan.
"""

CACHE = Namespace("ref-cache", f"{ID_URI}cache/")
"""
Files the REF derived and cached for other executions, as ``ref-cache:<cache>/<file>``,
and the activities that made them, ``ref-cache:<cache>/<file>/activity``.

They outlive the execution that made them, so they are not in its namespaces.
"""

PACKAGE = Namespace("ref-package", f"{ID_URI}package/")
"""Files that ship with a Python package, as ``ref-package:<name>==<version>/<file>``."""

SHARED_NAMESPACES: tuple[Namespace, ...] = (
    REF,
    PARAMETER,
    SCHEMA,
    DCTERMS,
    SOFTWARE,
    ESGF,
    REGISTRY,
    HANDLE,
    DIAGNOSTIC,
    CACHE,
    PACKAGE,
)
"""
The namespaces that do not depend on the run, which every document the REF writes declares,
before a provider's namespaces, so that a provider's namespace with the same prefix is the one renamed.
"""

_EXECUTION_URI = f"{ID_URI}execution/"
"""
Base of the namespaces of an execution, which continue with ``<run uuid>/``
(see :func:`execution_namespaces`).

These are identifiers, not addresses to fetch.
"""

EXECUTION_PREFIX = "ref-execution"
"""Prefix of the namespace of what belongs to an execution and is neither an activity nor a file."""

_ACTIVITY_PREFIX = "ref-activity"
"""Prefix of the namespace of an execution's activities."""

_ENTITY_PREFIX = "ref-entity"
"""Prefix of the namespace of an execution's files."""

EXECUTION_REFERENCE = "execution:"
"""
Prefix of a reference, in a step log, to something of the execution that is not a file,
such as the settings a step prepared (:attr:`ProvenanceStep.settings`): ``execution:<name>`` is
``ref-execution:<name>``.
"""

INPUT_DATA = REF["InputData"]
"""Type of the files of an execution's input datasets."""

INTERMEDIATE_DATA = REF["IntermediateData"]
"""Type of the files an execution made on the way to its results, such as preprocessed or cached data."""

RESULT_DATA = REF["ResultData"]
"""Type of the files an execution's output bundle registers, and of the bundles themselves."""

FIGURE = REF["Figure"]
"""Type of the figures an execution's output bundle registers, which are also :data:`RESULT_DATA`."""

DATASET_TYPE = REF["Dataset"]
"""Type of an input dataset, which is also a ``prov:Collection`` of its files."""

_ESGF_SOURCE_TYPES = frozenset({"cmip6", "cmip7", "obs4mips"})
"""Values of the source types whose datasets are published on ESGF, and so identified in :data:`ESGF`."""

STEP_LOG = "ref_provenance_steps.jsonl"
"""
File in the output directory that logged steps are appended to, one JSON object per line.

The first line of a log written by :func:`start_run` is the run record,
``{"run": "<run uuid>", "output_fragment": "<fragment>"}``,
which :func:`read_step_log` skips.
"""

_RUN_RECORD = "run"
"""Key of the line of the :data:`STEP_LOG` that holds the UUID of the run (see :func:`start_run`)."""

_RUN_FRAGMENT = "output_fragment"
"""Key of the run record that holds the output fragment the run wrote to (see :func:`start_run`)."""

PROVENANCE_DOCUMENT = "provenance.json"
"""File in the output directory that holds the execution's PROV-JSON document."""

RUN_PROVIDER_STEP = "run-provider"
"""Name of the step that runs a provider's command, logged by command line diagnostics."""

_EXECUTE_STEP = "execute"
"""
Name of the step logged for a diagnostic whose ``execute`` logged none, such as one that computes in Python
(see :func:`execute_step`).
"""

_BUILD_RESULT_STEP = "build-result"
"""Name of the step that builds an execution's bundles from its outputs."""

_REBUILD_RESULT_STEP = "rebuild-result"
"""
Name of the step that builds the bundles again from a run that wrote to another output fragment,
as reingest does (see :attr:`ExecutionProvenance.build_step`).
"""

_REF_LABEL_PREFIX = "ref/"
"""Prefix of the labels and identifiers of the activities the REF performs, such as ``ref/run-provider``."""

SOFTWARE_ENVIRONMENT = REF["SoftwareEnvironment"]
"""Type of the software environment a tool activity ran in (see [climate_ref_core.software_environment])."""

SETTINGS = REF["Settings"]
"""Type of the settings a REF step prepared for the tools it calls (see :attr:`ProvenanceStep.settings`)."""

CALLBACK = REF["Callback"]
"""
Type of an activity of REF code that a tool called back into, such as a transform ilamb3 runs
(see :attr:`ToolActivity.activities`).
"""

ENVIRONMENT_ROLE = REF["Environment"]
"""Role of the software environment in the usage of the tool activity that ran in it."""

CACHE_REFERENCE = "cache:"
"""Prefix of the portable reference of a file the REF derived and cached (see :func:`cache_reference`)."""

_NAMESPACE_REFERENCES: dict[str, Namespace] = {
    "registry:": REGISTRY,
    "esgf:": ESGF,
    "hdl:": HANDLE,
    "software:": SOFTWARE,
    CACHE_REFERENCE: CACHE,
    "package:": PACKAGE,
}
"""
Portable references, mapped to the namespaces of their identifiers.

``registry:<registry>/<key>`` is a file of a data registry, ``esgf:<instance_id>/<file>`` and
``registry:<source type>/<slug>/<file>`` a file of an input dataset's directory,
``software:<root>/<file>`` a file of installed software such as a conda environment,
``cache:<cache>/<file>`` a file the REF derived and cached,
and ``package:<name>==<version>/<file>`` a file that ships with a Python package.
"""

_TIME_PLACEHOLDER = "<TIME>"
"""
Value that regression capture writes over the times in a step log, so that baselines are deterministic.

Steps with this value get no times in the document.
"""

_UUID_PLACEHOLDER = "<UUID>"
"""
Value that regression capture writes over the run UUID in a step log, so that baselines are deterministic.

A run with this value has its UUID derived from the execution (see :func:`_derived_run_uuid`).
"""

VERSION_PLACEHOLDER = "<VERSION>"
"""
Value that regression capture writes over the software versions in a step log.

Software with this value gets no ``schema:softwareVersion`` in the document.
"""

_COMMIT_PLACEHOLDER = "<COMMIT>"
"""
Value that regression capture writes over the git commits in a step log.

Software with this value gets no commit in the document.
"""

_ENVIRONMENT_PLACEHOLDER = "<ENVIRONMENT>"
"""
Value that regression capture writes over the environment of a tool activity in a step log.

An activity with this value used no environment in the document.
"""

_FRAGMENT_PLACEHOLDER = "<OUTPUT_FRAGMENT>"
"""
Value that regression capture writes over the output fragment of the run record.

A run with this value is built as if it wrote to the fragment it is built in.
"""

CALLBACK_SETTINGS = "settings"
"""Parameter of a callback that lists the distinct settings of its runs (see :func:`callback_activity`)."""


def encode_local_name(text: str) -> str:
    """
    Percent-encode a local name.

    CMIP6 activity ids and ESMValTool author ids contain spaces,
    which are not valid in a qualified name or an IRI.
    """
    return quote(text, safe="/.=+-_~")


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


def _time(text: str) -> datetime.datetime | None:
    """Parse a logged time, or return None for an empty or redacted one."""
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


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


def _input_datasets(datasets: Any, tracking_ids: Mapping[str, str] | None = None) -> list[_InputDataset]:
    """
    Identify the input datasets of an execution and their files.

    A file of a dataset published on ESGF whose ``tracking_id`` is a handle is ``hdl:<handle>``.
    The tracking id comes from the dataset's ``tracking_id`` column,
    or else from ``tracking_ids``, such as those a provider read from the files.
    Other files are the dataset's reference followed by ``/<file name>``.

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
                handle = None
                if reference.startswith("esgf:"):
                    handle = _file_handle(tracking_id) or _file_handle(tracking_ids.get(str(path)))
                identifier = (
                    HANDLE[encode_local_name(handle)]
                    if handle
                    else portable_identifier(f"{reference}/{Path(path).name}")
                )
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
        Input file paths mapped to their identifiers: ``hdl:<handle>`` for a file of a dataset on ESGF
        whose ``tracking_id`` is a handle, otherwise its dataset's reference followed by ``/<file name>``
    """
    return {
        path: identifier
        for dataset in _input_datasets(datasets)
        for path, identifier in dataset.files.items()
    }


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


def _as_uuid(text: object) -> uuid.UUID | None:
    """Parse a logged UUID, or return None for an empty or redacted one."""
    try:
        return uuid.UUID(str(text)) if isinstance(text, str) else None
    except ValueError:
        return None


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


class ExecutionProvenance:
    """
    Builds the PROV document of one execution.

    The document starts with the diagnostic as the plan (:data:`DIAGNOSTIC`),
    and the input datasets (``prov:Collection``), which hold their files.
    Steps are added as activities (:meth:`add_step`),
    either from the step log (:meth:`add_logged_steps`) or directly by the code that builds the result,
    each with the calls it made into tools (:meth:`add_tool_activity`).
    A provider's own PROV records can be copied in (:meth:`import_native`).

    Identifiers of the execution are in the run's namespaces (:func:`execution_namespaces`):
    files and directories are ``ref-entity:<path>`` (:meth:`id`),
    activities ``ref-activity:<name>`` (:meth:`activity_id`), as ``ref/<step>`` for the REF's steps,
    and other things of the execution ``ref-execution:<name>`` (:meth:`execution_id`).
    The run UUID is the one :func:`start_run` logged,
    or for a log without one derived from the output fragment.
    Every activity the REF performs carries the facts of this execution (:attr:`execution_attributes`).

    Parameters
    ----------
    definition
        The execution
    tracking_ids
        Tracking ids of input files whose dataset row has none, by path,
        such as those a provider's own records name (see :func:`input_file_identifiers`)
    """

    def __init__(
        self, definition: ExecutionDefinition, *, tracking_ids: Mapping[str, str] | None = None
    ) -> None:
        self.definition = definition
        self.output_directory = definition.output_directory
        self.fragment = definition.output_fragment().as_posix()
        """The execution's output fragment."""

        run = _read_run_record(self.output_directory)
        self.run_uuid: uuid.UUID = _as_uuid(run.get(_RUN_RECORD)) or _derived_run_uuid(self.fragment)
        """
        UUID of the run, which scopes the identifiers of the execution (see :func:`execution_namespaces`).

        A reingest copies the step log, so it keeps the identifiers of the run.
        """

        logged = run.get(_RUN_FRAGMENT)
        self.run_fragment: str = (
            logged
            if isinstance(logged, str) and logged and logged != _FRAGMENT_PLACEHOLDER
            else self.fragment
        )
        """The output fragment the run wrote to, which differs from :attr:`fragment` after a reingest."""

        self.namespaces = execution_namespaces(self.run_uuid)
        """The run's namespaces."""

        self.document = ProvDocument()
        """The document being built."""
        # Declared first, so that a provider's namespace with the same prefix is the one renamed
        for namespace in (
            *SHARED_NAMESPACES,
            self.namespaces.execution,
            self.namespaces.activity,
            self.namespaces.entity,
        ):
            self.document.add_namespace(namespace)

        self.input_files: dict[str, QualifiedName] = {}
        """Input file paths, as in the dataset catalog, mapped to their identifiers."""

        self.steps: dict[str, QualifiedName] = {}
        """Names of the REF steps added so far mapped to their activities."""

        self.credited: set[str] = set()
        """Software, as ``name==version``, that ran steps producing data."""

        self.ran: set[str] = set()
        """Every software agent added with :meth:`software`, as ``name==version``, credited or not."""

        self._environments: dict[str, dict[str, Any]] | None = None

        self.execution_attributes: dict[QualifiedName, Any] = {
            REF["run"]: str(self.run_uuid),
            REF["output_fragment"]: self.fragment,
            REF["execution_group"]: definition.key,
            REF["selectors"]: json_value(
                {source: dict(selector) for source, selector in definition.datasets.selectors.items()}
            ),
            REF["dataset_hash"]: definition.datasets.hash,
        }
        """
        Facts of this execution, which every activity added with :meth:`add_step` carries:
        the run UUID (``ref:run``), the output fragment (``ref:output_fragment``),
        the execution group's key (``ref:execution_group``) and selectors (``ref:selectors``, JSON),
        and the hash of the input datasets (``ref:dataset_hash``).
        """

        dataset_directories = self._add_definition(tracking_ids or {})
        replacements = {
            f"{self.output_directory}/": "",
            **dataset_directories,
            **definition.diagnostic.provider.provenance_roots(),
        }
        # Longest first, so a directory nested in another is replaced as a whole
        self._replacements = sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True)

    @property
    def build_step(self) -> str:
        """
        Name of the step that builds the bundles in this document.

        It is ``build-result``, or ``rebuild-result`` when the run wrote to another output fragment
        (:attr:`run_fragment`), as after a reingest, which keeps the run UUID:
        the rebuild is then a new activity of the run rather than the original build,
        which its document does not hold.
        """
        return _BUILD_RESULT_STEP if self.run_fragment == self.fragment else _REBUILD_RESULT_STEP

    def id(self, name: str) -> QualifiedName:
        """
        Return the identifier of a file of this execution, ``ref-entity:<name>``.

        Parameters
        ----------
        name
            Path relative to the output directory
        """
        return self.namespaces.entity[encode_local_name(name)]

    def execution_id(self, name: str) -> QualifiedName:
        """
        Return the identifier of something of this execution that is neither an activity nor a file.

        Parameters
        ----------
        name
            Local name, such as ``esmvaltool/preprocessor/<name>``

        Returns
        -------
        :
            ``ref-execution:<name>``
        """
        return self.namespaces.execution[encode_local_name(name)]

    def activity_id(self, name: str) -> QualifiedName:
        """
        Return the identifier of an activity of this execution, ``ref-activity:<name>``.

        Parameters
        ----------
        name
            Name of the activity, such as ``ref/build-result`` or ``esmvaltool/run``
        """
        return self.namespaces.activity[encode_local_name(name)]

    def _unique_activity_name(self, name: str) -> str:
        """Return the name of a new activity, suffixed ``-2``, ``-3``, ... if an activity has the name."""
        unique, count = name, 1
        while self.document.get_record(self.activity_id(unique)):
            count += 1
            unique = f"{name}-{count}"
        return unique

    def relative(self, text: str) -> str:
        """
        Replace every known absolute directory in ``text``, so no worker paths leak.

        The output directory is removed from paths below it and is itself replaced with ``.``,
        input dataset directories become their datasets' references, such as ``esgf:<instance_id>/``,
        and the provider's software directories become the references of
        [provenance_roots][climate_ref_core.providers.DiagnosticProvider.provenance_roots].
        """
        for old, new in self._replacements:
            text = text.replace(old, new)
        # The output directory itself, as in a command line argument, after the paths below it
        return _without_directory(text, self.output_directory)

    def reference(self, path: str) -> QualifiedName:
        """
        Return the identifier of an input file, a file outside the output directory, or one inside it.

        Parameters
        ----------
        path
            An input file path, a path that :meth:`relative` makes portable,
            a portable reference (see :func:`portable_identifier`),
            ``execution:<name>`` for something of the execution that is not a file,
            or a path relative to the output directory
        """
        if path in self.input_files:
            return self.input_files[path]
        if path.startswith(EXECUTION_REFERENCE):
            return self.execution_id(path.removeprefix(EXECUTION_REFERENCE))
        path = self.relative(path)
        identifier = portable_identifier(path)
        return identifier if identifier is not None else self.id(path)

    def software(
        self, name_version: str, *, credit: bool = False, commit: str | None = None
    ) -> QualifiedName:
        """
        Add a software agent and return its identifier.

        Parameters
        ----------
        name_version
            The software, as ``name==version``, or its name alone if its version is unknown
        credit
            Whether the software produced data, so that it is cited (see :attr:`credited`)
        commit
            The git commit the software was installed from, recorded as ``ref:git_commit``,
            with ``ref:git_dirty`` if it ends in ``-dirty``, or None if it is unknown
        """
        self.ran.add(name_version)
        if credit:
            self.credited.add(name_version)
        attributes = software_attributes(name_version)
        if commit and commit != _COMMIT_PLACEHOLDER:
            dirty = commit.endswith(_DIRTY_SUFFIX)
            attributes.append((REF["git_commit"], commit.removesuffix(_DIRTY_SUFFIX)))
            if dirty:
                attributes.append((REF["git_dirty"], True))
        agent = self.document.agent(software_identifier(name_version), attributes)
        return agent.identifier

    @property
    def cited(self) -> set[str]:
        """
        The software to cite, as ``name==version``.

        This is the software that produced data (:attr:`credited`).
        When nothing did, as for a result built from outputs whose run logged no steps
        (``execute`` was called without :func:`execute_step`, or a regression replay holds no step log),
        it is the software that ran the execution's steps (:attr:`ran`),
        such as the wrapper package and climate-ref that ran ``build-result``,
        so that the code that made the outputs is still credited.
        Once any step produced data, steps that only repackage results add nothing.
        """
        return set(self.credited or self.ran)

    def _add_definition(self, tracking_ids: Mapping[str, str]) -> dict[str, str]:
        """
        Add the diagnostic as the plan every step follows, and each input dataset and file.

        The plan is ``ref-diagnostic:<provider>/<diagnostic>@<version>`` (:func:`_diagnostic_identifier`),
        with the provider, the diagnostic's slug and version as attributes, and its name as ``dcterms:title``,
        so that every execution of the diagnostic version names the same plan.
        Each dataset is a ``ref:Dataset`` and a ``prov:Collection`` of its files,
        which are ``ref:InputData`` (see :func:`_input_datasets` for their identifiers).

        Returns
        -------
        :
            The input datasets' directories mapped to their dataset references,
            to rewrite paths in command lines
        """
        definition = self.definition
        diagnostic = definition.diagnostic
        provider = diagnostic.provider.slug
        plan = self.document.entity(
            _diagnostic_identifier(provider, diagnostic.slug, diagnostic.version),
            {
                PROV_TYPE: PROV["Plan"],
                PROV_LABEL: f"{provider}/{diagnostic.slug}@{diagnostic.version}",
                REF["provider"]: provider,
                REF["diagnostic"]: diagnostic.slug,
                REF["diagnostic_version"]: diagnostic.version,
                DCTERMS["title"]: diagnostic.name,
            },
        )
        self.plan = plan.identifier
        """Identifier of the diagnostic version, the plan of the REF's steps."""

        directories = {}
        for found in _input_datasets(definition.datasets, tracking_ids):
            dataset = self.document.collection(
                found.identifier,
                [
                    (PROV_TYPE, DATASET_TYPE),
                    (REF["source_type"], found.source_type),
                    (REF["slug"], found.slug),
                ],
            )
            for path, identifier in found.files.items():
                file = self.document.entity(identifier, {PROV_TYPE: INPUT_DATA})
                self.document.hadMember(dataset, file)
                self.input_files[path] = identifier
                directories[f"{Path(path).parent}/"] = f"{found.reference}/"
        return directories

    def add_types(self, path: str, *types: QualifiedName) -> QualifiedName:
        """
        Add types to a file, such as its role (:data:`RESULT_DATA`, :data:`FIGURE`, ...).

        Parameters
        ----------
        path
            The file, as for :meth:`reference`
        types
            The types to add

        Returns
        -------
        :
            Identifier of the file
        """
        identifier = self.reference(path)
        self.document.entity(identifier, [(PROV_TYPE, type_) for type_ in types])
        return identifier

    def _add_usage(self, activity: Any, record: ActivityRecord) -> None:
        """
        Add what an activity used and generated.

        Each generated file is derived from the inputs named in the record's derivations,
        or, when it names none, from every file it used that holds data:
        not from ``execution:`` settings, nor from files that ship with a package (:data:`PACKAGE`),
        such as parameter files and scripts, which configure the activity rather than feed it data.
        """
        references = dict.fromkeys([*record.used, *(u for _, u in record.derivations)])
        used = [self.reference(u) for u in references]
        for identifier in used:
            self.document.used(activity, self.document.entity(identifier))
        files = [
            identifier
            for reference, identifier in zip(references, used)
            if not reference.startswith(EXECUTION_REFERENCE) and identifier.namespace != PACKAGE
        ]
        sources: dict[str, list[QualifiedName]] = {}
        for generated, source_path in record.derivations:
            sources.setdefault(generated, []).append(self.reference(source_path))
        for generated in dict.fromkeys([*record.generated, *sources]):
            entity = self.document.entity(self.reference(generated))
            self.document.wasGeneratedBy(entity, activity)
            # Without explicit derivations, an output derives from every file the activity used
            for source in sources.get(generated, files):
                self.document.wasDerivedFrom(entity, source, activity)

    def add_step(self, step: ProvenanceStep) -> QualifiedName:
        """
        Add a step as an activity, with its software, what it used and generated, and its tool calls.

        The activity is ``ref-activity:ref/<name>``, with ``-2``, ``-3``, ... appended
        to a name already taken, so that rebuilding from the same log gives the same identifiers.
        It is labelled ``ref/<name>`` (:func:`ref_label`),
        and carries the step's parameters (:meth:`_parameters`) and the :attr:`execution_attributes`.
        It is associated with the wrapper, following the plan, climate-ref and each tool the step itself ran,
        each with its commit (:attr:`ProvenanceStep.commits`).
        Each setting the step prepared (:attr:`ProvenanceStep.settings`) is an entity ``ref-execution:<name>``
        that it generated, and each tool call is added with :meth:`add_tool_activity`.

        Parameters
        ----------
        step
            The step

        Returns
        -------
        :
            Identifier of the activity
        """
        label = ref_label(step.name)
        unique = self._unique_activity_name(label)
        # The step keeps its bare name, with the identifier's suffix
        key = step.name + unique.removeprefix(label)
        attributes: dict[Any, Any] = {
            PROV_LABEL: label,
            **self._parameters(step.parameters),
            **self.execution_attributes,
        }
        activity = self.document.activity(
            self.activity_id(unique), _time(step.started), _time(step.ended), attributes
        )
        credit = step.produces_data
        self._associate(activity, [step.agent], step.commits, credit=credit, plan=self.plan)
        self._associate(activity, [ref_agent(step.ref_version), *step.tools], step.commits, credit=credit)

        for name, values in step.settings.items():
            setting = self.document.entity(
                self.execution_id(name), [(PROV_TYPE, SETTINGS), *self._parameters(values).items()]
            )
            self.document.wasGeneratedBy(setting, activity)
        self._add_usage(activity, step)
        self.steps[key] = activity.identifier
        for tool_activity_record in step.activities:
            self.add_tool_activity(tool_activity_record, activity.identifier)
        return activity.identifier

    def _associate(
        self,
        activity: Any,
        software: Iterable[str],
        commits: Mapping[str, str],
        *,
        credit: bool,
        plan: QualifiedName | None = None,
    ) -> None:
        """Associate an activity with software, as ``name==version``, each with its commit in ``commits``."""
        for name_version in software:
            agent = self.software(
                name_version, credit=credit, commit=commits.get(software_name(name_version))
            )
            self.document.wasAssociatedWith(activity, agent, plan)

    def _parameters(self, parameters: Mapping[str, Any]) -> dict[QualifiedName, Any]:
        """
        Return parameters or settings as ``ref-param:<name>`` attributes (:data:`PARAMETER`).

        Absolute paths in them are made portable (:meth:`relative`),
        and values other than strings are JSON (:func:`attribute_value`).
        """
        return {
            PARAMETER[encode_local_name(name)]: attribute_value(_map_strings(value, self.relative))
            for name, value in parameters.items()
        }

    def environment(self, reference: str) -> QualifiedName | None:
        """
        Add the software environment a tool ran in, as a ``ref:SoftwareEnvironment`` entity.

        Its attributes come from the snapshot the worker wrote into the output directory
        ([ENVIRONMENT_FILE][climate_ref_core.software_environment.ENVIRONMENT_FILE]):
        the platform (``ref:platform``), the version of Python (``ref:python_version``),
        the number of installed packages (``ref:package_count``),
        the SHA-256 of their ``name==version`` list (``ref:packages_sha256``),
        and the versions of the selected packages by name, as JSON (``ref:packages``)
        (see [selected][climate_ref_core.software_environment.SoftwareEnvironment.selected]).
        Without a snapshot the entity has its type only.

        Parameters
        ----------
        reference
            The environment's reference, such as ``software:conda/<environment>``

        Returns
        -------
        :
            Identifier of the environment, or None if ``reference`` is empty, redacted or not portable
        """
        identifier = (
            portable_identifier(reference) if reference and reference != _ENVIRONMENT_PLACEHOLDER else None
        )
        if identifier is None:
            return None
        if self._environments is None:
            self._environments = _read_environments(self.output_directory)
        snapshot = self._environments.get(reference) or {}
        attributes: list[tuple[Any, Any]] = [(PROV_TYPE, SOFTWARE_ENVIRONMENT)]
        found = snapshot.get("packages")
        packages: dict[str, Any] = found if isinstance(found, dict) else {}
        if snapshot:
            attributes += [
                (REF["platform"], str(snapshot.get("platform", ""))),
                (REF["python_version"], str(snapshot.get("python", ""))),
                (REF["package_count"], len(packages)),
                (REF["packages_sha256"], str(snapshot.get("packages_sha256", ""))),
            ]
            names = snapshot.get("selected") or ()
            selected = {name: str(packages[name]) for name in names if name in packages}
            if selected:
                attributes.append((REF["packages"], json_value(selected)))
        self.document.entity(identifier, attributes)
        return identifier

    def add_tool_activity(
        self, record: ToolActivity, starter: QualifiedName | None = None, *, callback: bool = False
    ) -> QualifiedName:
        """
        Add a call into a tool as an activity.

        The activity is ``ref-activity:<name>``, with ``-2``, ... for a name already taken,
        is labelled ``<name>`` and carries the record's parameters (:meth:`_parameters`).
        It is associated with each tool, following the plan, with the tool's commit.
        It used its environment (:meth:`environment`) in the role ``ref:Environment``
        (:data:`ENVIRONMENT_ROLE`) and what the record names, generated the record's files,
        and was started by the activity that made the call (``wasStartedBy``, without a trigger).
        The calls the tool made back into the REF (:attr:`ToolActivity.activities`) follow,
        each a ``ref:Callback`` (:data:`CALLBACK`) started by this activity,
        which was informed by it (``wasInformedBy``), since the tool goes on with what the REF code returned.

        A REF step and its tool activity are linked by the start rather than by ``wasInformedBy``,
        which would only repeat what they share through an entity, such as settings the step prepared,
        or, when they share none, say that information passed rather than that the step launched the call.
        A callback returns what it computed to the tool in memory, so no entity links them,
        and ``wasInformedBy`` is the link.

        Parameters
        ----------
        record
            The tool activity
        starter
            The activity that made the call: the REF step, or for a callback the tool activity
        callback
            Whether the record is a call the tool made back into the REF

        Returns
        -------
        :
            Identifier of the activity
        """
        attributes: dict[Any, Any] = {PROV_LABEL: record.name, **self._parameters(record.parameters)}
        if callback:
            attributes[PROV_TYPE] = CALLBACK
        activity = self.document.activity(
            self.activity_id(self._unique_activity_name(record.name)),
            _time(record.started),
            _time(record.ended),
            attributes,
        )
        self._associate(activity, record.tools, record.commits, credit=True, plan=self.plan)
        environment = self.environment(record.environment)
        if environment is not None:
            self.document.used(activity, environment, other_attributes={PROV_ROLE: ENVIRONMENT_ROLE})
        self._add_usage(activity, record)
        if starter is not None:
            self.document.wasStartedBy(activity, starter=starter)
        for nested in record.activities:
            callback_id = self.add_tool_activity(nested, activity.identifier, callback=True)
            self.document.wasInformedBy(activity, callback_id)
        return activity.identifier

    def add_logged_steps(self) -> list[ProvenanceStep]:
        """
        Add every step in the output directory's :data:`STEP_LOG`, if there is one.

        Returns
        -------
        :
            The steps added, in the order they were logged
        """
        steps = read_step_log(self.output_directory)
        for step in steps:
            self.add_step(step)
        return steps

    def add_build_step(
        self,
        cmec_output: CMECOutput,
        bundles: Iterable[str],
        derivations: Iterable[tuple[str, str]] = (),
    ) -> QualifiedName:
        """
        Add the step that builds the bundles from the outputs, named :attr:`build_step`.

        It used every output the output bundle names
        ([output_filenames][climate_ref_core.pycmec.output.CMECOutput.output_filenames])
        and generated the bundles, each derived from every output unless ``derivations`` name its sources.
        It only repackages results (``produces_data`` is false), is performed by the wrapper,
        and is made when the result is built, so it ends when it starts and records no commits.

        Parameters
        ----------
        cmec_output
            The output bundle
        bundles
            The bundles the step generated, relative to the output directory
        derivations
            ``(generated, used)`` pairs, for bundles that come from specific outputs
            (see :attr:`ActivityRecord.derivations`)

        Returns
        -------
        :
            Identifier of the activity
        """
        step = ProvenanceStep(
            name=self.build_step,
            agent=provider_agent(self.definition.diagnostic.provider),
            produces_data=False,
            used=cmec_output.output_filenames(),
            generated=list(bundles),
            derivations=list(derivations),
        )
        step.ended = step.started
        return self.add_step(step)

    def import_native(self, native: ProvDocument, rename: Callable[[Any], Any]) -> None:
        """
        Copy a provider's own PROV records in, passing identifiers and values through ``rename``.

        Parameters
        ----------
        native
            The provider's document
        rename
            Called with every identifier and attribute value,
            to scope identifiers to the execution and remove absolute paths.
            Attribute names are kept.
        """
        # Only the namespaces the copied records still use are declared, as they are used,
        # so a provider's namespace whose identifiers are all renamed is left out
        copy_records(native, self.document, rename)

    def write(self) -> str:
        """
        Write the document as PROV-JSON into the output directory.

        Records are merged by identifier, repeated relations are removed,
        and records are sorted, so that the same steps always give the same file.

        Returns
        -------
        :
            Path of the document relative to the output directory
        """
        self.output_directory.mkdir(parents=True, exist_ok=True)
        (self.output_directory / PROVENANCE_DOCUMENT).write_text(
            deduplicated(self.document).serialize(format="json", indent=2), encoding="utf-8"
        )
        return PROVENANCE_DOCUMENT


def build_provenance(
    definition: ExecutionDefinition,
    *,
    tracking_ids: Mapping[str, str] | None = None,
    prepare: Callable[[list[ProvenanceStep]], None] | None = None,
    extend: Callable[[ExecutionProvenance, list[ProvenanceStep]], None] | None = None,
) -> ExecutionProvenance | None:
    """
    Build the provenance of an execution from its step log, with a provider's additions.

    The document holds the execution (:class:`ExecutionProvenance`) and the logged steps
    with their tool activities and callbacks (:meth:`ExecutionProvenance.add_step`).
    A failure is logged as a warning (:func:`log_provenance_failure`) and gives None,
    so that the default document is written and the execution does not fail.

    Parameters
    ----------
    definition
        The execution
    tracking_ids
        Tracking ids of input files whose dataset row has none, by path (see :class:`ExecutionProvenance`)
    prepare
        Called with the logged steps before they are added, to adjust them,
        such as to complete the versions of the tools that ran
    extend
        Called with the provenance and the steps once they are added, to add the provider's records,
        such as the tool's own records or the types of intermediate files

    Returns
    -------
    :
        The provenance, or None if it could not be built
    """
    try:
        provenance = ExecutionProvenance(definition, tracking_ids=tracking_ids)
        steps = read_step_log(definition.output_directory)
        if prepare is not None:
            prepare(steps)
        for step in steps:
            provenance.add_step(step)
        if extend is not None:
            extend(provenance, steps)
    except Exception:
        log_provenance_failure(
            f"Could not build the {definition.diagnostic.provider.name} provenance "
            f"in {definition.output_directory}, writing the default document instead"
        )
        return None
    return provenance


def copy_records(
    source: ProvDocument,
    target: ProvDocument,
    rename: Callable[[Any], Any],
    *,
    rename_extra: bool = True,
) -> None:
    """
    Copy every record of a document into another, passing identifiers and values through ``rename``.

    Attribute names are kept.
    Namespaces are not copied: ``target`` declares those the copied records use, as they are added.

    Parameters
    ----------
    source
        The document to copy from
    target
        The document to copy into
    rename
        Called with every identifier and attribute value, such as to scope identifiers to an execution
    rename_extra
        Whether the values of attributes other than the formal ones, such as ``prov:label``, are renamed too
    """
    for record in source.get_records():
        target.new_record(
            record.get_type(),
            rename(record.identifier) if record.identifier else None,
            [(key, rename(value)) for key, value in record.formal_attributes if value is not None],
            [(key, rename(value) if rename_extra else value) for key, value in record.extra_attributes],
        )


def deduplicated(document: ProvDocument) -> ProvDocument:
    """
    Return a document with its records merged by identifier, repeated relations removed, and sorted.

    The same records then always give the same file, in whatever order they were added.

    Parameters
    ----------
    document
        The document, which is not changed
    """
    unified = document.unified()
    # unified() merges records by identifier only, so repeated relations need a set
    records = sorted(set(unified.get_records()), key=str)
    return ProvDocument(records=records, namespaces=unified.namespaces)


# For each relation: which formal argument is the subject,
# and which arguments explain where the subject came from.
# Usage is left out on purpose, so an output keeps only the inputs it was derived from,
# except the usage of context (see _CONTEXT_TYPES).
_ANCESTOR_EDGES: dict[type[ProvRelation], tuple[int, tuple[int, ...]]] = {
    ProvDerivation: (0, (1, 2)),
    ProvGeneration: (0, (1,)),
    ProvAttribution: (0, (1,)),
    ProvSpecialization: (0, (1,)),
    ProvAssociation: (0, (1, 2)),
    ProvStart: (0, (1, 2)),
    ProvCommunication: (0, (1,)),
    ProvMembership: (1, (0,)),  # a member is explained by its collection, e.g. a file by its dataset
}

_CONTEXT_TYPES = frozenset({SOFTWARE_ENVIRONMENT, SETTINGS})
"""Types of the entities an activity used that explain how it ran rather than what it read."""


def lineage(document: ProvDocument, target: QualifiedName) -> ProvDocument:
    """
    Return the records of ``document`` that explain how ``target`` came to be.

    These are the target's ancestors through derivation, generation, attribution, specialisation,
    association, start, communication and membership,
    and the relations between them.
    The activities that generated an ancestor are kept, but not everything they used,
    so an output keeps only the inputs it was derived from,
    and steps that came after the target are left out.
    What an activity used as its context is kept, though:
    the software environment it ran in (``ref:SoftwareEnvironment``)
    and the settings a REF step prepared for it (``ref:Settings``).
    The calls a tool made back into the REF are kept through communication, since they informed it.

    Parameters
    ----------
    document
        A document, such as an execution's
    target
        Identifier of the entity to explain

    Returns
    -------
    :
        A new document with the kept records and all the namespaces of ``document``
    """
    context = {
        record.identifier
        for record in document.get_records(ProvEntity)
        if _CONTEXT_TYPES & set(record.get_attribute(PROV_TYPE))
    }
    parents: dict[QualifiedName, set[QualifiedName]] = defaultdict(set)
    for relation in document.get_records(ProvRelation):
        if isinstance(relation, ProvUsage):
            activity, entity = (value for _, value in relation.formal_attributes[:2])
            if isinstance(activity, QualifiedName) and entity in context:
                parents[activity].add(entity)
            continue
        rule = _ANCESTOR_EDGES.get(type(relation))
        if rule is None:
            continue
        args = [value for _, value in relation.formal_attributes]
        subject = args[rule[0]]
        for index in rule[1]:
            if isinstance(subject, QualifiedName) and isinstance(args[index], QualifiedName):
                parents[subject].add(args[index])
    kept, todo = {target}, [target]
    while todo:
        for parent in parents[todo.pop()] - kept:
            kept.add(parent)
            todo.append(parent)

    def inside(record: ProvRecord) -> bool:
        if isinstance(record, ProvElement):
            return record.identifier in kept
        return all(value in kept for _, value in record.formal_attributes if isinstance(value, QualifiedName))

    return ProvDocument(
        records=[record for record in document.get_records() if inside(record)],
        namespaces=document.namespaces,
    )

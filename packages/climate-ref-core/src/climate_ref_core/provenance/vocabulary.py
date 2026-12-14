"""Namespaces, types, roles, attributes and file and step names of the REF's PROV documents."""

from __future__ import annotations

from prov.identifier import Namespace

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
    "PACKAGE",
    "PARAMETER",
    "PROVENANCE_DOCUMENT",
    "RDF_JSON",
    "REF",
    "REGISTRY",
    "RUN_PROVIDER_STEP",
    "SCHEMA",
    "SETTINGS",
    "SHARED_NAMESPACES",
    "SOFTWARE",
    "SOFTWARE_ENVIRONMENT",
    "STEP_LOG",
    "VERSION_PLACEHOLDER",
]


REF = Namespace("ref", "https://climate-ref.org/ns#")
"""Namespace of the REF's own fixed terms, such as ``ref:Dataset`` and ``ref:Figure``."""

ID_URI = "https://climate-ref.org/id/"
"""Base URI of the identifiers of things the REF names, such as software, datasets and runs."""
PARAMETER = Namespace("ref-param", "https://climate-ref.org/ns/param#")
"""Namespace of the free-form settings that steps and tools report, such as ``ref-param:command``."""

SCHEMA = Namespace("schema", "https://schema.org/")
"""schema.org, for the name and version of software agents."""

DCTERMS = Namespace("dcterms", "http://purl.org/dc/terms/")
"""Dublin Core terms, such as the title of a diagnostic."""

CITATION_ATTRIBUTE = DCTERMS["bibliographicCitation"]
"""Attribute holding the BibTeX of an input file's sources, such as an ILAMB reference file's."""

RDF_JSON = Namespace("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#")["JSON"]
"""Datatype of the attribute values that hold JSON (see :func:`json_value`)."""

SOFTWARE = Namespace("software", f"{ID_URI}software/")
"""Namespace of software agents (``name==version``), software environments and files of installed software."""

ESGF = Namespace("esgf", f"{ID_URI}esgf/")
"""Namespace of datasets published on ESGF, identified by their ``instance_id``, and their files."""

REGISTRY = Namespace("registry", f"{ID_URI}registry/")
"""Namespace of data served from the REF's data registries rather than ESGF."""

HANDLE = Namespace("hdl", "https://hdl.handle.net/")
"""Namespace of CMIP6 and CMIP7 files, identified by the handle in their ``tracking_id``."""

DIAGNOSTIC = Namespace("ref-diagnostic", f"{ID_URI}diagnostic/")
"""Namespace of diagnostics, as ``<provider>/<diagnostic>@<version>``."""

CACHE = Namespace("ref-cache", f"{ID_URI}cache/")
"""Namespace of files the REF derived and cached, and the activities that made them."""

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
"""Namespaces that do not depend on the run, declared in every document before the provider's own."""

_EXECUTION_URI = f"{ID_URI}execution/"
"""Base URI of the namespaces of an execution, which continue with ``<run uuid>/``."""

EXECUTION_PREFIX = "ref-execution"
"""Prefix of the namespace of an execution's records that are neither activities nor files."""

_ACTIVITY_PREFIX = "ref-activity"
"""Prefix of the namespace of an execution's activities."""

_ENTITY_PREFIX = "ref-entity"
"""Prefix of the namespace of an execution's files."""

EXECUTION_REFERENCE = "execution:"
"""Prefix of a step log reference to an execution record that is not a file, such as ``execution:<name>``."""

FIGURE = REF["Figure"]
"""Type of the figures registered in an execution's output bundle."""

DATASET_TYPE = REF["Dataset"]
"""Type of an input dataset, which is also a ``prov:Collection`` of its files."""

_ESGF_SOURCE_TYPES = frozenset({"cmip6", "cmip7", "obs4mips"})
"""Source types whose datasets are published on ESGF."""

_HANDLE_SOURCE_TYPES = frozenset({"cmip6", "cmip7"})
"""Source types whose files are identified by their handle."""

STEP_LOG = "ref_provenance_steps.jsonl"
"""File in the output directory that steps are logged to, one JSON object per line."""

_RUN_RECORD = "run"
"""Key of the step log line that holds the run UUID."""

_RUN_FRAGMENT = "output_fragment"
"""Key of the step log line that holds the output fragment of the run."""

PROVENANCE_DOCUMENT = "provenance.json"
"""File in the output directory that holds the execution's PROV-JSON document."""

RUN_PROVIDER_STEP = "run-provider"
"""Name of the step that runs a provider's command."""

_EXECUTE_STEP = "execute"
"""Name of the step logged for a diagnostic's ``execute`` if it logged no step itself."""

_BUILD_RESULT_STEP = "build-result"
"""Name of the step that builds an execution's bundles from its outputs."""

_REBUILD_RESULT_STEP = "rebuild-result"
"""Name of the build step when the run wrote to another output fragment, as on reingest."""

_REF_LABEL_PREFIX = "ref/"
"""Prefix of the labels of the activities the REF performs, such as ``ref/run-provider``."""

SOFTWARE_ENVIRONMENT = REF["SoftwareEnvironment"]
"""Type of the software environment a tool activity ran in."""

SETTINGS = REF["Settings"]
"""Type of the settings a REF step prepared for the tools it calls."""

CALLBACK = REF["Callback"]
"""Type of REF code that a tool called back into, such as a transform run by ilamb3."""

ENVIRONMENT_ROLE = REF["Environment"]
"""Role of the software environment in the usage of the tool activity that ran in it."""

CACHE_REFERENCE = "cache:"
"""Prefix of the portable reference of a file the REF derived and cached."""

_NAMESPACE_REFERENCES: dict[str, Namespace] = {
    "registry:": REGISTRY,
    "esgf:": ESGF,
    "hdl:": HANDLE,
    "software:": SOFTWARE,
    CACHE_REFERENCE: CACHE,
    "package:": PACKAGE,
}
"""Prefixes of portable references, mapped to the namespaces of their identifiers."""

_TIME_PLACEHOLDER = "<TIME>"
"""Placeholder for times in regression baselines."""

_UUID_PLACEHOLDER = "<UUID>"
"""Placeholder for the run UUID in regression baselines."""

VERSION_PLACEHOLDER = "<VERSION>"
"""Placeholder for software versions in regression baselines."""

_COMMIT_PLACEHOLDER = "<COMMIT>"
"""Placeholder for git commits in regression baselines."""

_ENVIRONMENT_PLACEHOLDER = "<ENVIRONMENT>"
"""Placeholder for the environment of a tool activity in regression baselines."""

_FRAGMENT_PLACEHOLDER = "<OUTPUT_FRAGMENT>"
"""Placeholder for the output fragment in regression baselines."""

CALLBACK_SETTINGS = "settings"
"""Parameter of a callback that lists the distinct settings of its runs."""

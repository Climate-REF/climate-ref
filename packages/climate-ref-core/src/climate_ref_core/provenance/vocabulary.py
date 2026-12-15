"""
Namespaces, terms and names of the REF's PROV documents and step logs.

Terms are grouped by what they are in a document: a `Type`, a `Role`, an `Attribute` or a `Datatype`.
The other groups are strings of the step log and the output directory.
"""

from __future__ import annotations

from enum import StrEnum

from prov.identifier import Namespace

__all__ = [
    "EXECUTION_URI",
    "ID_URI",
    "QUERY_URI",
    "ActivityName",
    "Attribute",
    "Datatype",
    "NamespacePrefix",
    "Ns",
    "OutputFile",
    "Parameter",
    "Placeholder",
    "ReferencePrefix",
    "Resolver",
    "Role",
    "RunRecordKey",
    "Type",
]


ID_URI = "https://climate-ref.org/id/"
"""Base URI of the identifiers of things the REF names, such as software, datasets and runs."""

EXECUTION_URI = f"{ID_URI}execution/"
"""Base URI of the namespaces of an execution, which continue with ``<run uuid>/``."""

QUERY_URI = f"{ID_URI}query/"
"""Base URI of the namespace of a chart read, which continues with ``<digest>/``."""


class Ns:
    """Namespaces that do not depend on the run."""

    REF = Namespace("ref", "https://climate-ref.org/ns#")
    """The REF's own fixed terms, such as ``ref:Dataset`` and ``ref:Figure``."""

    PARAMETER = Namespace("ref-param", "https://climate-ref.org/ns/param#")
    """Free-form settings that steps and tools report, such as ``ref-param:command``."""

    DCTERMS = Namespace("dcterms", "http://purl.org/dc/terms/")
    """Dublin Core terms, such as the title of a diagnostic."""

    SOFTWARE = Namespace("software", f"{ID_URI}software/")
    """Software agents (``name==version``), software environments and files of installed software."""

    ESGF = Namespace("esgf", f"{ID_URI}esgf/")
    """Datasets published on ESGF, identified by their ``instance_id``, and their files."""

    REGISTRY = Namespace("registry", f"{ID_URI}registry/")
    """Data served from the REF's data registries rather than ESGF."""

    HANDLE = Namespace("hdl", "https://hdl.handle.net/")
    """CMIP6 and CMIP7 files, identified by the handle in their ``tracking_id``."""

    DIAGNOSTIC = Namespace("ref-diagnostic", f"{ID_URI}diagnostic/")
    """Diagnostics, as ``<provider>/<diagnostic>@<version>``."""

    CACHE = Namespace("ref-cache", f"{ID_URI}cache/")
    """Files the REF derived and cached, and the activities that made them."""

    PACKAGE = Namespace("ref-package", f"{ID_URI}package/")
    """Files that ship with a Python package, as ``ref-package:<name>==<version>/<file>``."""

    SHARED: tuple[Namespace, ...] = (
        REF,
        PARAMETER,
        DCTERMS,
        SOFTWARE,
        ESGF,
        REGISTRY,
        HANDLE,
        DIAGNOSTIC,
        CACHE,
        PACKAGE,
    )
    """All of the above, declared in every document before the provider's own namespaces."""


class NamespacePrefix(StrEnum):
    """Prefixes of the namespaces whose URI depends on a run or a query, unlike those in `Ns`."""

    EXECUTION = "ref-execution"
    """Records of the execution that are neither activities nor files."""

    ACTIVITY = "ref-activity"
    """The execution's activities."""

    ENTITY = "ref-entity"
    """The execution's files."""

    QUERY = "ref-query"
    """One read of the values of a chart, below `QUERY_URI`."""


class Type:
    """Values of ``prov:type`` that the REF defines."""

    DATASET = Ns.REF["Dataset"]
    """An input dataset, which is also a ``prov:Collection`` of its files."""

    FIGURE = Ns.REF["Figure"]
    """A figure registered in an execution's output bundle."""

    SETTINGS = Ns.REF["Settings"]
    """Settings a REF step prepared for the tools it calls."""

    SOFTWARE_ENVIRONMENT = Ns.REF["SoftwareEnvironment"]
    """The software environment a tool activity ran in."""

    CALLBACK = Ns.REF["Callback"]
    """REF code that a tool called back into, such as a transform run by ilamb3."""

    CACHED_FILE = Ns.REF["CachedFile"]
    """A file the REF derived and cached for later executions, such as a coarsened reference dataset."""

    QUERY = Ns.REF["Query"]
    """An activity that read the values of a chart from the REF's database."""


class Role:
    """Values of ``prov:role`` that the REF defines."""

    ENVIRONMENT = Ns.REF["Environment"]
    """The software environment, in the usage of the tool activity that ran in it."""


class Attribute:
    """Attributes the REF gives records, grouped by the records that carry them."""

    # REF steps
    RUN = Ns.REF["run"]
    """The UUID of the run that the step belongs to."""

    OUTPUT_FRAGMENT = Ns.REF["output_fragment"]
    """The execution's output directory relative to the results directory."""

    EXECUTION_GROUP = Ns.REF["execution_group"]
    """The key of the execution group, made from the values of the selectors."""

    SELECTORS = Ns.REF["selectors"]
    """The facets that selected the execution's input datasets, by source type."""

    DATASET_HASH = Ns.REF["dataset_hash"]
    """A hash of the execution's input datasets."""

    # Diagnostics
    PROVIDER = Ns.REF["provider"]
    """The slug of the provider of the diagnostic."""

    DIAGNOSTIC = Ns.REF["diagnostic"]
    """The slug of the diagnostic within its provider."""

    DIAGNOSTIC_VERSION = Ns.REF["diagnostic_version"]
    """The version of the diagnostic."""

    TITLE = Ns.DCTERMS["title"]
    """The name of the diagnostic."""

    # Datasets
    SOURCE_TYPE = Ns.REF["source_type"]
    """The source type a dataset belongs to, such as ``cmip6``."""

    SLUG = Ns.REF["slug"]
    """The identifier of a dataset in the REF's database, such as its ``instance_id``."""

    # Input files
    BIBLIOGRAPHIC_CITATION = Ns.DCTERMS["bibliographicCitation"]
    """The BibTeX of an input file's sources, such as an ILAMB reference file's."""

    # Datasets and software, added when a document is read from the REF
    IDENTIFIER = Ns.DCTERMS["identifier"]
    """The DOIs and handles of input datasets and software agents, as resolvable URLs."""

    # Software
    SOFTWARE_NAME = Ns.REF["software_name"]
    """The name of a piece of software, as its package is named."""

    SOFTWARE_VERSION = Ns.REF["software_version"]
    """The version of a piece of software that ran, left out if it is unknown."""

    GIT_COMMIT = Ns.REF["git_commit"]
    """The git commit a piece of software was installed from."""

    GIT_DIRTY = Ns.REF["git_dirty"]
    """True if the checkout the software was installed from had uncommitted changes."""

    DEPENDENCIES = Ns.REF["dependencies"]
    """The versions of the libraries that a tool reports itself, such as PMP's."""

    # Software environments
    PLATFORM = Ns.REF["platform"]
    """The platform the environment is built for."""

    PYTHON_VERSION = Ns.REF["python_version"]
    """The version of Python in the environment, or empty if it has none."""

    PACKAGE_COUNT = Ns.REF["package_count"]
    """The number of packages installed in the environment."""

    PACKAGES_SHA256 = Ns.REF["packages_sha256"]
    """The SHA-256 of the sorted ``name==version`` list of every installed package."""

    PACKAGES = Ns.REF["packages"]
    """The versions of selected packages: the tools that ran, their dependencies and a core stack."""

    # Cached files and the activities that made them
    TRANSFORM = Ns.REF["transform"]
    """The name of the transform whose activity computed a cached file."""

    SOURCE_FILE = Ns.REF["source_file"]
    """The file name of a source of a cached file that has no portable identifier."""

    # Queries
    FILTER = Ns.REF["filter"]
    """The filter that selected the values of a chart, with the fields that differ from their defaults."""

    VALUE_TYPE = Ns.REF["value_type"]
    """Whether the chart shows scalar values or series."""

    DIAGNOSTIC_VERSIONS = Ns.REF["diagnostic_versions"]
    """The versions of each diagnostic whose executions the values come from."""

    OUTLIERS = Ns.REF["outliers"]
    """The policy that flagged unusual values, if outlier detection was enabled."""

    INCLUDE_UNVERIFIED = Ns.REF["include_unverified"]
    """Whether executions whose only values are outliers were kept, if outlier detection was enabled."""

    UNRECORDED_EXECUTIONS = Ns.REF["unrecorded_executions"]
    """The ids of executions behind the values whose provenance was not recorded."""


class Resolver(StrEnum):
    """Prefixes of the resolvable URLs that `Attribute.IDENTIFIER` holds."""

    DOI = "https://doi.org/"
    """Resolves a DOI."""

    HANDLE = Ns.HANDLE.uri
    """Resolves a handle."""


class Datatype:
    """Datatypes of attribute values."""

    JSON = Namespace("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#")["JSON"]
    """Values that hold JSON (see [json_value][climate_ref_core.provenance.json_value])."""


class Parameter(StrEnum):
    """Names of the parameters (``ref-param:``) that ``climate_ref_core`` records itself."""

    COMMAND = "command"
    """The command line a step ran, with paths made portable."""

    CALLBACK_SETTINGS = "settings"
    """Parameter of a callback that lists the distinct settings of its runs."""


class ActivityName(StrEnum):
    """Names of the activities the REF performs itself, labelled ``ref/<name>``."""

    RUN_PROVIDER = "run-provider"
    """The step that runs a provider's command."""

    EXECUTE = "execute"
    """The step logged for a diagnostic's ``execute`` if it logged no step itself."""

    BUILD_RESULT = "build-result"
    """The step that builds an execution's bundles from its outputs."""

    REBUILD_RESULT = "rebuild-result"
    """The build step when the run wrote to another output fragment, as on reingest."""

    QUERY_VALUES = "query-values"
    """The read of the values of a chart from the REF's database."""


class RunRecordKey(StrEnum):
    """Keys of the run record, the first line of the step log."""

    RUN = "run"
    """The run UUID."""

    OUTPUT_FRAGMENT = "output_fragment"
    """The output fragment the run wrote to."""


class ReferencePrefix(StrEnum):
    """Prefixes of the references a step log uses for files outside the output directory."""

    EXECUTION = "execution:"
    """A record of the execution that is not a file, such as ``execution:<name>``."""

    REGISTRY = "registry:"
    """A file in a data registry, ``registry:<registry>/<key>``."""

    ESGF = "esgf:"
    """A dataset published on ESGF or one of its files, ``esgf:<instance_id>[/<file>]``."""

    HANDLE = "hdl:"
    """A file identified by its handle, ``hdl:<handle>``."""

    SOFTWARE = "software:"
    """A software environment or a file of installed software."""

    CACHE = "cache:"
    """A file the REF derived and cached, ``cache:<cache>/<file>``."""

    PACKAGE = "package:"
    """A file that ships with a Python package, ``package:<name>==<version>/<file>``."""


class OutputFile(StrEnum):
    """Files the REF writes to an execution's output directory."""

    STEP_LOG = "ref_provenance_steps.jsonl"
    """The log that steps are appended to, one JSON object per line."""

    PROVENANCE_DOCUMENT = "provenance.json"
    """The execution's PROV-JSON document."""


class Placeholder(StrEnum):
    """Placeholders that replace values specific to a run in regression baselines."""

    TIME = "<TIME>"
    """A time a step started or ended."""

    UUID = "<UUID>"
    """The run UUID."""

    VERSION = "<VERSION>"
    """A software version."""

    COMMIT = "<COMMIT>"
    """A git commit."""

    ENVIRONMENT = "<ENVIRONMENT>"
    """The environment of a tool activity."""

    OUTPUT_FRAGMENT = "<OUTPUT_FRAGMENT>"
    """The output fragment of the run."""

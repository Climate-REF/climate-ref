"""
The vocabulary of the REF's PROV documents.

The namespaces of the identifiers that do not depend on the run, the types, roles and attributes of the
``ref:`` vocabulary, the names of the files and steps of the step log, and the placeholders that regression
capture writes over the run-specific values of a step log.

Import these from [climate_ref_core.provenance], where they are documented.
"""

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
"""
Vocabulary of the REF's own types and attributes, such as ``ref:Dataset`` and ``ref:Figure``,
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
Files of these datasets are ``esgf:<instance_id>/<file name>``,
except CMIP6 and CMIP7 files with a handle, which are in :data:`HANDLE`.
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
"""
CMIP6 and CMIP7 files, identified by the handle in their ``tracking_id`` without the ``hdl:`` prefix.

Their handles are registered and name the file.
Other files are not named by their tracking id even when it is a handle:
obs4MIPs tracking ids are mostly not registered, and derived files can carry a handle inherited from
the file they were made from.
"""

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

FIGURE = REF["Figure"]
"""
Type of the figures an execution's output bundle registers.

It says what a file is. What a file is for in an execution, such as an input or a result, is not a type,
since another execution or step can use a result as its input; it follows from the relations
(``used``, ``wasGeneratedBy``).
"""

DATASET_TYPE = REF["Dataset"]
"""Type of an input dataset, which is also a ``prov:Collection`` of its files."""

_ESGF_SOURCE_TYPES = frozenset({"cmip6", "cmip7", "obs4mips"})
"""Values of the source types whose datasets are published on ESGF, and so identified in :data:`ESGF`."""

_HANDLE_SOURCE_TYPES = frozenset({"cmip6", "cmip7"})
"""Source types whose files are named by the handle in their ``tracking_id`` (:data:`HANDLE`)."""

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

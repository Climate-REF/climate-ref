"""
W3C PROV documents that record how the outputs of an execution were made.

Each execution writes one PROV-JSON document, :data:`PROVENANCE_DOCUMENT`, into its output directory.
It holds the execution definition as the plan, the input datasets and files,
one activity for each step the REF performed with the software that ran it,
and what each step used and generated.

Steps are logged while the execution runs (:func:`provenance_step`),
because only the worker knows which software versions ran.
The log, :data:`STEP_LOG`, is turned into the document when the result is built
(:class:`ExecutionProvenance`), which may happen later and in another directory,
for example on reingest or a regression replay.

[lineage][climate_ref_core.provenance.lineage] cuts the part of a document that explains one output.

This module imports nothing else from climate-ref-core at runtime except [climate_ref_core.env],
because [climate_ref_core.diagnostics] imports it.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import attrs
from loguru import logger
from prov.constants import PROV, PROV_TYPE
from prov.identifier import Namespace, QualifiedName
from prov.model import (
    ProvAssociation,
    ProvAttribution,
    ProvCommunication,
    ProvDerivation,
    ProvDocument,
    ProvElement,
    ProvGeneration,
    ProvMembership,
    ProvRecord,
    ProvRelation,
    ProvSpecialization,
    ProvStart,
)

from climate_ref_core.env import get_env

if TYPE_CHECKING:
    from climate_ref_core.diagnostics import ExecutionDefinition
    from climate_ref_core.providers import DiagnosticProvider

REF = Namespace("ref", "https://climate-ref.org/ns/")
"""Vocabulary of the REF's own attributes and types, and data the REF manages outside executions."""

SOFTWARE = Namespace("ref-software", "https://climate-ref.org/software/")
"""Software, identified as ``name==version``, and files that ship with it."""

DATASET = Namespace("ref-dataset", "https://climate-ref.org/datasets/")
"""Input datasets, identified by their slug, and the files that belong to them."""

STEP_LOG = "ref_provenance_steps.jsonl"
"""File in the output directory that logged steps are appended to, one JSON object per line."""

PROVENANCE_DOCUMENT = "provenance.json"
"""File in the output directory that holds the execution's PROV-JSON document."""

DEFAULT_BASE_URI = "https://climate-ref.org/deployments/unnamed/"
"""Base of execution identifiers when ``REF_PROVENANCE_BASE_URI`` is not set."""

EXECUTION_PREFIX = "ref-execution"
"""Prefix of the namespace of everything that belongs to one execution (see :class:`ExecutionProvenance`)."""

_PREFIXES: dict[str, Namespace] = {
    "registry:": REF,
    "cache:": REF,
    "package:": SOFTWARE,
    "software:": SOFTWARE,
}
"""
Portable references to files outside the output directory, and the namespace each one belongs to.

``registry:<registry>/<file>`` is a file of a data registry,
``cache:<cache>/<file>`` a file the REF derived and cached,
``package:<name>==<version>/<file>`` a file that ships with a Python package,
and ``software:<root>/<file>`` a file of installed software such as a conda environment.
"""

_DATASET_PREFIX = "ref-dataset:"
"""Prefix that :meth:`ExecutionProvenance.relative` gives paths under an input dataset's directory."""

TIME_PLACEHOLDER = "<TIME>"
"""
Value that regression capture writes over the times in a step log, so that baselines are deterministic.

Steps with this value get no times in the document.
"""


def encode_local_name(text: str) -> str:
    """
    Percent-encode a local name.

    CMIP6 activity ids and ESMValTool author ids contain spaces,
    which are not valid in a qualified name or an IRI.
    """
    return quote(text, safe="/.=+-_~")


def utc_now() -> str:
    """Return the current time in UTC as an ISO 8601 string with seconds."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _time(text: str) -> datetime.datetime | None:
    """Parse a logged time, or return None for an empty or redacted one."""
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


def base_uri() -> str:
    """Return the base of this deployment's identifiers, ``REF_PROVENANCE_BASE_URI``, ending in ``/``."""
    return get_env().str("REF_PROVENANCE_BASE_URI", DEFAULT_BASE_URI).rstrip("/") + "/"


def ref_version() -> str:
    """Return the installed version of climate-ref, or of climate-ref-core on a worker without it."""
    try:
        return importlib.metadata.version("climate-ref")
    except importlib.metadata.PackageNotFoundError:
        return importlib.metadata.version("climate-ref-core")


def provider_agent(provider: DiagnosticProvider) -> str:
    """Return the REF wrapper package of a provider, as ``name==version``."""
    return f"climate-ref-{provider.slug}=={provider.version}"


def software_identifier(name_version: str) -> QualifiedName:
    """
    Return the identifier of a software agent.

    Parameters
    ----------
    name_version
        The software, as ``name==version``
    """
    return SOFTWARE[encode_local_name(name_version)]


def portable_identifier(reference: str) -> QualifiedName | None:
    """
    Return the identifier of a portable reference to a file outside the output directory.

    The identifiers are the same in every execution's document,
    so records written outside an execution, such as the provenance of a cached file,
    can name the files they share with it.

    Parameters
    ----------
    reference
        A ``ref-dataset:<slug>/<file>``, ``registry:``, ``cache:``, ``package:`` or ``software:`` reference

    Returns
    -------
    :
        The identifier, or None if ``reference`` is not a portable reference
    """
    if reference.startswith(_DATASET_PREFIX):
        return DATASET[encode_local_name(reference.removeprefix(_DATASET_PREFIX))]
    for prefix, namespace in _PREFIXES.items():
        if reference.startswith(prefix):
            # registry:<name>/<file> becomes registry/<name>/<file> in the namespace
            local = f"{prefix.removesuffix(':')}/{reference.removeprefix(prefix)}"
            return namespace[encode_local_name(local)]
    return None


def _without_directory(text: str, directory: Path) -> str:
    """
    Remove a directory from the paths in ``text``.

    Paths below it become relative to it, and the directory itself becomes ``.``,
    for example in a command line that names the output directory as an argument.
    """
    text = text.replace(f"{directory}/", "")
    # Only where the directory ends, so that a sibling such as ``<directory>2`` is kept
    return re.sub(rf"{re.escape(str(directory))}(?![\w.-])", ".", text)


def _pairs(values: Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    """Convert ``(generated, used)`` pairs read from JSON, where they are lists, to tuples."""
    return [(generated, used) for generated, used in values]


@attrs.define
class ProvenanceStep:
    """One thing the REF did during an execution."""

    name: str
    """Name of the step, such as ``run-provider``, unique within an execution where possible."""

    agent: str
    """The wrapper package that did it, as ``name==version``."""

    started: str = attrs.field(factory=utc_now)
    """When the step started, as an ISO 8601 time."""

    ended: str = ""
    """When the step ended, as an ISO 8601 time, or empty while it runs."""

    ref_version: str = attrs.field(factory=ref_version)
    """Version of climate-ref that ran the step."""

    tools: list[str] = attrs.field(factory=list)
    """Tools the step ran, as ``name==version``, e.g. ``ilamb3==2026.6.15``."""

    produces_data: bool = True
    """
    False for steps that only repackage results.

    Their software is not credited in citations,
    unless no step of the execution produced data (see :attr:`ExecutionProvenance.cited`).
    """

    used: list[str] = attrs.field(factory=list)
    """
    Input file paths, paths relative to the output directory,
    or ``registry:``, ``package:``, ``software:`` and ``cache:`` references.
    """

    generated: list[str] = attrs.field(factory=list)
    """Paths of the files the step wrote, relative to the output directory."""

    derivations: list[tuple[str, str]] = attrs.field(factory=list, converter=_pairs)
    """``(generated, used)`` pairs, for outputs that come from one specific input."""

    parameters: dict[str, str] = attrs.field(factory=dict)
    """Settings of the step, such as the command line it ran."""

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> ProvenanceStep:
        """
        Read a logged step, ignoring fields a newer version may have added.

        Parameters
        ----------
        record
            One parsed line of the step log

        Returns
        -------
        :
            The step
        """
        known = {field.name for field in attrs.fields(cls)}
        return cls(**{key: value for key, value in record.items() if key in known})


current_step: ContextVar[ProvenanceStep | None] = ContextVar("current_step", default=None)
"""
The step whose block is running in this context, set by :func:`provenance_step`.

Code that the step calls, such as a transform run inside a provider's library,
can add what it used or how it was configured to the step,
without being passed the step.
"""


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
    for parent, _, filenames in directory.walk():
        for filename in filenames:
            path = parent / filename
            if path.is_symlink():
                continue
            stat = path.stat()
            states[path.relative_to(directory).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return states


@contextmanager
def provenance_step(
    definition: ExecutionDefinition, name: str, *, agent: str, track_outputs: bool = False
) -> Iterator[ProvenanceStep]:
    """
    Log a step the REF performs, for the execution's PROV document.

    The block fills in what the step used and generated.
    Nothing is logged if it raises.
    With ``track_outputs``, every file the block creates or changes counts as generated,
    for tools that report no lineage of their own.
    While the block runs, the step is :data:`current_step`.
    Paths under the output directory are stored relative to it,
    so the log stays valid when reingest or a regression replay moves the directory.

    The step is appended to :data:`STEP_LOG` in the output directory.
    A failure to record the step is logged and does not fail the block.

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
    before: dict[str, tuple[int, int]] = {}
    if track_outputs:
        try:
            before = _file_states(output)
        except OSError:
            logger.opt(exception=True).warning(f"Could not list the files in {output} before {name!r}")
    step = ProvenanceStep(name=name, agent=agent)
    token = current_step.set(step)
    try:
        yield step
    finally:
        current_step.reset(token)
    try:
        _finish_step(step, output, before if track_outputs else None)
        output.mkdir(parents=True, exist_ok=True)
        with (output / STEP_LOG).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(attrs.asdict(step), sort_keys=True) + "\n")
    except Exception:
        logger.exception(f"Could not record the provenance of the {name!r} step")


def _finish_step(step: ProvenanceStep, output: Path, before: dict[str, tuple[int, int]] | None) -> None:
    """
    Complete a step after its block ran.

    Sets its end time, adds the files that changed since ``before`` when that is given,
    and makes paths under ``output`` relative to it.
    """
    step.ended = utc_now()
    if before is not None:
        after = _file_states(output)
        changed = [path for path, state in after.items() if before.get(path) != state and path != STEP_LOG]
        step.generated += [path for path in changed if path not in step.generated]

    def relative(text: str) -> str:
        return _without_directory(text, output)

    step.used = [relative(path) for path in step.used]
    step.generated = list(dict.fromkeys(relative(path) for path in step.generated))
    step.derivations = [(relative(generated), relative(used)) for generated, used in step.derivations]
    step.parameters = {key: relative(value) for key, value in step.parameters.items()}


class ExecutionProvenance:
    """
    Builds the PROV document of one execution.

    The document starts with the execution definition as a plan,
    which holds the input datasets, which hold their files.
    Steps are added as activities (:meth:`add_step`),
    either from the step log (:meth:`add_logged_steps`) or directly by the code that builds the result.
    A provider's own PROV records can be copied in (:meth:`import_native`).

    Identifiers of things that belong to the execution are in a namespace of their own,
    below ``REF_PROVENANCE_BASE_URI``,
    so that documents of different executions and deployments can be combined.
    """

    def __init__(self, definition: ExecutionDefinition) -> None:
        self.definition = definition
        self.output_directory = definition.output_directory
        fragment = definition.output_fragment().as_posix()
        self.namespace = Namespace(EXECUTION_PREFIX, f"{base_uri()}executions/{encode_local_name(fragment)}/")
        """Namespace of everything that belongs to this execution."""

        self.document = ProvDocument()
        """The document being built."""
        for namespace in (REF, SOFTWARE, DATASET, self.namespace):
            self.document.add_namespace(namespace)

        self.input_files: dict[str, QualifiedName] = {}
        """Input file paths, as in the dataset catalog, mapped to their identifiers."""

        self.steps: dict[str, QualifiedName] = {}
        """Names of the steps added so far mapped to their activities."""

        self.credited: set[str] = set()
        """Software, as ``name==version``, that ran steps producing data."""

        self.ran: set[str] = set()
        """Every software agent added with :meth:`software`, as ``name==version``, credited or not."""

        dataset_directories = self._add_definition()
        replacements = {
            f"{self.output_directory}/": "",
            **dataset_directories,
            **definition.diagnostic.provider.provenance_roots(),
        }
        # Longest first, so a directory nested in another is replaced as a whole
        self._replacements = sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True)

    def id(self, name: str) -> QualifiedName:
        """
        Return the identifier of something that belongs to this execution.

        Parameters
        ----------
        name
            Local name, such as a path relative to the output directory
        """
        return self.namespace[encode_local_name(name)]

    def relative(self, text: str) -> str:
        """
        Replace every known absolute directory in ``text``, so no worker paths leak.

        The output directory is removed from paths below it and is itself replaced with ``.``,
        input dataset directories become ``ref-dataset:<slug>/``,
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
            a ``registry:``, ``cache:``, ``package:`` or ``software:`` reference,
            or a path relative to the output directory
        """
        if path in self.input_files:
            return self.input_files[path]
        path = self.relative(path)
        identifier = portable_identifier(path)
        return identifier if identifier is not None else self.id(path)

    def software(self, name_version: str, *, credit: bool = False) -> QualifiedName:
        """
        Add a software agent and return its identifier.

        Parameters
        ----------
        name_version
            The software, as ``name==version``
        credit
            Whether the software produced data, so that it is cited (see :attr:`credited`)
        """
        self.ran.add(name_version)
        if credit:
            self.credited.add(name_version)
        agent = self.document.agent(software_identifier(name_version), {PROV_TYPE: PROV["SoftwareAgent"]})
        return agent.identifier

    @property
    def cited(self) -> set[str]:
        """
        The software to cite, as ``name==version``.

        This is the software that produced data (:attr:`credited`).
        When nothing did, as for a diagnostic that computes its outputs in Python without logging steps,
        it is the software that ran the execution's steps (:attr:`ran`),
        such as the wrapper package and climate-ref that ran ``build-result``,
        so that the code that made the outputs is still credited.
        Once any step produced data, steps that only repackage results add nothing.
        """
        return set(self.credited or self.ran)

    def _add_definition(self) -> dict[str, str]:
        """
        Add the execution definition as the plan every step follows, with each input dataset and file.

        Returns
        -------
        :
            The input datasets' directories mapped to their dataset references,
            to rewrite paths in command lines
        """
        definition = self.definition
        plan = self.document.collection(
            self.id("definition"),
            {
                PROV_TYPE: PROV["Plan"],
                REF["diagnostic"]: definition.diagnostic_full_slug,
                REF["diagnostic_version"]: definition.diagnostic.version,
                REF["dataset_hash"]: definition.datasets.hash,
            },
        )
        self.plan = plan.identifier
        """Identifier of the execution definition."""

        directories = {}
        for source_type, collection in definition.datasets.items():
            for slug, rows in collection.datasets.groupby(collection.slug_column):
                dataset = self.document.entity(
                    DATASET[encode_local_name(str(slug))],
                    {PROV_TYPE: REF["Dataset"], REF["source_type"]: source_type.value},
                )
                self.document.hadMember(plan, dataset)
                for path in rows.get("path", ()):
                    file = self.document.entity(DATASET[encode_local_name(f"{slug}/{Path(path).name}")])
                    self.document.hadMember(dataset, file)
                    self.input_files[str(path)] = file.identifier
                    directories[f"{Path(path).parent}/"] = f"{_DATASET_PREFIX}{slug}/"
        return directories

    def add_step(self, step: ProvenanceStep) -> QualifiedName:
        """
        Add a step as an activity, with the software that ran it and what it used and generated.

        Each generated file is derived from the inputs named in the step's derivations,
        or from everything the step used when it names none.

        Parameters
        ----------
        step
            The step

        Returns
        -------
        :
            Identifier of the activity
        """
        key = step.name if step.name not in self.steps else f"{step.name}-{len(self.steps)}"
        activity = self.document.activity(
            self.id(f"ref/{key}"),
            _time(step.started),
            _time(step.ended),
            {REF[encode_local_name(k)]: self.relative(v) for k, v in step.parameters.items()},
        )
        credit = step.produces_data
        ref = f"climate-ref=={step.ref_version}"
        self.document.wasAssociatedWith(activity, self.software(step.agent, credit=credit), self.plan)
        self.document.wasAssociatedWith(activity, self.software(ref, credit=credit))
        for tool in step.tools:
            self.document.wasAssociatedWith(activity, self.software(tool, credit=credit))

        used = [self.reference(u) for u in dict.fromkeys([*step.used, *(u for _, u in step.derivations)])]
        for identifier in used:
            self.document.used(activity, self.document.entity(identifier))
        sources: dict[str, list[QualifiedName]] = {}
        for generated, source_path in step.derivations:
            sources.setdefault(generated, []).append(self.reference(source_path))
        for generated in dict.fromkeys([*step.generated, *sources]):
            entity = self.document.entity(self.reference(generated))
            self.document.wasGeneratedBy(entity, activity)
            # Without explicit derivations, an output derives from everything the step used
            for source in sources.get(generated, used):
                self.document.wasDerivedFrom(entity, source, activity)
        self.steps[key] = activity.identifier
        return activity.identifier

    def add_logged_steps(self) -> None:
        """Add every step in the output directory's :data:`STEP_LOG`, if there is one."""
        log = self.output_directory / STEP_LOG
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.add_step(ProvenanceStep.from_record(json.loads(line)))

    def import_native(self, native: ProvDocument, rename: Callable[[Any], Any]) -> None:
        """
        Copy a provider's own PROV records in, passing identifiers and values through ``rename``.

        Parameters
        ----------
        native
            The provider's document
        rename
            Called with every identifier and attribute value,
            to scope identifiers to the execution and remove absolute paths
        """
        for namespace in native.namespaces:
            self.document.add_namespace(namespace)
        for record in native.get_records():
            self.document.new_record(
                record.get_type(),
                rename(record.identifier) if record.identifier else None,
                [(k, rename(v)) for k, v in record.formal_attributes if v is not None],
                [(k, rename(v)) for k, v in record.extra_attributes],
            )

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
        unified = self.document.unified()
        # unified() merges records by identifier only, so repeated relations need a set
        records = sorted(set(unified.get_records()), key=str)
        document = ProvDocument(records=records, namespaces=unified.namespaces)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        (self.output_directory / PROVENANCE_DOCUMENT).write_text(
            document.serialize(format="json", indent=2), encoding="utf-8"
        )
        return PROVENANCE_DOCUMENT


# For each relation: which formal argument is the subject,
# and which arguments explain where the subject came from.
# Usage is left out on purpose, so an output keeps only the inputs it was derived from.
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


def lineage(document: ProvDocument, target: QualifiedName) -> ProvDocument:
    """
    Return the records of ``document`` that explain how ``target`` came to be.

    These are the target's ancestors through derivation, generation, attribution, specialisation,
    association, start, communication and membership,
    and the relations between them.
    The activities that generated an ancestor are kept, but not everything they used,
    so an output keeps only the inputs it was derived from,
    and steps that came after the target are left out.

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
    parents: dict[QualifiedName, set[QualifiedName]] = defaultdict(set)
    for relation in document.get_records(ProvRelation):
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

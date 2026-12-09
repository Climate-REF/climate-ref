"""
An execution's PROV document: building it from the step log, and copying, merging and tracing records.

Import these from [climate_ref_core.provenance], where they are documented.
"""

from __future__ import annotations

import datetime
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prov.constants import PROV, PROV_LABEL, PROV_ROLE, PROV_TYPE
from prov.identifier import QualifiedName
from prov.model import (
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

from climate_ref_core.provenance.identifiers import (
    _as_uuid,
    _derived_run_uuid,
    _diagnostic_identifier,
    _input_datasets,
    _without_directory,
    attribute_value,
    encode_local_name,
    execution_namespaces,
    json_value,
    portable_identifier,
    provider_agent,
    ref_agent,
    ref_label,
    software_attributes,
    software_identifier,
    software_name,
)
from climate_ref_core.provenance.steplog import (
    ActivityRecord,
    ProvenanceStep,
    ToolActivity,
    _map_strings,
    _read_run_record,
    log_provenance_failure,
    read_step_log,
)
from climate_ref_core.provenance.vocabulary import (
    _BUILD_RESULT_STEP,
    _COMMIT_PLACEHOLDER,
    _ENVIRONMENT_PLACEHOLDER,
    _FRAGMENT_PLACEHOLDER,
    _REBUILD_RESULT_STEP,
    _RUN_FRAGMENT,
    _RUN_RECORD,
    CALLBACK,
    DATASET_TYPE,
    DCTERMS,
    ENVIRONMENT_ROLE,
    EXECUTION_REFERENCE,
    INPUT_DATA,
    PACKAGE,
    PARAMETER,
    PROVENANCE_DOCUMENT,
    REF,
    SETTINGS,
    SHARED_NAMESPACES,
    SOFTWARE_ENVIRONMENT,
)
from climate_ref_core.software_environment import _DIRTY_SUFFIX, _read_environments

if TYPE_CHECKING:
    from climate_ref_core.diagnostics import ExecutionDefinition
    from climate_ref_core.pycmec.output import CMECOutput

__all__ = [
    "ExecutionProvenance",
    "build_provenance",
    "copy_records",
    "deduplicated",
    "lineage",
]


def _time(text: str) -> datetime.datetime | None:
    """Parse a logged time, or return None for an empty or redacted one."""
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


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

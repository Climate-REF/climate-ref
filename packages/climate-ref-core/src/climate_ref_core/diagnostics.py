"""
Diagnostic interface
"""

from __future__ import annotations

import pathlib
import shlex
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast, runtime_checkable

from attrs import field, frozen

from climate_ref_core.citations import CitationEntry, execution_citations, write_citations
from climate_ref_core.constraints import GroupConstraint
from climate_ref_core.datasets import ExecutionDatasetCollection, FacetFilter, SourceDatasetType
from climate_ref_core.metric_values import SeriesMetricValue
from climate_ref_core.metric_values.typing import FileDefinition, SeriesDefinition
from climate_ref_core.provenance import (
    FIGURE,
    RESULT_DATA,
    RUN_PROVIDER_STEP,
    ActivityRecord,
    ExecutionProvenance,
    clear_step_log,
    execute_step,
    input_paths,
    log_provenance_failure,
    provenance_step,
    provider_agent,
    ref_agent,
    start_run,
    tool_activity,
)
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.resources import ResourceUsage

if TYPE_CHECKING:
    import pandas as pd

    from climate_ref_core.providers import CommandLineDiagnosticProvider, DiagnosticProvider
    from climate_ref_core.testing import TestDataSpecification


OUTPUT_BUNDLE_FILENAME = "output.json"
"""The output bundle, in an execution's output directory."""

METRIC_BUNDLE_FILENAME = "diagnostic.json"
"""The metric bundle, in an execution's output directory."""

SERIES_FILENAME = "series.json"
"""The series values, in an execution's output directory."""

BUNDLE_FILENAMES: tuple[str, ...] = (OUTPUT_BUNDLE_FILENAME, METRIC_BUNDLE_FILENAME, SERIES_FILENAME)
"""
The bundles [build_from_output_bundle][climate_ref_core.diagnostics.ExecutionResult.build_from_output_bundle]
writes, which its build step generates.
"""


def ensure_relative_path(path: pathlib.Path | str, root_directory: pathlib.Path) -> pathlib.Path:
    """
    Ensure that a path is relative to a root directory

    If a path is an absolute path, but not relative to the root directory, a ValueError is raised.

    Parameters
    ----------
    path
        The path to check
    root_directory
        The root directory that the path should be relative to

    Raises
    ------
    ValueError
        If the path is not relative to the root directory

    Returns
    -------
        The path relative to the root directory
    """
    path = pathlib.Path(path)
    try:
        return path.relative_to(root_directory)
    except ValueError:
        if path.is_absolute():
            raise
    return path


@frozen
class ExecutionDefinition:
    """
    Definition of an execution of a diagnostic

    This represents the information needed by a diagnostic to perform an execution
    for a specific set of datasets fulfilling the requirements.
    """

    _diagnostic: Diagnostic | None = field(eq=False)
    """
    The diagnostic that is being executed

    May be None on a definition that has been deserialised,
    in which case it is resolved from :attr:`diagnostic_full_slug` on first access.
    """

    key: str
    """
    The unique identifier for the datasets in the diagnostic execution group.

    The key is derived from the datasets in the group using facet values.
    New datasets which match the same group by facet values will result in the same
    key.
    """

    datasets: ExecutionDatasetCollection
    """
    Collection of datasets required for the diagnostic execution
    """

    output_directory: pathlib.Path
    """
    Output directory to store the output of the diagnostic execution
    """

    _root_directory: pathlib.Path
    """
    Root directory for storing the output of the diagnostic execution
    """

    _diagnostic_full_slug: str | None = field(default=None)
    """
    Slug of the diagnostic, supplied when the diagnostic itself is not available.

    Read through :attr:`diagnostic_full_slug`.
    It is derived from the diagnostic at construction when it was not given,
    so it carries the diagnostic's identity into equality even though
    :attr:`_diagnostic` itself takes no part in it.
    """

    def __attrs_post_init__(self) -> None:
        # The diagnostic is excluded from equality because a deserialised definition resolves
        # its own instance, so the slug has to stand in for it.
        # Deriving it here means a definition always compares on which diagnostic it runs.
        #
        # A diagnostic that has not been registered with a provider yet has no slug to derive.
        # That stays permitted, and the slug is only demanded when something asks for it.
        # A subclass that never ran this class's __init__ has no _provider at all,
        # so the default keeps construction working for it too.
        if (
            self._diagnostic_full_slug is None
            and self._diagnostic is not None
            and getattr(self._diagnostic, "_provider", None) is not None
        ):
            object.__setattr__(self, "_diagnostic_full_slug", self._diagnostic.full_slug())

    @property
    def diagnostic_full_slug(self) -> str:
        """
        Slug of the diagnostic being executed, of the form `{provider_slug}/{diagnostic_slug}`

        This is the definition's identity that is serialised across the wire.
        """
        if self._diagnostic_full_slug is not None:
            return self._diagnostic_full_slug
        if self._diagnostic is None:
            raise ValueError("Either diagnostic or diagnostic_full_slug must be given")
        # Only reachable while the diagnostic is still unregistered, which raises on the provider.
        return self._diagnostic.full_slug()

    @property
    def diagnostic(self) -> Diagnostic:
        """
        The diagnostic that is being executed

        Resolved from the provider registry on first access if it was not supplied,
        which imports only the provider named in the slug.
        """
        if self._diagnostic is None:
            from climate_ref_core.providers import resolve_diagnostic  # noqa: PLC0415

            object.__setattr__(self, "_diagnostic", resolve_diagnostic(self.diagnostic_full_slug))
        return cast("Diagnostic", self._diagnostic)

    def execution_slug(self) -> str:
        """
        Get a slug for the execution
        """
        return f"{self.diagnostic_full_slug}/{self.key}"

    def to_output_path(self, filename: pathlib.Path | str | None) -> pathlib.Path:
        """
        Get the absolute path for a file in the output directory

        Parameters
        ----------
        filename
            Name of the file to get the full path for

        Returns
        -------
        :
            Full path to the file in the output directory
        """
        if filename is None:
            return self.output_directory
        else:
            return self.output_directory / filename

    def as_relative_path(self, filename: pathlib.Path | str) -> pathlib.Path:
        """
        Get the relative path of a file in the output directory

        Parameters
        ----------
        filename
            Path to a file in the output directory

            If this is an absolute path, it will be converted to a relative path within the output directory.

        Returns
        -------
        :
            Relative path to the file in the output directory
        """
        return ensure_relative_path(filename, self.output_directory)

    def output_fragment(self) -> pathlib.Path:
        """
        Get the relative path of the output directory to the root output directory

        Returns
        -------
        :
            Relative path to the output directory
        """
        return self.output_directory.relative_to(self._root_directory)


@frozen
class ExecutionResult:
    """
    The result of executing a diagnostic.

    This execution may or may not be successful.

    The content of the result follows the Earth System Metrics and Diagnostics Standards
    ([EMDS](https://github.com/Earth-System-Diagnostics-Standards/EMDS/blob/main/standards.md)).
    """

    definition: ExecutionDefinition
    """
    The definition of the diagnostic execution that produced this result.
    """

    output_bundle_filename: pathlib.Path | None = None
    """
    Filename of the output bundle file relative to the execution directory.

    The contents of this file are defined by
    [EMDS standard](https://github.com/Earth-System-Diagnostics-Standards/EMDS/blob/main/standards.md#common-output-bundle-format-)
    """

    metric_bundle_filename: pathlib.Path | None = None
    """
    Filename of the diagnostic bundle file relative to the execution directory.

    The contents of this file are defined by
    [EMDS standard](https://github.com/Earth-System-Diagnostics-Standards/EMDS/blob/main/standards.md#common-metric-output-format-)
    """

    successful: bool = False
    """
    Whether the diagnostic execution ran successfully.
    """

    retryable: bool = False
    """
    Whether a failed execution should be retried.

    System-level failures (OOM, disk full, process killed) are retryable
    because running again with the same data may succeed.
    Diagnostic logic errors are not retryable because the same inputs
    will produce the same failure.

    Only meaningful when ``successful`` is False.
    """

    series_filename: pathlib.Path | None = None
    """
    A collection of series metric values that were extracted from the execution.

    These are written to a CSV file in the output directory.
    """

    resource_usage: ResourceUsage | None = None
    """
    What the execution cost in wall time, CPU time and peak memory.

    None when the measurement was unavailable,
    or when the result predates this field.
    """

    def __repr__(self) -> str:
        # The default repr includes the definition's dataset tables, which run to many lines
        return (
            f"<ExecutionResult {self.definition.execution_slug()} "
            f"successful={self.successful} retryable={self.retryable}>"
        )

    @staticmethod
    def build_from_output_bundle(  # noqa: PLR0913
        definition: ExecutionDefinition,
        *,
        cmec_output_bundle: CMECOutput | dict[str, Any],
        cmec_metric_bundle: CMECMetric | dict[str, Any],
        series: Sequence[SeriesMetricValue] = tuple(),
        provenance: ExecutionProvenance | None = None,
        citations: Sequence[CitationEntry] = (),
    ) -> ExecutionResult:
        """
        Build a ExecutionResult from a CMEC output bundle.

        This also writes the execution's PROV document
        ([PROVENANCE_DOCUMENT][climate_ref_core.provenance.PROVENANCE_DOCUMENT])
        and its citations ([CITATIONS_FILE][climate_ref_core.citations.CITATIONS_FILE]),
        and names them in the output bundle's provenance block under ``prov_document`` and ``citations``.
        A failure to write either is logged, and the bundle is written without its key.

        Parameters
        ----------
        definition
            The execution definition.
        cmec_output_bundle
            An output bundle in the CMEC format.
        cmec_metric_bundle
            An diagnostic bundle in the CMEC format.
        series
            Series metric values extracted from the execution.
        provenance
            The execution's provenance, for providers that add their own records.

            When None, the document holds the execution definition and the steps in the step log.
            Either way, a ``build-result`` step that used the outputs the bundle names
            and generated the bundles is added, unless the caller already added one;
            it is ``rebuild-result`` when the run wrote to another output fragment, as on reingest
            (see [build_step][climate_ref_core.provenance.ExecutionProvenance.build_step]).
        citations
            Entries the provider adds to the execution's citations,
            such as the references a tool reports itself.

            The citations always hold the software the provenance credits
            ([ExecutionProvenance.cited][climate_ref_core.provenance.ExecutionProvenance.cited]:
            what produced data, or the wrapper and climate-ref that built the result
            when no logged step produced data)
            and the references the provider and the diagnostic declare
            (see [execution_citations][climate_ref_core.citations.execution_citations]).

        Returns
        -------
        :
            A prepared ExecutionResult object.
            The output bundle will be written to the output directory.
        """
        if isinstance(cmec_output_bundle, dict):
            cmec_output = CMECOutput.model_validate(cmec_output_bundle)
        else:
            cmec_output = cmec_output_bundle

        if isinstance(cmec_metric_bundle, dict):
            cmec_metric = CMECMetric.model_validate(cmec_metric_bundle)
        else:
            cmec_metric = cmec_metric_bundle

        definition.to_output_path(filename=None).mkdir(parents=True, exist_ok=True)

        output_filename = OUTPUT_BUNDLE_FILENAME
        metric_filename = METRIC_BUNDLE_FILENAME
        series_filename = SERIES_FILENAME

        artefacts = _write_provenance_artefacts(
            definition,
            cmec_output,
            provenance,
            bundles=BUNDLE_FILENAMES,
            citations=citations,
        )
        if artefacts:
            cmec_output = cmec_output.model_copy(
                update={"provenance": cmec_output.provenance.model_copy(update=artefacts)}
            )

        cmec_output.dump_to_json(definition.to_output_path(output_filename))
        cmec_metric.dump_to_json(definition.to_output_path(metric_filename))
        SeriesMetricValue.dump_to_json(definition.to_output_path(series_filename), series)

        # We are using relative paths for the output files for portability of the results
        return ExecutionResult(
            definition=definition,
            output_bundle_filename=pathlib.Path(output_filename),
            metric_bundle_filename=pathlib.Path(metric_filename),
            series_filename=pathlib.Path(series_filename),
            successful=True,
        )

    @staticmethod
    def build_from_failure(definition: ExecutionDefinition, *, retryable: bool = False) -> ExecutionResult:
        """
        Build a failed diagnostic result.

        Parameters
        ----------
        definition
            The execution definition.
        retryable
            Whether the failure is retryable.

            System-level failures (OOM, disk full, process killed) are retryable
            because running again may succeed.
            Diagnostic logic errors are not retryable.
        """
        return ExecutionResult(
            output_bundle_filename=None,
            metric_bundle_filename=None,
            successful=False,
            retryable=retryable,
            definition=definition,
        )

    def to_output_path(self, filename: str | pathlib.Path | None) -> pathlib.Path:
        """
        Get the absolute path for a file in the output directory

        Parameters
        ----------
        filename
            Name of the file to get the full path for

            If None the path to the output bundle will be returned

        Returns
        -------
        :
            Full path to the file in the output directory
        """
        return self.definition.to_output_path(filename)

    def as_relative_path(self, filename: pathlib.Path | str) -> pathlib.Path:
        """
        Get the relative path of a file in the output directory

        Parameters
        ----------
        filename
            Path to a file in the output directory

            If this is an absolute path, it will be converted to a relative path within the output directory.

        Returns
        -------
        :
            Relative path to the file in the output directory
        """
        return self.definition.as_relative_path(filename)


def _add_output_roles(
    provenance: ExecutionProvenance, cmec_output: CMECOutput, bundles: Sequence[str]
) -> None:
    """
    Type the outputs by their role: the bundle's figures, its other outputs and the bundles themselves.

    Figures (``plots``) are [FIGURE][climate_ref_core.provenance.FIGURE] and
    [RESULT_DATA][climate_ref_core.provenance.RESULT_DATA],
    and ``data``, ``html`` and the bundles are [RESULT_DATA][climate_ref_core.provenance.RESULT_DATA].
    """
    for filename in cmec_output.output_filenames((OutputCV.PLOTS.value,)):
        provenance.add_types(filename, RESULT_DATA, FIGURE)
    for filename in [*cmec_output.output_filenames((OutputCV.DATA.value, OutputCV.HTML.value)), *bundles]:
        provenance.add_types(filename, RESULT_DATA)


def _write_provenance_artefacts(
    definition: ExecutionDefinition,
    cmec_output: CMECOutput,
    provenance: ExecutionProvenance | None,
    *,
    bundles: Sequence[str],
    citations: Sequence[CitationEntry] = (),
) -> dict[str, str]:
    """
    Write the files that describe how an execution's outputs were made and whom to credit for them.

    Each file is written independently, and a failure is logged rather than raised,
    so that it never fails the execution.

    Parameters
    ----------
    definition
        The execution definition.
    cmec_output
        The output bundle, whose outputs the build step used.
    provenance
        The provenance built by the caller, or None to build the default document.
    bundles
        Filenames of the bundles the build step generates.
    citations
        Entries the provider adds to the citations.

    Returns
    -------
    :
        Keys of the output bundle's provenance block mapped to the files written,
        relative to the output directory.
    """
    artefacts: dict[str, str] = {}
    try:
        if provenance is None:
            provenance = ExecutionProvenance(definition)
            provenance.add_logged_steps()
        if provenance.build_step not in provenance.steps:
            provenance.add_build_step(cmec_output, bundles)
        _add_output_roles(provenance, cmec_output, bundles)
        artefacts[OutputCV.PROV_DOCUMENT.value] = provenance.write()
    except Exception:
        # The message names the directory, since an incomplete definition may be the cause
        log_provenance_failure(f"Could not write the provenance document in {definition.output_directory}")
    try:
        # The software the provenance credits, so the two always agree
        if provenance is not None:
            cited = provenance.cited
        else:
            # No document could be built; the wrapper and climate-ref still built the result
            cited = {provider_agent(definition.diagnostic.provider), ref_agent()}
        entries = execution_citations(definition, cited, citations)
        artefacts[OutputCV.CITATIONS.value] = write_citations(definition.output_directory, entries)
    except Exception:
        log_provenance_failure(f"Could not write the citations in {definition.output_directory}")
    return artefacts


@frozen(hash=True)
class DataRequirement:
    """
    Definition of the input datasets that a diagnostic requires to run.

    This is used to create groups of datasets.
    Each group will result in an execution of the diagnostic
    and defines the input data for that execution.

    The data catalog is filtered according to the `filters` field,
    then grouped according to the `group_by` field,
    and then each group is checked that it satisfies the `constraints`.
    Each such group will be processed as a separate execution of the diagnostic.
    """

    source_type: SourceDatasetType
    """
    Type of the source dataset (CMIP6, CMIP7 etc)
    """

    filters: tuple[FacetFilter, ...]
    """
    Filters to apply to the data catalog of datasets.

    This is used to reduce the set of datasets to only those that are required by the diagnostic.

    Each FacetFilter contains one or more facet values that must all be satisfied
    for a dataset to match that filter. The overall selection keeps any dataset
    that matches at least one of the provided filters.

    If no filters are specified, all datasets in the data catalog are used.
    """

    group_by: tuple[str, ...] | None
    """
    The fields to group the datasets by.

    This group by operation is performed after the data catalog is filtered according to `filters`.
    Each group will contain a unique combination of values from the metadata fields,
    and will result in a separate execution of the diagnostic.
    If `group_by=None`, all datasets will be processed together as a single execution.

    The unique values of the group by fields are used to create a unique key for the diagnostic execution.
    Changing the value of `group_by` may invalidate all previous diagnostic executions.
    """

    constraints: tuple[GroupConstraint, ...] = field(factory=tuple)
    """
    Constraints that must be satisfied when executing a given diagnostic run

    All of the constraints must be satisfied for a given group to be run.
    Each filter is applied iterative to a set of datasets to reduce the set of datasets.
    This is effectively an AND operation.
    """

    fallback_source_types: tuple[SourceDatasetType, ...] = field(factory=tuple)
    """
    Source types that may supply this requirement when ``source_type`` does not hold the dataset.

    A dataset present under ``source_type`` always wins,
    and the data is delivered under ``source_type`` whichever collection it came from.
    """

    def apply_filters(self, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Apply filters to a DataFrame-based data catalog.

        Parameters
        ----------
        data_catalog
            DataFrame to filter.
            Each column contains a facet

        Returns
        -------
        :
            Filtered data catalog
        """
        import pandas as pd  # noqa: PLC0415

        if not self.filters or any(not f.facets for f in self.filters):
            return data_catalog

        select = pd.Series(False, index=data_catalog.index)
        for facet_filter in self.filters:
            values = {}
            for facet, value in facet_filter.facets.items():
                clean_value = value if isinstance(value, tuple) else (value,)

                if facet not in data_catalog.columns:
                    raise KeyError(
                        f"Facet {facet!r} not in data catalog columns: {data_catalog.columns.to_list()}"
                    )
                values[facet] = clean_value

            select |= data_catalog[list(values)].isin(values).all(axis="columns")

        return data_catalog[select]


@runtime_checkable
class AbstractDiagnostic(Protocol):
    """
    Interface for the calculation of a diagnostic.

    This is a very high-level interface to provide maximum scope for the diagnostic packages
    to have differing assumptions about how they work.
    The configuration and output of the diagnostic should follow the
    Earth System Metrics and Diagnostics Standards formats as much as possible.

    A diagnostic can be executed multiple times,
    each time targeting a different group of input data.
    The groups are determined using the grouping the data catalog according to the `group_by` field
    in the `DataRequirement` object using one or more metadata fields.
    Each group must conform with a set of constraints,
    to ensure that the correct data is available to run the diagnostic.
    Each group will then be processed as a separate execution of the diagnostic.

    See (cmip_ref_example.example.ExampleDiagnostic)[] for an example implementation.
    """

    name: str
    """
    Name of the diagnostic being run

    This should be unique for a given provider,
    but multiple providers can implement the same diagnostic.
    """

    slug: str
    """
    Unique identifier for the diagnostic.

    Defaults to the name of the diagnostic in lowercase with spaces replaced by hyphens.
    """

    data_requirements: Sequence[DataRequirement] | Sequence[Sequence[DataRequirement]]
    """
    Description of the required datasets for the current diagnostic

    This information is used to filter the a data catalog of both model and/or observation datasets
    that are required by the diagnostic.

    A diagnostic may specify either a single set of requirements (i.e. a list of `DataRequirement`'s),
    or multiple sets of requirements (i.e. a list of lists of `DataRequirement`'s).
    Each of these sets of requirements will be processed separately which is effectively an OR operation
    across the sets of requirements.

    Any modifications to the input data will new diagnostic calculation.
    """

    facets: tuple[str, ...]
    """
    Facets that are used to describe the values produced by this metric.

    These facets represent the dimensions that can be used to uniquely identify a metric value.
    Each metric value should have a unique set of keys for the dimension (this isn't checked).
    A faceted search can then be performed on these facets.

    These facets must be present in the controlled vocabulary otherwise a `KeyError` exception
    is raised.
    """

    series: Sequence[SeriesDefinition]
    """
    Definition of the series that are produced by the diagnostic.
    """

    provider: DiagnosticProvider
    """
    The provider that provides the diagnostic.
    """

    test_data_spec: TestDataSpecification | None
    """
    Optional specification of test data and test cases for this diagnostic.

    If provided, defines how to fetch test data from ESGF
    and what test cases are available for testing this diagnostic.
    """

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Execute the diagnostic on the given configuration.

        The implementation of this method is left to the diagnostic providers.
        The results should be written to the output directory of the execution definition.
        These are later used to build the output bundle and the diagnostic bundle.

        This may occur in a separate process (or python environment in the case of a `CommandLineDiagnostic`).

        Parameters
        ----------
        definition
            The configuration to run the diagnostic on.
        """
        ...

    def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult:
        """
        Build the result from running the diagnostic on the given configuration.

        This can be replayed later to build the result from the output execution.

        Parameters
        ----------
        definition
            The configuration to run the diagnostic on.

        Returns
        -------
        :
            The result of running the diagnostic.
        """
        ...


class Diagnostic(AbstractDiagnostic):
    """
    Interface for the calculation of a diagnostic.

    This is a very high-level interface to provide maximum scope for the diagnostic packages
    to have differing assumptions.
    The configuration and output of the diagnostic should follow the
    Earth System Metrics and Diagnostics Standards formats as much as possible.

    A diagnostic can be executed multiple times,
    each time targeting a different group of input data.
    The groups are determined using the grouping the data catalog according to the `group_by` field
    in the `DataRequirement` object using one or more metadata fields.
    Each group must conform with a set of constraints,
    to ensure that the correct data is available to run the diagnostic.
    Each group will then be processed as a separate execution of the diagnostic.

    See (climate_ref_example.example.ExampleDiagnostic)[] for an example implementation.
    """

    version: int = 1
    """
    Diagnostic version.

    Bump when the diagnostic's results change in a way that requires recomputation
    (algorithm tweaks, bug fixes, data-requirement changes).
    The value is append-only: always increment, never reuse a previous number.

    Existing diagnostics inherit ``version = 1`` implicitly.
    """

    series: Sequence[SeriesDefinition] = tuple()
    files: Sequence[FileDefinition] = tuple()
    test_data_spec: TestDataSpecification | None = None

    references: tuple[str, ...] = ()
    """
    DOIs of the papers that describe this diagnostic's method, cited by each of its executions.

    List here what is specific to the diagnostic;
    papers about the provider's tool as a whole belong in
    [DiagnosticProvider.references][climate_ref_core.providers.DiagnosticProvider.references].
    They are written to the execution's citations (see [climate_ref_core.citations]).
    """

    reconstruction_inputs: tuple[str, ...] = ()
    """
    Extra output globs to persist into the regression baseline, beyond the files the
    CMEC output bundle references.

    :meth:`build_execution_result` for some providers re-derives the bundle by re-scanning raw
    execution artefacts (e.g. ESMValTool ``diagnostic_provenance.yml`` or the PMP driver's ``*_cmec.json``)
    that the native set (:func:`~climate_ref_core.regression.capture.native_output_files`)
    would otherwise exclude.
    Declaring those globs here makes them part of the persisted baseline,
    so a ``replay`` can rebuild the bundle from the stored native set alone.

    Patterns are relative to the execution output directory (see :meth:`pathlib.Path.glob`).
    The copied files are sanitised for portability like every other text artefact.
    """

    def __init__(self) -> None:
        super().__init__()
        self._provider: DiagnosticProvider | None = None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"

    def full_slug(self) -> str:
        """
        Full slug that describes the diagnostic

        This is a combination of the provider slug and the diagnostic slug.
        """
        return f"{self.provider.slug}/{self.slug}"

    @property
    def provider(self) -> DiagnosticProvider:
        """
        The provider that provides the diagnostic.
        """
        if self._provider is None:
            msg = f"Please register {self} with a DiagnosticProvider before using it."
            raise ValueError(msg)
        return self._provider

    @provider.setter
    def provider(self, value: DiagnosticProvider) -> None:
        self._provider = value

    def run(self, definition: ExecutionDefinition, *, capture_regression: bool = False) -> ExecutionResult:
        """
        Run the diagnostic on the given configuration.

        This executes the diagnostic and builds the result from the output bundle.
        The provenance step log of an earlier run into the same output directory is removed first,
        so the result's provenance holds only this run's steps
        (see [climate_ref_core.provenance.clear_step_log]),
        and a new log is started with a new run UUID and the output fragment
        (see [climate_ref_core.provenance.start_run]).
        If ``execute`` logs no step, an ``execute`` step is logged for it
        (see [climate_ref_core.provenance.execute_step]).

        Parameters
        ----------
        definition
            The configuration to run the diagnostic on.
        capture_regression
            When True, call :meth:`prepare_regression_output` between execute
            and build so the native output is normalised for deterministic regression capture.

            Used only by the test-case runner.
        """
        # Start with an empty step log, so a rerun into an existing directory does not
        # carry the earlier run's steps into this run's provenance
        clear_step_log(definition.output_directory)
        start_run(definition.output_directory, definition.output_fragment().as_posix())

        # Execute the diagnostic
        # This may be run in a separate process (or python environment)
        with execute_step(definition):
            self.execute(definition)

        if capture_regression:
            self.prepare_regression_output(definition)

        # Build the result from the output bundle
        return self.build_execution_result(definition)

    def prepare_regression_output(self, definition: ExecutionDefinition) -> None:
        """
        Normalise native output for deterministic regression capture.

        Hook called by :meth:`run` (only when ``capture_regression=True``) *between*
        :meth:`execute` and :meth:`build_execution_result`,
        allowing a provider to remove avoidable non-determinism (e.g. timestamped directory names)
        before the output bundle is built and captured as a baseline.

        Normal execution (``capture_regression=False``, the default) does not call it,
        so it must only be used for regression-capture concerns.

        The default implementation does nothing.

        Parameters
        ----------
        definition
            The configuration the diagnostic was run on.
        """


class CommandLineDiagnostic(Diagnostic):
    """
    Diagnostic that can be run from the command line.
    """

    provider: CommandLineDiagnosticProvider

    provenance_tracks_outputs: ClassVar[bool] = True
    """
    Whether every file the command creates or changes in the output directory is recorded as its output.

    Set this to False for tools that describe their outputs better in their own provenance records.
    """

    tool_packages: ClassVar[tuple[str, ...]] = ()
    """
    Distributions of the tool the command runs, such as ``("pcmdi_metrics",)``.

    Their versions and git commits are read from the environment the command runs in,
    and the environment's snapshot lists their direct dependencies
    (see [climate_ref_core.software_environment]).
    """

    def build_cmd(self, definition: ExecutionDefinition) -> Iterable[str]:
        """
        Build the command to run the diagnostic on the given configuration.

        Parameters
        ----------
        definition
            The configuration to run the diagnostic on.

        Returns
        -------
        :
            A command that can be run with :func:`subprocess.run`.
        """
        return []

    def tool_activity_name(self, definition: ExecutionDefinition, cmd: Sequence[str]) -> str | None:
        """
        Return the name of the tool activity that runs the command, such as ``pmp/enso_driver``.

        With a name, the ``run-provider`` step records the command,
        and the tool's run is an activity of its own
        (see [tool_activity][climate_ref_core.provenance.tool_activity]),
        associated with the tool, that used the input files and the environment
        and generated the outputs.
        Without one, the default, the ``run-provider`` step itself used the inputs and generated the outputs.

        Parameters
        ----------
        definition
            The configuration the command runs on.
        cmd
            The command.
        """
        return None

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Run the diagnostic on the given configuration.

        The command is logged as the ``run-provider`` provenance step
        (see [climate_ref_core.provenance.provenance_step]),
        and its run as the tool activity :meth:`tool_activity_name` names, if any,
        which used every input file and the environment the provider runs commands in.

        Parameters
        ----------
        definition
            The configuration to run the diagnostic on.
        """
        cmd = list(self.build_cmd(definition))
        self._run_command(definition, cmd, step_name=RUN_PROVIDER_STEP, used=input_paths(definition))

    def _run_command(
        self,
        definition: ExecutionDefinition,
        cmd: Sequence[str],
        *,
        step_name: str,
        used: Sequence[str],
        generated: Sequence[str] = (),
    ) -> ActivityRecord:
        """
        Run a command as a REF step, with its run as the tool activity :meth:`tool_activity_name` names.

        The step (see [climate_ref_core.provenance.provenance_step]) records the command
        as its ``command`` parameter and generated ``generated``, such as files the REF wrote for the command.
        The tool activity used ``used`` and the environment the provider runs commands in,
        with the versions and commits of :attr:`tool_packages`,
        and generated every file the command wrote, unless :attr:`provenance_tracks_outputs` is False.
        Without a name the step itself used ``used`` and generated what the command wrote.
        :meth:`describe_run` is then called with the activity, or the step.

        Parameters
        ----------
        definition
            The configuration the command runs on.
        cmd
            The command.
        step_name
            Name of the step, such as ``run-provider``.
        used
            Files the command reads, as for
            [ActivityRecord.used][climate_ref_core.provenance.ActivityRecord.used].
        generated
            Files the step wrote for the command, relative to the output directory.

        Returns
        -------
        :
            The tool activity, or the step without one, once its block ended,
            so that its paths are relative to the output directory.
        """
        name = self.tool_activity_name(definition, cmd)
        with provenance_step(
            definition,
            step_name,
            agent=provider_agent(self.provider),
            track_outputs=self.provenance_tracks_outputs and name is None,
        ) as step:
            step.parameters["command"] = shlex.join(cmd)
            step.generated = list(generated)
            if name is None:
                step.used = list(used)
                self.provider.run(cmd)
                self._describe_run(definition, step)
                return step
            with tool_activity(
                definition,
                step,
                name,
                tools=self.tool_packages,
                environment=self.provider.software_environment(self.tool_packages),
                track_outputs=self.provenance_tracks_outputs,
            ) as activity:
                activity.used = list(used)
                self.provider.run(cmd)
                self._describe_run(definition, activity)
        return activity

    def _describe_run(self, definition: ExecutionDefinition, activity: ActivityRecord) -> None:
        try:
            self.describe_run(definition, activity)
        except Exception:
            log_provenance_failure(f"Could not describe the run of {definition.execution_slug()!r}")

    def describe_run(self, definition: ExecutionDefinition, step: ActivityRecord) -> None:
        """
        Add what only the finished command tells to its provenance.

        Called by :meth:`execute` after the command succeeded, while the activity is open,
        with the tool activity, or with the ``run-provider`` step when there is none,
        for example to record the tools the command ran
        ([ActivityRecord.tools][climate_ref_core.provenance.ActivityRecord.tools])
        and the commits they were installed from
        ([ActivityRecord.commits][climate_ref_core.provenance.ActivityRecord.commits]).
        A failure is logged and does not fail the execution.
        The default implementation does nothing.

        Parameters
        ----------
        definition
            The configuration the command ran on.
        step
            The tool activity, or the ``run-provider`` step.
        """

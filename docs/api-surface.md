# climate-ref-core Public API Surface

This document catalogues the public API of `climate-ref-core` that diagnostic
provider packages depend on. Any breaking change to these interfaces requires
a major version bump and a migration guide.

## Stability Tiers

| Tier            | Meaning                                                |
| --------------- | ------------------------------------------------------ |
| **Stable**      | Covered by semver; breaking changes require major bump |
| **Provisional** | May change in minor releases with deprecation notice   |
| **Internal**    | Prefixed with `_`; no stability guarantee              |

---

## `climate_ref_core.diagnostics` (Stable)

The primary module providers interact with.

| Symbol                  | Kind          | Description                                           |
| ----------------------- | ------------- | ----------------------------------------------------- |
| `Diagnostic`            | Class         | Base class all diagnostics must subclass              |
| `AbstractDiagnostic`    | Protocol      | Protocol defining the diagnostic interface            |
| `CommandLineDiagnostic` | Class         | Base for diagnostics that shell out to CLI tools      |
| `DataRequirement`       | Class (attrs) | Declares what datasets a diagnostic needs             |
| `ExecutionDefinition`   | Class (attrs) | Immutable description of a single execution           |
| `ExecutionResult`       | Class (attrs) | Result of running a diagnostic, with `resource_usage` |
| `ensure_relative_path`  | Function      | Resolve a path relative to root_directory             |
| `OUTPUT_BUNDLE_FILENAME`, `METRIC_BUNDLE_FILENAME`, `SERIES_FILENAME` | Constants | File names of the output, metric and series bundles |

### Key extension points

- Override `Diagnostic.run(definition) -> ExecutionResult`
- Override `Diagnostic.build_execution_result(definition) -> ExecutionResult`
- Set `Diagnostic.data_requirements`, `facets`, `slug`, `name`
- Set `Diagnostic.test_data_spec` for test case support
- Set `DataRequirement.fallback_source_types` to name the collections that may supply a requirement
- Wrap the steps of `execute()` in `provenance_step`, and pass `provenance=` to
  `ExecutionResult.build_from_output_bundle` to add records of your own (see `climate_ref_core.provenance`)
- Set `CommandLineDiagnostic.provenance_tracks_outputs = False` for tools that describe their outputs themselves
- Set `CommandLineDiagnostic.tool_packages` to record a command's run as a tool activity of its `run-provider`
  step, with the versions and git commits of those packages in the environment it ran in; the activity is
  `<provider slug>/<first Python script of the command>`, or `<provider slug>/run` without one
- Pass `citations=` to `ExecutionResult.build_from_output_bundle`, the only way a provider passes citations:
  the papers describing its tool and methods, the references a tool reports itself,
  and the software DOIs of the tools it runs (see `climate_ref_core.citations` below)

---

## `climate_ref_core.providers` (Stable)

| Symbol                          | Kind     | Description                               |
| ------------------------------- | -------- | ----------------------------------------- |
| `DiagnosticProvider`            | Class    | Registry for diagnostics from one package |
| `CommandLineDiagnosticProvider` | Class    | Provider that executes CLI commands       |
| `CondaDiagnosticProvider`       | Class    | Provider that manages a conda environment |
| `import_provider`               | Function | Import a provider by fully qualified name |
| `data_roots`                    | Function | Directories of the data registries and caches, mapped to `registry:` and `cache:` references |

### Key extension points

- Override `DiagnosticProvider.configure(config)` for provider-level setup
- Override `setup_environment(config)`, `fetch_data(config)`, `data_to_ingest(config)`
- Override `validate_setup(config) -> bool`
- Call `provider.register(diagnostic)` to add diagnostics
- Override `DiagnosticProvider.software_environment(tools)` to describe the environment a provider's tools run in

---

## `climate_ref_core.datasets` (Stable)

| Symbol                       | Kind          | Description                                            |
| ---------------------------- | ------------- | ------------------------------------------------------ |
| `SourceDatasetType`          | Enum          | Enum of source types (CMIP6, obs4MIPs, PMPClimatology) |
| `DatasetCollection`          | Class (attrs) | A collection of datasets of one source type            |
| `ExecutionDatasetCollection` | Class (attrs) | Multi-source-type dataset bundle                       |
| `FacetFilter`                | Class (attrs) | Filter datasets by facet values                        |
| `Selector`                   | TypeAlias     | `tuple[tuple[str, str], ...]`                          |

---

## `climate_ref_core.constraints` (Stable)

| Symbol                        | Kind          | Description                                 |
| ----------------------------- | ------------- | ------------------------------------------- |
| `GroupConstraint`             | Protocol      | Interface for dataset grouping constraints  |
| `RequireFacets`               | Class (attrs) | Require specific facet values               |
| `IgnoreFacets`                | Class (attrs) | Exclude datasets matching facets            |
| `AddSupplementaryDataset`     | Class (attrs) | Attach supplementary data to groups         |
| `RequireTimerange`            | Class (attrs) | Require a minimum time range                |
| `RequireContiguousTimerange`  | Class (attrs) | Require contiguous time coverage            |
| `RequireOverlappingTimerange` | Class (attrs) | Require overlapping time ranges             |
| `AddParentDataset`            | Class (attrs) | Add each dataset's parent experiment data   |
| `SelectFirstMember`           | Class (attrs) | Keep one ensemble member per group          |
| `SelectPreferredFacet`        | Class (attrs) | Keep the most preferred of several values   |
| `PartialDateTime`             | Class         | Partial datetime for time range constraints |
| `apply_constraint`            | Function      | Apply a constraint to grouped data          |

---

## `climate_ref_core.executor` (Stable)

| Symbol                | Kind     | Description                                |
| --------------------- | -------- | ------------------------------------------ |
| `Executor`            | Protocol | Interface for execution backends           |
| `execute_locally`     | Function | Run a diagnostic in the current process    |
| `import_executor_cls` | Function | Import an executor by fully qualified name |

---

## `climate_ref_core.provenance` (Provisional)

The public names are those in the package's `__all__`; the others are internal.
Import them from `climate_ref_core.provenance`: its submodules `vocabulary`, `identifiers`, `steplog` and
`document` only organise the code, and which submodule holds a name may change.

Recording steps, for a provider's `execute()` and the library code it calls:

| Symbol                                             | Kind            | Description                                                            |
| -------------------------------------------------- | --------------- | ---------------------------------------------------------------------- |
| `provenance_step`                                  | Context manager | Log a step of an execution to its step log                             |
| `tool_activity`                                    | Context manager | Log a call into a tool as an activity of a step                        |
| `callback_activity`                                | Context manager | Log a call a running tool made back into the REF                       |
| `calling_activity`, `note_used`                    | Functions       | The tool activity that called a callback; record a file an activity used |
| `ActivityRecord`, `ProvenanceStep`, `ToolActivity` | Class (attrs)   | One logged step or tool call: what it used, generated and ran          |
| `current_step`                                     | ContextVar      | The running step, tool activity or callback, for code called inside it |
| `utc_now`, `json_compatible`                       | Functions       | A time as the step log holds it; a value as JSON holds it              |
| `provider_agent`, `ref_agent`                      | Functions       | A provider's wrapper package, or climate-ref, as `name==version`       |
| `input_paths`                                      | Function        | The paths of an execution's input files                                |
| `registry_reference`, `cache_reference`, `package_reference` | Functions | Portable references to files outside the output directory       |
| `clear_step_log`, `start_run`, `execute_step`      | Functions       | What `Diagnostic.run` does around `execute`, for code that overrides it |
| `log_provenance_failure`                           | Function        | Log a failure to record provenance or citations as a warning           |

Building and reading documents, for a provider's `build_execution_result()` and for readers:

| Symbol                                                        | Kind          | Description                                                          |
| ------------------------------------------------------------- | ------------- | -------------------------------------------------------------------- |
| `ExecutionProvenance`                                         | Class         | Builds an execution's PROV document                                  |
| `build_provenance`                                            | Function      | Build a document from the step log with a provider's additions, or None on failure |
| `read_step_log`, `iter_activity_records`                      | Functions     | The logged steps; each step followed by its tool activities and callbacks |
| `input_file_identifiers`                                      | Function      | The identifiers of an execution's input files in its document        |
| `portable_identifier`, `portable_path`                        | Functions     | Identifier of a portable reference; the reference of a path below known roots |
| `encode_local_name`                                           | Function      | Percent-encode a local name for an identifier                        |
| `software_name`, `software_identifier`, `software_attributes` | Functions     | Name, identifier and attributes of a software agent                  |
| `json_value`, `attribute_value`, `ref_label`                  | Functions     | Attribute values (JSON typed `rdf:JSON`) and labels of the REF's activities, as documents hold them |
| `copy_records`, `deduplicated`                                | Functions     | Copy records into another document; merge, deduplicate and sort them |
| `lineage`                                                     | Function      | The part of a document that explains one entity                     |
| `execution_namespaces`, `ExecutionNamespaces`                 | Function, Class (attrs) | The `ref-execution`, `-activity` and `-entity` namespaces of a run |
| `run_of_namespace`                                            | Function      | The run UUID of a `ref-execution` namespace URI                      |

Vocabulary and file names:

| Symbol                                                                    | Kind      | Description                                                       |
| ------------------------------------------------------------------------- | --------- | ----------------------------------------------------------------- |
| `REF`, `PARAMETER`, `DCTERMS`, `SOFTWARE`, `ESGF`, `REGISTRY`, `HANDLE`, `DIAGNOSTIC`, `CACHE`, `PACKAGE` | Namespaces | Terms and identifiers that do not depend on the run |
| `SHARED_NAMESPACES`                                                       | Constant  | Those namespaces, which every document the REF writes declares    |
| `ID_URI`, `EXECUTION_PREFIX`                                              | Constants | Base URI of the REF's identifiers; prefix of the `ref-execution` namespace |
| `FIGURE`                                                                  | Constant  | Type of the figures an output bundle registers                    |
| `DATASET_TYPE`, `SOFTWARE_ENVIRONMENT`, `SETTINGS`, `CALLBACK`            | Constants | Types of datasets, environments, prepared settings and callbacks  |
| `ENVIRONMENT_ROLE`, `CITATION_ATTRIBUTE`, `RDF_JSON`                      | Constants | Role of an environment; attribute holding BibTeX; datatype of JSON values |
| `STEP_LOG`, `PROVENANCE_DOCUMENT`                                         | Constants | File names of the step log and the PROV document                  |
| `RUN_PROVIDER_STEP`, `CALLBACK_SETTINGS`                                  | Constants | Name of the step that runs a command; parameter listing a callback's settings |
| `EXECUTION_REFERENCE`, `CACHE_REFERENCE`                                  | Constants | Prefixes of `execution:` and `cache:` references in a step log    |
| `VERSION_PLACEHOLDER`                                                     | Constant  | Version that regression capture writes over the versions in a step log |

`climate_ref_core.software_environment` (`SoftwareEnvironment`, `conda_environment`, `python_environment`,
`distribution_commit`, `ENVIRONMENT_FILE`) describes the environments tools run in and the commits of installed software.

Provisional because the `ref:` vocabulary of the documents may still grow; it is described in
[Provenance Vocabulary](ns/index.md).
See [Provenance and citations internals](development/provenance-and-citations.md).

---

## `climate_ref_core.citations` (Provisional)

| Symbol                                                   | Kind          | Description                                             |
| -------------------------------------------------------- | ------------- | ------------------------------------------------------- |
| `CitationEntry`                                          | Class (attrs) | One BibTeX entry with the kind of work it credits; `from_doi`, `for_software`, `from_bibtex` make one, `software_doi` reads a software entry's DOI |
| `parse_citations`, `read_citations`                      | Functions     | Read the entries of BibTeX, or of a file                |
| `merge_citations`                                        | Function      | Remove repeated entries, by DOI or key                  |
| `without_esgf_data`                                      | Function      | Leave out entries for data published on ESGF            |
| `split_bibtex`, `bibtex_field`, `set_bibtex_field`       | Functions     | Split BibTeX into entries; read or set a field of one   |
| `normalise_doi`, `doi_key`, `software_key`               | Functions     | A bare DOI; the citation keys of a DOI and of software  |
| `CITATION_KINDS`                                         | Constant      | `software`, `method`, `model-data` and `reference-data` |
| `SOFTWARE`, `METHOD`, `MODEL_DATA`, `REFERENCE_DATA`     | Constants     | Each kind                                               |
| `KIND_FIELD`                                             | Constant      | BibTeX field holding an entry's kind                    |
| `CITATIONS_FILE`                                         | Constant      | File name of an execution's citations, `citations.bib`  |

A provider passes everything it wants cited as `citations=` to `ExecutionResult.build_from_output_bundle`,
in every call, which writes them to `citations.bib` next to the software the provenance credits:

```python
from climate_ref_core.citations import METHOD, CitationEntry

MY_CITATIONS = (
    CitationEntry.from_doi("10.1234/mytool-paper", METHOD),  # the paper describing the tool
    CitationEntry.for_software("mytool", doi="10.5281/zenodo.1234567"),  # its Zenodo concept DOI
)

return ExecutionResult.build_from_output_bundle(
    definition, ..., provenance=provenance, citations=[*tool_reported_entries, *MY_CITATIONS]
)
```

- A method paper is a `CitationEntry.from_doi(doi, METHOD)`.
  Of several entries with the same DOI the first is kept, so list a tool's full entries before bare DOIs.
- A software entry without a version, `CitationEntry.for_software("<name>", doi=...)`, declares the software DOI
  of a tool the provider runs. It is not cited itself: core gives its DOI to each credited version of that tool
  (`software:<name>==<version>`, from the provenance; names compare as Python distribution names do),
  as the entry's `url`, `https://doi.org/<doi>`.
  For software released on Zenodo, give the concept DOI, `10.5281/zenodo.<concept record id>`,
  so `ref citations resolve` can cite the release that ran; otherwise the project's own DOI.
- climate-ref and the provider wrappers `climate-ref-<provider>` are cited with the REF's DOI by core;
  providers do not declare them.

---

## `climate_ref_core.resources` (Provisional)

| Symbol              | Kind            | Description                                            |
| ------------------- | --------------- | ------------------------------------------------------ |
| `measure_resources` | Context manager | Measure wall time, CPU time and peak memory of a block |
| `ResourceUsage`     | Class (attrs)   | Frozen record of what one block of work cost           |
| `ResourceRecorder`  | Class           | Handle yielded by `measure_resources`, holding `usage` |
| `MemorySource`      | TypeAlias       | Provenance of a peak memory figure                     |

Provisional because the set of measured fields is expected to grow as more hosts are covered.
`ExecutionResult.resource_usage` carries a `ResourceUsage` back from the worker,
and defaults to `None`, so a provider that never sets it stays valid.

---

## `climate_ref_core.dataset_registry` (Stable)

| Symbol                     | Kind     | Description                        |
| -------------------------- | -------- | ---------------------------------- |
| `DatasetRegistryManager`   | Class    | Manages named pooch registries     |
| `dataset_registry_manager` | Instance | Singleton registry manager         |
| `fetch_all_files`          | Function | Download all files from a registry |
| `validate_registry_cache`  | Function | Verify cached file checksums       |
| `DATASET_URL`              | Constant | Base URL for dataset downloads     |

---

## `climate_ref_core.testing` (Stable)

| Symbol                     | Kind          | Description                                     |
| -------------------------- | ------------- | ----------------------------------------------- |
| `TestCase`                 | Class (attrs) | A single test case definition                   |
| `TestDataSpecification`    | Class (attrs) | Collection of test cases for a diagnostic       |
| `TestCasePaths`            | Class (attrs) | Path resolver for test case data                |
| `collect_test_case_params` | Function      | Collect pytest parametrize params from provider |
| `load_datasets_from_yaml`  | Function      | Load ExecutionDatasetCollection from YAML       |
| `save_datasets_to_yaml`    | Function      | Save ExecutionDatasetCollection to YAML         |

---

## `climate_ref_core.exceptions` (Stable)

| Symbol                       | Kind  | Description                       |
| ---------------------------- | ----- | --------------------------------- |
| `RefException`               | Class | Base exception for all REF errors |
| `InvalidExecutorException`   | Class | Invalid executor configuration    |
| `InvalidProviderException`   | Class | Invalid provider configuration    |
| `InvalidDiagnosticException` | Class | Invalid diagnostic registration   |
| `ConstraintNotSatisfied`     | Class | Dataset constraint not met        |
| `ResultValidationError`      | Class | Result validation failure         |
| `ExecutionError`             | Class | Execution failure                 |
| `CondaCommandError`          | Class | Conda environment command failure |
| `DiagnosticError`            | Class | Diagnostic runtime error          |
| `TestCaseError`              | Class | Base test case error              |
| `TestCaseNotFoundError`      | Class | Test case not found               |
| `NoTestDataSpecError`        | Class | Diagnostic has no test data spec  |
| `DatasetResolutionError`     | Class | Dataset resolution failure        |

---

## `climate_ref_core.pycmec` (Stable)

Import these from their submodules, eg. `from climate_ref_core.pycmec.metric import CMECMetric`.

| Symbol                     | Kind             | Description                |
| -------------------------- | ---------------- | -------------------------- |
| `metric.CMECMetric`        | Class (Pydantic) | CMEC metric bundle model   |
| `output.CMECOutput`        | Class (Pydantic) | CMEC output bundle model   |
| `controlled_vocabulary.CV` | Class (attrs)    | CMEC controlled vocabulary |

---

## `climate_ref_core.esgf` (Provisional)

| Symbol                  | Kind          | Description                                |
| ----------------------- | ------------- | ------------------------------------------ |
| `ESGFRequest`           | Class (attrs) | ESGF data request specification            |
| `CMIP6Request`          | Class (attrs) | CMIP6-specific ESGF request                |
| `CMIP7Request`          | Class (attrs) | CMIP7-specific ESGF request                |
| `Obs4MIPsRequest`       | Class (attrs) | obs4MIPs-specific ESGF request             |
| `ESGFFetcher`           | Class         | Fetch data from ESGF                       |
| `RegistryRequest`       | Class         | Request for files from a dataset registry  |

---

## `climate_ref_core.source_types` (Stable)

| Symbol              | Kind | Description                                            |
| ------------------- | ---- | ------------------------------------------------------ |
| `SourceDatasetType` | Enum | Canonical source type enum (re-exported from datasets) |

---

## `climate_ref_core.logging` (Stable)

| Symbol               | Kind            | Description                            |
| -------------------- | --------------- | -------------------------------------- |
| `add_log_handler`    | Function        | Add a loguru handler                   |
| `remove_log_handler` | Function        | Remove the default handler             |
| `redirect_logs`      | Context manager | Redirect logs to file during execution |
| `capture_logging`    | Function        | Capture stdlib logging into loguru     |

---

## `climate_ref_core.env` (Internal)

| Symbol                    | Kind     | Description             |
| ------------------------- | -------- | ----------------------- |
| `env`                     | Instance | Environs Env instance   |
| `get_available_cpu_count` | Function | Get available CPU count |

---

## Entry Point Contract

Providers register via `pyproject.toml`:

```toml
[project.entry-points."climate-ref.providers"]
my_provider = "my_package:provider"
```

The `provider` attribute must be a `DiagnosticProvider` instance.

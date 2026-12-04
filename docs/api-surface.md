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

### Key extension points

- Override `Diagnostic.run(definition) -> ExecutionResult`
- Override `Diagnostic.build_execution_result(definition) -> ExecutionResult`
- Set `Diagnostic.data_requirements`, `facets`, `slug`, `name`
- Set `Diagnostic.test_data_spec` for test case support
- Set `DataRequirement.fallback_source_types` to name the collections that may supply a requirement
- Wrap the steps of `execute()` in `provenance_step`, and pass `provenance=` to
  `ExecutionResult.build_from_output_bundle` to add records of your own (see `climate_ref_core.provenance`)
- Set `CommandLineDiagnostic.provenance_tracks_outputs = False` for tools that describe their outputs themselves
- Set `CommandLineDiagnostic.tool_packages` and override `tool_activity_name(definition, cmd)`
  to record a command's run as a tool activity of its `run-provider` step
- Override `CommandLineDiagnostic.describe_run(definition, step)` to add the tools a command ran,
  with their versions and git commits, to its tool activity (or its `run-provider` step)
- Set `Diagnostic.references` to the DOIs of the papers behind a diagnostic's method,
  and pass `citations=` to `ExecutionResult.build_from_output_bundle` to add references a tool reports itself
  (see `climate_ref_core.citations`)

---

## `climate_ref_core.providers` (Stable)

| Symbol                          | Kind     | Description                               |
| ------------------------------- | -------- | ----------------------------------------- |
| `DiagnosticProvider`            | Class    | Registry for diagnostics from one package |
| `CommandLineDiagnosticProvider` | Class    | Provider that executes CLI commands       |
| `CondaDiagnosticProvider`       | Class    | Provider that manages a conda environment |
| `import_provider`               | Function | Import a provider by fully qualified name |

### Key extension points

- Override `DiagnosticProvider.configure(config)` for provider-level setup
- Override `setup_environment(config)`, `fetch_data(config)`, `data_to_ingest(config)`
- Override `validate_setup(config) -> bool`
- Call `provider.register(diagnostic)` to add diagnostics
- Set `DiagnosticProvider.references` to the DOIs of the papers that describe the provider's tool
- Override `DiagnosticProvider.provenance_roots()` to map more software or data directories to portable references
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

| Symbol                            | Kind            | Description                                              |
| --------------------------------- | --------------- | -------------------------------------------------------- |
| `provenance_step`                 | Context manager | Log a step of an execution to its step log               |
| `tool_activity`                   | Context manager | Log a call into a tool as an activity of a step          |
| `ProvenanceStep`, `ToolActivity`  | Class (attrs)   | One logged step or tool call: what it used and generated |
| `current_step`                    | ContextVar      | The running step or tool call, for code called inside it |
| `provider_agent`                  | Function        | A provider's wrapper package as `name==version`          |
| `clear_step_log`                  | Function        | Remove a step log so a new run starts with an empty one  |
| `start_run`, `read_run_uuid`      | Functions       | Start a step log with a new run UUID, and read it back   |
| `execution_namespaces`            | Function        | The `ref-execution`, `-activity`, `-entity` namespaces   |
| `ExecutionProvenance`             | Class           | Builds an execution's PROV document                      |
| `lineage`                         | Function        | The part of a document that explains one entity          |
| `encode_local_name`               | Function        | Percent-encode a local name for an identifier            |
| `portable_identifier`             | Function        | Identifier of a portable reference such as `registry:`   |
| `STEP_LOG`, `PROVENANCE_DOCUMENT` | Constants       | File names of the step log and the PROV document         |

`climate_ref_core.software_environment` (`SoftwareEnvironment`, `conda_environment`, `python_environment`,
`distribution_commit`, `ENVIRONMENT_FILE`) describes the environments tools run in and the commits of installed software.

Provisional because the `ref:` vocabulary of the documents may still grow.
See [Provenance and citations internals](development/provenance-and-citations.md).

---

## `climate_ref_core.citations` (Provisional)

| Symbol              | Kind          | Description                                             |
| ------------------- | ------------- | ------------------------------------------------------- |
| `CitationEntry`     | Class (attrs) | One BibTeX entry with the kind of work it credits       |
| `parse_citations`   | Function      | Read the entries of BibTeX                              |
| `merge_citations`   | Function      | Remove repeated entries, by DOI or key                  |
| `without_esgf_data` | Function      | Leave out entries for data published on ESGF            |
| `CITATION_KINDS`    | Constant      | `software`, `method`, `model-data` and `reference-data` |
| `CITATIONS_FILE`    | Constant      | File name of an execution's citations, `citations.bib`  |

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

# climate-ref-core Public API Surface

This page lists the public interfaces that diagnostic providers use in `climate-ref-core`.
Any breaking change to these interfaces requires a major version bump and a migration guide.

Note that the package versions are still pre-1.0 so this is not yet in effect.
We will document any breaking changes to help users migrate,
but will be reworking the public interfaces to make it clearer what is public.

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

---

## `climate_ref_core.catalog` (Stable)

`Catalog` groups file metadata by source, such as CMIP6 or obs4MIPs.
In `execute(definition)`, `definition.datasets` lists the files REF selected for that run.
See [Find the files for one run](how-to-guides/adding_custom_diagnostics.md#find-the-files-for-one-run).

| Task | Method |
| --- | --- |
| Build a catalog from one pandas DataFrame per source | `Catalog.from_frames(frames)` |
| Choose sources and filter files by metadata | `catalog.select("cmip6").filter(variable_id="tas")` |
| Get a copy of the file metadata for one source | `catalog.to_pandas("cmip6")` |
| Keep the selected rows independently of the database | `catalog.materialize()` |
| Save or load a list of files and dataset versions | `catalog.save(path)`, `Catalog.load(path)` |
| Find local copies of the files in a saved catalog | `catalog.resolve(locate)` |

`Catalog`, `DatasetCollection` and the `CatalogSource` protocol are the public names in `climate_ref_core.catalog`.
The modules beneath it (`_model`, `_io`, `_times`) are internal.

These behaviours are part of the interface:

- A source is named by a `SourceDatasetType` or its string value.
- A catalog has one row per file. Repeated rows and pinned dataset versions are kept.
- `filter` keeps rows that match every facet given. A source without that column is left unfiltered.
- `to_pandas` returns a copy, so changing it does not change the catalog.
- `materialize` does not open any data file.
- `save` writes no local paths. The file it writes is described in [Catalog file format](background/catalog-format.md).

### Compatibility

Some existing providers use an older interface that will be removed in future.
New code should use the methods above.

| Symbol | Notes |
| --- | --- |
| `catalog[source]`, `source in catalog`, iteration, `keys()`, `values()`, `items()` | Mapping access to one `DatasetCollection` per source |
| `catalog.hash`, `catalog.selectors` | The identifier of the selection and the facets that defined it |
| `DatasetCollection` | `datasets`, `slug_column`, `selector`, `selector_dict()` and `to_pandas()` |
| `DatasetCollection.datasets` and pandas attribute forwarding, e.g. `collection.path` | Returns the underlying DataFrame, not a copy. Do not modify it |

---

## `climate_ref_core.datasets` (Stable)

| Symbol                       | Kind          | Description                                            |
| ---------------------------- | ------------- | ------------------------------------------------------ |
| `SourceDatasetType`          | Enum          | Enum of source types (CMIP6, obs4MIPs, PMPClimatology) |
| `DatasetCollection`          | Deprecated    | Moved to `climate_ref_core.catalog`. Removed in 0.23.0 |
| `ExecutionDatasetCollection` | Deprecated    | Previous name for `climate_ref_core.catalog.Catalog`. Removed in 0.23.0 |
| `FacetFilter`                | Class (attrs) | Filter datasets by facet values                        |
| `Selector`                   | TypeAlias     | `tuple[tuple[str, str], ...]`                          |

---

## `climate_ref_core.constraints` (Stable)

Import these names from `climate_ref_core.constraints`. Its submodules are internal.

| Symbol                        | Kind          | Description                                        |
| ----------------------------- | ------------- | -------------------------------------------------- |
| `GroupConstraint`             | Protocol      | Interface for dataset grouping constraints         |
| `ExplainingConstraint`        | ABC           | Base class for constraints that explain rejections |
| `ConstraintResult`            | Class (attrs) | Surviving rows and the reasons for any rejections  |
| `ConstraintFailure`           | Class (attrs) | Why a constraint rejected one subgroup             |
| `RequireFacets`               | Class (attrs) | Require specific facet values                      |
| `IgnoreFacets`                | Class (attrs) | Exclude datasets matching facets                   |
| `AddSupplementaryDataset`     | Class (attrs) | Attach supplementary data to groups                |
| `RequireTimerange`            | Class (attrs) | Require a minimum time range                       |
| `RequireContiguousTimerange`  | Class (attrs) | Require contiguous time coverage                   |
| `RequireOverlappingTimerange` | Class (attrs) | Require overlapping time ranges                    |
| `AddParentDataset`            | Class (attrs) | Add each dataset's parent experiment data          |
| `SelectFirstMember`           | Class (attrs) | Keep one ensemble member per group                 |
| `SelectPreferredFacet`        | Class (attrs) | Keep the most preferred of several values          |
| `SelectSingleGrid`            | Class (attrs) | Keep one grid per variable                         |
| `GridPreference`              | Protocol      | Interface for choosing one of several grids        |
| `PreferNativeGrid`            | Class (attrs) | Prefer the native grid, then the finest            |
| `PartialDateTime`             | Class         | Partial datetime for time range constraints        |
| `apply_constraint`            | Function      | Apply a constraint to grouped data                 |

---

## `climate_ref_core.executor` (Stable)

| Symbol                | Kind     | Description                                |
| --------------------- | -------- | ------------------------------------------ |
| `Executor`            | ABC      | Base class for execution backends          |
| `execute_locally`     | Function | Run a diagnostic in the current process    |
| `import_executor_cls` | Function | Import an executor by fully qualified name |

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
| `load_datasets_from_yaml`  | Function      | Load a catalog plus its local-paths sidecar     |
| `save_datasets_to_yaml`    | Function      | Save a catalog plus its local-paths sidecar     |

---

## `climate_ref_core.exceptions` (Stable)

| Symbol                       | Kind  | Description                       |
| ---------------------------- | ----- | --------------------------------- |
| `RefException`               | Class | Base exception for all REF errors |
| `InvalidExecutorException`   | Class | Invalid executor configuration    |
| `InvalidProviderException`   | Class | Invalid provider configuration    |
| `InvalidDiagnosticException` | Class | Invalid diagnostic registration   |
| `ConstraintNotSatisfied`     | Class | Dataset constraint not met        |
| `ConstraintRuleError`        | Class | Constraint returned invalid rows  |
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

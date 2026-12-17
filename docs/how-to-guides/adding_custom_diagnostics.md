# Adding Custom Diagnostics

/// admonition | Caveat
    type: warning

This workflow is currently untested,
as the core development team focuses on Assessment Fast Track providers.
If you add custom diagnostics, please contribute improvements to this documentation or even better open-source your provider package.

///

The REF delegates all calculations to diagnostic providers.
To add your own diagnostics, you must create a provider package
and implement one or more classes based on the [Diagnostic][climate_ref_core.diagnostics.AbstractDiagnostic] protocol.

This protocol defines the interface that all diagnostics must implement, including:

- `slug`: A unique identifier for the diagnostic.
- `name`: A human-readable name for the diagnostic.
- `data_requirements`: A collection of data requirements needed to run the diagnostic.
- `facets`: The facets that this diagnostic provides metric values for.
- `def execute(self, definition: ExecutionDefinition) -> None`:
  The method that executes the diagnostic logic, taking an `ExecutionDefinition` object as input.
- `def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult`:
  The method that builds the execution result, returning an `ExecutionResult` object.

## Working with diagnostic inputs

`definition.datasets` is a `climate_ref_core.catalog.Catalog`. The same operations work
on a fixture created with `Catalog.from_frames({"cmip6": frame})`. Use the versioned
`instance_id` and file path to identify a local file. Pandas index labels are disposable.

```python
from pathlib import Path

from climate_ref_core.catalog import Catalog

models = definition.datasets.select("cmip6").filter(variable_id=["tas", "pr"])
frame = models.to_pandas()  # A copy for the diagnostic
snapshot = Path("inputs.yaml")
definition.datasets.materialize().save(snapshot)
offline = Catalog.load(snapshot)
```

`select` restricts sources. `filter` keeps rows matching every supplied facet present
in that source. Select a source before filtering when other sources lack that facet.
Existing providers can still use `definition.datasets["cmip6"].datasets` and import
`ExecutionDatasetCollection` as an alias for `Catalog`.

In REF, `climate_ref.data_catalog.catalog_from_database(config, db)` loads metadata
on demand. Lazy sources reject filters on fields that require file reads, such as
`calendar` for CMIP6. Filter on these fields only once the metadata is available in a frame.

`materialize()` captures the selected rows, including any inputs added by constraints.
It does not copy data files or open them to resolve missing metadata.
A YAML or JSON snapshot omits local paths and loads without searching for newer versions.
To bind it to local files, call `offline.resolve(locate)`.
Supply a function taking the origin source type, dataset identifier and filename and
returning a local `Path`. Missing files and ambiguous references raise errors.

## 1. Scaffold a new provider

Use the [climate-ref-example](https://github.com/Climate-REF/climate-ref/tree/main/packages/climate-ref-example) package as a template:

```bash
cp -r packages/climate-ref-example packages/climate-ref-myprovider
sed -i '' 's/climate_ref_example/climate_ref_myprovider/g' packages/climate-ref-myprovider/**/*.py
```

Rename modules and `pyproject.toml` metadata to match your provider name (e.g., `climate_ref_myprovider`).

## 2. Provider dependencies

You can also install any additional dependencies your diagnostics require in the `pyproject.toml` file.
These dependencies will be installed with the other provider dependencies when the REF is installed.
Instead, it is recommended to use a `conda` environment for your provider.

This involves creating an `environment.yml` file that is used to generate a `conda-lock.yml` lock file.
This lock file contains the exact versions of all dependencies required to run your diagnostics on the different
support environments. The [ESMValTool provider](https://github.com/Climate-REF/climate-ref/tree/main/packages/climate-ref-esmvaltool/src/climate_ref_esmvaltool/requirements) has an example of a `environment.yml` file.

This lockfile can be generated using the `uvx` command line tool, which is part of the `uv` package manager (see the [Development Docs](../development.md) for more information on how to install `uv`).

```bash
uvx conda-lock -p linux-64 -p osx-64 -p osx-arm64 -f packages/climate-ref-myprovider/src/climate_ref_myprovider/requirements/environment.yml
mv conda-lock.yml packages/climate-ref-myprovider/src/climate_ref_myprovider/requirements/conda-lock.yml
```

## 3. Implement Diagnostic classes

Inside your provider package, create classes that implement the [Diagnostic protocol][climate_ref_core.diagnostics.AbstractDiagnostic].

/// admonition | Offline execution requirement
    type: warning

Diagnostics **must not** make network calls during `execute()` or `build_execution_result()`.
The REF is designed to run on HPC compute nodes that typically lack internet access.

All required data must be either:

- Provided via the `definition.datasets` (input data from CMIP6, obs4MIPs, etc.)
- Pre-fetched during provider setup via `fetch_data()` lifecycle hook

If your diagnostic needs reference datasets, climatologies, or auxiliary files,
implement the `fetch_data()` hook on your provider (see [Section 5](#5-provider-lifecycle-hooks-optional)).

///

```python
from climate_ref_core.diagnostics import Diagnostic, ExecutionResult, ExecutionDefinition, DataRequirement
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.constraints import AddSupplementaryDataset, RequireContiguousTimerange
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput


class GlobalMeanTimeseries(Diagnostic):
    """
    Calculate the annual mean global mean timeseries for a dataset
    """

    name = "Global Mean Timeseries"
    slug = "global-mean-timeseries"

    data_requirements = (
        DataRequirement(
            source_type=SourceDatasetType.CMIP6,
            filters=(FacetFilter(facets={"variable_id": ("tas", "rsut")}),),
            # Run the diagnostic on each unique combination of model, variable, experiment, and variant
            group_by=("source_id", "variable_id", "experiment_id", "variant_label"),
            constraints=(
                # Add cell areas to the groups
                AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6),
                RequireContiguousTimerange(group_by=("instance_id",)),
            ),
        ),
    )
    facets = ("region", "metric", "statistic")

    def execute(self, definition: ExecutionDefinition) -> None:
        """
        Run a diagnostic

        Parameters
        ----------
        definition
            A description of the information needed for this execution of the diagnostic
        """
        # This is where one would hook into however they want to run
        # their benchmarking packages.
        # cmec-driver, python calls, subprocess calls all would work

        input_datasets = definition.datasets[SourceDatasetType.CMIP6]

        # calculation_function would be your own function to process the data
        # calculate_annual_mean_timeseries(input_files=input_datasets.path.to_list()).to_netcdf(
        #     definition.output_directory / "annual_mean_global_mean_timeseries.nc"
        # )
        pass  # Replace with your calculation logic

    def build_execution_result(self, definition: ExecutionDefinition) -> ExecutionResult:
        """
        Create a result object from the output of the diagnostic
        """
        # This involves loading some computed data and formatting it into a CMECOutput and CMECMetric bundle.
        # ds = xr.open_dataset(
        #     definition.output_directory / "annual_mean_global_mean_timeseries.nc"
        # )
        #
        # return ExecutionResult.build_from_output_bundle(
        #     definition,
        #     cmec_output_bundle=format_cmec_output_bundle(ds), # Your formatting function
        #     cmec_metric_bundle=format_cmec_metric_bundle(ds), # Your formatting function
        # )
        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=CMECOutput.create_template(),
            cmec_metric_bundle=CMECMetric.create_template(),
        )
```

A diagnostic that compares against observations adds a reference requirement.
The obs4REF registry carries the datasets obs4MIPs has not published yet,
so the requirement must declare it as a fallback.
The solver does not fold obs4REF into obs4MIPs on its own.

```python
DataRequirement(
    source_type=SourceDatasetType.obs4MIPs,
    fallback_source_types=(SourceDatasetType.obs4REF,),
    filters=(FacetFilter(facets={"source_id": "HadISST-1-1", "variable_id": "ts"}),),
    group_by=("source_id", "variable_id"),
)
```

A dataset ingested as `obs4mips` wins a version tie,
and the data is delivered under `obs4mips` whichever collection it came from.

If your diagnostic must run in its own Conda environment,
extend [CommandLineDiagnostic][climate_ref_core.diagnostics.CommandLineDiagnostic] instead.

## 4. Register your diagnostics

In your package entry point (e.g. `__init__.py`), register all diagnostics:

```python
import importlib.metadata

from climate_ref_core.providers import DiagnosticProvider
from .example import GlobalMeanTimeseries  # Assuming your diagnostic is in example.py

__version__ = importlib.metadata.version("climate-ref-myprovider")  # Or your package name

# Initialise the diagnostics manager and register the example diagnostic
provider = DiagnosticProvider("MyProvider", __version__)  # Replace "MyProvider" with your provider name
provider.register(GlobalMeanTimeseries())

# If you have more diagnostics, you can register them as well:
# from .another_metric import AnotherMetric
# provider.register(AnotherMetric())
```

The REF will discover providers listed under the `"climate-ref.providers`
entrypoint group in `pyproject.toml`. For example, if your provider module is named
`climate_ref_myprovider` and the provider instance is named `provider`
as in the examples above, you would add the following to your `pyproject.toml`:

```toml
[project.entry-points."climate-ref.providers"]
myprovider = "climate_ref_myprovider:provider"
```

## 5. Provider lifecycle hooks (optional)

If your provider needs to run on HPC systems where compute nodes lack internet access,
you can implement lifecycle hooks to prepare for offline execution.
These hooks are called by `ref providers setup` before any diagnostics are run.

### Available hooks

| Hook | Purpose | When to use |
| ------ | --------- | ------------- |
| `setup_environment(config)` | Set up execution environment | Conda env creation, tool installation |
| `fetch_data(config)` | Download required data | Reference datasets, auxiliary files |
| `post_setup(config)` | Post-setup tasks | Tasks requiring both env and data |
| `validate_setup(config)` | Validate setup is complete | Return `True` if ready for offline execution |

All hooks receive the application `Config` object and **must be idempotent** (safe to call multiple times).

### Choosing a provider base class

The REF provides several provider base classes depending on your needs:

| Base Class                      | Use Case                                               |
| ------------------------------- | ------------------------------------------------------ |
| `DiagnosticProvider`            | Pure Python diagnostics, no special environment needed |
| `CommandLineDiagnosticProvider` | Diagnostics that run via subprocess                    |
| `CondaDiagnosticProvider`       | Diagnostics requiring an isolated conda environment    |

`CondaDiagnosticProvider` automatically implements `setup_environment()` to create conda environments.

### Example: Provider with data fetching

If your diagnostics need reference data, override `fetch_data()`:

```python
from climate_ref_core.providers import DiagnosticProvider


class MyProvider(DiagnosticProvider):
    def __init__(self):
        super().__init__("MyProvider", __version__)
        self._registry = None  # DatasetRegistry for reference data

    def fetch_data(self, config):
        """Download reference datasets for offline execution."""
        if self._registry is None:
            return

        # Fetch all registered files to the pooch cache
        self._registry.fetch_all_files()

    def validate_setup(self, config):
        """Check all required data is available."""
        if self._registry is None:
            return True
        # Check that all files are cached
        return all(self._registry.is_cached(name) for name in self._registry.list_files())
```

### Example: Conda-based provider

For providers using conda environments, extend `CondaDiagnosticProvider`:

```python
from climate_ref_core.providers import CondaDiagnosticProvider


class MyCondaProvider(CondaDiagnosticProvider):
    def __init__(self):
        super().__init__("MyCondaProvider", __version__)

    def fetch_data(self, config):
        """Fetch data after conda env is ready."""
        # Called after setup_environment() creates the conda env
        # Download any reference data here
        pass

    def post_setup(self, config):
        """Run any post-setup tasks."""
        # Called after both env and data are ready
        pass
```

The conda environment is defined by a `conda-lock.yml` file in your package's `requirements/` directory.
See the [ESMValTool provider](https://github.com/Climate-REF/climate-ref/tree/main/packages/climate-ref-esmvaltool/src/climate_ref_esmvaltool/requirements) for an example.

### Running setup

Users run provider setup with:

```bash
# Setup all providers
ref providers setup

# Setup specific provider
ref providers setup --provider myprovider

# Validate setup
ref providers setup --validate-only
```

## 6. Write basic tests

You can check which datasets a diagnostic would use with just `climate-ref-core`.
Build a small catalog in memory or load a saved catalog with `Catalog.load(path)`.
This test checks that the diagnostic defined above selects temperature and skips precipitation.

```python
import pandas as pd
from climate_ref_myprovider import GlobalMeanTimeseries

from climate_ref_core.catalog import Catalog
from climate_ref_core.solver import Match, collect


def test_expected_groups():
    rows = pd.DataFrame(
        {
            "instance_id": ["tas.v1", "pr.v1"],
            "variable_id": ["tas", "pr"],
            "source_id": "ACCESS-ESM1-5",
            "experiment_id": "historical",
            "variant_label": "r1i1p1f1",
            "grid_label": "gn",
            "start_time": pd.Timestamp("2000-01-01"),
            "end_time": pd.Timestamp("2000-12-31"),
        }
    )
    catalog = Catalog.from_frames({"cmip6": rows})
    (match,) = collect(catalog, GlobalMeanTimeseries())
    assert isinstance(match, Match)
    assert match.datasets["cmip6"].selector_dict()["variable_id"] == "tas"
```

For larger catalogs, iterate over `discover(catalog, diagnostic)`.
It yields the same results as `collect` in the same order.
Each alternative in the diagnostic's requirements is numbered from zero.

- A `Match` contains the selected catalog for one possible execution.
- A `NoGroups` result identifies a missing source, empty catalog, filter with no matches,
  or rows with no usable grouping keys.
- A `Rejection` identifies the group, constraint and reason. Check `remaining` to see how
  many rows survived that constraint. For example, `RequireFacets` can reject one ensemble
  member and still produce a match for the others.

Only the groups reached by the iterator have been checked.
Discovery does not run the diagnostic or check execution history.

### Understanding a time rejection

For example, if one member has a gap between files, `event.selector` identifies the
diagnostic group and `event.reason.selector` identifies the affected time series.
Use `event.reason.code` to interpret `event.reason.details`.

| Code | What happened |
| --- | --- |
| `late_start` or `early_end` | Compare the `actual` date with the `required` fields. A requirement for a year alone compares only the year. |
| `time_gap` | The interval from `previous_end` to `next_start` exceeded `max_gap_days` (45 days). |
| `mixed_calendars` | The series declared multiple `calendars`, so its files could not be checked for continuity. |
| `no_overlap` | Across the series, `latest_start` was on or after `earliest_end`. The entire group failed. |

One series can miss both bounds or have several gaps. Each produces a separate
rejection, so use `event.remaining` to count surviving rows. The bounds and continuity
checks skip rows without both dates, such as fixed cell areas.

### Adding explanations to a constraint

Existing constraints can keep their `apply(group, data_catalog)` method.
If it returns an empty frame, discovery reports `constraint_not_satisfied`.
To add detail, inherit from `ExplainingConstraint` and move the operation to
`apply_with_reasons(group, data_catalog)`. Return a `ConstraintResult` with the surviving
frame and a tuple of `ConstraintFailure` objects. The inherited `apply` method returns
the frame for existing callers. See `RequireFacets` for an example.

We also recommend pinning each diagnostic to a **regression baseline** so that an
unintended change in its output is caught in CI.
Baselines are managed with the `ref test-cases` CLI rather than by hand:

1. Define one or more test cases for the diagnostic
   (see [Testing diagnostics](testing-diagnostics.md) for the `test_data_spec` format).
2. Fetch the inputs and record a baseline:

    ```bash
    ref test-cases fetch --provider my-provider --diagnostic my-diagnostic
    ref test-cases run --provider my-provider --diagnostic my-diagnostic --force-regen
    ```

    This writes the small, git-tracked committed bundle
    (`series.json`, `diagnostic.json`, `output.json`)
    plus a `manifest.json` and `catalog.yaml` into the test case's `regression/` directory.
3. Commit those files.
   The shared `test_validate_test_case_regression` and `test_run_test_cases` tests
   (provided in each provider's `tests/integration/test_diagnostics.py`)
   then exercise the baseline automatically.

See [Regression baselines](../background/regression-baselines.md)
for the full two-layer model and the CI coupling gate,
and [Testing diagnostics](testing-diagnostics.md) for the day-to-day workflow.

## 7. Enable your provider in configuration

Edit your `ref.toml` configuration file to include your new provider:

```toml
[[diagnostic_providers]]
provider = "climate_ref_myprovider:provider"
```

Next time you run a `ref` command you should see your provider being added to the database.

## 8. Update Controlled Vocabulary (optional)

If your metrics use new facets in its metric output (e.g. custom experiment IDs or grid labels),
extend the controlled vocabulary in `climate-ref-core`:

- Copy the default CV, which is shipped inside `climate_ref_core` and can be written out with:

```bash
python -m climate_ref_core.pycmec.controlled_vocabulary > cv_custom.yaml
```

  It is also visible on [GitHub](https://github.com/Climate-REF/climate-ref/blob/main/packages/climate-ref-core/src/climate_ref_core/pycmec/cv_cmip7_aft.yaml).

- Modify it to include your new facets or values.
- Update your [configuration][paths_dimensions_cv] to point to your custom CV file:

```toml
[paths]
dimensions_cv = "/path/to/my/custom/cv_custom.yaml"
```

---

Once complete, run:

```bash
ref solve --provider myprovider
```

and inspect results with `ref executions list-groups` and `ref executions inspect <group_id>`.

---

Contributions welcome! Please submit PRs to improve this guide and examples.

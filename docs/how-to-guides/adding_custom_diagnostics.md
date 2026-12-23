# Adding Custom Diagnostics

/// admonition | Caveat
    type: warning

The core team tests the Assessment Fast Track providers.
The full workflow for creating a new provider has yet to be tested end to end.

///

A diagnostic provider is a Python package that tells REF which datasets a calculation needs
and how to run it.
The example below shows how to select files for an annual global mean calculation.
For each model, REF finds the files for one variable, experiment and ensemble member.
It also looks for a file containing the area of each grid cell so the calculation can weight the mean.

You declare these rules in `data_requirements`.
Inside `execute(definition)`, use [`definition.datasets`](#find-the-files-for-one-run)
to find the files REF selected for that run.

## 1. Scaffold a new provider

Use the [climate-ref-example](https://github.com/Climate-REF/climate-ref/tree/main/packages/climate-ref-example) package as a template:

```bash
cp -r packages/climate-ref-example packages/climate-ref-myprovider
sed -i '' 's/climate_ref_example/climate_ref_myprovider/g' packages/climate-ref-myprovider/**/*.py
```

Rename modules and `pyproject.toml` metadata to match your provider name (e.g., `climate_ref_myprovider`).

## 2. Provider dependencies

We recommend using a separate Conda environment for your provider.
Dependencies you list in `pyproject.toml` share REF's Python environment with the other providers.

List your dependencies in `environment.yml`, then generate `conda-lock.yml` to pin their versions for each platform.
The [ESMValTool provider](https://github.com/Climate-REF/climate-ref/tree/main/packages/climate-ref-esmvaltool/src/climate_ref_esmvaltool/requirements) has an example `environment.yml` file.

This lockfile can be generated using the `uvx` command line tool, which is part of the `uv` package manager (see the [Development Docs](../development.md) for more information on how to install `uv`).

```bash
uvx conda-lock -p linux-64 -p osx-64 -p osx-arm64 -f packages/climate-ref-myprovider/src/climate_ref_myprovider/requirements/environment.yml
mv conda-lock.yml packages/climate-ref-myprovider/src/climate_ref_myprovider/requirements/conda-lock.yml
```

## 3. Implement a diagnostic

Create a class that implements the [Diagnostic protocol][climate_ref_core.diagnostics.AbstractDiagnostic].
Give it a human-readable `name` and a unique `slug`.
Declare the datasets it needs in `data_requirements` and the dimensions of the results in `facets`.
Use `execute()` to run the calculation and `build_execution_result()` to return the results to REF.

/// admonition | Offline execution requirement
    type: warning

Diagnostics **must not** make network calls during `execute()` or `build_execution_result()`.
The REF is designed to run on HPC compute nodes that typically lack internet access.

REF provides the paths to the selected datasets in `definition.datasets`.
If the calculation needs other files, such as a land mask, download them during provider setup
with the [`fetch_data()` hook](#5-provider-lifecycle-hooks-optional).

///

```python
from climate_ref_core.diagnostics import Diagnostic, ExecutionResult, ExecutionDefinition, DataRequirement
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.constraints import AddSupplementaryDataset, RequireContiguousTimerange
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput


class GlobalMeanTimeseries(Diagnostic):
    """
    Calculate an area-weighted global mean for each simulated year.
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
        """Pass the selected file paths to your calculation."""
        files = definition.datasets.to_pandas("cmip6")
        # Replace this example call with your own calculation.
        # result = calculate_annual_mean_timeseries(input_files=files["path"].tolist())
        # result.to_netcdf(definition.output_directory / "annual_mean_global_mean_timeseries.nc")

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

### Find the files for one run

Suppose REF finds near-surface air temperature (`tas`) for one model's historical experiment.
The time series spans two NetCDF files, one for 1850 and one for 1851.
REF groups them into one run and adds the matching grid-cell area file (`areacella`) if available.

`definition.datasets` is a **catalog** of the files REF selected for that run.
Each row describes one file.
For example, `definition.datasets.to_pandas("cmip6")` might return these rows, shown here with
shortened identifiers and paths.

| `variable_id` | `instance_id` | `path` |
| --- | --- | --- |
| `tas` | `tas.v1` | `/data/tas_1850.nc` |
| `tas` | `tas.v1` | `/data/tas_1851.nc` |
| `areacella` | `areacella.v1` | `/data/areacella.nc` |

The two temperature files share an `instance_id` because they belong to the same dataset version.
Keep both paths when you read the time series.
Identify each local file by its `instance_id` and `path`.
The pandas row index can change when you filter or copy the table.

If your calculation takes temperature and grid-cell area files separately,
select the CMIP6 files first and then filter by variable.

```python
cmip6 = definition.datasets.select("cmip6")
temperature_files = cmip6.filter(variable_id="tas").to_pandas()["path"].tolist()
area_files = cmip6.filter(variable_id="areacella").to_pandas()["path"].tolist()
```

`to_pandas()` returns a copy of the metadata and leaves the NetCDF files unopened.
When you filter on several fields, each row must match all the fields present in its source.
A source without a given field ignores that filter, so use `select()` to restrict the sources first.

Existing providers can still use `definition.datasets["cmip6"].datasets`.
Importing `ExecutionDatasetCollection` from `climate_ref_core.datasets` still works as an alias for `Catalog`,
but emits a `DeprecationWarning` and will be removed in climate-ref-core 0.23.0.

### Compare model output with observations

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

REF discovers providers through the `climate-ref.providers` entry point group.
For the `provider` object in `climate_ref_myprovider`, add this entry to `pyproject.toml`.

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

### Check which files REF selects

You can test the example's data requirements without opening any NetCDF files.
Create a small table of available files and check that REF produces one run with both
temperature files and the grid-cell area file.
The precipitation file (`pr`) should be left out.

```python
import pandas as pd
from climate_ref_myprovider import GlobalMeanTimeseries

from climate_ref_core.catalog import Catalog
from climate_ref_core.solver import Match, collect


def test_selected_files():
    files = pd.DataFrame(
        [
            ("tas", "tas.v1", "Amon", "/data/tas_1850.nc", "1850-01-01", "1850-12-31"),
            ("tas", "tas.v1", "Amon", "/data/tas_1851.nc", "1851-01-01", "1851-12-31"),
            ("areacella", "areacella.v1", "fx", "/data/areacella.nc", None, None),
            ("pr", "pr.v1", "Amon", "/data/pr.nc", "1850-01-01", "1851-12-31"),
        ],
        columns=["variable_id", "instance_id", "table_id", "path", "start_time", "end_time"],
    ).assign(
        source_id="ACCESS-ESM1-5",
        experiment_id="historical",
        variant_label="r1i1p1f1",
        member_id="r1i1p1f1",
        grid_label="gn",
        version="v1",
    )
    for column in ("start_time", "end_time"):
        files[column] = pd.to_datetime(files[column])

    available = Catalog.from_frames({"cmip6": files})
    (match,) = collect(available, GlobalMeanTimeseries())
    assert isinstance(match, Match)
    selected = match.datasets.to_pandas("cmip6")
    assert sorted(selected["path"]) == [
        "/data/areacella.nc",
        "/data/tas_1850.nc",
        "/data/tas_1851.nc",
    ]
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

### Understanding a rejection

For example, if one member has a gap between files, `event.selector` identifies the
diagnostic group and `event.reason.selector` identifies the affected time series.
Use `event.reason.code` to interpret `event.reason.details`.

| Code | What happened |
| --- | --- |
| `missing_facets` | The rows did not have `all` or `any` (the `operator`) of the required values. `missing` lists the absent ones. |
| `ignored_facets` | `IgnoreFacets` dropped the rows whose facets are in the selector. |
| `not_preferred` | Several values of `dimension` were available. The constraint kept `selected` and removed those in `dropped`. |
| `missing_parent_facets` | The dataset did not say what its parent is. `missing` lists the empty facets. |
| `missing_parent` | The data catalog did not contain the dataset described by `parent`. |
| `late_start` or `early_end` | Compare the `actual` date with the `required` fields. A requirement for a year alone compares only the year. |
| `time_gap` | The interval from `previous_end` to `next_start` exceeded `max_gap_days` (45 days). |
| `mixed_calendars` | The series declared multiple `calendars`, so REF skipped the bounds and continuity checks. |
| `no_overlap` | Across the series, `latest_start` was on or after `earliest_end`. The entire group failed. |
| `missing_group_keys` | Rows had no value for a facet in `group_by`. `SelectFirstMember` drops only those rows. `RequireOverlappingTimerange` rejects the entire group when no row can be grouped. |
| `filtered_out` | Reading the files showed that none matched the diagnostic's filters. |
| `constraint_not_satisfied` | The constraint returned no rows and gave no reason. |

A rejection does not always mean that something is wrong.
`IgnoreFacets` and the `Select` constraints report the rows they dropped even if the group still matches.
`AddSupplementaryDataset` never drops rows, so it reports nothing when it finds no supplementary dataset.
Follow it with `RequireFacets` if the diagnostic needs one.

For the time constraints, one series can miss both bounds or have several gaps. Each produces a separate
rejection, so use `event.remaining` to count surviving rows.
Gaps are only checked once the bounds pass, so a series that misses a bound may also have gaps.
The bounds and continuity
checks skip rows without both dates, such as fixed cell areas.

### Adding explanations to a constraint

A constraint can keep, drop or add rows, but it cannot change them.
See the [rules for filters and constraints](dataset-selection.py) before you write one.

Your own constraints can keep their `apply(group, data_catalog)` method.
If it returns an empty frame, discovery reports `constraint_not_satisfied`.
To add detail, inherit from `ExplainingConstraint` and move the operation to
`apply_with_reasons(group, data_catalog)`. Return a `ConstraintResult` with the surviving
frame and a tuple of `ConstraintFailure` objects. The inherited `apply` method returns
the frame for existing callers. See `RequireFacets` for an example.
Do not define `apply` as well, because REF then uses it and reports no explanations.

### Reuse the same files in a test

To record the files REF selected for a run, save `definition.datasets` from inside `execute()`.
Use a `.yaml` or `.json` extension to choose the format.

```python
snapshot = definition.output_directory / "catalog.yaml"
definition.datasets.materialize().save(snapshot)
```

`materialize()` captures the selected rows without opening the data files.
The YAML or JSON snapshot records filenames and dataset versions but omits local paths.
You can inspect it on another machine without a REF database.
Loading it keeps the recorded versions even if newer ones are available.

To open the files on that machine, tell REF where to find each one.
For example, suppose you copied the snapshot to your test directory and the three files to `/data`.

```python
from pathlib import Path

from climate_ref_core.catalog import Catalog


def locate(source, instance_id, filename):
    return Path("/data") / filename


saved = Catalog.load(Path("catalog.yaml"))
local = saved.resolve(locate)
paths = local.to_pandas("cmip6")["path"].tolist()
```

If filenames repeat across datasets, use `source` and `instance_id` to choose the directory.
REF raises an error if a file is missing or a lookup is ambiguous.

You can also create a catalog directly from the table in the test above.
`Catalog.from_frames({"cmip6": selected})` keeps every row, including both temperature files.

### Check the calculation results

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
    in the test case's `regression/` directory.
    The [test case directory](testing-diagnostics.md) holds `manifest.json` and `catalog.yaml`.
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

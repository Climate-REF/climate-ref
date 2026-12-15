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
            filters=(
                FacetFilter(facets={"variable_id": ("tas", "rsut")}),
            ),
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
        pass # Replace with your calculation logic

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
from .example import GlobalMeanTimeseries # Assuming your diagnostic is in example.py

__version__ = importlib.metadata.version("climate-ref-myprovider") # Or your package name

# Initialise the diagnostics manager and register the example diagnostic
provider = DiagnosticProvider("MyProvider", __version__) # Replace "MyProvider" with your provider name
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
        return all(
            self._registry.is_cached(name)
            for name in self._registry.list_files()
        )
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

## 6. Record provenance and declare references (optional)

[ExecutionResult.build_from_output_bundle][climate_ref_core.diagnostics.ExecutionResult.build_from_output_bundle]
writes every execution's provenance document, `provenance.json`, and its citations, `citations.bib`.
A [CommandLineDiagnostic][climate_ref_core.diagnostics.CommandLineDiagnostic] records its command
as a `run-provider` step that used every input file.
Set [tool_packages][climate_ref_core.diagnostics.CommandLineDiagnostic.tool_packages] to the distributions
of your tool to record the tool's run as an activity of its own, associated with the tool, with the versions
and git commits the conda environment it ran in has installed.
The activity is named `<provider slug>/<script>` after the first Python script of the command,
as PMP's `pmp/mean_climate_driver`, or `<provider slug>/run` for a command without one, as `esmvaltool/run`.
A diagnostic whose `execute` records no steps, such as one that computes in Python, gets an `execute` step
that used every input file and generated every file it wrote,
so it cites its wrapper package and climate-ref as software, and its figures cite all of the execution's data.
Recording never uses the network and never fails the execution.

Pass what your executions should cite as `citations=` to `build_from_output_bundle`, in every diagnostic:
the papers behind your methods, and the software DOI of each tool you run.
Keep them in one constant of your package, as the ESMValTool, PMP and ILAMB providers do:

```python
from climate_ref_core.citations import METHOD, CitationEntry

MY_CITATIONS = (
    # The paper describing the tool, and any paper behind this provider's methods
    CitationEntry.from_doi("10.1234/mytool-paper", METHOD),
    # The tool's software DOI: for software on Zenodo, the concept DOI
    CitationEntry.for_software("mytool", doi="10.5281/zenodo.1234567"),
)


class GlobalMeanTimeseries(Diagnostic):
    def build_execution_result(self, definition):
        ...
        return ExecutionResult.build_from_output_bundle(
            definition,
            cmec_output_bundle=output_bundle,
            cmec_metric_bundle=metric_bundle,
            citations=MY_CITATIONS,
        )
```

A software entry without a version is not cited itself:
its DOI goes to each version of `mytool` that the provenance credits (see below),
and `ref citations resolve` cites the Zenodo release of the version that ran.
climate-ref and your wrapper package, `climate-ref-<provider>`, are cited with the REF's DOI without declaring them.

Wrap each step of `execute()` in [provenance_step][climate_ref_core.provenance.provenance_step],
and each call into a tool inside it in [tool_activity][climate_ref_core.provenance.tool_activity],
and fill in what they used and generated.
Software in a tool activity's `tools` is credited in the citations:

```python
from climate_ref_core.provenance import json_compatible, provenance_step, provider_agent, tool_activity

with provenance_step(definition, "prepare-inputs", agent=provider_agent(self.provider)) as step:
    step.settings["mytool/setup"] = {"options": json_compatible(options)}  # nothing on disk to point at
    with tool_activity(
        definition,
        step,
        "mytool/compute",
        tools=[f"mytool=={mytool.__version__}"],
        environment=self.provider.software_environment(("mytool",)),
    ) as call:
        call.used = [*input_files, "execution:mytool/setup"]
        compute(input_files, output_file, **options)
        call.generated.append(str(output_file))
```

With `track_outputs=True`, every file the block creates or changes is recorded as generated.
Outputs derive from every file the activity used, unless you name the inputs of each in `derivations`.
A `CommandLineDiagnostic` does this; set `provenance_tracks_outputs = False` if your tool describes its outputs itself.
If the tool calls code of your wrapper back, such as a transform, wrap that code in
[callback_activity][climate_ref_core.provenance.callback_activity], so it is recorded as a call back into the REF.

Paths outside the output directory become portable references without your help:
input files are named by their datasets, files of your package by `package:<wrapper>==<version>/`,
files of any registry of `climate_ref_core.dataset_registry.dataset_registry_manager`
by `registry:<name>/<key>`, files in a cache directory
([resolve_cache_dir][climate_ref_core.data.resolve_cache_dir]) by `cache:<cache>/<file>`,
and a conda provider's environments by `software:conda/<environment>`
(see [data_roots][climate_ref_core.providers.data_roots]).
Keep the files your tool reads in a registry or a cache directory, so they are named this way.

To add your tool's own records or references, build the document in `build_execution_result()` with
[build_provenance][climate_ref_core.provenance.build_provenance], whose `extend` adds them
to the [ExecutionProvenance][climate_ref_core.provenance.ExecutionProvenance],
pass it with `provenance=`, and add the BibTeX entries your tool reports to `citations=`,
before your bare DOIs, so a full entry of the same paper is kept.
If your tool reads input files through links and its own records name the links,
rename each link to the input file's identifier (`provenance.input_files[path]`) when importing them,
rather than recording linking as a step, since linking makes no new data.
If building fails, `build_provenance` logs the error and returns None, which you pass as `provenance=`.
Add `OutputFile.STEP_LOG` and any files the document is built from to `reconstruction_inputs`,
so a regression replay rebuilds the same document.

Settings and parameters you record (`step.parameters`, `step.settings`) appear as `ref-param:<name>` attributes;
describe new ones in [Provenance Parameters](../ns/param/index.md).
See [Provenance and citations internals](../development/provenance-and-citations.md) for details.

## 7. Write basic tests

Add unit tests under `packages/climate-ref-myprovider/tests/` to verify the data requirements and execution logic of your diagnostics.

An example test to check that the data requirements are correct might look like this:

```python

import pandas as pd
from climate_ref_myprovider import GlobalMeanTimeseries
from climate_ref_myprovider import provider as myprovider_provider

from climate_ref.solver import solve_executions
from climate_ref_core.datasets import SourceDatasetType


def test_expected_executions():
    diagnostic = GlobalMeanTimeseries()
    data_catalog = {
        SourceDatasetType.CMIP6: pd.DataFrame(
            [
                ["ts", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "gn"],
                ["ts", "ACCESS-ESM1-5", "ssp119", "r1i1p1f1", "mon", "gn"],
                ["ts", "ACCESS-ESM1-5", "historical", "r2i1p1f1", "mon", "gn"],
                ["pr", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "gn"],
            ],
            columns=("variable_id", "source_id", "experiment_id", "member_id", "frequency", "grid_label"),
        ),
    }
    executions = list(solve_executions(data_catalog, diagnostic, provider=myprovider_provider))
    assert len(executions) == 3

    # ts
    assert executions[0].datasets[SourceDatasetType.CMIP6].selector == (
        ("experiment_id", "historical"),
        ("member_id", "r1i1p1f1"),
        ("source_id", "ACCESS-ESM1-5"),
        ("variable_id", "ts"),
    )
```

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

## 8. Enable your provider in configuration

Edit your `ref.toml` configuration file to include your new provider:

```toml
[[diagnostic_providers]]
provider = "climate_ref_myprovider:provider"
```

Next time you run a `ref` command you should see your provider being added to the database.

## 9. Update Controlled Vocabulary (optional)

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

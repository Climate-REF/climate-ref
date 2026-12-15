# Cite and trace results

Every successful execution records whom to credit for its results (**citations**)
and how its outputs were made (**provenance**, a [W3C PROV](https://www.w3.org/TR/prov-overview/) document).
This guide shows how to look up and export citations, and read provenance,
for an execution, a figure or the values in a chart.

The examples need a database with results. They share this setup:

```python
from climate_ref.config import Config
from climate_ref.database import Database
from climate_ref.results import MetricValueFilter, OutlierPolicy, Reader

config = Config.default()
```

## Look up citations

Citations are recorded without network access, under keys such as
`cmip6:C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2` or `software:climate-ref==0.20.5`.
Their DOIs, titles, authors and BibTeX are looked up separately:

```bash
ref citations resolve
```

Run it after ingesting datasets and after executions finish.
A citation that has not been looked up yet is shown as *pending*, and is still exported from what is known locally.
A failed lookup is reported and tried again on the next run.
Reference data that the REF has no entry for is cited by the DOI its files give
(their `doi`, `references` or `reference` attribute), if they give one;
otherwise it stays pending, as does software whose provider declares no software DOI for it.
Datasets ingested before the REF read these DOIs get them when ingested again, without `--skip-existing`.

The same command looks up the [handles](https://www.handle.net/) of CMIP6 and CMIP7 datasets
from the handle in one of their files' `tracking_id`, checking that the file's record names the local file
(its name and size) and that the dataset's record names the dataset and its version.
Copies of files that keep the original's `tracking_id`, such as the REF's sample data, get no handle.

`ref citations resolve --refresh` also looks up again every citation that was found without a DOI,
and every dataset that was found without a handle,
so DOIs registered since the last lookup are picked up. Run it from time to time.

This command is the only part of the REF that needs network access for citations.
On an HPC system, run it on any host that can reach the database and these services over HTTPS:
`cmip7-citations.ceda.ac.uk`, `cera-www.dkrz.de`, `doi.org`, `zenodo.org` and `hdl.handle.net`,
and the hosts they redirect to.
It reads the size of one file of each CMIP6 and CMIP7 dataset, so run it where the data is mounted.

## Cite an execution

```python
with Database.from_config(config, read_only=True) as db:
    citations = Reader(db).citations.for_execution(42)

for item in citations:
    print(item.kind, item.key, item.doi, "pending" if item.pending else "")
```

An execution cites the datasets it used, the software that produced its outputs at the versions that ran,
and the papers behind its methods.
Software is cited by the software DOI its provider declares, which for software on Zenodo is the DOI of
the release that ran, such as ESMValTool v2.15.0,
or, for a version without a release there, the project with the version that ran;
climate-ref and its provider wrappers are cited by the REF's DOI.
The papers describing ESMValTool, the PCMDI Metrics Package and ILAMB are cited as methods, as their providers pass them.
Each item's `kind` is `model-data`, `reference-data`, `software` or `method`;
`citations.of_kind("model-data")` keeps one kind and `citations.to_pandas()` gives one row per work.

## Export BibTeX and CSL-JSON

```python
bibtex = citations.to_bibtex()  # one entry per work
csl = citations.to_csl_json()  # a list of CSL-JSON items
```

BibTeX entries are keyed by their REF key, such as `doi:10.5194/gmd-17-3919-2024`.

## Cite a figure

An execution may make each figure from only some of its inputs.
`for_output` cites the input data in the figure's provenance,
plus everything else the execution cites, such as its software and methods.
It reads provenance from the results folder, so the reader needs the results root.
Outputs are identified by their `id`:

```python
with Database.from_config(config, read_only=True) as db:
    reader = Reader(db, results=config.paths.results)
    figure = next(
        output
        for output in reader.executions.outputs(42)
        if output.filename and output.filename.endswith("tcre.png")
    )
    citations = reader.citations.for_output(figure.id)
```

When the provenance does not say which inputs a figure came from,
the figure cites all of its execution's data.

## Cite the values in a chart

`for_values` takes the same filter and outlier policy as `reader.values`,
so it cites exactly the executions behind the plotted values:

```python
filters = MetricValueFilter(
    provider_slug="esmvaltool", diagnostic_slug="transient-climate-response-emissions"
)
outliers = OutlierPolicy(method="iqr", factor=10.0)

with Database.from_config(config, read_only=True) as db:
    reader = Reader(db)
    values = reader.values.scalar_values(filters, outliers=outliers).to_pandas()
    citations = reader.citations.for_values(filters, outliers=outliers)

for item in citations.of_kind("model-data"):
    print(item.title or item.key, item.execution_count)
for name, versions in citations.mixed_versions.items():
    print(f"Values come from {name} versions {', '.join(versions)}")
```

Each work is listed once; `execution_count` says how many of the chart's executions cite it.
`mixed_versions` names software that ran in several versions.
For a chart of series pass `value_type="series"`,
and pass `include_unverified=True` if the chart also shows values flagged as outliers.

## Read provenance

`reader.provenance` returns [prov](https://prov.readthedocs.io) `ProvDocument` objects,
or `None` when provenance was not recorded, such as for older executions or removed results.

```python
from climate_ref.results.provenance import to_prov_json

with Database.from_config(config, read_only=True) as db:
    reader = Reader(db, results=config.paths.results)
    execution = reader.provenance.for_execution(42)
    figure_document = reader.provenance.for_output(figure.id)
    datasets = reader.provenance.datasets_of_output(figure.id)
    chart = reader.provenance.for_values(filters, outliers=outliers)

if execution is not None:
    print(to_prov_json(execution))
```

- `for_execution` gives the whole document, also on disk as the execution's `provenance.json`:
  its input datasets and files, each step the REF took (`ref/<step>`) and each call it made into a tool
  (such as `ilamb3/run_single_block` or `pmp/mean_climate_driver`),
  with the software that ran it, the environment it ran in, and what it used and generated.
  The software records its git commit when it was installed from git.
  Every activity follows the diagnostic, `ref-diagnostic:<provider>/<diagnostic>@<version>`,
  a plan that every execution of that diagnostic version shares;
  the REF's steps record the run (`ref:run`), output fragment, execution group, selectors and dataset hash.
- `for_output` keeps only what explains one output: the inputs it was derived from, the activities that made it,
  their software and environments.
  `datasets_of_output` lists the input datasets in it.
  An empty tuple means the document does not link the output to particular datasets.
- `for_values` describes how a chart's values were read: one `ref/query-values` activity that used the
  bundles of every execution behind them, with the filter as an attribute and the time of the read as its start.
  Merge in the executions' own documents with `ProvDocument.update` if needed.

The documents are returned with a `dcterms:identifier` of `https://doi.org/<doi>` on each input dataset
and software agent whose citation `ref citations resolve` found a DOI,
and of `https://hdl.handle.net/<handle>` on each CMIP6 and CMIP7 dataset whose handle it found;
the records keep their own identifiers, and `provenance.json` on disk is not changed.

`to_prov_xml` writes PROV-XML instead, and needs lxml (`pip install "prov[xml]"`).

The types, attributes and parameters the REF uses in these documents are described in
[Provenance Vocabulary](../ns/index.md), with examples of how the records relate.

## Identifiers

Each run of an execution gets a UUID when it starts, and its activities and files are named below it,
such as `https://climate-ref.org/id/execution/<run uuid>/entity/plot.png`,
so documents from different executions and deployments can be combined without clashes.
These URIs do not resolve yet, and there is nothing to configure.

## Backfill an existing deployment

Executions that ran before citations and provenance were recorded can be filled in:

1. Migrate the database with `ref db migrate`.
   This also computes the citation keys of every dataset already ingested.
2. Run `ref citations resolve`.
   Every execution now cites the datasets it used, but not yet its software or methods.
3. Rebuild the results that need software, method citations or provenance,
   then look up the new citations:

    ```bash
    ref executions reingest --provider esmvaltool --dry-run
    ref executions reingest --provider esmvaltool
    ref citations resolve
    ```

    [`ref executions reingest`](../cli.md#app-executions-reingest) builds the result again
    from the original scratch directory, as a new execution in the same group,
    and writes `provenance.json` and `citations.bib`.
    Executions run before steps were logged get a shorter document.

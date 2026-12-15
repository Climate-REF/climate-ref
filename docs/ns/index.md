# Climate REF Provenance Information

The provenance information that the Climate REF provides follows the W3C [PROV](https://www.w3.org/TR/prov-overview/) standard,
using the data model of [PROV-DM](https://www.w3.org/TR/prov-dm/) and the terms of [PROV-O](https://www.w3.org/TR/prov-o/).
Each successful execution writes a PROV-JSON document, `provenance.json`, into its output directory.
To allow tracing outputs back to their sources, and in the spirit of reproducible science,
the REF adds a number of its own types and attributes to these documents.
Their purpose is defined below.

This page is the target of the `ref:` namespace, `https://climate-ref.org/ns#`:
every term has its own anchor, so that `ref:Dataset` (`https://climate-ref.org/ns#Dataset`)
leads to the definition of [`ref:Dataset`](#Dataset).
Free-form parameters of steps and tools are in the `ref-param:` namespace,
described on [Provenance Parameters](param/index.md).
To read the documents of your own results, see [Cite and trace results](../how-to-guides/cite-and-trace-results.md).

## PROV Primer and Conventions

The PROV standard leaves some freedom in how relations are expressed, and in particular in how much detail is recorded.
Below are examples of the records and relations found in the REF's provenance documents.
They should give you an idea of what kind of information these documents capture.
Each is shown with a graphical representation, which is for illustration only,
and with the records as they appear in a document, written in [PROV-N](https://www.w3.org/TR/prov-n/),
PROV's human-readable notation.
The prefixes in the examples are listed under [Prefixes](#prefixes).
The examples show the documents as obtained from the REF, through its API or its `Reader`,
which add the DOIs and handles that `ref citations resolve` found as `dcterms:identifier`;
the `provenance.json` that an execution writes does not contain them.
PROV-N escapes `=` in local names as `\=` and spaces as `%20`.

The graphs follow PROV's usual conventions: entities are yellow ovals, activities blue rectangles
and agents orange trapezoids.
Arrows point from the newer record to the older one, that is, from an effect to its cause.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart LR
    exampleEntity(["Entity"]):::entity
    exampleActivity["Activity"]:::activity
    exampleAgent[/"Agent"\]:::agent
    exampleEntity -- wasGeneratedBy --> exampleActivity
    exampleActivity -- wasAssociatedWith --> exampleAgent
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 1 stroke:#d68910,stroke-width:1.5px,color:#d68910
```

### Agents

An agent is a [person, organisation or software](https://www.w3.org/TR/prov-o/#Agent)
that bears responsibility for work relevant to the scientific results.
Most agents in the REF's documents are software (`prov:SoftwareAgent`) at the version that ran,
such as the REF itself, its provider wrappers (`climate-ref-<provider>`) and the tools they run.
Their name and version are also given as [`ref:software_name`](#software_name) and [`ref:software_version`](#software_version),
and their git commit as [`ref:git_commit`](#git_commit) when they were installed from git.
Documents obtained from the REF also give the DOI of the release that ran as `dcterms:identifier`, once it is known.
People and organisations appear where a tool records them, such as the authors and funding projects of an ESMValTool recipe.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart LR
    refAgent[/"software:climate-ref==0.20.5"\]:::agent
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000

```

/// details | PROV-N examples of agents
    type: example

```text
agent(software:climate-ref\=\=0.20.5,
      [prov:type='prov:SoftwareAgent',
       ref:software_name="climate-ref",
       ref:software_version="0.20.5",
       ref:git_commit="662c34b6251659257d822d281bd443599acb6bf3",
       dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])
agent(software:esmvaltool\=\=2.15.0,
      [prov:type='prov:SoftwareAgent',
       ref:software_name="esmvaltool",
       ref:software_version="2.15.0",
       dcterms:identifier="https://doi.org/10.5281/zenodo.21029532"])
agent(author:Doe%2C%20Jane, [prov:type='prov:Person'])
agent(project:EU%20H2020%20project%20CRESCENDO, [prov:type='prov:Organization'])
```

///

### Activities

An activity is a [process with a dedicated task](https://www.w3.org/TR/prov-o/#Activity), with its start and end time.
The REF records three kinds:

- **REF steps**, such as writing a recipe or building the result bundles, labelled `ref/<step>`.
  They carry the facts of the execution they belong to, such as [`ref:run`](#run) and [`ref:selectors`](#selectors).
- **Tool activities**, one per call the REF makes into a tool, labelled after the tool and what it ran,
  such as `esmvaltool/run`, `pmp/mean_climate_driver` or `ilamb3/run_single_block`,
  and the tasks a tool reports itself, such as ESMValTool's `esmvaltool/task/<task>`.
- **Callbacks** (type [`ref:Callback`](#Callback)): REF code that a running tool calls back into.

Settings of an activity, such as the command it ran, are [`ref-param:`](param/index.md) attributes.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart LR
    runProvider["ref-activity:ref/run-provider"]:::activity
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000

```

/// details | PROV-N examples of activities
    type: example

```text
activity(ref-activity:ref/write-recipe, 2026-12-14T14:37:28+00:00, 2026-12-14T14:37:28+00:00,
         [prov:label="ref/write-recipe",
          ref-param:base_recipe_hash="ab3f06d269bb2c1368f4dc39da9bcb232fb2adb1fa556ba769e6c16294ffb4a3",
          ref-param:edits="[\"fix_annual_statistics_keep_year\"]" %% rdf:JSON,
          ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0",
          ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137",
          ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR",
          ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON,
          ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"])
activity(ref-activity:esmvaltool/run, 2026-12-14T14:37:28+00:00, 2026-12-14T14:52:03+00:00,
         [prov:label="esmvaltool/run"])
activity(ref-activity:esmvaltool/task/tcre/calculate, -, -,
         [prov:label="tcre/calculate"])
```

///

### Entities

An entity is a [thing with fixed aspects](https://www.w3.org/TR/prov-o/#Entity):
a dataset, a file on disk or a piece of in-memory information.
In the REF's documents these are

- the input datasets ([`ref:Dataset`](#Dataset)) and their files,
- the files an execution writes, such as figures ([`ref:Figure`](#Figure)), data files and the result bundles,
- the diagnostic an execution follows, as a `prov:Plan`,
- settings that a REF step prepares for a tool ([`ref:Settings`](#Settings)),
- the software environment a tool runs in ([`ref:SoftwareEnvironment`](#SoftwareEnvironment)),
- files the REF derives and caches for other executions ([`ref:CachedFile`](#CachedFile)).

Files are typed by what they are, not by the role they play (see [Design Decisions](#design-decisions)).

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart LR
    figure(["ref-entity:plots/tcre.png"]):::entity
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000

```

/// details | PROV-N examples of entities
    type: example

```text
entity(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
       [prov:type='ref:Dataset',
        prov:type='prov:Collection',
        ref:source_type="cmip6",
        ref:slug="CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815",
        dcterms:identifier="https://doi.org/10.22033/esgf/cmip6.10736",
        dcterms:identifier="https://hdl.handle.net/21.14100/5ae4d3c4-5f0c-3f1a-9a5b-1d8e6c2b7e01"])
entity(hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
entity(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png,
       [prov:type='ref:Figure'])
entity(ref-diagnostic:esmvaltool/transient-climate-response-emissions@1,
       [prov:type='prov:Plan',
        prov:label="esmvaltool/transient-climate-response-emissions@1",
        ref:provider="esmvaltool",
        ref:diagnostic="transient-climate-response-emissions",
        ref:diagnostic_version=1,
        dcterms:title="Transient Climate Response to Cumulative CO2 Emissions"])
entity(software:conda/esmvaltool-abc,
       [prov:type='ref:SoftwareEnvironment',
        ref:platform="linux-64",
        ref:python_version="3.13",
        ref:package_count=489,
        ref:packages_sha256="a0c45a4fcc8b0b3079e259c4c25546b027abb2977953e15e2186424a5166d1c9",
        ref:packages="{\"esmvalcore\": \"2.15.0\", \"esmvaltool\": \"2.15.0\", \"numpy\": \"2.3.4\"}" %% rdf:JSON])
```

///

### Association and Attribution

The software that performed an activity is linked to it by `wasAssociatedWith`.
The association names the diagnostic the activity carried out as its plan (`prov:hadPlan`),
so every activity of an execution can be traced to the diagnostic version that defined it.
REF steps are associated with the provider's wrapper (following the plan) and with `climate-ref`,
tool activities with the tools that ran.

Authorship of a file is expressed by `wasAttributedTo`, as recorded by tools that know it,
such as the authors of an ESMValTool diagnostic script.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    run["ref-activity:esmvaltool/run"]:::activity
    tool[/"software:esmvaltool==2.15.0"\]:::agent
    plan(["ref-diagnostic:esmvaltool/tcre@1"]):::entity
    figure(["ref-entity:plots/tcre.png"]):::entity
    author[/"author:Doe, Jane"\]:::agent
    run -- wasAssociatedWith --> tool
    run -. hadPlan .-> plan
    figure -. wasAttributedTo .-> author
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 1 stroke:#8e44ad,stroke-width:1.5px,color:#8e44ad
    linkStyle 2 stroke:#d68910,stroke-width:1.5px,color:#d68910
```

/// details | PROV-N example of association and attribution
    type: example

```text
activity(ref-activity:esmvaltool/run, 2026-12-14T14:37:28+00:00, 2026-12-14T14:52:03+00:00,
         [prov:label="esmvaltool/run"])
agent(software:esmvaltool\=\=2.15.0,
      [prov:type='prov:SoftwareAgent',
       ref:software_name="esmvaltool",
       ref:software_version="2.15.0",
       dcterms:identifier="https://doi.org/10.5281/zenodo.21029532"])
entity(ref-diagnostic:esmvaltool/transient-climate-response-emissions@1,
       [prov:type='prov:Plan',
        prov:label="esmvaltool/transient-climate-response-emissions@1",
        ref:provider="esmvaltool",
        ref:diagnostic="transient-climate-response-emissions",
        ref:diagnostic_version=1,
        dcterms:title="Transient Climate Response to Cumulative CO2 Emissions"])
entity(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, [prov:type='ref:Figure'])
agent(author:Doe%2C%20Jane, [prov:type='prov:Person'])

wasAssociatedWith(ref-activity:esmvaltool/run, software:esmvaltool\=\=2.15.0,
                  ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
wasAttributedTo(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, author:Doe%2C%20Jane)
```

///

### Data Derivation

An activity `used` the files it read, and the files it wrote `wasGeneratedBy` it.
Each generated file `wasDerivedFrom` the files it was made from, naming the activity that made it.
Where a tool does not report which inputs an output was made from,
the output derives from every file holding data that the activity used.
Files that only configure an activity, such as parameter files shipped with a provider or [settings](#Settings),
are used but not derived from.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    source(["hdl:21.14100/db9ad393-…"]):::entity
    task["ref-activity:esmvaltool/task/tcre/tas"]:::activity
    output(["ref-entity:preproc/tcre/tas/tas.nc"]):::entity
    task -- used --> source
    output -- wasGeneratedBy --> task
    output -. wasDerivedFrom .-> source
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 1 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 2 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
```

/// details | PROV-N example of data derivation
    type: example

```text
entity(hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
activity(ref-activity:esmvaltool/task/tcre/tas, -, -, [prov:label="tcre/tas"])
entity(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc,
       [preprocessor:regrid="{'target_grid': '1x1'}"])

used(ref-activity:esmvaltool/task/tcre/tas, hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9, -)
wasGeneratedBy(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, ref-activity:esmvaltool/task/tcre/tas, -)
wasDerivedFrom(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc,
               hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9,
               ref-activity:esmvaltool/task/tcre/tas, -, -)
```

///

### Datasets and Files

An input dataset is a [`ref:Dataset`](#Dataset) and a `prov:Collection` whose members (`hadMember`) are its files.
A figure's lineage therefore reaches the datasets it was made from through the files it derives from.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    dataset(["esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815"]):::entity
    file(["hdl:21.14100/db9ad393-…"]):::entity
    dataset -. hadMember .-> file
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#16a085,stroke-width:1.5px,color:#16a085
```

/// details | PROV-N example of a dataset and its file
    type: example

```text
entity(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
       [prov:type='ref:Dataset',
        prov:type='prov:Collection',
        ref:source_type="cmip6",
        ref:slug="CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815",
        dcterms:identifier="https://doi.org/10.22033/esgf/cmip6.10736",
        dcterms:identifier="https://hdl.handle.net/21.14100/5ae4d3c4-5f0c-3f1a-9a5b-1d8e6c2b7e01"])
entity(hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)

hadMember(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
          hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
```

///

### Tool Calls

A REF step that calls into a tool starts the tool's activity (`wasStartedBy`, with the step as the starter).
The tool activity used the [software environment](#SoftwareEnvironment) it ran in,
in the role [`ref:Environment`](#Environment).
Settings that the step prepared for the tool without writing them to a file are an entity of type
[`ref:Settings`](#Settings), generated by the step and used by the tool activity.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    step["ref-activity:ref/prepare-inputs"]:::activity
    setup(["ref-execution:ilamb/setup"]):::entity
    ilambRun["ref-activity:ilamb3/run_single_block"]:::activity
    environment(["software:python/49d45c8edd549b2a"]):::entity
    setup -- wasGeneratedBy --> step
    ilambRun -- used --> setup
    ilambRun -- "used (role ref:Environment)" --> environment
    ilambRun -. wasStartedBy .-> step
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 1 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 2 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 3 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
```

/// details | PROV-N example of a tool call
    type: example

```text
activity(ref-activity:ref/prepare-inputs, 2026-12-14T14:37:29+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ref/prepare-inputs",
          ref:run="10d25c2c-fa95-4b06-b3bb-419ac996be13",
          ref:output_fragment="ilamb/lai-avh15c1/r1i1p1f1_CanESM5_g7_v1_5c0e9a41/212",
          ref:execution_group="cmip6_r1i1p1f1_CanESM5",
          ref:selectors="{\"cmip6\": {\"member_id\": \"r1i1p1f1\", \"source_id\": \"CanESM5\"}}" %% rdf:JSON,
          ref:dataset_hash="2ec4ed18a7e7acfee2fd07ceb0ebf51978d97405"])
entity(ref-execution:ilamb/setup,
       [prov:type='ref:Settings',
        ref-param:options="{\"relationships\": {}, \"sources\": {\"lai\": \"ilamb/lai/AVH15C1/lai.nc\"}}" %% rdf:JSON,
        ref-param:configuration="{\"model_name_facets\": [\"source_id\"], \"run_mode\": \"interactive\"}" %% rdf:JSON])
activity(ref-activity:ilamb3/run_single_block, 2026-12-14T14:37:29+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ilamb3/run_single_block"])
entity(software:python/49d45c8edd549b2a,
       [prov:type='ref:SoftwareEnvironment',
        ref:platform="linux-x86_64",
        ref:python_version="3.12.13",
        ref:package_count=290,
        ref:packages_sha256="49d45c8edd549b2ac182d92f7a02543a93934a9f7bba10d4b4322c3e8c2053c9",
        ref:packages="{\"ilamb3\": \"2026.6.15\", \"numpy\": \"2.5.2\", \"xarray\": \"2026.7.0\"}" %% rdf:JSON])

wasGeneratedBy(ref-execution:ilamb/setup, ref-activity:ref/prepare-inputs, -)
used(ref-activity:ilamb3/run_single_block, ref-execution:ilamb/setup, -)
used(ref-activity:ilamb3/run_single_block, software:python/49d45c8edd549b2a, -,
     [prov:role='ref:Environment'])
wasStartedBy(ref-activity:ilamb3/run_single_block, -, ref-activity:ref/prepare-inputs, -)
```

///

### Callbacks

Some tools call back into REF code while they run, such as the data transforms that ilamb3 applies.
Such a call is an activity of type [`ref:Callback`](#Callback), associated with the REF wrapper whose code ran,
and started by the tool activity.
The tool activity `wasInformedBy` the callback, since the tool continues with what the REF code returned in memory.
Repeated calls of the same code are one activity, whose
[`ref-param:settings`](param/index.md#settings) lists the distinct settings it ran with.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    ilambRun["ref-activity:ilamb3/run_single_block"]:::activity
    coarsen["ref-activity:ref/climate_ref_coarsen_spatial"]:::activity
    wrapper[/"software:climate-ref-ilamb==0.20.5"\]:::agent
    coarsen -. wasStartedBy .-> ilambRun
    ilambRun -- wasInformedBy --> coarsen
    coarsen -- wasAssociatedWith --> wrapper
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
    linkStyle 1 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
    linkStyle 2 stroke:#d68910,stroke-width:1.5px,color:#d68910
```

/// details | PROV-N example of a callback
    type: example

```text
activity(ref-activity:ilamb3/run_single_block, 2026-12-14T14:37:31+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ilamb3/run_single_block"])
activity(ref-activity:ref/climate_ref_coarsen_spatial, 2026-12-14T14:37:31+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ref/climate_ref_coarsen_spatial",
          prov:type='ref:Callback',
          ref-param:settings="[{\"resolution\": 0.5, \"variable_id\": \"lai\"}]" %% rdf:JSON])
agent(software:climate-ref-ilamb\=\=0.20.5,
      [prov:type='prov:SoftwareAgent',
       ref:software_name="climate-ref-ilamb",
       ref:software_version="0.20.5",
       dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])
entity(ref-diagnostic:ilamb/lai-avh15c1@5,
       [prov:type='prov:Plan',
        prov:label="ilamb/lai-avh15c1@5",
        ref:provider="ilamb",
        ref:diagnostic="lai-avh15c1",
        ref:diagnostic_version=5,
        dcterms:title="lai-AVH15C1"])

wasStartedBy(ref-activity:ref/climate_ref_coarsen_spatial, -, ref-activity:ilamb3/run_single_block, -)
wasInformedBy(ref-activity:ilamb3/run_single_block, ref-activity:ref/climate_ref_coarsen_spatial)
wasAssociatedWith(ref-activity:ref/climate_ref_coarsen_spatial, software:climate-ref-ilamb\=\=0.20.5,
                  ref-diagnostic:ilamb/lai-avh15c1@5)
```

///

### Cached Files

Files that the REF derives once and reuses in later executions, such as coarsened reference data,
are [`ref:CachedFile`](#CachedFile) entities with their own record of how they were made.
Since they outlive the execution that made them, they and the activity that made them are in the `ref-cache:`
namespace rather than in an execution's.
An execution that reads a cached file uses it in place of the files it was made from.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    source(["registry:obs4ref/…/lai_mon_gn.nc"]):::entity
    making["ref-cache:ilamb-coarsened/lai_….nc/activity"]:::activity
    cached(["ref-cache:ilamb-coarsened/lai_….nc"]):::entity
    ilambRun["ref-activity:ilamb3/run_single_block"]:::activity
    making -- used --> source
    cached -- wasGeneratedBy --> making
    cached -. wasDerivedFrom .-> source
    ilambRun -- used --> cached
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 1 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 2 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 3 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
```

/// details | PROV-N example of a cached file
    type: example

```text
entity(registry:obs4ref/obs4REF.NOAA-NCEI.LAI-AVHRR-5-0.mon.lai.gn.v20250101/lai_mon_gn.nc)
activity(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc/activity,
         2026-12-14T14:37:31+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ref/climate_ref_coarsen_spatial",
          ref:transform="climate_ref_coarsen_spatial"])
entity(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc,
       [prov:type='ref:CachedFile',
        ref-param:cache_version="4" %% rdf:JSON,
        ref-param:resolution="0.5" %% rdf:JSON,
        ref-param:variable_id="lai"])
activity(ref-activity:ilamb3/run_single_block, 2026-12-14T14:37:31+00:00, 2026-12-14T14:37:31+00:00,
         [prov:label="ilamb3/run_single_block"])

used(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc/activity,
     registry:obs4ref/obs4REF.NOAA-NCEI.LAI-AVHRR-5-0.mon.lai.gn.v20250101/lai_mon_gn.nc, -)
wasGeneratedBy(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc,
               ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc/activity, -)
wasDerivedFrom(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc,
               registry:obs4ref/obs4REF.NOAA-NCEI.LAI-AVHRR-5-0.mon.lai.gn.v20250101/lai_mon_gn.nc,
               ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc/activity, -, -)
used(ref-activity:ilamb3/run_single_block, ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc, -)
```

///

### Chart Queries

The values in a chart usually come from many executions.
When asked how they were read, the REF describes the read as an activity of type [`ref:Query`](#Query)
that used the result bundles of every execution behind the values,
with the filter that selected them as an attribute.
Such a document is made on request and is not stored.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    query["ref-query:activity/query-values"]:::activity
    bundle1(["ref-entity:diagnostic.json (execution 1)"]):::entity
    bundle2(["ref-entity:diagnostic.json (execution 2)"]):::entity
    refAgent[/"software:climate-ref==0.20.5"\]:::agent
    query -- used --> bundle1
    query -- used --> bundle2
    query -- wasAssociatedWith --> refAgent
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 1 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 2 stroke:#d68910,stroke-width:1.5px,color:#d68910
```

/// details | PROV-N example of a chart query
    type: example

```text
activity(ref-query:activity/query-values, 2026-12-14T15:02:11+00:00, -,
         [prov:type='ref:Query',
          prov:label="ref/query-values",
          ref:filter="{\"diagnostic_slug\": \"transient-climate-response-emissions\"}" %% rdf:JSON,
          ref:value_type="scalar",
          ref:diagnostic_versions="{\"esmvaltool/transient-climate-response-emissions\": [1]}" %% rdf:JSON])
entity(ref-entity:diagnostic.json)
entity(ref-entity_1:diagnostic.json)
agent(software:climate-ref\=\=0.20.5,
      [prov:type='prov:SoftwareAgent',
       ref:software_name="climate-ref",
       ref:software_version="0.20.5",
       dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])

used(ref-query:activity/query-values, ref-entity:diagnostic.json, -)
used(ref-query:activity/query-values, ref-entity_1:diagnostic.json, -)
wasAssociatedWith(ref-query:activity/query-values, software:climate-ref\=\=0.20.5, -)
```

Here `ref-entity:` and `ref-entity_1:` are the namespaces of the two executions' runs.

///

### Example

Below is a typical graph of a single diagnostic execution, an ESMValTool diagnostic,
with its records grouped by where they come from.
Every node carries attributes that are not shown, and the associations of the REF's steps with `climate-ref`
are left out for readability.

```mermaid
---
config:
  flowchart:
    wrappingWidth: 600
---
flowchart BT
    subgraph inputGroup ["Input data (esgf:, hdl:, registry:)"]
        dataset(["dataset<br/>CMIP6.….Amon.tas.gn.v20190815"]):::entity
        input(["hdl:21.14100/db9ad393-…"]):::entity
        base(["recipe_ref_tcre.yml<br/>(recipe registry)"]):::entity
    end
    subgraph runGroup ["This run (ref-activity:, ref-entity:)"]
        writeRecipe["ref/write-recipe"]:::activity
        recipe(["recipe.yml"]):::entity
        runProvider["ref/run-provider"]:::activity
        run["esmvaltool/run"]:::activity
        preprocess["esmvaltool/task/tcre/tas"]:::activity
        preprocessed(["preproc/…/tas.nc"]):::entity
        calculate["esmvaltool/task/tcre/calculate"]:::activity
        figure(["plots/…/tcre.png<br/>(ref:Figure)"]):::entity
        data(["work/…/tcre.nc"]):::entity
        build["ref/build-result"]:::activity
        bundle(["diagnostic.json"]):::entity
    end
    subgraph planGroup ["Plan (ref-diagnostic:)"]
        plan(["esmvaltool/transient-climate-response-emissions@1"]):::entity
    end
    subgraph softwareGroup ["Software (software:)"]
        wrapper[/"climate-ref-esmvaltool==0.20.5"\]:::agent
        esmvaltool[/"esmvaltool==2.15.0"\]:::agent
        esmvalcore[/"esmvalcore==2.15.0"\]:::agent
        environment(["environment<br/>conda/esmvaltool-…"]):::entity
    end

    dataset -. hadMember .-> input
    writeRecipe -- used --> base
    writeRecipe -- wasAssociatedWith --> wrapper
    writeRecipe -. hadPlan .-> plan
    recipe -- wasGeneratedBy --> writeRecipe
    recipe -. wasDerivedFrom .-> base
    runProvider -- wasAssociatedWith --> wrapper
    runProvider -. hadPlan .-> plan
    run -. wasStartedBy .-> runProvider
    run -- used --> input
    run -- "used (role ref:Environment)" --> environment
    run -- wasAssociatedWith --> esmvaltool
    run -- wasAssociatedWith --> esmvalcore
    run -. hadPlan .-> plan
    preprocess -- used --> input
    preprocess -. wasStartedBy .-> run
    preprocess -- wasAssociatedWith --> esmvalcore
    preprocessed -- wasGeneratedBy --> preprocess
    preprocessed -. wasDerivedFrom .-> input
    calculate -- used --> preprocessed
    calculate -. wasStartedBy .-> run
    calculate -- wasAssociatedWith --> esmvaltool
    calculate -- wasAssociatedWith --> esmvalcore
    figure -- wasGeneratedBy --> calculate
    figure -. wasDerivedFrom .-> preprocessed
    data -- wasGeneratedBy --> calculate
    data -. wasDerivedFrom .-> preprocessed
    build -- used --> figure
    build -- used --> data
    build -- wasAssociatedWith --> wrapper
    build -. hadPlan .-> plan
    bundle -- wasGeneratedBy --> build
    bundle -. wasDerivedFrom .-> data
    bundle -. wasDerivedFrom .-> figure
    classDef entity fill:#FFFC87,stroke:#9A9A00,color:#000000
    classDef activity fill:#9FB1FC,stroke:#3949AB,color:#000000
    classDef agent fill:#FED37F,stroke:#B9770E,color:#000000
    linkStyle 0 stroke:#16a085,stroke-width:1.5px,color:#16a085
    linkStyle 1 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 2 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 3 stroke:#8e44ad,stroke-width:1.5px,color:#8e44ad
    linkStyle 4 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 5 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 6 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 7 stroke:#8e44ad,stroke-width:1.5px,color:#8e44ad
    linkStyle 8 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
    linkStyle 9 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 10 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 11 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 12 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 13 stroke:#8e44ad,stroke-width:1.5px,color:#8e44ad
    linkStyle 14 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 15 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
    linkStyle 16 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 17 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 18 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 19 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 20 stroke:#7d3c98,stroke-width:1.5px,color:#7d3c98
    linkStyle 21 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 22 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 23 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 24 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 25 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 26 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 27 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 28 stroke:#1f6fb2,stroke-width:1.5px,color:#1f6fb2
    linkStyle 29 stroke:#d68910,stroke-width:1.5px,color:#d68910
    linkStyle 30 stroke:#8e44ad,stroke-width:1.5px,color:#8e44ad
    linkStyle 31 stroke:#c0392b,stroke-width:1.5px,color:#c0392b
    linkStyle 32 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    linkStyle 33 stroke:#7f7f7f,stroke-width:1.5px,color:#7f7f7f
    style inputGroup fill:#F7F7F7,stroke:#CCCCCC,color:#555555
    style runGroup fill:#F7F7F7,stroke:#CCCCCC,color:#555555
    style planGroup fill:#F7F7F7,stroke:#CCCCCC,color:#555555
    style softwareGroup fill:#F7F7F7,stroke:#CCCCCC,color:#555555
```

/// details | PROV-N of the full example
    type: example

```text
document
  prefix ref <https://climate-ref.org/ns#>
  prefix ref-param <https://climate-ref.org/ns/param#>
  prefix dcterms <http://purl.org/dc/terms/>
  prefix rdf <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
  prefix software <https://climate-ref.org/id/software/>
  prefix esgf <https://climate-ref.org/id/esgf/>
  prefix hdl <https://hdl.handle.net/>
  prefix registry <https://climate-ref.org/id/registry/>
  prefix ref-diagnostic <https://climate-ref.org/id/diagnostic/>
  prefix ref-activity <https://climate-ref.org/id/execution/ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0/activity/>
  prefix ref-entity <https://climate-ref.org/id/execution/ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0/entity/>
  prefix preprocessor <https://www.esmvaltool.org/preprocessor>

  entity(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
         [prov:type='ref:Dataset',
          prov:type='prov:Collection',
          ref:source_type="cmip6",
          ref:slug="CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815",
          dcterms:identifier="https://doi.org/10.22033/esgf/cmip6.10736",
          dcterms:identifier="https://hdl.handle.net/21.14100/5ae4d3c4-5f0c-3f1a-9a5b-1d8e6c2b7e01"])
  entity(hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
  hadMember(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815, hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
  entity(registry:esmvaltool-recipes-v2.15.0/ref/recipe_ref_tcre.yml)
  entity(ref-diagnostic:esmvaltool/transient-climate-response-emissions@1,
         [prov:type='prov:Plan',
          prov:label="esmvaltool/transient-climate-response-emissions@1",
          ref:provider="esmvaltool",
          ref:diagnostic="transient-climate-response-emissions",
          ref:diagnostic_version=1,
          dcterms:title="Transient Climate Response to Cumulative CO2 Emissions"])
  agent(software:climate-ref-esmvaltool\=\=0.20.5,
        [prov:type='prov:SoftwareAgent',
         ref:software_name="climate-ref-esmvaltool",
         ref:software_version="0.20.5",
         ref:git_commit="662c34b6251659257d822d281bd443599acb6bf3",
         dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])
  agent(software:climate-ref\=\=0.20.5,
        [prov:type='prov:SoftwareAgent',
         ref:software_name="climate-ref",
         ref:software_version="0.20.5",
         ref:git_commit="662c34b6251659257d822d281bd443599acb6bf3",
         dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])
  agent(software:esmvaltool\=\=2.15.0,
        [prov:type='prov:SoftwareAgent',
         ref:software_name="esmvaltool",
         ref:software_version="2.15.0",
         dcterms:identifier="https://doi.org/10.5281/zenodo.21029532"])
  agent(software:esmvalcore\=\=2.15.0,
        [prov:type='prov:SoftwareAgent',
         ref:software_name="esmvalcore",
         ref:software_version="2.15.0",
         dcterms:identifier="https://doi.org/10.5281/zenodo.21367848"])
  entity(software:conda/esmvaltool-abc,
         [prov:type='ref:SoftwareEnvironment',
          ref:platform="linux-64",
          ref:python_version="3.13",
          ref:package_count=489,
          ref:packages_sha256="a0c45a4fcc8b0b3079e259c4c25546b027abb2977953e15e2186424a5166d1c9",
          ref:packages="{\"esmvalcore\": \"2.15.0\", \"esmvaltool\": \"2.15.0\", \"numpy\": \"2.3.4\"}" %% rdf:JSON])
  activity(ref-activity:ref/write-recipe, 2026-12-14T14:37:20+00:00, 2026-12-14T14:37:21+00:00,
           [prov:label="ref/write-recipe",
            ref-param:base_recipe_hash="ab3f06d269bb2c1368f4dc39da9bcb232fb2adb1fa556ba769e6c16294ffb4a3",
            ref-param:edits="[\"TransientClimateResponseEmissions.update_recipe\", \"fix_annual_statistics_keep_year\"]" %% rdf:JSON,
            ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0",
            ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137",
            ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR",
            ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON,
            ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"])
  wasAssociatedWith(ref-activity:ref/write-recipe, software:climate-ref-esmvaltool\=\=0.20.5, ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
  wasAssociatedWith(ref-activity:ref/write-recipe, software:climate-ref\=\=0.20.5, -)
  entity(ref-entity:recipe.yml)
  used(ref-activity:ref/write-recipe, registry:esmvaltool-recipes-v2.15.0/ref/recipe_ref_tcre.yml, -)
  wasGeneratedBy(ref-entity:recipe.yml, ref-activity:ref/write-recipe, -)
  wasDerivedFrom(ref-entity:recipe.yml, registry:esmvaltool-recipes-v2.15.0/ref/recipe_ref_tcre.yml, ref-activity:ref/write-recipe, -, -)
  activity(ref-activity:ref/run-provider, 2026-12-14T14:37:21+00:00, 2026-12-14T14:52:03+00:00,
           [prov:label="ref/run-provider",
            ref-param:command="esmvaltool run --config-dir=config recipe.yml",
            ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0",
            ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137",
            ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR",
            ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON,
            ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"])
  wasAssociatedWith(ref-activity:ref/run-provider, software:climate-ref-esmvaltool\=\=0.20.5, ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
  wasAssociatedWith(ref-activity:ref/run-provider, software:climate-ref\=\=0.20.5, -)
  activity(ref-activity:esmvaltool/run, 2026-12-14T14:37:22+00:00, 2026-12-14T14:52:02+00:00,
           [prov:label="esmvaltool/run"])
  wasStartedBy(ref-activity:esmvaltool/run, -, ref-activity:ref/run-provider, -)
  used(ref-activity:esmvaltool/run, hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9, -)
  used(ref-activity:esmvaltool/run, software:conda/esmvaltool-abc, -,
       [prov:role='ref:Environment'])
  wasAssociatedWith(ref-activity:esmvaltool/run, software:esmvaltool\=\=2.15.0, ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
  wasAssociatedWith(ref-activity:esmvaltool/run, software:esmvalcore\=\=2.15.0, ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
  activity(ref-activity:esmvaltool/task/tcre/tas, -, -, [prov:label="tcre/tas"])
  activity(ref-activity:esmvaltool/task/tcre/calculate, -, -,
           [prov:label="tcre/calculate"])
  wasStartedBy(ref-activity:esmvaltool/task/tcre/tas, ref-entity:recipe.yml, ref-activity:esmvaltool/run, -)
  wasStartedBy(ref-activity:esmvaltool/task/tcre/calculate, ref-entity:recipe.yml, ref-activity:esmvaltool/run, -)
  entity(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc,
         [preprocessor:regrid="{'target_grid': '1x1'}"])
  used(ref-activity:esmvaltool/task/tcre/tas, hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9, -)
  wasGeneratedBy(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, ref-activity:esmvaltool/task/tcre/tas, -)
  wasDerivedFrom(ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9, ref-activity:esmvaltool/task/tcre/tas, -, -)
  wasAssociatedWith(ref-activity:esmvaltool/task/tcre/tas, software:esmvalcore\=\=2.15.0, -)
  entity(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png,
         [prov:type='ref:Figure'])
  entity(ref-entity:executions/recipe/work/tcre/calculate/tcre.nc)
  used(ref-activity:esmvaltool/task/tcre/calculate, ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, -)
  wasGeneratedBy(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, ref-activity:esmvaltool/task/tcre/calculate, -)
  wasDerivedFrom(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, ref-activity:esmvaltool/task/tcre/calculate, -, -)
  wasGeneratedBy(ref-entity:executions/recipe/work/tcre/calculate/tcre.nc, ref-activity:esmvaltool/task/tcre/calculate, -)
  wasDerivedFrom(ref-entity:executions/recipe/work/tcre/calculate/tcre.nc, ref-entity:executions/recipe/preproc/tcre/tas/tas.nc, ref-activity:esmvaltool/task/tcre/calculate, -, -)
  wasAssociatedWith(ref-activity:esmvaltool/task/tcre/calculate, software:esmvalcore\=\=2.15.0, -)
  wasAssociatedWith(ref-activity:esmvaltool/task/tcre/calculate, software:esmvaltool\=\=2.15.0, -)
  activity(ref-activity:ref/build-result, 2026-12-14T14:52:04+00:00, 2026-12-14T14:52:04+00:00,
           [prov:label="ref/build-result",
            ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0",
            ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137",
            ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR",
            ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON,
            ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"])
  wasAssociatedWith(ref-activity:ref/build-result, software:climate-ref-esmvaltool\=\=0.20.5, ref-diagnostic:esmvaltool/transient-climate-response-emissions@1)
  wasAssociatedWith(ref-activity:ref/build-result, software:climate-ref\=\=0.20.5, -)
  entity(ref-entity:diagnostic.json)
  used(ref-activity:ref/build-result, ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, -)
  wasDerivedFrom(ref-entity:diagnostic.json, ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, ref-activity:ref/build-result, -, -)
  used(ref-activity:ref/build-result, ref-entity:executions/recipe/work/tcre/calculate/tcre.nc, -)
  wasDerivedFrom(ref-entity:diagnostic.json, ref-entity:executions/recipe/work/tcre/calculate/tcre.nc, ref-activity:ref/build-result, -, -)
  wasGeneratedBy(ref-entity:diagnostic.json, ref-activity:ref/build-result, -)
endDocument
```

This is the complete document of the graph above, including the associations with `climate-ref` that the graph leaves out.
Its records are arranged for reading; the documents the REF writes sort them by identifier.

///

### Design Decisions

- **Implied relations are stated explicitly.**
  Where a relation follows from others, both forms are recorded:
  an activity that used and generated files also gets `wasDerivedFrom` relations between them,
  and a derivation that a tool reports with its activity is complemented by the `used` and `wasGeneratedBy`
  relations it implies.
  PROV-O encourages this: "When the qualified form is expressed, including the equivalent unqualified form
  can facilitate PROV-O consumption, and is thus encouraged."
  ([PROV-O, section 3.3](https://www.w3.org/TR/prov-o/#description-qualified-terms))
- **Namespaces lead to their definitions or further information.**
  Where possible the namespaces resolve to relevant documentation or further information about named entity or activity. The `ref:` and `ref-param:` namespaces resolve to these pages, with an anchor for every term,
  and the external vocabularies to their own definitions.
  Handles (`hdl:`) resolve to the record of the file they name. Similarly it is intended for the identifiers below `https://climate-ref.org/id/` to resolve to relevant pages on the dashboard about the respective execution.
- **Only identical records merge.**
  When documents are combined, records with the same identifier become one record.
  Records that describe the same thing in every execution, such as diagnostics, software versions and input data,
  therefore have the same identifier in every document, so that they merge.
  The activities and files of an execution, on the other hand, must stay separate from those of other executions.
  Their namespace URI contains the UUID of the run (see [Prefixes](#prefixes)), which keeps them apart,
  while their names stay short and readable, such as `ref-entity:plots/tcre.png`.
- **Persistent identifiers for inputs.**
  Input files that have a registered handle in their `tracking_id`, as CMIP6 and CMIP7 files do,
  are identified by that handle (`hdl:`).
  Datasets published on ESGF are identified by their `instance_id` (`esgf:`), other datasets by their registry (`registry:`).
  Executions based on the same input data therefore share these records.
- **Information of interest is provided in attributes.** Identifiers and titles may contain redundant information in a human readable format (e.g. `software:climate-ref==0.20.5`), but all values of interest are also exposed as attributes for programmatic consumption (here [`ref:software_name`](#software_name) and [`ref:software_version`](#software_version)).
- **Activities follow functional units.**
  Activities are created per functional unit of a calculation, such as a REF step or a task a tool reports,
  rather than per function in the source code.
  Where a tool reports no such units, one activity is created per call into the tool.
  At least one new activity is created whenever the code that runs changes owner,
  such as from the REF to a tool or from a tool back to the REF.
- **Files are typed by what they are, not by their role.**
  A figure is a [`ref:Figure`](#Figure), but no file is marked as an input, intermediate or result:
  that holds for one point in time only, and changes once a result is used as input to further calculation.
  The role of a file follows from the relations: an activity `used` it, or it `wasGeneratedBy` one.
- **No machine-specific paths.**
  Paths are relative to the execution's output directory or replaced with portable references,
  such as `registry:<registry>/<file>`, so that documents do not depend on the machine they were made on.

## Vocabulary

### Prefixes

| Prefix            | Namespace URI                                                   | Used for |
| ----------------- | --------------------------------------------------------------- | -------- |
| `prov:`           | [`http://www.w3.org/ns/prov#`](https://www.w3.org/TR/prov-o/)   | PROV's own types, roles and relations |
| `xsd:`, `rdf:`    | `http://www.w3.org/2001/XMLSchema#`, [`http://www.w3.org/1999/02/22-rdf-syntax-ns#`](https://www.w3.org/TR/rdf11-concepts/#section-json) | Datatypes of attribute values; `rdf:JSON` for values that hold JSON |
| `dcterms:`        | [`http://purl.org/dc/terms/`](https://www.dublincore.org/specifications/dublin-core/dcmi-terms/) | [`dcterms:title`](http://purl.org/dc/terms/title) of diagnostics, [`dcterms:bibliographicCitation`](http://purl.org/dc/terms/bibliographicCitation) (BibTeX) of reference data files, and [`dcterms:identifier`](http://purl.org/dc/terms/identifier) (DOIs and handles) of datasets and software, added when a document is read from the REF |
| `ref:`            | [`https://climate-ref.org/ns#`](#the-ref-vocabulary)           | The REF's types, roles and attributes, defined below |
| `ref-param:`      | [`https://climate-ref.org/ns/param#`](param/index.md)           | Free-form parameters of activities and settings |
| `ref-diagnostic:` | `https://climate-ref.org/id/diagnostic/`                        | Diagnostics, the plans of executions, as `<provider>/<diagnostic>@<version>` |
| `ref-activity:`   | `https://climate-ref.org/id/execution/<run uuid>/activity/`     | The activities of one run of an execution |
| `ref-entity:`     | `https://climate-ref.org/id/execution/<run uuid>/entity/`       | The files of one run of an execution, by their path in its output directory |
| `ref-execution:`  | `https://climate-ref.org/id/execution/<run uuid>/`              | Other records of one run, such as [settings](#Settings) |
| `software:`       | `https://climate-ref.org/id/software/`                          | Software agents as `<name>==<version>`, [software environments](#SoftwareEnvironment) and files of installed software |
| `esgf:`           | `https://climate-ref.org/id/esgf/`                              | Datasets published on ESGF (CMIP6, CMIP7, obs4MIPs) by their `instance_id`, and their files without a handle as `<instance_id>/<file name>` |
| `hdl:`            | [`https://hdl.handle.net/`](https://www.handle.net/)            | Files identified by the registered handle in their `tracking_id` |
| `registry:`       | `https://climate-ref.org/id/registry/`                          | Data the REF reads from its data registries, as `<registry>/<file>`, and datasets that are not on ESGF |
| `ref-cache:`      | `https://climate-ref.org/id/cache/`                             | [Cached files](#CachedFile) as `<cache>/<file>`, and the activities that made them |
| `ref-package:`    | `https://climate-ref.org/id/package/`                           | Files that ship with a Python package, such as parameter files, as `<name>==<version>/<file>` |
| `ref-query:`      | `https://climate-ref.org/id/query/<digest>/`                    | A read of the values of a chart ([`ref:Query`](#Query)) |

Records that a tool writes itself keep the namespaces of that tool,
such as ESMValTool's `author:` (`https://www.esmvaltool.org/author`)
or `preprocessor:` (`https://www.esmvaltool.org/preprocessor`).

When several documents are combined, PROV renames clashing prefixes,
such as the `ref-entity:` of a second run to `ref-entity_1:`; the namespace URIs stay unique.

### The `ref:` Vocabulary

The `ref:` namespace, `https://climate-ref.org/ns#`, holds the REF's own types, roles and attributes.
Its terms are fixed; free-form settings are in [`ref-param:`](param/index.md).
Every term is described in a block of the same form:

Description
:   What the term means.

URI
:   The full identifier of the term.

Applies to
:   The kind of record the term is used on.

Attributes
:   For types and records, every attribute that the REF sets on them, including PROV's own.

Value type
:   For attributes, the datatype of the value. Values that hold JSON are strings typed `rdf:JSON`.

Example
:   How the term appears in a document as obtained from the REF, written in PROV-N.

#### Types

##### `ref:Dataset` {#Dataset}

Description
:   An input dataset of an execution, as the REF ingested it, holding its files as members (`hadMember`).

URI
:   `https://climate-ref.org/ns#Dataset`

Applies to
:   `prov:Entity`, also typed `prov:Collection`

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:Dataset` and `prov:Collection`),
    [`ref:source_type`](#source_type),
    [`ref:slug`](#slug),
    [`dcterms:identifier`](http://purl.org/dc/terms/identifier) (DOIs and handles, added when a document is read from the REF)

Example
:   As written in PROV-N:

    ```text
    entity(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
           [prov:type='ref:Dataset',
            prov:type='prov:Collection',
            ref:source_type="cmip6",
            ref:slug="CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815",
            dcterms:identifier="https://doi.org/10.22033/esgf/cmip6.10736",
            dcterms:identifier="https://hdl.handle.net/21.14100/5ae4d3c4-5f0c-3f1a-9a5b-1d8e6c2b7e01"])
    hadMember(esgf:CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815,
              hdl:21.14100/db9ad393-222e-4462-831c-dcfb48059ad9)
    ```

##### `ref:Figure` {#Figure}

Description
:   A figure that an execution's output bundle registers.

URI
:   `https://climate-ref.org/ns#Figure`

Applies to
:   `prov:Entity`, a file in the execution's output directory (`ref-entity:`)

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:Figure`), and any attributes that the tool that made the figure records

Example
:   As written in PROV-N:

    ```text
    entity(ref-entity:executions/recipe/plots/tcre/calculate/tcre.png, [prov:type='ref:Figure'])
    ```

##### `ref:Settings` {#Settings}

Description
:   Settings that a REF step prepared for the tools it calls without writing them to a file, such as the options that the REF passes to ilamb3. They are generated by the step and used by the tool activities.

URI
:   `https://climate-ref.org/ns#Settings`

Applies to
:   `prov:Entity`, identified as `ref-execution:<name>`

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:Settings`),
    [`ref-param:options`](param/index.md#options),
    [`ref-param:configuration`](param/index.md#configuration),
    [`ref-param:unresolved_sources`](param/index.md#unresolved_sources) (if any),
    [`ref-param:unresolved_relationships`](param/index.md#unresolved_relationships) (if any)

Example
:   As written in PROV-N:

    ```text
    entity(ref-execution:ilamb/setup,
           [prov:type='ref:Settings',
            ref-param:options="{\"relationships\": {}, \"sources\": {\"lai\": \"ilamb/lai/AVH15C1/lai.nc\"}}" %% rdf:JSON,
            ref-param:configuration="{\"model_name_facets\": [\"source_id\"]}" %% rdf:JSON])
    ```

##### `ref:SoftwareEnvironment` {#SoftwareEnvironment}

Description
:   The software environment a tool ran in, such as a provider's conda environment (`software:conda/<environment>`) or the REF's own Python environment (`software:python/<hash of the installed packages>`). Tool activities use it in the role [`ref:Environment`](#Environment).

URI
:   `https://climate-ref.org/ns#SoftwareEnvironment`

Applies to
:   `prov:Entity`, identified in the `software:` namespace

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:SoftwareEnvironment`),
    [`ref:platform`](#platform),
    [`ref:python_version`](#python_version),
    [`ref:package_count`](#package_count),
    [`ref:packages_sha256`](#packages_sha256),
    [`ref:packages`](#packages) (the attributes other than the type are left out if the environment could not be described)

Example
:   As written in PROV-N:

    ```text
    entity(software:conda/esmvaltool-abc,
           [prov:type='ref:SoftwareEnvironment',
            ref:platform="linux-64",
            ref:python_version="3.13",
            ref:package_count=489,
            ref:packages_sha256="a0c45a4fcc8b0b3079e259c4c25546b027abb2977953e15e2186424a5166d1c9",
            ref:packages="{\"esmvalcore\": \"2.15.0\", \"esmvaltool\": \"2.15.0\"}" %% rdf:JSON])
    ```

##### `ref:Callback` {#Callback}

Description
:   An activity of REF code that a running tool called back into, such as a data transform that ilamb3 applies. It is started by the tool activity, which it informs (`wasInformedBy`).

URI
:   `https://climate-ref.org/ns#Callback`

Applies to
:   `prov:Activity`, identified as `ref-activity:ref/<name>`

Attributes
:   [`prov:startTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:endTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:Callback`),
    [`prov:label`](https://www.w3.org/TR/prov-dm/#term-attribute-label) (`ref/<name>`),
    [`ref-param:settings`](param/index.md#settings)

Example
:   As written in PROV-N:

    ```text
    activity(ref-activity:ref/climate_ref_coarsen_spatial, 2026-12-14T14:37:31+00:00, 2026-12-14T14:37:31+00:00,
             [prov:type='ref:Callback',
              prov:label="ref/climate_ref_coarsen_spatial",
              ref-param:settings="[{\"resolution\": 0.5, \"variable_id\": \"lai\"}]" %% rdf:JSON])
    ```

##### `ref:CachedFile` {#CachedFile}

Description
:   A file that the REF derived and cached for use by later executions, such as a coarsened reference dataset. The activity that made it is identified as the file followed by `/activity` and carries [`ref:transform`](#transform).

URI
:   `https://climate-ref.org/ns#CachedFile`

Applies to
:   `prov:Entity`, identified as `ref-cache:<cache>/<file>`

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:CachedFile`),
    [`ref-param:variable_id`](param/index.md#variable_id),
    [`ref-param:resolution`](param/index.md#resolution),
    [`ref-param:cache_version`](param/index.md#cache_version),
    [`ref:source_file`](#source_file) (for each source without a portable identifier)

Example
:   As written in PROV-N:

    ```text
    entity(ref-cache:ilamb-coarsened/lai_f55dbba1a3bf09fbfe23c77dbfc96156.nc,
           [prov:type='ref:CachedFile',
            ref-param:cache_version="4" %% rdf:JSON,
            ref-param:resolution="0.5" %% rdf:JSON,
            ref-param:variable_id="lai"])
    ```

##### `ref:Query` {#Query}

Description
:   An activity that read the values of a chart from the REF's database. It is made when the provenance of a chart is requested and is not stored.

URI
:   `https://climate-ref.org/ns#Query`

Applies to
:   `prov:Activity`, identified as `ref-query:activity/query-values`

Attributes
:   [`prov:startTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`ref:Query`),
    [`prov:label`](https://www.w3.org/TR/prov-dm/#term-attribute-label) (`ref/query-values`),
    [`ref:filter`](#filter),
    [`ref:value_type`](#value_type),
    [`ref:diagnostic_versions`](#diagnostic_versions),
    [`ref:outliers`](#outliers) (if enabled),
    [`ref:include_unverified`](#include_unverified) (if outlier detection is enabled),
    [`ref:unrecorded_executions`](#unrecorded_executions) (if any)

Example
:   As written in PROV-N:

    ```text
    activity(ref-query:activity/query-values, 2026-12-14T15:02:11+00:00, -,
             [prov:type='ref:Query',
              prov:label="ref/query-values",
              ref:filter="{\"diagnostic_slug\": \"transient-climate-response-emissions\"}" %% rdf:JSON,
              ref:value_type="scalar",
              ref:diagnostic_versions="{\"esmvaltool/transient-climate-response-emissions\": [1]}" %% rdf:JSON])
    ```

#### Roles

##### `ref:Environment` {#Environment}

Description
:   The role of a [software environment](#SoftwareEnvironment) in its usage by a tool activity that ran in it, given as [`prov:role`](https://www.w3.org/TR/prov-dm/#term-attribute-role).

URI
:   `https://climate-ref.org/ns#Environment`

Applies to
:   `used`, from a tool activity to a [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Example
:   `used(ref-activity:esmvaltool/run, software:conda/esmvaltool-abc, -, [prov:role='ref:Environment'])`

#### Records with PROV Types

These records have no `ref:` type, but carry `ref:` attributes.

##### REF Steps

Description
:   An activity that the REF performs itself, such as `ref/write-recipe` or `ref/build-result`.

Applies to
:   `prov:Activity`, identified as `ref-activity:ref/<step>`

Attributes
:   [`prov:startTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:endTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:label`](https://www.w3.org/TR/prov-dm/#term-attribute-label) (`ref/<step>`),
    [`ref-param:command`](param/index.md#command) (if the step runs a command),
    [`ref-param:base_recipe_hash`](param/index.md#base_recipe_hash) (`ref/write-recipe`),
    [`ref-param:edits`](param/index.md#edits) (`ref/write-recipe`),
    [`ref:run`](#run),
    [`ref:output_fragment`](#output_fragment),
    [`ref:execution_group`](#execution_group),
    [`ref:selectors`](#selectors),
    [`ref:dataset_hash`](#dataset_hash)

Example
:   As written in PROV-N:

    ```text
    activity(ref-activity:ref/run-provider, 2026-12-14T14:37:28+00:00, 2026-12-14T14:52:03+00:00,
             [prov:label="ref/run-provider",
              ref-param:command="esmvaltool run --config-dir=config recipe.yml",
              ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0",
              ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137",
              ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR",
              ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON,
              ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"])
    ```

##### Tool Activities

Description
:   A call that the REF made into a tool, or a task that a tool reports itself, such as `esmvaltool/run`.

Applies to
:   `prov:Activity`, identified as `ref-activity:<tool>/<name>`

Attributes
:   [`prov:startTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:endTime`](https://www.w3.org/TR/prov-dm/#term-Activity),
    [`prov:label`](https://www.w3.org/TR/prov-dm/#term-attribute-label) (and any attributes that the tool records itself)

Example
:   As written in PROV-N:

    ```text
    activity(ref-activity:esmvaltool/run, 2026-12-14T14:37:28+00:00, 2026-12-14T14:52:03+00:00,
             [prov:label="esmvaltool/run"])
    ```

##### Diagnostics

Description
:   The diagnostic version that an execution's activities follow, as the plan of their associations.

Applies to
:   `prov:Entity` of type `prov:Plan`, identified as `ref-diagnostic:<provider>/<diagnostic>@<version>`

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`prov:Plan`),
    [`prov:label`](https://www.w3.org/TR/prov-dm/#term-attribute-label) (`<provider>/<diagnostic>@<version>`),
    [`ref:provider`](#provider),
    [`ref:diagnostic`](#diagnostic),
    [`ref:diagnostic_version`](#diagnostic_version),
    [`dcterms:title`](http://purl.org/dc/terms/title) (the diagnostic's name)

Example
:   As written in PROV-N:

    ```text
    entity(ref-diagnostic:esmvaltool/transient-climate-response-emissions@1,
           [prov:type='prov:Plan',
            prov:label="esmvaltool/transient-climate-response-emissions@1",
            ref:provider="esmvaltool",
            ref:diagnostic="transient-climate-response-emissions",
            ref:diagnostic_version=1,
            dcterms:title="Transient Climate Response to Cumulative CO2 Emissions"])
    ```

##### Software

Description
:   A piece of software at the version that ran: the REF, its provider wrappers and the tools they run.

Applies to
:   `prov:Agent` of type `prov:SoftwareAgent`, identified as `software:<name>==<version>`, or `software:<name>` if the version is unknown

Attributes
:   [`prov:type`](https://www.w3.org/TR/prov-dm/#term-attribute-type) (`prov:SoftwareAgent`),
    [`ref:software_name`](#software_name),
    [`ref:software_version`](#software_version) (if known),
    [`ref:git_commit`](#git_commit) (if installed from git),
    [`ref:git_dirty`](#git_dirty) (if the checkout had changes),
    [`ref:dependencies`](#dependencies) (if the tool reports them),
    [`dcterms:identifier`](http://purl.org/dc/terms/identifier) (its DOI, added when a document is read from the REF)

Example
:   As written in PROV-N:

    ```text
    agent(software:climate-ref\=\=0.20.5,
          [prov:type='prov:SoftwareAgent',
           ref:software_name="climate-ref",
           ref:software_version="0.20.5",
           ref:git_commit="662c34b6251659257d822d281bd443599acb6bf3",
           dcterms:identifier="https://doi.org/10.5281/zenodo.24150257"])
    ```

#### Attributes of REF Steps

##### `ref:run` {#run}

Description
:   The UUID of the run of the execution that the step belongs to. It is also part of the namespace URIs of the run's activities and files.

URI
:   `https://climate-ref.org/ns#run`

Applies to
:   [REF steps](#ref-steps)

Value type
:   `xsd:string`, a UUID

Example
:   `ref:run="ebaaf7c7-4d85-5f07-a4a7-a2861f4a9ce0"`

##### `ref:output_fragment` {#output_fragment}

Description
:   The path of the execution's output directory relative to the REF's results directory, `<provider>/<diagnostic>/<group>/<execution id>`, which identifies the execution's results within a REF deployment.

URI
:   `https://climate-ref.org/ns#output_fragment`

Applies to
:   [REF steps](#ref-steps)

Value type
:   `xsd:string`

Example
:   `ref:output_fragment="esmvaltool/transient-climate-response-emissions/gn_r1i1p1f1_MPI-ESM1-2-LR_g42_v1_3f9a2c1d/137"`

##### `ref:execution_group` {#execution_group}

Description
:   The key of the execution group, made from the values of the [selectors](#selectors), with the keys of several source types joined by `__`. All executions of a diagnostic on the same group of datasets, such as reruns with newer data, share it.

URI
:   `https://climate-ref.org/ns#execution_group`

Applies to
:   [REF steps](#ref-steps)

Value type
:   `xsd:string`

Example
:   `ref:execution_group="cmip6_gn_r1i1p1f1_MPI-ESM1-2-LR"`

##### `ref:selectors` {#selectors}

Description
:   The facets that selected the execution's input datasets, by source type.

URI
:   `https://climate-ref.org/ns#selectors`

Applies to
:   [REF steps](#ref-steps)

Value type
:   `rdf:JSON`, an object of source types to objects of facets and their values

Example
:   `ref:selectors="{\"cmip6\": {\"grid_label\": \"gn\", \"member_id\": \"r1i1p1f1\", \"source_id\": \"MPI-ESM1-2-LR\"}}" %% rdf:JSON`

##### `ref:dataset_hash` {#dataset_hash}

Description
:   A hash of the execution's input datasets, which changes when any of them changes.

URI
:   `https://climate-ref.org/ns#dataset_hash`

Applies to
:   [REF steps](#ref-steps)

Value type
:   `xsd:string`, a SHA-1 hex digest

Example
:   `ref:dataset_hash="67dca075d8164f49ebdb07e6f8fcd3e1902b82ce"`

#### Attributes of Diagnostics

##### `ref:provider` {#provider}

Description
:   The slug of the provider of the diagnostic.

URI
:   `https://climate-ref.org/ns#provider`

Applies to
:   [Diagnostics](#diagnostics)

Value type
:   `xsd:string`

Example
:   `ref:provider="esmvaltool"`

##### `ref:diagnostic` {#diagnostic}

Description
:   The slug of the diagnostic within its provider.

URI
:   `https://climate-ref.org/ns#diagnostic`

Applies to
:   [Diagnostics](#diagnostics)

Value type
:   `xsd:string`

Example
:   `ref:diagnostic="transient-climate-response-emissions"`

##### `ref:diagnostic_version` {#diagnostic_version}

Description
:   The version of the diagnostic.

URI
:   `https://climate-ref.org/ns#diagnostic_version`

Applies to
:   [Diagnostics](#diagnostics)

Value type
:   `xsd:int`

Example
:   `ref:diagnostic_version=1`

#### Attributes of Datasets

##### `ref:source_type` {#source_type}

Description
:   The type of source a dataset belongs to: `cmip6`, `cmip7`, `obs4mips`, `obs4ref`, `pmp-climatology` or `esmvaltool-reference`.

URI
:   `https://climate-ref.org/ns#source_type`

Applies to
:   [`ref:Dataset`](#Dataset)

Value type
:   `xsd:string`

Example
:   `ref:source_type="cmip6"`

##### `ref:slug` {#slug}

Description
:   The identifier of a dataset in the REF's database, such as its `instance_id`.

URI
:   `https://climate-ref.org/ns#slug`

Applies to
:   [`ref:Dataset`](#Dataset)

Value type
:   `xsd:string`

Example
:   `ref:slug="CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v20190815"`

#### Attributes of Software

##### `ref:software_name` {#software_name}

Description
:   The name of a piece of software, as its package is named.

URI
:   `https://climate-ref.org/ns#software_name`

Applies to
:   [Software](#software)

Value type
:   `xsd:string`

Example
:   `ref:software_name="climate-ref"`

##### `ref:software_version` {#software_version}

Description
:   The version of a piece of software that ran, left out if it is unknown.

URI
:   `https://climate-ref.org/ns#software_version`

Applies to
:   [Software](#software)

Value type
:   `xsd:string`

Example
:   `ref:software_version="0.20.5"`

##### `ref:git_commit` {#git_commit}

Description
:   The git commit that a piece of software was installed from, for software installed from a git repository.

URI
:   `https://climate-ref.org/ns#git_commit`

Applies to
:   [Software](#software)

Value type
:   `xsd:string`, a commit hash

Example
:   `ref:git_commit="662c34b6251659257d822d281bd443599acb6bf3"`

##### `ref:git_dirty` {#git_dirty}

Description
:   Present and true if the checkout that the software was installed from had uncommitted changes to tracked files, so that the code that ran differs from [`ref:git_commit`](#git_commit).

URI
:   `https://climate-ref.org/ns#git_dirty`

Applies to
:   [Software](#software)

Value type
:   `xsd:boolean`

Example
:   `ref:git_dirty="true" %% xsd:boolean`

##### `ref:dependencies` {#dependencies}

Description
:   The versions of the libraries that a tool reports itself, such as those PMP lists in its output.

URI
:   `https://climate-ref.org/ns#dependencies`

Applies to
:   [Software](#software)

Value type
:   `rdf:JSON`, an object of package names to versions

Example
:   `ref:dependencies="{\"numpy\": \"2.5.3\", \"xarray\": \"2026.7.0\"}" %% rdf:JSON`

#### Attributes of Software Environments

##### `ref:platform` {#platform}

Description
:   The platform the environment is built for.

URI
:   `https://climate-ref.org/ns#platform`

Applies to
:   [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Value type
:   `xsd:string`

Example
:   `ref:platform="linux-64"`

##### `ref:python_version` {#python_version}

Description
:   The version of Python in the environment, or empty if it has none.

URI
:   `https://climate-ref.org/ns#python_version`

Applies to
:   [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Value type
:   `xsd:string`

Example
:   `ref:python_version="3.13"`

##### `ref:package_count` {#package_count}

Description
:   The number of packages installed in the environment.

URI
:   `https://climate-ref.org/ns#package_count`

Applies to
:   [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Value type
:   `xsd:int`

Example
:   `ref:package_count=489`

##### `ref:packages_sha256` {#packages_sha256}

Description
:   The SHA-256 of the sorted `name==version` list of every installed package, which tells environments apart.

URI
:   `https://climate-ref.org/ns#packages_sha256`

Applies to
:   [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Value type
:   `xsd:string`, a hex digest

Example
:   `ref:packages_sha256="a0c45a4fcc8b0b3079e259c4c25546b027abb2977953e15e2186424a5166d1c9"`

##### `ref:packages` {#packages}

Description
:   The versions of selected packages: the tools that ran, their direct dependencies, and a core stack such as Python, numpy, xarray and netCDF.

URI
:   `https://climate-ref.org/ns#packages`

Applies to
:   [`ref:SoftwareEnvironment`](#SoftwareEnvironment)

Value type
:   `rdf:JSON`, an object of package names to versions

Example
:   `ref:packages="{\"esmvalcore\": \"2.15.0\", \"esmvaltool\": \"2.15.0\", \"numpy\": \"2.3.4\"}" %% rdf:JSON`

#### Attributes of Cached Files

##### `ref:transform` {#transform}

Description
:   The name of the transform whose activity computed a [cached file](#CachedFile).

URI
:   `https://climate-ref.org/ns#transform`

Applies to
:   The activity that made a [`ref:CachedFile`](#CachedFile), `ref-cache:<cache>/<file>/activity`

Value type
:   `xsd:string`

Example
:   `ref:transform="climate_ref_coarsen_spatial"`

##### `ref:source_file` {#source_file}

Description
:   The file name of a source of a cached file that has no portable identifier, given instead of a `wasDerivedFrom` relation so that no machine-specific path is recorded. Sources from the REF's data registries and the execution's inputs have portable identifiers, so this only occurs for files from elsewhere.

URI
:   `https://climate-ref.org/ns#source_file`

Applies to
:   [`ref:CachedFile`](#CachedFile)

Value type
:   `xsd:string`, a file name without its directory

Example
:   `ref:source_file="lai_mon_gn.nc"`

#### Attributes of Queries

##### `ref:filter` {#filter}

Description
:   The filter that selected the values of a chart, with the fields that differ from their defaults.

URI
:   `https://climate-ref.org/ns#filter`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `rdf:JSON`, an object of filter fields to values

Example
:   `ref:filter="{\"diagnostic_slug\": \"transient-climate-response-emissions\"}" %% rdf:JSON`

##### `ref:value_type` {#value_type}

Description
:   Whether the chart shows scalar values or series.

URI
:   `https://climate-ref.org/ns#value_type`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `xsd:string`, `scalar` or `series`

Example
:   `ref:value_type="scalar"`

##### `ref:diagnostic_versions` {#diagnostic_versions}

Description
:   The versions of each diagnostic whose executions the values come from.

URI
:   `https://climate-ref.org/ns#diagnostic_versions`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `rdf:JSON`, an object of `<provider>/<diagnostic>` to a list of versions

Example
:   `ref:diagnostic_versions="{\"esmvaltool/transient-climate-response-emissions\": [1]}" %% rdf:JSON`

##### `ref:outliers` {#outliers}

Description
:   The policy that flagged unusual values, present only when outlier detection was enabled.

URI
:   `https://climate-ref.org/ns#outliers`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `rdf:JSON`, an object of the policy's settings

Example
:   `ref:outliers="{\"factor\": 10.0, \"group_by\": null, \"method\": \"iqr\", \"min_n\": 4}" %% rdf:JSON`

##### `ref:include_unverified` {#include_unverified}

Description
:   Whether executions whose only values are flagged as outliers were kept, present only when outlier detection was enabled.

URI
:   `https://climate-ref.org/ns#include_unverified`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `xsd:boolean`

Example
:   `ref:include_unverified="false" %% xsd:boolean`

##### `ref:unrecorded_executions` {#unrecorded_executions}

Description
:   The ids of executions behind the values whose provenance was not recorded, so that their files are not named.

URI
:   `https://climate-ref.org/ns#unrecorded_executions`

Applies to
:   [`ref:Query`](#Query)

Value type
:   `rdf:JSON`, a list of integers

Example
:   `ref:unrecorded_executions="[12, 15]" %% rdf:JSON`

### The `ref-param:` Vocabulary

The `ref-param:` namespace, `https://climate-ref.org/ns/param#`, holds the parameters and settings
that activities, [settings](#Settings) and [cached files](#CachedFile) report, such as the command a step ran.
Unlike the `ref:` terms, their names are chosen by the code that reports them.
They are described on [Provenance Parameters](param/index.md).

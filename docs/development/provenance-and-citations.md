# Provenance and citations internals

How climate-ref records provenance and citations.
For using them see [Cite and trace results](../how-to-guides/cite-and-trace-results.md);
for the vocabulary of the PROV documents see [Provenance Vocabulary](../ns/index.md);
for recording them in a provider see
[Adding custom diagnostics](../how-to-guides/adding_custom_diagnostics.md#6-record-provenance-and-declare-references-optional).

| Where                                       | What                                                               |
| ------------------------------------------- | ------------------------------------------------------------------ |
| `climate_ref_core.provenance`               | Namespaces, every `ref:` term by its function, and file names (`.vocabulary`), identifiers and portable references (`.identifiers`), the step log (`.steplog`), `ExecutionProvenance` and `lineage` (`.document`) |
| `climate_ref_core.software_environment`     | Environment snapshots (`ref_environment.json`), git commits        |
| `climate_ref_core.citations`                | `citations.bib`: `CitationEntry`, parsing, merging, writing        |
| `climate_ref_core.diagnostics`              | `build_from_output_bundle` writes both files                       |
| `climate_ref_esmvaltool.provenance`, `climate_ref_pmp.pmp_driver`, `climate_ref_ilamb.provenance` | Provider-specific records |
| `climate_ref.citations`                     | Dataset keys (`keys`), storage (`store`), lookups (`resolve`), dataset handles (`handles`), packaged reference data citations (`data/`) |
| `climate_ref.models.citation`               | The `citation`, `dataset_citation` and `execution_citation` tables |
| `climate_ref.results.provenance`, `.citations` | `reader.provenance` and `reader.citations`                     |

`climate_ref_core.provenance`, `.software_environment` and `.citations`, the providers' `provenance` modules,
`climate_ref.citations.*` and `climate_ref.results.provenance` and `.citations` list their public names in `__all__`;
core's are catalogued in the [API surface](../api-surface.md).
Import `climate_ref_core.provenance`'s names from the package itself: its submodules only organise the code.
Names with a leading underscore are internal, and appear below only to explain how the parts fit together.

```mermaid
flowchart LR
    step["provenance_step()"] --> log["ref_provenance_steps.jsonl"]
    log --> build["build_from_output_bundle()"]
    build --> prov["provenance.json"]
    build --> bib["citations.bib"]
    bib -- "ingest" --> db[("citation tables")]
    ingest["dataset ingest"] -- "keys, DOIs of the files" --> db
    resolve["ref citations resolve"] -- "citations, dataset handles" --> db
```

## Files written per execution

| File                         | Written                          | Holds                                          |
| ---------------------------- | -------------------------------- | ---------------------------------------------- |
| `ref_provenance_steps.jsonl` | During the run, one line per step | The step log (`OutputFile.STEP_LOG`), after the run record |
| `ref_environment.json`       | During the run, per tool activity | Snapshots of the environments tools ran in (`ENVIRONMENT_FILE`) |
| `provenance.json`            | When the result is built         | The PROV-JSON document (`OutputFile.PROVENANCE_DOCUMENT`) |
| `citations.bib`              | When the result is built         | Software, method and tool-reported entries (`CITATIONS_FILE`) |

`ExecutionResult.build_from_output_bundle` writes the last two and names them in `output.json`'s
provenance block under `prov_document` and `citations`.
Readers find the files through these keys, and `referenced_output_files()` counts them among the result's files.
A failure to write either is logged, never raised.
The worker builds them, because only it knows which software versions ran.
Building may happen later elsewhere (reingest, regression replay),
so the step log stores paths below the output directory relative to it.

## Step log and PROV document

`provenance_step(definition, name, agent=...)` yields a `ProvenanceStep` for the block to fill
(`used`, `generated`, `derivations`, `parameters`, `settings`, `produces_data`)
and appends it to the step log when the block ends. Nothing is logged if the block raises.
Inside it, `tool_activity(definition, step, name, tools=..., environment=...)` logs one call into a tool
as a `ToolActivity` nested in the step (`activities`), with its own `used`, `generated`, `derivations`,
`parameters`, `tools`, `commits`, `environment` and `activities`: the calls the tool made back into the REF,
such as the transforms ilamb3 runs, each a `ToolActivity` whose `tools` are the REF wrappers that ran.
REF code that a tool calls back into logs itself with `callback_activity(name, tools=..., settings=...)`:
inside a tool activity it finds or adds the callback `ref/<name>`, so the runs of one name are one callback
whose `settings` parameter (`Parameter.CALLBACK_SETTINGS`) lists their distinct settings and which ends when its last run
ends; outside one it records nothing.
While a callback runs, `calling_activity()` is the tool activity that called it, and
`note_used(reference, caller=True)` records a file on both, as ILAMB does for a cached file whose data the
transform returns to ilamb3.
With `track_outputs=True`, every file a block creates or changes counts as generated,
except the step log and `ref_environment.json`.
While a block runs, library code can reach the step, tool activity or callback as `current_step`.
A step records the git commits of its wrapper and of climate-ref (`commits`, see below).
A tool activity sets its own end time when its block ends; a callback that already has one, such as a transform
that ended before the tool call did, keeps it.
Because steps are appended, `Diagnostic.run` removes an existing step log (`clear_step_log()`) before `execute`,
so a rerun into an existing output directory (a test case run without `--clean`, a retry into the same folder)
does not carry the earlier run's steps into its document.
It then writes the run record (`start_run()`, a first line `{"run": "<uuid4>", "output_fragment": "<fragment>"}`),
which `_read_run_record()` reads and `read_step_log()` skips; logs without one
(`execute` called without `run`, as some tests do) stay readable.
A line of the log that is not JSON, such as one cut short when a worker was killed, is skipped with a warning,
so the other steps are kept.
Failures to record provenance or citations are logged as warnings (`log_provenance_failure()`), never raised:
a step that cannot be logged, a step log that cannot be removed, a document or `citations.bib` that cannot be
written, or a provider's records that cannot be read.
If the output directory cannot be listed before a tracked block, its outputs are not tracked,
rather than every file present afterwards counting as generated.
Every executor and the test-case runner go through `run`; code that calls `execute` directly should clear the log first.
Reingest and regression replay only call `build_execution_result` and keep the log, since the document is built from it.

`Diagnostic.run` runs `execute` inside `execute_step()`: if `execute` logged no step, as a diagnostic that
computes in Python (the example provider) does not, it logs `execute` (`ref/execute`) for it, by the wrapper,
which used every input file and generated every file `execute` created or changed, so the outputs derive from
the inputs. A diagnostic that logs its own steps keeps only those. Nothing is logged if `execute` raises.

`CommandLineDiagnostic.execute` logs `run-provider` with the command (`_run_command`, which PMP's annual cycle
calls once for each of its two commands).
When the diagnostic sets `tool_packages`, the command's run is a tool activity of that step that
used every input file (`input_paths()`) and the environment (`provider.software_environment(tool_packages)`),
with the versions and commits of `tool_packages` read from it; otherwise the step itself used the inputs.
Core names the activity (`_tool_activity_name()`) `<provider slug>/<script>` after the first Python script
(`*.py`) of the command, without its suffix, or `<provider slug>/run` when the command names none:
PMP's `mean_climate_driver.py -p <parameter file>` is `pmp/mean_climate_driver`,
`python <path>/enso_driver.py ...` is `pmp/enso_driver`, and `esmvaltool run ...` is `esmvaltool/run`.
The command itself is the step's `command` parameter.

`ExecutionProvenance(definition)` builds the document:

- The plan is the diagnostic version, `ref-diagnostic:<provider>/<diagnostic>@<version>` (`_diagnostic_identifier()`),
  a `prov:Plan` with `ref:provider`, `ref:diagnostic`, `ref:diagnostic_version` and the name as `dcterms:title`.
  Every execution of that version names the same plan, so documents merge on it.
  A dataset is a `ref:Dataset` and a `prov:Collection` with `ref:slug` and `ref:source_type`, holding its files;
  `_input_datasets()` names datasets and files (see below); `input_file_identifiers()` gives the files' identifiers
  to code outside the document, such as ILAMB's cache. The files are not typed (see [Types of files](#types-of-files)).
- The run UUID (`run_uuid`) is the logged one, or for logs without one (logs redacted for regression
  baselines, `execute` called without `run`) `_derived_run_uuid()`: `uuid5(NAMESPACE_URL, "https://climate-ref.org/id/execution/<fragment>")`.
  Output fragments are unique only per deployment, so a derived UUID is too.
- `add_step()` adds `ref-activity:ref/<name>` labelled `ref/<name>`
  (the step log and `provenance.steps` keep the bare name), with times, `ref-param:<parameter>` attributes and the
  `execution_attributes`, associated with the wrapper (following the plan), `climate-ref==<version>` and any
  `tools` the step ran itself, each with its commit. Each of its `settings` is a `ref:Settings` entity
  `ref-execution:<name>` it generated, with `ref-param:<name>` attributes. Its tool activities follow
  (`add_tool_activity()`).
- Parameters and settings are free-form, so they are in their own namespace, `ref-param:`, apart from the fixed
  `ref:` terms. A string is kept as it is; any other value the log holds (a mapping, a list, a number) is written as
  JSON typed `rdf:JSON` (`attribute_value()`), as are the REF's own JSON attributes (`json_value()`), so every
  JSON value is formatted alike, including ILAMB's cache records and the reader's chart reads.
- A software agent (`software()`, `software_attributes()`) states its name and version as `ref:software_name` and
  `ref:software_version`, so readers need not parse `name==version` (`software_name()` does where code must);
  an unknown or redacted version is left out. The REF itself is `ref_agent()`, `climate-ref==<version>`.
- `add_tool_activity()` adds `ref-activity:<name>` labelled `<name>`, with `ref-param:<parameter>` attributes,
  associated with each tool following the plan, credited.
  It used its environment (`environment()`) in the role `ref:Environment`,
  and was started by the step that made the call (`wasStartedBy`, with the step as the starter, without a trigger).
  It carries no `execution_attributes`; those are on the REF's steps.
  Its calls back into the REF are activities of type `ref:Callback`, associated with their wrappers,
  started by it, and informing it (`wasInformedBy`): the tool goes on with what the REF code returned in memory,
  so no entity links them.
- REF steps and their tool activities are not linked by `wasInformedBy`: where the call used something the step
  generated, such as settings, that path says it already, and where it used nothing, the step launched the call
  rather than informed it.
- A second activity with a name already used gets `-2`, `-3`, ... in log order, so rebuilding gives the same ids.
- A generated file derives from its `derivations`, or from every file the activity used that holds data:
  not `execution:` settings, nor files that ship with a package (`ref-package:`, such as PMP's parameter files),
  which configure the activity rather than feed it.
- The execution's facts are on every REF step, rather than on one main step:
  `ref:run`, `ref:output_fragment`, `ref:execution_group` (the group key), `ref:selectors` (`rdf:JSON`) and
  `ref:dataset_hash`.
- `add_logged_steps()` reads the step log (`read_step_log()`) and returns the steps it added;
  `import_native()` copies another document's records through a rename function (`copy_records()`),
  declaring only the namespaces the renamed records still use.
- `add_types(path, *types)` adds types, which say what a file is, such as `ref:Figure`.
- `add_build_step(cmec_output, bundles, derivations)` adds the build step: it used every output the bundle names
  (`CMECOutput.output_filenames()`), generated the bundles (`output.json`, `diagnostic.json` and `series.json`),
  each derived from every output unless `derivations` name its sources, with `produces_data=False`.
  `build_from_output_bundle` adds it unless the caller already did, and types the bundle's figures `ref:Figure`.
- `relative()` replaces the output directory, the input dataset directories and the provider's
  `_provenance_roots()` (see [Namespaces and portable references](#namespaces-and-portable-references))
  in every path and parameter, longest first, so no worker path leaks.
  The output directory itself, as in a command line, goes with the paths below it, before a directory it
  is nested in, such as the cache directory, could replace it.
- `write()` merges, deduplicates and sorts records (`deduplicated()`), so the same steps give the same file.

Providers build their document with `build_provenance(definition, prepare=..., extend=...)`:
it makes the `ExecutionProvenance`, reads the step log, lets `prepare` adjust the steps (PMP completes the version
of PMP), adds them, lets `extend` add the provider's records, and on a failure logs it and returns None.
`iter_activity_records(steps)` gives each step followed by its tool activities and their callbacks.

`credited` is the software of steps with `produces_data` set and of every tool activity; `ran` is every software agent.
`cited` is `credited`, or `ran` when nothing produced data (a run that logged no steps, such as a replay),
and is what `citations.bib` lists as software, so citations and provenance agree.

`lineage(document, target)` cuts what explains one entity: ancestors through derivation, generation,
attribution, specialisation, association, start, communication and membership,
plus the usage of context, `ref:SoftwareEnvironment` and `ref:Settings` entities.
Communication reaches the `ref:Callback` activities that informed a kept tool activity.
Other usage is not followed, so later steps and unrelated inputs drop out.
Membership is followed from a file to its dataset, so a figure's lineage reaches its datasets
(`datasets_of_output` finds them this way), and association reaches the plan.

### Reingest

Reingest copies the scratch directory, step log included, into a new output fragment and builds the result there.
The document keeps the run UUID, so the run's activities and files keep their identifiers.
The build is not the original one, though: the run record names the fragment the run wrote to,
and when it differs from the fragment being built (`ExecutionProvenance.build_step`),
the build step is `rebuild-result` (`ref-activity:ref/rebuild-result`) and no `ref/build-result` is added,
so merging the original and the rebuilt document shows both builds rather than one with two sets of times.
The REF steps' `ref:output_fragment` is the fragment being built.
A redacted fragment (`<OUTPUT_FRAGMENT>`, regression baselines) or none (no run record) builds `build-result`.

### Git commits

`distribution_commit()` reads, in order: PEP 610 `direct_url.json` `vcs_info.commit_id` (a VCS install),
a `+g<hash>` local version (setuptools-scm, hatch-vcs; abbreviated),
or for an editable install from a local directory that directory's `git rev-parse HEAD`,
with `-dirty` when `git status --porcelain --untracked-files=no` lists changes.
It is read on the worker when a step starts and cached for the process: a REF step records its wrapper and
`climate-ref` (or climate-ref-core where climate-ref is not installed); a tool activity records its tools'
commits from the environment's snapshot. The document has `ref:git_commit`, and `ref:git_dirty true` for `-dirty`.
Build steps, made at build time, record none.
A wheel from an index (ilamb3) or a conda build (`pcmdi_metrics`, whose `direct_url.json` names its feedstock
directory) records no commit.
ESMValTool and ESMValCore are installed by pip from the git commits the wrapper pins (`pip_packages`), so their
`direct_url.json` names those commits, and their metadata the versions ESMValTool reports in its log
(both 2.15.0 in the current environment), so the snapshot gives the pinned commits and the logged versions.

### Software environments

A tool activity's `environment` is a portable reference: `software:conda/<environment directory>` for conda
providers, whose directory name holds a hash of the lock file, or `software:python/<16 hex digits>` for the REF's
Python environment (in-process ilamb3), a hash of its `name==version` list.
`tool_activity` writes a snapshot of it to `ref_environment.json`, keyed by reference, so a build elsewhere can
describe it: platform (conda subdir or `sysconfig.get_platform()`), Python version, every package
(`conda-meta/*.json` plus the `site-packages` dist-info conda does not know; `importlib.metadata` for the REF),
their SHA-256, the selected packages and the tools' commits.
The document's `ref:SoftwareEnvironment` entity has `ref:platform`, `ref:python_version`, `ref:package_count`,
`ref:packages_sha256` and `ref:packages`, the versions of the selected packages only, as a JSON object by name:
the tools, their direct dependencies (conda `depends`, `Requires-Dist` without extras) and a core stack
(Python, numpy, scipy, pandas, xarray, dask, netCDF and HDF5, cftime, matplotlib).
Listing every package would add 290-490 packages per environment (ESMValTool 489, PMP 392, the REF 290),
12-20 kB of PROV-JSON on documents of 110-140 kB; the selection keeps 78, 32 and 22 (1.4-3.7 kB),
the hash still tells environments apart, and the full list stays in `ref_environment.json` (9-15 kB).

## Namespaces and portable references

Terms are in two hash namespaces below `https://climate-ref.org/ns`, so that one page can define them at anchors
([Provenance Vocabulary](../ns/index.md); add new terms there):

| Prefix            | URI                                                      | Holds                                            |
| ----------------- | -------------------------------------------------------- | ------------------------------------------------ |
| `ref:`            | `https://climate-ref.org/ns#`                            | Fixed vocabulary: types, roles and attributes    |
| `ref-param:`      | `https://climate-ref.org/ns/param#`                      | Free-form parameters and settings of steps, tool activities, settings entities and cached files |
| `dcterms:`        | `http://purl.org/dc/terms/`                              | `dcterms:title` of plans, `dcterms:bibliographicCitation` of reference files, `dcterms:identifier` (DOIs and dataset handles, when served) |

Things the REF names are below `https://climate-ref.org/id/` (`ID_URI`), so one rule on the web server can explain them:

| Prefix            | URI                                                         | Identifies                                       |
| ----------------- | ----------------------------------------------------------- | ------------------------------------------------ |
| `ref-activity:`   | `https://climate-ref.org/id/execution/<run uuid>/activity/` | The run's activities: `ref/write-recipe`, `esmvaltool/run`, `esmvaltool/task/<task>`, `pmp/<driver>`, `ilamb3/run_single_block` |
| `ref-entity:`     | `https://climate-ref.org/id/execution/<run uuid>/entity/`   | The run's files by path: `recipe.yml`, `executions/recipe/plots/x.png` |
| `ref-execution:`  | `https://climate-ref.org/id/execution/<run uuid>/`          | Other things of the run: `ilamb/setup`, `esmvaltool/preprocessor/<name>` |
| `software:`       | `https://climate-ref.org/id/software/`                      | Agents `<name>==<version>`; environments `conda/<env>`, `python/<hash>`; installed files `conda/<env>/…` |
| `esgf:`           | `https://climate-ref.org/id/esgf/`                          | ESGF datasets (CMIP6, CMIP7, obs4MIPs) by `instance_id`; their files as `<instance_id>/<file>`, unless a CMIP6 or CMIP7 file has a handle |
| `registry:`       | `https://climate-ref.org/id/registry/`                      | Other datasets as `<source type>/<slug>`, their files as `…/<file>`; registry files as `<registry>/<key>` |
| `ref-diagnostic:` | `https://climate-ref.org/id/diagnostic/`                    | Plans: diagnostic versions as `<provider>/<diagnostic>@<version>` |
| `ref-cache:`      | `https://climate-ref.org/id/cache/`                         | Cached files as `<cache>/<file>`, which outlive the run, and the activities that made them, `<cache>/<file>/activity` |
| `ref-package:`    | `https://climate-ref.org/id/package/`                       | Files that ship with a package, as `<name>==<version>/<file>` |
| `ref-query:`      | `https://climate-ref.org/id/query/<digest>/`                | A chart read: `activity/query-values`           |
| `hdl:`            | `https://hdl.handle.net/`                                   | CMIP6 and CMIP7 input files with a `tracking_id` handle, without `hdl:` |

`execution_namespaces(run)` gives the three run namespaces; nothing depends on the deployment.
The others are `Ns.SHARED`, which every document the REF writes declares, ILAMB's cache records included.
These URIs do not resolve yet; the intent is for them to lead to pages about the execution on the dashboard.
A chart read (`reader.provenance.for_values`) is `ref-query:activity/query-values`, labelled `ref/query-values`,
whose digest covers the executions and the query; it uses each execution's files in that run's `ref-entity`
namespace, so the prefixes of all but the first run are numbered (`ref-entity_1`, ...).
Readers take the run from the declared `ref-execution` namespace (`_execution_namespace()`, `_execution_run()` in `climate_ref.results.provenance`);
a document that declares none is treated as not recorded.

An input file is `hdl:<handle>` when it is a CMIP6 or CMIP7 file whose `tracking_id` is a `hdl:` handle;
otherwise it is its dataset's identifier followed by `/<file name>`.
Only these handles are used because they are registered (prefixes `21.14100` and `21.14107`) and name the file.
obs4MIPs and obs4REF tracking ids (`21.14102`) are mostly not registered, and derived files,
such as PMP climatologies or the REF's sample data, carry a handle inherited from another file,
so obs4MIPs files are always `esgf:<instance_id>/<file name>` and obs4REF and other registry files `registry:…`.
The tracking id comes from the dataset's `tracking_id` column; for a CMIP6 or CMIP7 row without one,
from the file's `tracking_id` global attribute
(`_read_tracking_id()`, which reads only the header, and only for those rows).
A file that is missing or unreadable there, as in a reingest or regression replay on another machine,
falls back to `esgf:<instance_id>/<file name>`, so such a build can name a file differently
from one where the file was readable; rows with the column filled are named alike everywhere.
Tools' records are not consulted, so providers pass nothing for this. The consequence: where the files are not
at hand and the row has no tracking id, as in a regression replay of an ESMValTool execution whose catalog lacks
the column, a CMIP6 or CMIP7 file is `esgf:<instance_id>/<file name>` rather than `hdl:<handle>`, although
ESMValTool's records hold its tracking id; those records still merge onto that identifier through the staging links.
The column is `DatasetFile.tracking_id`, a `file_specific_metadata` column of the CMIP6, CMIP7 and obs4MIPs
(and so obs4REF and PMP climatology) adapters, read by the parsers that open files (`read_tracking_id()`).
The CMIP6 DRS parser leaves it empty until finalisation; rows ingested before are filled by
`ref datasets ingest` without `--skip-existing`, since `register_dataset` updates changed file metadata.
Test-case catalogs (`catalog.yaml`) carry the column once `ref test-cases fetch` rewrites them.
obs4REF datasets are `registry:obs4ref/<slug>` even under the obs4MIPs source type.

Steps name files outside the output directory by portable references (`_dataset_reference()`,
`registry_reference()`, `cache_reference()`, `package_reference()`), which `portable_identifier()` maps:
`registry:`, `esgf:`, `hdl:` and `software:` references are the qualified names as written,
`cache:<cache>/<file>` and `package:<name>==<version>/<file>` become `ref-cache:…` and `ref-package:…`,
and `execution:<name>` is `ref-execution:<name>`.
`relative()` turns input dataset directories into their dataset's reference, such as `esgf:<instance_id>/`.
The other directories are core's, so providers declare none (`DiagnosticProvider._provenance_roots()`):
the provider's package directory is `package:<wrapper>==<version>/`, and `CondaDiagnosticProvider` adds its
environments' root as `software:conda/`.
`data_roots()` (in `climate_ref_core.providers`, as `climate_ref_core.provenance` imports no other part of core)
adds the directory (`abspath`) of every registry of `dataset_registry_manager` as `registry:<name>/`,
and the directory holding the REF's caches (`resolve_cache_dir()`, `REF_DATASET_CACHE_DIR` or the user cache)
as `cache:`, so a file of cache `<cache>` is `cache:<cache>/<file>`, such as ILAMB's
`cache:ilamb-coarsened/<file>`; registries are in it, but longer, so they are matched first.
Registries sharing a directory are named by the name that sorts first: `ilamb-regions` keeps its region masks in
the directory of `ilamb` (`cache_name="ilamb"`), so they are `registry:ilamb/<key>`.
Every provider maps every registry, so a file of another provider's registry, or one in a cache directory that is
not a registry, is a portable reference rather than an absolute path too.
`portable_path(path, roots)` maps a single path by the longest root it starts with, for records written outside
a document, such as ILAMB's cache records, which use `data_roots()`.
Local names are percent-encoded (`encode_local_name`), since CMIP activity ids and ESMValTool author names contain spaces.

### Types of files

Files are typed by what they are, not by their role:
`ref:Figure` marks the bundle's `plots`, and `ref:CachedFile` a file in a REF cache, such as ILAMB's coarsened
references (besides `ref:Dataset`, `ref:Settings`, `ref:SoftwareEnvironment` and `ref:Callback` for other records).
Roles such as input, intermediate or result data are deliberately not recorded: they hold for one execution only,
and stop being true once another execution or step adds to the graph and uses a result as its input.
A file's role follows from the relations instead: an activity `used` it, or it `wasGeneratedBy` one,
and a file both generated and used within the execution was intermediate.

## ESMValTool

`ESMValToolDiagnostic` logs `write-recipe` (used `registry:esmvaltool-recipes-v<version>/<recipe>`)
and `run-provider` with the tool activity of `esmvaltool run`, `esmvaltool/run` (`ESMVALTOOL_RUN`, core's name
for a command without a Python script), which used the inputs and the conda environment, with the versions and
pinned commits of ESMValTool and ESMValCore from its snapshot (see [Git commits](#git-commits)), and tracks no
outputs (`provenance_tracks_outputs = False`); ESMValTool's records describe them.
This already fits the REF-step-plus-tool-activity pattern: the import renames ESMValTool's run to the same
`ref-activity:esmvaltool/run`, so the two merge.
Staging the inputs only symlinks them into `climate_data/` and `reference_data/`, so it is not a step.

`_build_provenance` calls `build_provenance`, which adds the logged steps; its `prepare` leaves tools logged
without a version (the environment could not be described) out of `esmvaltool/run`, since the import credits the
versions the session's log or ESMValTool's records state (see below); its `extend` reads ESMValTool's
`*_provenance.xml` files (`read_esmvaltool_provenance`), whose local names are percent-encoded before parsing,
builds the table of staged files (`staged_file_table`): links read from the staged directories
(`_read_staged_links`), since staging paths change with the code; links recomputed from the definition
(`_staged_input_links()`) for a directory that is gone, as in a regression replay; and, for a staged file in
ESMValTool's records that matches neither, the input file of the same name if that name is unique.
Only links to input files are kept.
It then imports ESMValTool's records and adds the build step,
whose `series.json` derives only from the files the series were extracted from.
`_native_parts` finds their parts by record type and relations, not by identifier patterns:
the run is an activity in ESMValTool's `software` namespace or one that started another (`wasStartedBy`),
every other activity is a task, and a task whose outputs all carry `preprocessor:` settings is preprocessing;
software agents are agents typed `prov:SoftwareAgent` or in the `software` namespace;
`author` agents (or agents typed `prov:Person`) are authors and `project` agents projects.
ESMValTool's namespaces are matched by `_esmvaltool_kind()` (`http` or `https`, with or without `www`).
`_rename_esmvaltool_identifiers` maps:

- the run, found as above whatever its identifier, to `ref-activity:esmvaltool/run`;
- handles (`https://hdl.handle.net/`, a `file:hdl:…`) to `hdl:`, kept as they are;
- a staged `file:` to the input file's identifier, so ESMValTool's netCDF attributes merge onto it;
- other `file:` and `recipe:` identifiers to `ExecutionProvenance.reference()`, so outputs and `recipe.yml`
  get the same identifiers as the REF's own steps
  (a relative `file:` path is first resolved against the session, the output and the staged directories);
- tasks `task:<name>` to `ref-activity:esmvaltool/task/<name>` (a task in another ESMValTool namespace to
  `esmvaltool/<kind>/<name>`; one with an identifier of its own, such as `urn:uuid:`, keeps it),
  and `preprocessor:<name>` to `ref-execution:esmvaltool/preprocessor/<name>`;
- software agents `name==version` to `software:name==version`, so they merge with the REF's;
- everything else keeps its namespace. Strings pass through `relative()`.

ESMValTool names its run after `esmvalcore.__version__`, so that version is ESMValCore's.
`_esmvaltool_software` takes the versions from the logged `esmvaltool/run` activity, else the session's log,
else ESMValTool's records (ESMValCore's from the run, ESMValTool's only from an agent that names it);
commits only from the step log, so a run that logged none claims none.
The document then has `software:esmvaltool==<v>` and `software:esmvalcore==<v>`, both credited,
each with `ref:git_commit` when known; an unknown version gives the bare name (`software:esmvaltool`).
The run, labelled `esmvaltool/run` (ESMValTool's own label is kept besides), is associated with both and the plan,
and started by `run-provider` when logged.
Tasks, labelled with ESMValTool's name (`tcre/calculate`) unless labelled, are associated without a plan
with ESMValCore, which runs every task, and with ESMValTool only if they run a diagnostic script
from it: a preprocessing task runs only ESMValCore's code, so crediting ESMValTool for it would overstate.
ESMValTool records a task's outputs only by derivations that name the task. PROV implies that the task used the
source and generated the output (PROV-CONSTRAINTS Definition 4 and Inference 11), and the import states both
(`_add_implied_generation_and_usage`), as the REF's own records do: readers such as the `prov` library do not
draw PROV's inferences, and PROV-O encourages stating the simpler implied form alongside the detailed one.
Authors get `prov:type prov:Person` and projects `prov:Organization` (the `projects` of `config-references.yml`
are funding projects, programmes and agencies, collective agents as schema.org's `Project`, an `Organization`),
unless already typed.
ESMValTool's `file`, `recipe`, `task` and `software` namespaces are not declared, so no prefix such as
`software_1` appears; `preprocessor` stays declared, as ESMValTool names preprocessor settings in it.

`*_citation.bibtex` entries are added as method citations, without ESGF data (`without_esgf_data`),
before `ESMVALTOOL_CITATIONS` (see [Citations from providers](#citations-from-providers)).
If any of this fails, `None` is passed and the default document is written.

### If ESMValTool improves its format

Tests feed synthetic records of each change through the import (`test_future_formats_are_recognised`,
`test_provenance_document_from_a_future_esmvaltool`). What changes for us:

| ESMValTool change | Effect on the import |
| ----------------- | -------------------- |
| Software as a `prov:SoftwareAgent`, versions of ESMValTool and ESMValCore each recorded | Agents merge into `software:`; the version quirk and reading the main log become unnecessary; the run is found by `wasStartedBy` |
| Run and tasks with UUIDs and labels | The run is still `ref-activity:esmvaltool/run`; tasks keep their UUIDs; labels kept |
| Authors typed `prov:Person`, projects `prov:Organization` | The typing becomes a no-op |
| Files as `hdl:` handles | Kept as `hdl:`, merging with CMIP6 and CMIP7 input files named by their handle; staging links become unnecessary for them, but a file named otherwise (obs4MIPs, or a CMIP file whose tracking id could not be found) no longer merges |
| Files as relative paths | Resolved against the session first; absolute-path stripping becomes unnecessary for them |
| New namespaces | Kept as declared; nothing to change |
| Git commits recorded | Commits would come from the records too; the environment's snapshot stays a fallback |

## PMP and ILAMB

Neither tool reports lineage. Both follow one pattern: a REF step for what the REF prepares,
and one tool activity, started by it, for each call into the tool, associated with the tool and its environment.

- **PMP.** Each command is a REF step (`ref/run-provider` for ENSO and modes of variability;
  `ref/compute-climatology` and `ref/compute-metrics` for the annual cycle) that records the command,
  with one `pmp/<driver>` tool activity (core's name: the first `*.py` of the command, without suffix,
  such as `pmp/mean_climate_driver` or `pmp/enso_driver`) that used the inputs, the parameter files
  (`package:climate-ref-pmp==<version>/params/<file>`) and `software:conda/<pmp env>`, and generated what it wrote.
  Its outputs derive from the inputs, not from the parameter files (see above).
  `compute-metrics` generated `obs_dict.json`, which the REF writes for the driver;
  `pmp/mean_climate_driver` used the climatology files (`*.nc`) `pmp/pcmdi_compute_climatologies` generated,
  but not the figure of the climatology it also drew. `build_pmp_provenance` associates each driver run with `pcmdi_metrics==<version>`:
  the logged version, or PMP's own provenance block when none was logged or it was redacted,
  with the libraries PMP reports, by name, as the JSON attribute `ref:dependencies`.
- **ILAMB.** `ref/prepare-inputs` resolves the sources and reference files, builds the data frames, options and
  region masks, and writes nothing to disk, so it generated `ref-execution:ilamb/setup` (`ref:Settings`,
  with `ref-param:options`, `ref-param:configuration` and, by variable, `ref-param:unresolved_sources` and
  `ref-param:unresolved_relationships`, each JSON).
  Each `run.run_single_block` call (one per execution) is `ref-activity:ilamb3/run_single_block`,
  associated with `ilamb3==<version>` (named as the other providers name their tools, with the version and commit
  from the environment's snapshot, or the installed version when no snapshot could be taken), that used the setup,
  the model and reference files, the region masks and `software:python/<hash>`,
  and generated every file in the output directory.
  The settings are not in the output bundle; they are the entity that carries ilamb3's configuration
  from the preparation to the call, which is how the graph shows what the preparation contributed.
  ilamb3's file names give the derivations (`_output_derivations`): `Reference*` from the reference side
  (reference files, cached files, masks), `<source_id>*` from that source's model files and the reference side,
  and the rest (Taylor diagrams, `index.html`, logs) from every file.
  A cached file the call read stands in for the files it was made from (`note_cache_used`, `derive_outputs`):
  the call used the cached file and not those files, and its outputs derive from the cached file,
  and through its record from those files.
- **REF transforms inside ilamb3** (`_CoarsenSpatial`, `_RelationshipTimeTransform`, `_MsftmzToRapid`) run during the
  ilamb3 call, on data ilamb3 loaded, so each is a call back into the REF from the ilamb3 call
  (`transform_activity`, a `callback_activity` with the wrapper as its tool), not part of the preparation,
  which ran before any data was read:
  `ref-activity:ref/<transform>`, a `ref:Callback` associated with `climate-ref-ilamb==<version>`,
  started by the ilamb3 call, which it informed, with the distinct settings of its runs (ilamb3 runs a transform on the reference
  and on every model) in `ref-param:settings`.
  While it runs it is `current_step`, so what it reads is recorded on it.
  The coarsening also caches its result for other executions, so it keeps its own activity:
  it writes `<file>.prov.json` next to each file in the `ilamb-coarsened` cache, holding the file
  `ref-cache:ilamb-coarsened/<file>` and the activity `ref-cache:ilamb-coarsened/<file>/activity`
  labelled `ref/<transform>`, with sources named as in the execution (`_source_identifier`);
  the cached file has its settings as `ref-param:` attributes, typed as an execution's parameters
  (numbers as `rdf:JSON`); the activity that made it names the wrapper, so it has no attribution.
  A reference of several files is one dataset to ilamb3 (`open_mfdataset`), whose `encoding["source"]` names
  only the first file, so the preparation records which files ilamb3 opens together (`_note_file_groups`), and
  the cache key and the sources cover all of them (`source_files`).
  The transform's activity and the ilamb3 call used `cache:ilamb-coarsened/<file>` (`note_cache_used`), and
  `build_ilamb_provenance` imports the record as it is.
  The cached file is a new file: it does not keep its source's `tracking_id` (no handle is made for it),
  and a line appended to its `history` says the REF coarsened it, with the transform, the target resolution and
  the number of source files. The field returned to ilamb3 is described alike whether computed or read from the
  cache, so ilamb3's `Reference.nc` does not inherit the source's tracking id either.
  A change to how the cache or its record is written bumps `_CoarsenSpatial._CACHE_VERSION`, which is part of the
  cache key, so earlier files and their records are recomputed rather than upgraded.
  Each reference file's `references` attribute becomes `dcterms:bibliographicCitation`, cited as reference data.

## Citations from providers

`citations=` of `build_from_output_bundle` is the only way a provider passes citations;
`_execution_citations()` merges them with the software the provenance credits (`ExecutionProvenance.cited`)
into `citations.bib`. Each provider keeps what every one of its executions cites in one constant,
passed in each of its `build_from_output_bundle` calls:

| Provider  | Constant                                          | Method paper                         | Software DOIs                     |
| --------- | ------------------------------------------------- | ------------------------------------ | --------------------------------- |
| ESMValTool | `climate_ref_esmvaltool.provenance.ESMVALTOOL_CITATIONS` | Righi and others (2020), `10.5194/gmd-13-1179-2020` | `esmvaltool` `10.5281/zenodo.3401363`, `esmvalcore` `10.5281/zenodo.3387139` |
| PMP       | `climate_ref_pmp.pmp_driver.PMP_CITATIONS` (annual cycle, ENSO, modes of variability) | Lee and others (2024), `10.5194/gmd-17-3919-2024` | `pcmdi_metrics` `10.5281/zenodo.592790` |
| ILAMB     | `climate_ref_ilamb.provenance.ILAMB_CITATIONS`    | Collier and others (2018), `10.1029/2018MS001354` | `ilamb3` `10.5281/zenodo.23890985` |

The example provider runs no tool and passes none.
ESMValTool's own BibTeX and ILAMB's reference files' BibTeX come first, so a tool's full entry of a paper
wins over the bare DOI (`merge_citations` keeps the first entry of each DOI).

- **Method papers** are `CitationEntry.from_doi(doi, METHOD)`, `@misc{doi:<doi>, doi, url}` stubs that
  `ref citations resolve` fills from doi.org.
- **Software DOIs** are software entries without a version, `CitationEntry.for_software("<name>", doi=...)`.
  The provider knows which tools it runs but not which versions ran; only the provenance knows that.
  So `_execution_citations()` takes these declarations out (`_declared_software()`) and gives the DOI to every
  credited `software:<name>==<version>` (and a bare `software:<name>` of an unknown version) of that name,
  comparing names as Python distribution names (`_software_name()`, so `pcmdi-metrics` is `pcmdi_metrics`).
  A declaration for software the provenance does not credit is dropped.
  climate-ref and every `climate-ref-<provider>` get `_REF_SOFTWARE_DOI`, `10.5281/zenodo.15103441`, the REF's
  concept DOI, from core itself: the wrappers are released with climate-ref, so they share its releases.
- The DOI is written as the software entry's `url`, `https://doi.org/<doi>`, and read back with
  `CitationEntry.software_doi`. It is not the entry's `doi`: an entry with a `doi` is stored and merged under
  `doi:<doi>` (`index_key`), which would make every version one citation, and `citation.doi` means the DOI of
  exactly that work, which a concept DOI is not.
- A Zenodo DOI is the concept DOI, `10.5281/zenodo.<concept record id>`, so the concept id follows from it.

## Citation keys, resolvers and tables

Dataset keys are computed without network access by `dataset_citation_keys()` at ingest and again at finalisation
(the citations migration computed them for datasets ingested before):

| Source type                              | Key                                              | Kind             |
| ---------------------------------------- | ------------------------------------------------ | ---------------- |
| CMIP7, CMIP6                             | `cmip7:` / `cmip6:<activity>.<institution>.<source>.<experiment>`, one per activity | `model-data` |
| obs4MIPs, obs4REF, PMP climatology       | `obs:<source_id>`                                | `reference-data` |
| ESMValTool reference                     | `esmvaltool-obs:<project>.<source_id>`           | `reference-data` |

Execution entries come from `citations.bib` (`ingest_execution_citations`), stored under `CitationEntry.index_key`:
`doi:<doi>` when the entry has a DOI, its own key otherwise.
A software entry also stores its version and, as `citation.url`, its declared software DOI's URL;
an existing row only gets columns it does not have yet.

| Table                | Holds                                                                    |
| -------------------- | ------------------------------------------------------------------------ |
| `citation`           | Each work once: key, kind, DOI, URL, title, version, CSL-JSON, BibTeX, `resolved_at` (NULL means pending) |
| `dataset_citation`   | Dataset to citation, from the dataset's metadata, with the DOI its files give (`doi`) |
| `execution_citation` | Execution to citation, from `citations.bib`                              |

`ProvenanceReader` serves documents (`for_execution`, `for_output`, `for_values`) with `dcterms:identifier`
added in memory (`_with_identifiers()`), never written back: a `ref:Dataset` gets `https://doi.org/<doi>`
for each citation with a DOI linked to the dataset of its `ref:slug`, and `https://hdl.handle.net/<prefix>/<suffix>`
for the dataset's handle, if it has one; a `software:<name>==<version>` agent
the DOI of citation `software:<name>==<version>` (an alias row once resolved).
The URL forms fill a template's `dcterms:identifier='var:doi'` with a resolvable value.
The records keep their identifiers: a dataset stays `esgf:<instance_id>`, so documents still merge on it.

`select_citations()` unions an execution's dataset citations (through `execution_datasets`) with its own;
`reader.citations.for_output` narrows the datasets to those in the output's lineage, unless that is empty.

`_resolve_key()` dispatches on the key prefix through `_RESOLVERS`: CMIP7 and CMIP6 citation services,
`reference_data.yaml` (else the DOI of the files, see below), and doi.org content negotiation;
`software:` keys go to `_resolve_software()` with their declared DOI (below).
A resolver returns a `_Resolution` (`_NOT_FOUND` if the service has no record), or `None` when nothing can look the key up.
`_apply_resolution()` stores a result; a key found to have a DOI moves its links to the `doi:<doi>` row
and stays as an alias (`_canonical_citation()`).
`_select_unresolved(refresh=True)` adds every row without a DOI.

Software is resolved from the DOI its provider declared, which `resolve_citations()` reads from each
`software:` row's URL (`_select_unresolved()` selects the URL, `_software_dois()` takes the DOI of a
`https://doi.org/` URL). A row without one stays pending (`unknown`), such as a row ingested before providers
declared DOIs and not looked up since; rows looked up before keep what was found. When the declared DOI is a Zenodo DOI (`_ZENODO_DOI`), `_resolve_software()` searches its concept
on Zenodo (`_zenodo_release_doi()`) for a release whose version is the credited one, with or without a leading `v`
(the projects tag releases `v<version>`, the REF credits `<version>`), and cites that release's DOI,
such as `10.5281/zenodo.21029532` for `software:esmvaltool==2.15.0`: the row becomes an alias of `doi:<release>`.
A version without a release on Zenodo, such as a development version, and software with a DOI elsewhere,
are cited by the declared DOI's details with the version set, without a DOI of their own,
since the declared DOI identifies no particular version.
The URL stays `https://doi.org/<declared DOI>`, so `--refresh`, which looks up rows without a DOI again,
searches for a release again; a row that found its release has a DOI and needs the declared one no more.
The URL rather than a new column keeps the declaration: it is what the row's landing page is until a release
is found, survives the lookup unchanged, and needs no schema change.

### DOIs in reference data files

Reference data often names its citation in its files: obs4REF and PMP climatology files a `doi` attribute
(sometimes `N/A` or `to be added`), obs4MIPs files a DOI or `https://doi.org/` URL in `references`,
ESMValTool's reformatted observations `reference = "doi:10.1175/…"`.
The obs4MIPs parser (and so obs4REF and PMP climatology), which opens every file already,
and the ESMValTool reference parser, which opens each file for this only and gives None for a file it cannot read,
read it with `read_citation_doi()`: the first DOI (`find_doi()`, `10.<4-9 digits>/<suffix>`, also in its `doi:` and
URL forms, URL-decoded, without trailing punctuation or unbalanced closing brackets) of `doi`, else `references`,
else `reference`, normalised to lowercase. Free text without a DOI gives none; nothing is made up from it.
The DOI is the catalog column `citation_doi` (`CITATION_DOI_COLUMN`), not a column of the dataset tables:
`register_dataset` takes the most common DOI of the dataset's files (`_files_citation_doi`, logging disagreement)
and stores it with each of the dataset's citation links, `dataset_citation.doi`.
It is kept with the link rather than on the citation row or as a dataset column, because it is evidence a dataset
gives for one of its citations: it needs no column per source type, does not enter the data catalogs the solver
reads, and lets `ref citations resolve` count what the datasets of one key say.
A later ingest that parses the files again (`ref datasets ingest` without `--skip-existing`) updates it;
a catalog without the column, such as one loaded from the database, leaves it as it is.

`ref citations resolve` cites the DOI for a key that `reference_data.yaml` does not list:
`_file_dois()` takes the most common DOI of the key's linked datasets (logging disagreement),
and `_resolve_key()` falls back to it, looked up at doi.org like any DOI, when the key's resolver returns None.
The packaged entry takes precedence, so it also corrects a file's DOI, as for `obs:RAPID`, whose files' `doi`
attribute lacks the dashes of the DOI in their `references`.
A DOI doi.org does not know is logged and leaves the key pending.
A key resolved this way moves to its `doi:` row like any other; a later change of the packaged entry is only
picked up for keys that are still pending.

### Dataset handles

CMIP6 and CMIP7 datasets and files are registered with the Handle service (prefixes `21.14100` and `21.14107`).
A file's record (`https://hdl.handle.net/api/handles/<prefix>/<suffix>`) has `AGGREGATION_LEVEL FILE`,
`FILE_NAME`, `FILE_SIZE` and `IS_PART_OF hdl:<dataset handle>` (possibly several);
the dataset's record has `AGGREGATION_LEVEL DATASET`, its DRS id without version
(`DRS_ID` for CMIP6; `DATASET_ID`, starting with `MIP-DRS7.`, for CMIP7)
and its version (`VERSION_NUMBER` such as `20191206` for CMIP6, `DATASET_VERSION` such as `v20261002` for CMIP7).
`ref citations resolve` also runs `resolve_dataset_handles()` (`climate_ref.citations.handles`): for each CMIP6 and
CMIP7 dataset without a handle, it takes the first of its files whose `tracking_id` is a handle of that prefix,
stats the local file, fetches the file's record and checks that it is a file record with the file's name and size,
then follows `IS_PART_OF` to a dataset record that names the dataset's instance id without version and its version.
The REF's sample data are reduced copies that keep the originals' tracking ids, so their sizes differ and they get
no handle. The handle is stored as `<prefix>/<suffix>` in `dataset.handle`, a nullable column of the base table,
without changing `updated_at`. NULL means not looked up yet (or a failed lookup, tried again next run), and an empty
string looked up without a match, which only `--refresh` looks up again.
Network failures and files that cannot be read are counted as failed (`HandleSummary`) and never fail the command.
The documents built on workers stay offline: the handle is only added when a document is served.

## Regression baselines

- `provenance.json` and `citations.bib` are `DERIVED_OUTPUT_FILES`, left out of the native set and rebuilt on replay.
- `strip_provenance_artefact_keys()` drops `prov_document` and `citations` from committed and regenerated `output.json`.
- `redact_step_log()` writes `<TIME>` over times, `<UUID>` over the run UUID, `<OUTPUT_FRAGMENT>` over the run's
  fragment, `<VERSION>` over the versions of climate-ref, the wrapper and tools, `<COMMIT>` over commits
  and `<ENVIRONMENT>` over environments, in steps, their tool activities and the calls those made back into the REF,
  so native digests are stable;
  a replay derives the run UUID, builds `build-result`, and records no commit or environment.
- `ref_environment.json` is a `MACHINE_SPECIFIC_FILES` entry, left out of the native set even if a glob matches it.
  Paths in `*.jsonl` are sanitised like other text outputs.
- Files the document is built from belong in `reconstruction_inputs`, as ESMValTool lists `OutputFile.STEP_LOG`, PROV-XML and BibTeX.

## Extending

- **A new resolver:** add the key prefix and its function to `_RESOLVERS` in `climate_ref/citations/resolve.py`.
  Take a `requests.Session`, so tests replay recorded responses from `tests/unit/citations/recorded/`.
- **A new kind of dataset key:** add it to `_DATASET_KEYS` in `climate_ref/citations/keys.py`.
  Datasets already ingested need a data migration, since the existing migration computes keys on its own.
- **Unlisted reference data:** add an entry to `data/reference_data.yaml`,
  with the project's own recommended citation and a comment naming the work; check every DOI at doi.org.
  Reference data whose files give a DOI is cited by it without an entry; add one to correct or replace it.
- **Software or papers of a provider:** add them to the provider's citations constant
  (see [Citations from providers](#citations-from-providers)), with a comment naming the work;
  check every DOI at doi.org. Give the software's own DOI rather than a paper describing it, which is a method;
  for software that publishes each release on Zenodo, give the concept DOI, so the release that ran is cited.
- **A new provider:** see the provider guide linked above;
  build the document with `build_provenance()`, which logs a failure with `log_provenance_failure()` (a warning)
  and returns None to pass as `provenance=`, as the existing providers do.
- **New `ref:` attributes:** the vocabulary is provisional ([API surface](../api-surface.md)).
  Prefer an established term (`dcterms:`) where one fits, put free-form settings in `step.parameters`
  or `step.settings` (`ref-param:`) rather than in `ref:`, and keep variable names out of attribute names:
  record a mapping as one JSON value instead.
  Keep documents deterministic and free of absolute paths.
  Describe every new `ref:` term in `docs/ns/index.md` and every new parameter in `docs/ns/param/index.md`,
  at an anchor named after it, since the namespace URIs resolve to these pages.

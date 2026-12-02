# Provenance and citations internals

How climate-ref records provenance and citations.
For using them see [Cite and trace results](../how-to-guides/cite-and-trace-results.md);
for recording them in a provider see
[Adding custom diagnostics](../how-to-guides/adding_custom_diagnostics.md#6-record-provenance-and-declare-references-optional).

| Where                                       | What                                                               |
| ------------------------------------------- | ------------------------------------------------------------------ |
| `climate_ref_core.provenance`               | Step log, `ExecutionProvenance`, namespaces, `lineage`             |
| `climate_ref_core.citations`                | `citations.bib`: `CitationEntry`, parsing, merging, writing        |
| `climate_ref_core.diagnostics`              | `build_from_output_bundle` writes both files                       |
| `climate_ref_esmvaltool.provenance`, `climate_ref_pmp.pmp_driver`, `climate_ref_ilamb.provenance` | Provider-specific records |
| `climate_ref.citations`                     | Dataset keys (`keys`), storage (`store`), lookups (`resolve`), packaged lists (`data/`) |
| `climate_ref.models.citation`               | The `citation`, `dataset_citation` and `execution_citation` tables |
| `climate_ref.results.provenance`, `.citations` | `reader.provenance` and `reader.citations`                     |

```mermaid
flowchart LR
    step["provenance_step()"] --> log["ref_provenance_steps.jsonl"]
    log --> build["build_from_output_bundle()"]
    build --> prov["provenance.json"]
    build --> bib["citations.bib"]
    bib -- "ingest" --> db[("citation tables")]
    ingest["dataset ingest"] -- "keys" --> db
    resolve["ref citations resolve"] --> db
```

## Files written per execution

| File                         | Written                          | Holds                                          |
| ---------------------------- | -------------------------------- | ---------------------------------------------- |
| `ref_provenance_steps.jsonl` | During the run, one line per step | The step log (`STEP_LOG`)                     |
| `provenance.json`            | When the result is built         | The PROV-JSON document (`PROVENANCE_DOCUMENT`) |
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
(`used`, `generated`, `derivations`, `tools`, `parameters`, `produces_data`)
and appends it to the step log when the block ends. Nothing is logged if the block raises.
With `track_outputs=True`, every file the block creates or changes counts as generated.
While the block runs, library code can reach the step as `current_step`.

`ExecutionProvenance(definition)` builds the document:

- The execution definition is `ref-execution:definition`, a `prov:Plan`,
  with each input dataset (`ref-dataset:<slug>`) as a member and each file as a member of its dataset.
- `add_step()` adds activity `ref-execution:ref/<name>` with times and `ref:<parameter>` attributes,
  associated with the wrapper (following the plan), `climate-ref==<version>` and each tool.
  A generated file derives from its `derivations`, or from everything the step used.
- `add_logged_steps()` reads the step log; `import_native()` copies another document's records
  through a rename function.
- `build_from_output_bundle` adds `build-result` (used every output in the bundle, generated the bundles,
  `produces_data=False`) unless the caller already did.
- `relative()` replaces the output directory, the input dataset directories and the provider's
  `provenance_roots()` in every path and parameter, longest first, so no worker path leaks.
- `write()` merges, deduplicates and sorts records, so the same steps give the same file.

`credited` is the software of steps with `produces_data` set; `ran` is every software agent.
`cited` is `credited`, or `ran` when nothing produced data (a diagnostic that logs no steps),
and is what `citations.bib` lists as software, so citations and provenance agree.

`lineage(document, target)` cuts what explains one entity: ancestors through derivation, generation,
attribution, specialisation, association, start, communication and membership.
Usage is not followed, so later steps and unrelated inputs drop out.

## Namespaces and portable references

| Prefix           | URI                                  | Identifies                                       |
| ---------------- | ------------------------------------ | ------------------------------------------------ |
| `ref:`           | `https://climate-ref.org/ns/`        | Attributes and types; `registry/…` and `cache/…` files |
| `ref-software:`  | `https://climate-ref.org/software/`  | `<name>==<version>`; `package/…` and `software/…` files |
| `ref-dataset:`   | `https://climate-ref.org/datasets/`  | Datasets by slug, files as `<slug>/<filename>`   |
| `ref-execution:` | `<base>executions/<output fragment>/` | Everything belonging to one execution           |
| `ref-query:`     | `<base>queries/`                     | Chart reads, `query-values/<digest>`             |

`<base>` is `REF_PROVENANCE_BASE_URI` (`base_uri()`).
The first three are shared by every deployment; readers take an execution's namespace from its document
(`execution_namespace()`), never from the current setting.

Steps name files outside the output directory by portable references,
which `portable_identifier()` maps into the shared namespaces:
`registry:<registry>/<file>`, `cache:<cache>/<file>`, `package:<name>==<version>/<file>` and `software:<root>/<file>`.
`DiagnosticProvider.provenance_roots()` maps the provider's package directory to `package:`;
`CondaDiagnosticProvider` adds `software:conda/`, and providers add their registries and caches.
Local names are percent-encoded (`encode_local_name`), since CMIP activity ids and ESMValTool author names contain spaces.

## ESMValTool

`ESMValToolDiagnostic` logs `write-recipe` (used `registry:esmvaltool-recipes-v<version>/<recipe>`)
and `stage-inputs` (one derivation per symlinked input).
Its `run-provider` step does not track outputs (`provenance_tracks_outputs = False`).

`_build_provenance` adds the logged steps, a reconstructed `stage-inputs` (no times, `reconstructed=true`)
when the log has none, and ESMValTool's `*_provenance.xml` files (`read_esmvaltool_provenance`),
whose local names are percent-encoded before parsing.
`rename_esmvaltool_identifiers` then maps:

- `file:` and `recipe:` identifiers to `ExecutionProvenance.reference()`, so staged links, outputs and `recipe.yml`
  get the same identifiers as the REF's own steps;
- `task:` and `preprocessor:` to `ref-execution:esmvaltool/<kind>/<name>`;
- the run (`software:esmvaltool==<version>`) to `ref-execution:esmvaltool/run`,
  associated with credited `esmvaltool==<version>` and informed by `run-provider`;
- everything else keeps ESMValTool's namespace. Strings pass through `relative()`.

`*_citation.bibtex` entries are added as method citations, without ESGF data (`without_esgf_data`).
If any of this fails, `None` is passed and the default document is written.

## PMP and ILAMB

Neither tool reports lineage, so there is one activity per command or library call,
and every output derives from everything its step used.

- PMP ENSO and modes of variability log `run-provider` through `CommandLineDiagnostic`.
  The annual cycle logs `compute-climatology` and `compute-metrics`, using parameter files as
  `package:climate-ref-pmp==<version>/params/<file>` and chaining through the climatology.
  `build_pmp_provenance` credits `pcmdi_metrics==<version>` from PMP's own provenance block,
  with the libraries it reports as `ref:dependency/<package>` attributes.
- ILAMB logs `ilamb-analysis` with `tools=[ilamb3==<version>]`, the model and resolved reference files,
  region masks, and ilamb3's options and configuration as JSON parameters.
  The REF's transforms report into `current_step` (`note_transform`, `note_used`).
  The coarsening transform writes `<file>.prov.json` next to each file in the `ilamb-coarsened` cache,
  and `build_ilamb_provenance` imports it for every `cache:` file a step used.
  Each reference file's `references` attribute becomes `ref:references`, cited as reference data.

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

| Table                | Holds                                                                    |
| -------------------- | ------------------------------------------------------------------------ |
| `citation`           | Each work once: key, kind, DOI, URL, title, version, CSL-JSON, BibTeX, `resolved_at` (NULL means pending) |
| `dataset_citation`   | Dataset to citation, from the dataset's metadata                         |
| `execution_citation` | Execution to citation, from `citations.bib`                              |

`select_citations()` unions an execution's dataset citations (through `execution_datasets`) with its own;
`reader.citations.for_output` narrows the datasets to those in the output's lineage, unless that is empty.

`resolve_key()` dispatches on the key prefix through `_RESOLVERS`: CMIP7 and CMIP6 citation services,
`software.yaml` (with a Zenodo search for release DOIs), `reference_data.yaml`, and doi.org content negotiation.
A resolver returns a `Resolution` (`NOT_FOUND` if the service has no record), or `None` when nothing can look the key up.
`apply_resolution()` stores a result; a key found to have a DOI moves its links to the `doi:<doi>` row
and stays as an alias (`canonical_citation()`).
`select_unresolved(refresh=True)` adds every row without a DOI.

## Regression baselines

- `provenance.json` and `citations.bib` are `DERIVED_OUTPUT_FILES`, left out of the native set and rebuilt on replay.
- `strip_provenance_artefact_keys()` drops `prov_document` and `citations` from committed and regenerated `output.json`.
- `redact_step_log()` writes `<TIME>` over step times and `<VERSION>` over the versions of climate-ref,
  the wrapper and tools, so native digests are stable. Paths in `*.jsonl` are sanitised like other text outputs.
- Files the document is built from belong in `reconstruction_inputs`, as ESMValTool lists `STEP_LOG`, PROV-XML and BibTeX.

## Extending

- **A new resolver:** add the key prefix and its function to `_RESOLVERS` in `climate_ref/citations/resolve.py`.
  Take a `requests.Session`, so tests replay recorded responses from `tests/unit/citations/recorded/`.
- **A new kind of dataset key:** add it to `_DATASET_KEYS` in `climate_ref/citations/keys.py`.
  Datasets already ingested need a data migration, since the existing migration computes keys on its own.
- **Unlisted reference data or software:** add an entry to `data/reference_data.yaml` or `data/software.yaml`.
- **A new provider:** see the provider guide linked above;
  catch failures while building the document and pass `provenance=None`, as the existing providers do.
- **New `ref:` attributes:** the vocabulary is provisional ([API surface](../api-surface.md)).
  Keep documents deterministic and free of absolute paths.

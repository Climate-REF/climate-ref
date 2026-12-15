# Climate REF Provenance Parameters

This page is the target of the `ref-param:` namespace, `https://climate-ref.org/ns/param#`,
used in the provenance documents that the Climate REF provides (see [Climate REF Provenance Information](../index.md)).
It holds the parameters and settings that activities and other records report, such as the command a step ran.

Unlike the fixed terms of the [`ref:` vocabulary](../index.md#the-ref-vocabulary),
the names of parameters are chosen by the code that reports them,
so providers can record whatever settings describe how they ran.
The parameters that the REF and its providers currently report are listed below, each at its own anchor;
a parameter that is not listed leads to the top of this page.

## Values

A parameter whose value is a string is recorded as it is.
Any other value, such as a number, a list or a mapping, is recorded as JSON, a string typed `rdf:JSON`.
Absolute paths in values are replaced, as everywhere in the REF's documents,
with paths relative to the execution's output directory or with portable references
(see [Prefixes](../index.md#prefixes)).

Each parameter is described in a block of the same form as the terms of the
[`ref:` vocabulary](../index.md#the-ref-vocabulary).

## Parameters of Activities

These are attributes of [REF steps](../index.md#ref-steps) and [callbacks](../index.md#Callback).

### `ref-param:command` {#command}

Description
:   The command line that a step ran. The output directory is `.` and other paths are portable references.

URI
:   `https://climate-ref.org/ns/param#command`

Applies to
:   [REF steps](../index.md#ref-steps) that run a command

Value type
:   `xsd:string`

Example
:   `ref-param:command="esmvaltool run --config-dir=config recipe.yml"`

### `ref-param:base_recipe_hash` {#base_recipe_hash}

Description
:   The hash that the recipe registry gives for the ESMValTool recipe that the `ref/write-recipe` step started from.

URI
:   `https://climate-ref.org/ns/param#base_recipe_hash`

Applies to
:   The `ref/write-recipe` [REF step](../index.md#ref-steps)

Value type
:   `xsd:string`, a SHA-256 hex digest

Example
:   `ref-param:base_recipe_hash="ab3f06d269bb2c1368f4dc39da9bcb232fb2adb1fa556ba769e6c16294ffb4a3"`

### `ref-param:edits` {#edits}

Description
:   The edits that the `ref/write-recipe` step made to the ESMValTool recipe, in the order they were applied. Edits that changed nothing are left out.

URI
:   `https://climate-ref.org/ns/param#edits`

Applies to
:   The `ref/write-recipe` [REF step](../index.md#ref-steps)

Value type
:   `rdf:JSON`, a list of strings

Example
:   `ref-param:edits="[\"fix_annual_statistics_keep_year\"]" %% rdf:JSON`

### `ref-param:settings` {#settings}

Description
:   The distinct settings that a callback ran with. A tool may call the same REF code many times, such as a transform for the reference data and for every model, and these runs are recorded as one activity.

URI
:   `https://climate-ref.org/ns/param#settings`

Applies to
:   [`ref:Callback`](../index.md#Callback)

Value type
:   `rdf:JSON`, a list of objects

Example
:   `ref-param:settings="[{\"resolution\": 0.5, \"variable_id\": \"lai\"}]" %% rdf:JSON`

## Parameters of Settings

These are attributes of [`ref:Settings`](../index.md#Settings) entities, such as the settings `ref-execution:ilamb/setup` that the REF prepares for ilamb3.

### `ref-param:options` {#options}

Description
:   The options that the REF passes to the tool, such as the sources, relationships and transforms passed to ilamb3's `run_single_block`.

URI
:   `https://climate-ref.org/ns/param#options`

Applies to
:   [`ref:Settings`](../index.md#Settings)

Value type
:   `rdf:JSON`, an object

Example
:   `ref-param:options="{\"relationships\": {}, \"sources\": {\"lai\": \"ilamb/lai/AVH15C1/lai.nc\"}}" %% rdf:JSON`

### `ref-param:configuration` {#configuration}

Description
:   The tool's global configuration while it ran, such as ilamb3's `ilamb3.conf`.

URI
:   `https://climate-ref.org/ns/param#configuration`

Applies to
:   [`ref:Settings`](../index.md#Settings)

Value type
:   `rdf:JSON`, an object

Example
:   `ref-param:configuration="{\"model_name_facets\": [\"source_id\"], \"run_mode\": \"interactive\"}" %% rdf:JSON`

### `ref-param:unresolved_sources` {#unresolved_sources}

Description
:   The sources of reference data that matched no file, by variable, with the key they were configured with. Present only if there are any.

URI
:   `https://climate-ref.org/ns/param#unresolved_sources`

Applies to
:   [`ref:Settings`](../index.md#Settings)

Value type
:   `rdf:JSON`, an object of variables to keys

Example
:   `ref-param:unresolved_sources="{\"lai\": \"ilamb/lai/AVH15C1/lai.nc\"}" %% rdf:JSON`

### `ref-param:unresolved_relationships` {#unresolved_relationships}

Description
:   The relationships whose reference data matched no file, by variable, with the key they were configured with. Present only if there are any.

URI
:   `https://climate-ref.org/ns/param#unresolved_relationships`

Applies to
:   [`ref:Settings`](../index.md#Settings)

Value type
:   `rdf:JSON`, an object of variables to keys

Example
:   `ref-param:unresolved_relationships="{\"pr\": \"ilamb/pr/GPCPv2.3/pr.nc\"}" %% rdf:JSON`

## Parameters of Cached Files

These are attributes of [`ref:CachedFile`](../index.md#CachedFile) entities and describe how the file was computed.

### `ref-param:variable_id` {#variable_id}

Description
:   The variable that the cached file holds.

URI
:   `https://climate-ref.org/ns/param#variable_id`

Applies to
:   [`ref:CachedFile`](../index.md#CachedFile)

Value type
:   `xsd:string`

Example
:   `ref-param:variable_id="lai"`

### `ref-param:resolution` {#resolution}

Description
:   The target resolution of a coarsened field, in degrees.

URI
:   `https://climate-ref.org/ns/param#resolution`

Applies to
:   [`ref:CachedFile`](../index.md#CachedFile)

Value type
:   `rdf:JSON`, a number

Example
:   `ref-param:resolution="0.5" %% rdf:JSON`

### `ref-param:cache_version` {#cache_version}

Description
:   The version of the code that wrote the cached file. It changes when the computation or the attributes of cached files change, so that older files are not reused.

URI
:   `https://climate-ref.org/ns/param#cache_version`

Applies to
:   [`ref:CachedFile`](../index.md#CachedFile)

Value type
:   `rdf:JSON`, an integer

Example
:   `ref-param:cache_version="4" %% rdf:JSON`

# Catalog file format

`Catalog.save(path)` writes the files REF selected for a run, so a test can reload the same selection later.
This page describes that file.
A catalog written by one release stays readable by every later release within the same major version.

The file is JSON when the path ends in `.json` and YAML otherwise.
Both hold the same structure.

```yaml
_metadata:
  format_version: 1
  hash: 51cfd0813814e89f4dbcab1e41f09908a6e4aa0b
cmip6:
  slug_column: instance_id
  selector:
    source_id: ACCESS-ESM1-5
    variable_id: tos
  columns: [instance_id, variable_id, start_time, filename]
  datasets:
    - instance_id: CMIP6.CMIP.CSIRO.ACCESS-ESM1-5.historical.r1i1p1f1.Omon.tos.gn.v20191115
      variable_id: tos
      start_time:
        __ref_type__: cftime
        value: "1850-01-16T12:00:00"
        calendar: proleptic_gregorian
        has_year_zero: true
      filename: tos_Omon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_185001-201412.nc
```

## Top level

| Key                                       | Value                                                                         |
| ----------------------------------------- | ----------------------------------------------------------------------------- |
| `_metadata`                               | Information about the file itself.                                            |
| A source name, e.g. `cmip6` or `obs4mips` | The files selected from that source. The name is a `SourceDatasetType` value. |

## `_metadata`

| Key | Value |
| --- | --- |
| `format_version` | The version of this format, currently `1`. |
| `hash` | `Catalog.hash` of the selection. It covers the dataset identifiers only, not filenames, metadata or file contents. |

A reader rejects a `format_version` it does not know.

## A source

| Key           | Required | Value                                                                                 |
| ------------- | -------- | ------------------------------------------------------------------------------------- |
| `datasets`    | Yes      | One mapping per file. A dataset that spans several files has several entries.         |
| `slug_column` | No       | The field that identifies a dataset. Defaults to `instance_id`.                       |
| `selector`    | No       | The facet values that defined the group for this run.                                 |
| `columns`     | No       | Column names and their order. This keeps the columns of a selection that has no rows. |

## A file entry

Each entry holds the metadata REF knows for one file.
The fields depend on the source, so only these are fixed:

| Field | Required | Value |
| --- | --- | --- |
| The slug column, usually `instance_id` | Yes | The dataset identifier, including its version. |
| `filename` | Yes | The file's basename. It never contains a directory. |
| `origin_source` | No | The source the file came from, when it differs from the source it is listed under. |
| `start_time`, `end_time` | No | A date, written as described below. |

A missing value is written as `null`.
`Catalog.save` keeps the rows in their original order and never writes a `path`.
It also leaves out `dataset_id` and `file_id`, because database IDs differ between databases.

## Dates

Climate data often requires non-gregorian calendars.
`cftime` dates are serialised as follows:

| Key             | Value                                 |
| --------------- | ------------------------------------- |
| `__ref_type__`  | Always `cftime`.                      |
| `value`         | The date in ISO 8601 form.            |
| `calendar`      | The CF calendar name.                 |
| `has_year_zero` | Whether the calendar has a year zero. |

A date may instead be a plain string such as `"1850-01-16 12:00:00"`.
The reader then takes the calendar from the entry's `calendar` field, and falls back to the standard calendar.

## Local paths

To make these files portable they should not contain absolute paths.
`catalog.resolve(locate)` finds each file again from its source, dataset identifier and filename.

REF's own test cases keep paths in a second YAML file, `catalog.paths.yaml`, which is not committed.
It maps `<slug>::<filename>` to a local path.
A legacy paths file uses the slug alone as the key, and is still read.

## Legacy catalogs

A catalog written before `format_version` existed has no version and writes every date as a plain string.
It is still read.

## Changing the format

- A reader accepts extra fields in a file entry, so adding a metadata column needs no new version.
- A change that an existing reader would misread gets a new `format_version`.
- Readers keep reading every earlier version within a major release.

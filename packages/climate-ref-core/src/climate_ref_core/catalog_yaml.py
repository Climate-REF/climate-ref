"""Portable REF catalog metadata and optional machine-local file bindings."""

import json
from pathlib import Path
from typing import Any

import cftime
import pandas as pd
import yaml
from loguru import logger

from climate_ref_core.catalog import Catalog, DatasetCollection
from climate_ref_core.catalog_times import coerce_catalog_times
from climate_ref_core.serialisation import TAG, from_wire, to_wire
from climate_ref_core.source_types import Selector, SourceDatasetType


def _read_yaml(file: Any) -> Any:
    return yaml.load(file, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # noqa: S506


def load_datasets_from_yaml(path: Path, paths_file: Path | None = None) -> Catalog:
    """
    Load Catalog from a YAML file.

    The YAML file structure:

    ```yaml
    cmip6:
      slug_column: instance_id
      selector:
        source_id: ACCESS-ESM1-5
      datasets:
        - instance_id: CMIP6.CMIP...
          variable_id: tas
          filename: tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_185001-201412.nc
          # ... other metadata
    ```

    Paths are loaded from ``paths_file`` if it exists, allowing the main catalog to be
    version-controlled while paths remain machine-specific. Multi-file datasets have
    multiple rows with paths keyed by `{instance_id}::{filename}`.

    Parameters
    ----------
    path
        Path to the catalog YAML file
    paths_file
        Path to the local-paths sidecar (see :attr:`TestCasePaths.catalog_paths`).
        If it does not exist, the loaded datasets carry no ``path`` column.
    """
    with open(path) as f:
        data = json.load(f) if path.suffix == ".json" else _read_yaml(f)

    paths_map: dict[str, str] = {}
    if paths_file is not None and paths_file.exists():
        with open(paths_file) as f:
            paths_map = _read_yaml(f) or {}

    collections: dict[SourceDatasetType | str, DatasetCollection] = {}

    for source_type_str, source_data in data.items():
        if source_type_str == "_metadata":
            continue  # Skip metadata section
        source_type = SourceDatasetType(source_type_str)
        selector_dict = source_data.get("selector", {})
        selector: Selector = tuple(sorted(selector_dict.items()))
        datasets_list = source_data.get("datasets", [])
        slug_column = source_data.get("slug_column", "instance_id")

        # Merge paths from paths file using composite key
        for dataset in datasets_list:
            for key, value in dataset.items():
                if isinstance(value, dict) and value.get(TAG) == "cftime":
                    dataset[key] = from_wire(value)
            instance_id = dataset.get(slug_column)
            filename = dataset.get("filename")
            if not instance_id:
                continue
            composite_key = f"{instance_id}::{filename}"
            if filename and composite_key in paths_map:
                dataset["path"] = paths_map[composite_key]
            elif instance_id in paths_map:
                # Legacy sidecars used a single entry for the dataset.
                dataset["path"] = paths_map[instance_id]

        # A paths sidecar can add a column to an otherwise portable snapshot.
        frame = (
            pd.DataFrame(datasets_list) if datasets_list else pd.DataFrame(columns=source_data.get("columns"))
        )
        if datasets_list and "columns" in source_data:
            frame = frame.reindex(columns=list(dict.fromkeys([*source_data["columns"], *frame.columns])))
        collections[source_type] = DatasetCollection(
            datasets=coerce_catalog_times(frame, strict=True),
            slug_column=slug_column,
            selector=selector,
        )

    return Catalog(collections)


def _sanitize_for_yaml(value: Any) -> Any:
    """Convert non-YAML-safe values to plain Python types."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return None if pd.isna(value) else value
    # Convert datetime-like objects (cftime, datetime, pd.Timestamp) to strings
    if hasattr(value, "strftime"):
        return str(value)
    return value


def _serialise_datasets(
    datasets: Catalog,
    *,
    include_paths: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Build the version-controlled catalog payload and its separate local-paths map.

    Returns a ``(data, paths_map)`` tuple: ``data`` is the catalog content (metadata plus
    per-source records with local paths stripped out), and ``paths_map`` maps
    ``{instance_id}::{filename}`` to each local file path. The two are written to
    ``catalog.yaml`` (in the package tree) and ``catalog.paths.yaml`` (under the dataset
    cache) respectively.
    """
    data: dict[str, Any] = {
        "_metadata": {"hash": datasets.hash},
    }
    paths_map: dict[str, str] = {}

    for source_type, collection in datasets.items():
        slug_column = collection.slug_column
        datasets_records = collection.datasets.to_dict(orient="records")

        # Extract paths to separate map, keeping all rows (including multi-file datasets)
        filtered_records = []
        for record in datasets_records:
            instance_id = record.get(slug_column)
            if not isinstance(instance_id, str) or not instance_id:
                raise ValueError(
                    f"Dataset is missing the required {slug_column!r} identity field and cannot be saved"
                )
            file_path = record.pop("path", None)
            local = isinstance(file_path, (str, Path)) and bool(str(file_path))
            filename = record.get("filename")
            if (filename is None or pd.isna(filename)) and local:
                filename = Path(file_path).name
            if (include_paths and not local) or filename is None:
                raise ValueError(
                    f"Dataset {instance_id!r} is missing the required 'path' field and cannot be saved"
                )
            if (
                not isinstance(filename, str)
                or not filename
                or filename == ".."
                or Path(filename).name != filename
            ):
                raise ValueError(f"Invalid filename: {filename!r}")
            record["filename"] = filename
            if include_paths:
                key = f"{instance_id}::{filename}"
                if key in paths_map and paths_map[key] != str(file_path):
                    raise ValueError(f"Ambiguous file identity: {key}")
                paths_map[key] = str(file_path)
            # Sanitize and sort fields within each record alphabetically
            sanitized_record = {
                k: to_wire(v)
                if isinstance(v, cftime.datetime)
                and (not include_paths or not isinstance(record.get("calendar"), str))
                else _sanitize_for_yaml(v)
                for k, v in record.items()
            }
            sorted_record = dict(sorted(sanitized_record.items()))
            filtered_records.append(sorted_record)

        # Sort records by instance_id, then by filename for stability
        if include_paths:
            filtered_records.sort(key=lambda r: (r.get(slug_column, ""), r.get("filename", "")))

        data[source_type.value] = {
            "slug_column": slug_column,
            "selector": collection.selector_dict(),
            "datasets": filtered_records,
        }

        if not include_paths:
            # Pinned snapshots retain ordering and the schema of an empty selection.
            columns = [name for name in collection.datasets.columns if name != "path"]
            if "path" in collection.datasets and "filename" not in columns:
                columns.append("filename")
            data[source_type.value]["columns"] = columns

    return data, paths_map


def _write_paths_file(paths_file: Path | None, paths_map: dict[str, str]) -> None:
    """Write the local-paths sidecar (``catalog.paths.yaml``, under the dataset cache)."""
    if paths_file is None:
        return
    paths_file.parent.mkdir(parents=True, exist_ok=True)
    with open(paths_file, "w") as f:
        yaml.safe_dump(paths_map, f, default_flow_style=False, sort_keys=False)


def save_datasets_to_yaml(
    datasets: Catalog,
    path: Path,
    paths_file: Path | None = None,
    *,
    force: bool = False,
) -> bool:
    """
    Save Catalog to a YAML file.

    Paths are saved to a separate sidecar file to allow the main catalog to be
    version-controlled while paths remain machine-specific.

    Multi-file datasets (e.g., time-chunked data) are stored as multiple rows,
    one per file. Paths are keyed by `{instance_id}::{filename}` to support
    multiple files per dataset.

    By default, the catalog is only written if its content would change -- which covers
    the datasets selected and the metadata recorded for them. Use `force=True` to always
    write.

    The paths sidecar is regenerated on every save, even when the catalog content is
    unchanged. Local cache contents can change independently of the version-controlled
    catalog, so retaining an existing sidecar can leave missing or stale paths behind.

    Parameters
    ----------
    datasets
        The datasets to save
    path
        Path to write the YAML file
    paths_file
        Path to write the local-paths sidecar (see :attr:`TestCasePaths.catalog_paths`)
    force
        If True, always write the catalog even if unchanged

    Returns
    -------
    :
        True if the catalog was (re)written, False if the catalog was left unchanged
        (the paths sidecar may still have been regenerated).
    """
    data, paths_map = _serialise_datasets(datasets, include_paths=paths_file is not None)
    if path.suffix == ".json":
        content = json.dumps(data, allow_nan=False, separators=(",", ":"))
    else:
        content = yaml.dump(
            data,
            Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
            default_flow_style=False,
            sort_keys=False,
        )

    # Compared as content rather than by the stored hash: that hash identifies which
    # datasets were selected, deliberately ignoring their metadata, so going by it alone
    # would leave a catalog whose datasets are unchanged but whose recorded metadata is
    # stale. The hash is part of the content, so a different selection still writes.
    if not force and path.exists() and path.read_text() == content:
        # Keep the tracked catalog byte-identical, but always refresh its machine-local
        # paths. An existing sidecar may be partial or point at an old cache location.
        _write_paths_file(paths_file, paths_map)
        if paths_file is not None:
            logger.info(f"Catalog unchanged, refreshed paths file: {paths_file}")
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    _write_paths_file(paths_file, paths_map)
    logger.info(f"Saved catalog to {path}")
    return True

"""A catalog of dataset metadata, independent of the REF database and executor."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, ItemsView, Iterable, Iterator, Mapping, Sequence, ValuesView
from pathlib import Path
from typing import Any, Protocol, Self

import pandas as pd
from attrs import evolve, field, frozen

from climate_ref_core.source_types import Selector, SourceDatasetType

__all__ = ["Catalog", "DatasetCollection"]


class CatalogSource(Protocol):
    """One lazy source. The adapter owns metadata reads and cache invalidation."""

    @property
    def columns_requiring_finalisation(self) -> frozenset[str]:
        """Fields unavailable until files have been read."""
        ...

    def to_frame(self) -> pd.DataFrame:
        """Load the current source, respecting its scope."""
        ...

    def filtered(self, filters: Mapping[str, Sequence[str]]) -> Self:
        """Return a scoped source that retains its filters across refreshes."""
        ...

    def finalise(self, subset: pd.DataFrame) -> pd.DataFrame:
        """Read file metadata for the selected rows."""
        ...


def finalise_selection(
    source: CatalogSource, frame: pd.DataFrame, subset: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep parsed metadata while aligning the selected files with a reloaded catalog."""
    selected = source.finalise(subset)
    refreshed = source.to_frame()
    if refreshed is frame or selected.empty:
        return refreshed, selected

    # Updating a dataset can change the database sort order. Parent and supplementary
    # lookups use row labels within the refreshed frame, never across separate loads.
    keys = ["instance_id", "path"]
    if set(keys).issubset(selected.columns):
        # Limit the lookup to candidate files instead of indexing the whole archive.
        candidates = refreshed.loc[refreshed["path"].isin(selected["path"]), keys]
        files = pd.MultiIndex.from_frame(candidates)
        if not files.is_unique or not refreshed.index.is_unique:
            raise ValueError("Ambiguous file identity after catalog finalisation")
        positions = files.get_indexer(pd.MultiIndex.from_frame(selected[keys]))
        if (positions < 0).any():
            raise ValueError("Selected file disappeared during catalog finalisation")
        selected = selected.set_axis(candidates.index.take(positions))
    return refreshed, selected


def sort_selector(inp: Selector) -> Selector:
    """
    Sort the selector by key

    Parameters
    ----------
    inp
        Selector to sort

    Returns
    -------
    :
        Sorted selector
    """
    return tuple(sorted(inp, key=lambda x: x[0]))


@frozen
class DatasetCollection:
    """
    Group of datasets required for a given diagnostic execution for a specific source dataset type.
    """

    datasets: pd.DataFrame
    """
    DataFrame containing the datasets that were selected for the execution.

    The slug column identifies a dataset. A portable row carries a filename,
    and a locally resolved row also has a path.
    """
    slug_column: str
    """
    Column in datasets that contains the unique identifier for the dataset
    """
    selector: Selector = field(converter=sort_selector, factory=tuple)
    """
    Unique key, value pairs that were selected during the initial groupby
    """

    def to_pandas(self) -> pd.DataFrame:
        """Return a copy for a provider that needs a mutable pandas frame."""
        return self.datasets.reset_index(drop=True)

    def selector_dict(self) -> dict[str, str]:
        """
        Convert the selector to a dictionary

        Returns
        -------
        :
            Dictionary of the selector
        """
        return {key: value for key, value in self.selector}

    def __getattr__(self, item: str) -> Any:
        return getattr(self.datasets, item)

    def __getitem__(self, item: str | list[str]) -> Any:
        return self.datasets[item]

    @property
    def stable_hash(self) -> str:
        """
        Reproducible SHA1 digest of the collection's dataset identifiers.

        Hashes the sorted ``slug_column`` values directly
        so the result is stable across platforms and independent of row order.
        """
        values = (
            [] if self.datasets.empty else sorted(str(value) for value in self.datasets[self.slug_column])
        )
        return hashlib.sha1("\n".join(values).encode("utf-8")).hexdigest()  # noqa: S324

    def __hash__(self) -> int:
        return int(self.stable_hash, 16)

    def __eq__(self, other: object) -> bool:
        return self.__hash__() == other.__hash__()


def _clean_facets(raw_values: Mapping[str, str | Collection[str]]) -> dict[str, tuple[str, ...]]:
    """Normalise scalar and multi-value filters for Catalog and FacetFilter."""
    return {key: (value,) if isinstance(value, str) else tuple(value) for key, value in raw_values.items()}


def filter_frame(df: pd.DataFrame, filters: Iterable[tuple[str, Sequence[str]]]) -> pd.DataFrame:
    """Match every facet present in this source, allowing several values per facet."""
    mask = pd.Series(True, index=df.index)
    for facet, values in filters:
        if facet in df.columns:
            mask &= df[facet].isin(values)
    return df[mask]


def _validate_filename(name: object) -> str:
    """Require a portable basename for both snapshot writes and local lookups."""
    if not isinstance(name, str) or not name or name == ".." or Path(name).name != name:
        raise ValueError(f"Invalid filename: {name!r}")
    return name


def _file_identities(source: SourceDatasetType, part: DatasetCollection) -> pd.DataFrame:
    """Identify files by their original source, dataset slug and portable filename."""
    frame = part.datasets
    keys = [part.slug_column, "filename"]
    if not set(keys).issubset(frame) or frame[keys].isna().any().any():
        raise ValueError(f"Missing file identity for {source.value}")
    origins = pd.Series(source.value, index=frame.index)
    if source == SourceDatasetType.obs4MIPs:
        # Older fixtures recorded the requested source but only the slug identifies a fallback.
        origins.loc[frame[part.slug_column].str.startswith("obs4REF.")] = SourceDatasetType.obs4REF.value
    if "origin_source" in frame:
        origins = frame["origin_source"].fillna(origins)
    identities = frame[keys].assign(origin_source=origins)
    if identities.duplicated().any():
        raise ValueError(f"Ambiguous file identity for {source.value}")
    return identities


class Catalog:
    """File metadata grouped by data source, with one row per file.

    A catalog can list all available files or just the files selected for one run.
    For example, ``definition.datasets.to_pandas("cmip6")`` returns a copy of the
    CMIP6 file metadata for the current run. A dataset that spans several files
    has several rows with the same ``instance_id``.

    Use ``materialize()`` to keep the selected rows independently of a database.
    Use ``save()`` to share the filenames and metadata without local paths.
    """

    def __init__[K: SourceDatasetType | str](self, collection: Mapping[K, DatasetCollection | CatalogSource]):
        self._collection = {SourceDatasetType(k): v for k, v in collection.items()}

    @staticmethod
    def from_frames[K: SourceDatasetType | str](frames: Mapping[K, pd.DataFrame]) -> Catalog:
        """Use the supplied rows as-is, including pinned versions and repeated files."""
        parts = {
            SourceDatasetType(source): DatasetCollection(df.reset_index(drop=True), "instance_id")
            for source, df in frames.items()
        }
        return Catalog(parts)

    def __repr__(self) -> str:
        return f"Catalog({self._collection})"

    def __contains__(self, key: SourceDatasetType | str) -> bool:
        return SourceDatasetType(key) in self._collection

    def __getitem__(self, key: SourceDatasetType | str) -> DatasetCollection:
        source = self._collection[SourceDatasetType(key)]
        if isinstance(source, DatasetCollection):
            return source
        return DatasetCollection(source.to_frame(), "instance_id")

    def __iter__(self) -> Iterator[SourceDatasetType]:
        return iter(self._collection)

    def keys(self) -> Iterable[SourceDatasetType]:
        """Source types, without loading data."""
        return self._collection.keys()

    def __len__(self) -> int:
        """Count sources without loading their metadata."""
        return len(self._collection)

    def values(self) -> ValuesView[DatasetCollection]:
        """Load each source as the view is iterated."""
        return ValuesView(self)

    def items(self) -> ItemsView[SourceDatasetType, DatasetCollection]:
        """Pair each source type with its metadata as the view is iterated."""
        return ItemsView(self)

    def sources(self) -> dict[SourceDatasetType, pd.DataFrame | CatalogSource]:
        """Provide discovery with the original lazy adapters or selected frames."""
        return {
            key: part.datasets if isinstance(part, DatasetCollection) else part
            for key, part in self._collection.items()
        }

    def select(self, *sources: SourceDatasetType | str) -> Catalog:
        """Scope the catalog without reading metadata, even for a single source."""
        keys = [SourceDatasetType(source) for source in sources]
        return Catalog({key: self._collection[key] for key in keys})

    def filter(self, **facets: str | Sequence[str]) -> Catalog:
        """Match all requested facets, ignoring columns absent from a source."""
        if not facets:
            return Catalog(self._collection)
        filters = _clean_facets(facets)
        selected: dict[SourceDatasetType | str, DatasetCollection | CatalogSource] = {}
        for key, part in self._collection.items():
            if isinstance(part, DatasetCollection):
                selected[key] = evolve(part, datasets=filter_frame(part.datasets, filters.items()))
            else:
                pending = part.columns_requiring_finalisation.intersection(filters)
                if pending:
                    raise ValueError(
                        f"Cannot filter {key.value} on columns that require finalisation: {sorted(pending)}"
                    )
                selected[key] = part.filtered(filters)
        return Catalog(selected)

    def to_pandas(self, source: SourceDatasetType | str | None = None) -> pd.DataFrame:
        """Return a copy. Specify the source unless exactly one is present."""
        if source is None:
            if len(self._collection) != 1:
                raise ValueError("Select exactly one source for conversion to pandas")
            source = next(iter(self))
        return self[source].to_pandas()

    def materialize(self) -> Catalog:
        """Fix exactly the selected rows without reapplying filters or opening data files."""
        return Catalog({key: evolve(part, datasets=part.to_pandas()) for key, part in self.items()})

    @property
    def hash(self) -> str:
        """Preserve the execution eligibility digest, including repeated dataset identifiers."""
        parts = sorted(f"{source.value}:{part.stable_hash}" for source, part in self.items())
        return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()  # noqa: S324

    def __hash__(self) -> int:
        return hash(self.hash)

    @property
    def selectors(self) -> dict[str, Selector]:
        """Original grouping selectors, even if constraints subsequently added files."""
        return {
            source.value: part.selector if isinstance(part, DatasetCollection) else ()
            for source in SourceDatasetType.ordered()
            if (part := self._collection.get(source)) is not None
        }

    def save(self, path: Path) -> None:
        """Write a portable REF snapshot as JSON (.json) or YAML, omitting local paths."""
        from climate_ref_core.catalog_yaml import save_datasets_to_yaml  # noqa: PLC0415

        if any(not isinstance(part, DatasetCollection) for part in self._collection.values()):
            raise ValueError("Call materialize() before saving a lazy catalog")
        save_datasets_to_yaml(self, path)

    @classmethod
    def load(cls, path: Path) -> Catalog:
        """Read pinned metadata without requiring files, a database or a paths sidecar."""
        from climate_ref_core.catalog_yaml import load_datasets_from_yaml  # noqa: PLC0415

        return load_datasets_from_yaml(path)

    def resolve(self, locate: Callable[[SourceDatasetType, str, str], Path]) -> Catalog:
        """Bind a portable selection to local files without modifying the original catalog."""
        bound: dict[SourceDatasetType | str, DatasetCollection] = {}
        for source, part in self.items():
            frame = part.datasets
            if frame.empty:
                bound[source] = part
                continue
            identities = _file_identities(source, part)
            paths: list[str] = []
            for slug, name, origin in identities.itertuples(index=False, name=None):
                if not isinstance(slug, str) or not slug:
                    raise ValueError(f"Invalid dataset identifier: {slug!r}")
                path = locate(SourceDatasetType(origin), slug, _validate_filename(name))
                if not path.is_file():
                    raise FileNotFoundError(path)
                paths.append(str(path))
            if len(set(paths)) != len(paths):
                raise ValueError(f"Ambiguous local file for {source.value}")
            bound[source] = evolve(part, datasets=frame.assign(path=paths))
        return Catalog(bound)

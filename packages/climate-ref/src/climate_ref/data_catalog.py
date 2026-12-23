"""
DataCatalog wrapper for lazy loading and finalisation of dataset catalogs.

This module provides a wrapper around pandas DataFrames that supports:
- Lazy loading of dataset catalogs from the database
- Lazy finalisation of unfinalised datasets at solve time
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Self

import pandas as pd
from attrs import define, field

from climate_ref.config import Config
from climate_ref.database import Database
from climate_ref.datasets import get_dataset_adapter
from climate_ref.datasets.base import DatasetAdapter
from climate_ref.datasets.mixins import FinaliseableDatasetAdapterMixin
from climate_ref_core.catalog import Catalog

# One facet rule for the solver and Catalog.filter, so both select the same rows.
from climate_ref_core.catalog._model import filter_frame
from climate_ref_core.exceptions import RefException
from climate_ref_core.source_types import SourceDatasetType

__all__ = ["DataCatalog", "catalog_from_database", "filter_frame"]


def catalog_from_database(config: Config, db: Database) -> Catalog:
    """Create a lazy catalog. Only requested sources will query the database."""
    sources = {}
    for source in SourceDatasetType:
        options = {"config": config} if source.is_model_output else {}
        adapter = get_dataset_adapter(source.value, n_jobs=config.n_jobs, **options)
        sources[source] = DataCatalog(database=db, adapter=adapter)
    return Catalog(sources)


def _file_index(frame: pd.DataFrame) -> pd.MultiIndex:
    """Identify each file by its dataset and path."""
    return pd.MultiIndex.from_frame(frame[["instance_id", "path"]])


@define
class DataCatalog:
    """
    Wrapper around a dataset catalog DataFrame that supports lazy loading and lazy finalisation.

    This replaces the raw pd.DataFrame in the solver's data_catalog dict,
    enabling two-phase ingestion where datasets are first bootstrapped from
    DRS metadata and only finalised when needed.

    This lowers the amount of file I/O needed.
    """

    database: Database | None
    adapter: DatasetAdapter | None
    _df: pd.DataFrame | None = None
    _filters: tuple[tuple[str, tuple[str, ...]], ...] = ()
    _parsed: pd.DataFrame | None = field(default=None, init=False)
    """Files read since the last load, for callers still holding rows from before they were read."""

    @property
    def columns_requiring_finalisation(self) -> frozenset[str]:
        """
        Columns that require finalisation before they can be used for filtering or grouping.

        Delegates to the adapter's ``columns_requiring_finalisation`` attribute.
        Returns an empty frozenset when no adapter is set.
        """
        if self.adapter is None:
            return frozenset()
        return self.adapter.columns_requiring_finalisation

    @staticmethod
    def from_frame(df: pd.DataFrame) -> DataCatalog:
        """
        Create a DataCatalog from an existing DataFrame, bypassing lazy loading.

        This is useful for testing or when the catalog is already loaded.

        Parameters
        ----------
        df
            The DataFrame to use as the catalog

        Returns
        -------
        :
            A DataCatalog instance with the given DataFrame as its catalog
        """
        return DataCatalog(database=None, adapter=None, df=df)

    def filtered(self, filters: Mapping[str, Sequence[str]]) -> Self:
        """Return a lazy catalog that retains its facet filters across cache invalidations."""
        criteria = tuple((facet, tuple(values)) for facet, values in filters.items())
        return type(self)(
            database=self.database,
            adapter=self.adapter,
            df=filter_frame(self._df, criteria) if self._df is not None else None,
            filters=self._filters + criteria,
        )

    def to_frame(self) -> pd.DataFrame:
        """
        Get the catalog as a DataFrame, lazily loading from DB on first access.
        """
        if self._df is None:
            if self.adapter is None or self.database is None:
                raise RefException("Cannot load catalog: adapter and database must be provided")

            frame = self.adapter.load_catalog(self.database)
            self._df = filter_frame(frame, self._filters) if self._filters else frame
            self._parsed = None
        return self._df

    def finalise(self, subset: pd.DataFrame) -> pd.DataFrame:
        """
        Finalise unfinalised datasets in the given subset.

        If the adapter supports finalization (implements FinaliseableDatasetAdapterMixin),
        unfinalised datasets in the subset are finalised by opening their files.
        Without a database, keep parsed rows in memory for later requirements.

        Parameters
        ----------
        subset
            DataFrame subset to finalise (typically after filter+group_by)

        Returns
        -------
        :
            The subset with any unfinalised datasets now finalised
        """
        if not isinstance(self.adapter, FinaliseableDatasetAdapterMixin):
            return subset

        if self.database is None and self._df is None:  # type: ignore[unreachable]
            raise RefException("Cannot finalise datasets without a database or a loaded catalog")

        has_unfinalised = (
            "finalised" in subset.columns and (subset["finalised"] == False).any()  # noqa: E712
        )
        if not has_unfinalised:
            return subset

        subset = self._reuse_parsed(subset)
        pending = subset["finalised"] == False  # noqa: E712
        if not pending.any():
            return filter_frame(subset, self._filters) if self.database is not None else subset

        result = self.adapter.finalise_datasets(self.database, subset)
        parsed = self._remember_parsed(result)

        if self.database is None:
            # A dataset index repeats for each file. Match the parsed rows by file
            # and keep the original order and index for subsequent requirements.
            frame = self.to_frame()
            if not parsed.empty:
                files = _file_index(frame)
                aligned = parsed.reindex(files).set_axis(frame.index)
                unread = pd.Series(~files.isin(parsed.index), index=frame.index)
                self._df = frame.where(unread, aligned)
            return result

        # Invalidate the cached DataFrame so the next to_frame() call
        # reloads from DB with correct finalised metadata.
        # In-place cache updates are unreliable because _apply_fixes()
        # can change the DataFrame's index structure.
        # Both constraints and subsequent requirements need the refreshed, filtered catalog.
        self._df = None

        # File metadata can correct a facet originally inferred from the path.
        return filter_frame(result, self._filters) if self._filters else result

    def _reuse_parsed(self, subset: pd.DataFrame) -> pd.DataFrame:
        """Replace rows whose files have been read since the caller loaded them."""
        if self._parsed is None:
            return subset
        files = _file_index(subset)
        stale = (subset["finalised"] == False).to_numpy() & files.isin(self._parsed.index)  # noqa: E712
        if not stale.any():
            return subset
        rows = subset.set_axis(pd.RangeIndex(len(subset)))
        parsed = self._parsed.reindex(files[stale]).set_axis(rows.index[stale])
        return pd.concat([rows[~stale], parsed]).sort_index().set_axis(subset.index)

    def _remember_parsed(self, result: pd.DataFrame) -> pd.DataFrame:
        """Keep every finalised row, because reading one file can correct the rest of its dataset."""
        read = result[result["finalised"].astype(bool)]
        parsed = read.set_axis(_file_index(read))
        parsed = parsed[~parsed.index.duplicated()]
        if self._parsed is None:
            self._parsed = parsed
        elif not parsed.empty:
            self._parsed = pd.concat([self._parsed[~self._parsed.index.isin(parsed.index)], parsed])
        return parsed

"""Constraints that add related datasets from the data catalog."""

from collections.abc import Mapping
from typing import Self

import numpy as np
import pandas as pd
from attrs import frozen

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import member_sort_key, to_tuple
from climate_ref_core.constraints._rules import file_columns, row_values
from climate_ref_core.datasets import SourceDatasetType, select_latest_version, version_sort_key
from climate_ref_core.source_types import Selector


def _find_rows(catalog: pd.DataFrame, facets: Mapping[str, tuple[object, ...]]) -> np.ndarray:
    """Return the positions of the catalog rows with these facet values."""
    positions = np.arange(len(catalog))
    for number, (facet, values) in enumerate(facets.items()):
        # Only the first facet scans the whole catalog, which can hold millions of rows.
        column = catalog[facet].iloc[positions] if number else catalog[facet]
        positions = positions[column.isin(values).to_numpy()]
    return positions


def _count_equal(row: tuple[object, ...], other: tuple[object, ...]) -> int:
    """Count the facets with the same value. A missing value matches nothing."""
    return sum([a is not None and a == b for a, b in zip(row, other)])


def _tie_break_key(row: tuple[object, ...]) -> list[tuple[int, tuple[int, ...] | str]]:
    """Order rows by their facet values, with a missing value ordered as the text "nan"."""
    return [member_sort_key("nan" if value is None else str(value)) for value in row]


@frozen
class AddSupplementaryDataset(ExplainingConstraint):
    """
    Include e.g. a cell measure or ancillary variable in the selection.

    This never drops a dataset, so it gives no reasons.
    Follow it with `RequireFacets` to reject a group that has no supplementary dataset.
    """

    supplementary_facets: Mapping[str, str | tuple[str, ...]]
    """
    Facets describing the supplementary dataset.
    """

    matching_facets: tuple[str, ...]
    """
    Facets that must match with datasets in the selection.
    """

    optional_matching_facets: tuple[str, ...]
    """
    Select only the best matching datasets based on similarity with these facets.
    """

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """
        Add a supplementary dataset to the group.
        """
        positions = self._find_files(group, data_catalog)
        if not positions:
            return ConstraintResult(group)
        supplementary_group = data_catalog.iloc[positions]
        files = file_columns(group, supplementary_group)
        if "path" in files:
            selected = set(row_values(group, files))
            is_new = [row not in selected for row in row_values(supplementary_group, files)]
            supplementary_group = supplementary_group[is_new]

        if supplementary_group.empty:
            return ConstraintResult(group)
        # Drop all-NA columns before concat as the default behaviour will change in pandas 3
        return ConstraintResult(
            pd.concat(
                [
                    group.dropna(axis="columns", how="all"),
                    supplementary_group.dropna(axis="columns", how="all"),
                ]
            )
        )

    def _find_files(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> list[int]:
        """Return the catalog positions of the best matching supplementary files."""
        # The main dataset decides the value of a matching facet.
        wanted: dict[str, tuple[object, ...]] = {
            facet: to_tuple(values)
            for facet, values in self.supplementary_facets.items()
            if facet not in self.matching_facets
        }
        wanted |= {facet: tuple(group[facet].unique()) for facet in self.matching_facets}
        positions = _find_rows(data_catalog, wanted)
        if not len(positions):
            return []

        facets = [*self.matching_facets, *self.optional_matching_facets]
        candidates = data_catalog.iloc[positions]
        rows = row_values(candidates, facets)
        versions = candidates["version"].map(version_sort_key).tolist() if "version" in candidates else None
        n_matching = len(self.matching_facets)
        by_match: dict[tuple[object, ...], list[int]] = {}
        for i, row in enumerate(rows):
            if None not in row[:n_matching]:
                by_match.setdefault(row[:n_matching], []).append(i)

        found: set[int] = set()
        for dataset in set(row_values(group, facets)):
            # Restrict the supplementary files to those that match the main dataset.
            matching = by_match.get(dataset[:n_matching])
            if matching is None:
                continue
            scores = {i: _count_equal(rows[i][n_matching:], dataset[n_matching:]) for i in matching}
            # Select the best match based on the optional matching facets, then the latest version.
            closest = max(scores.values())
            best = [i for i, score in scores.items() if score == closest]
            if versions is not None:
                latest = max(versions[i] for i in best)
                best = [i for i in best if versions[i] == latest]
            # Catalog order can change between solves, so break ties on the facet values.
            first = min((rows[i] for i in best), key=_tie_break_key)
            found.update(i for i in best if rows[i] == first)
        return [int(positions[i]) for i in sorted(found)]

    @classmethod
    def from_defaults(
        cls,
        variable: str,
        source_type: SourceDatasetType,
    ) -> Self:
        """
        Include e.g. a cell measure or ancillary variable in the selection.

        The constraint is created using the defaults for the source_type.

        Parameters
        ----------
        variable:
            The name of the variable to add.
        source_type:
            The source_type of the variable to add.

        Returns
        -------
        :
            A constraint to include a supplementary variable.

        """
        kwargs: dict[SourceDatasetType, dict[str, tuple[str, ...]]] = {
            SourceDatasetType.CMIP6: {
                "matching_facets": (
                    "source_id",
                    "grid_label",
                ),
                "optional_matching_facets": (
                    "table_id",
                    "experiment_id",
                    "member_id",
                    "version",
                ),
            },
            SourceDatasetType.CMIP7: {
                "matching_facets": (
                    "source_id",
                    "grid_label",
                ),
                "optional_matching_facets": (
                    "experiment_id",
                    "variant_label",  # CMIP7 uses variant_label instead of member_id
                ),
            },
        }
        variable_facet: dict[SourceDatasetType, str] = {
            SourceDatasetType.CMIP6: "variable_id",
            SourceDatasetType.CMIP7: "variable_id",
        }

        supplementary_facets = {variable_facet[source_type]: variable}
        source_kwargs = kwargs[source_type]
        return cls(
            supplementary_facets,
            matching_facets=source_kwargs["matching_facets"],
            optional_matching_facets=source_kwargs["optional_matching_facets"],
        )


def _in_catalog(rows: pd.DataFrame, data_catalog: pd.DataFrame) -> np.ndarray:
    """Mark the catalog rows that these rows came from."""
    mask = data_catalog.index.isin(rows.index)
    files = file_columns(rows, data_catalog)
    # Unrelated files can share a label.
    if "path" in files and not data_catalog.index.is_unique:
        mask &= pd.MultiIndex.from_frame(data_catalog[files]).isin(pd.MultiIndex.from_frame(rows[files]))
    return mask


@frozen
class AddParentDataset(ExplainingConstraint):
    """
    Include a dataset's parent in the selection.
    """

    parent_facet_map: dict[str, str]
    """
    Mapping from child to parent facets.
    """

    def apply_with_reasons(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> ConstraintResult:
        """Report datasets that do not name a parent, or whose parent is not in the data catalog."""
        all_parent_facets = sorted({*self.parent_facet_map.keys(), *self.parent_facet_map.values()})

        facets = group[all_parent_facets]
        reasons = [
            ConstraintFailure(
                "missing_parent_facets",
                self._child_selector(child),
                {"missing": tuple(child.index[child.isna()])},
            )
            for _, child in facets[facets.isna().any(axis="columns")].drop_duplicates().iterrows()
        ]

        # Keep the datasets that have all parent facets set, and add their parents from the data catalog.
        complete = facets.notna().all(axis="columns").to_numpy()
        select = _in_catalog(group[complete], data_catalog)
        for _, child_dataset in group[complete].groupby(all_parent_facets):
            child = child_dataset.iloc[0]
            parent = {facet: child[column] for facet, column in self.parent_facet_map.items()}
            positions = _find_rows(data_catalog, {facet: (value,) for facet, value in parent.items()})
            # Labels can repeat, so identify the parents by position.
            parent_dataset = data_catalog.iloc[positions].set_axis(positions)
            if parent_dataset.empty:
                # Drop the child dataset if no parent dataset is found.
                details: dict[str, object] = {
                    "parent": {facet: str(value) for facet, value in parent.items()}
                }
                reasons.append(ConstraintFailure("missing_parent", self._child_selector(child), details))
                select &= ~_in_catalog(child_dataset, data_catalog)
            else:
                # Add the latest version of the dataset to the selection.
                select[select_latest_version(parent_dataset).index] = True

        return ConstraintResult(data_catalog[select], tuple(reasons))

    def _child_selector(self, child: pd.Series) -> Selector:
        """Identify a child dataset by its own facets, leaving out any without a value."""
        return tuple((facet, str(child[facet])) for facet in self.parent_facet_map if pd.notna(child[facet]))

    @classmethod
    def from_defaults(
        cls,
        source_type: SourceDatasetType,
    ) -> Self:
        """
        Include a dataset's parent in the selection.

        The constraint is created using the defaults for the source_type.

        Parameters
        ----------
        source_type:
            The source_type of the variable to add.

        Returns
        -------
        :
            A constraint to include a dataset's parent in the selection.

        """
        parent_facet_options = {
            SourceDatasetType.CMIP6: {
                "source_id": "parent_source_id",
                "experiment_id": "parent_experiment_id",
                "variant_label": "parent_variant_label",
                "table_id": "table_id",
                "variable_id": "variable_id",
                "grid_label": "grid_label",
            },
            SourceDatasetType.CMIP7: {
                "source_id": "parent_source_id",
                "experiment_id": "parent_experiment_id",
                "variant_label": "parent_variant_label",
                "variable_id": "variable_id",
                "branding_suffix": "branding_suffix",
                "frequency": "frequency",
                "region": "region",
                "grid_label": "grid_label",
            },
        }
        return cls(parent_facet_map=parent_facet_options[source_type])

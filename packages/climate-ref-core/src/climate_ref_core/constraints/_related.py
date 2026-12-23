"""Constraints that add related datasets from the data catalog."""

from collections import defaultdict
from collections.abc import Mapping
from typing import Self

import numpy as np
import pandas as pd
from attrs import frozen

from climate_ref_core.constraints._base import ConstraintFailure, ConstraintResult, ExplainingConstraint
from climate_ref_core.constraints._helpers import member_sort_key
from climate_ref_core.constraints._rules import file_columns
from climate_ref_core.datasets import SourceDatasetType, select_latest_version
from climate_ref_core.source_types import Selector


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
        supplementary_facets: defaultdict[str, tuple[str, ...]] = defaultdict(tuple)
        for facet, values in self.supplementary_facets.items():
            supplementary_facets[facet] = values if isinstance(values, tuple) else (values,)

        for facet in self.matching_facets:
            values = tuple(group[facet].unique())
            supplementary_facets[facet] += values

        mask = data_catalog[list(supplementary_facets)].isin(supplementary_facets).all(axis="columns")
        supplementary_group = data_catalog[mask]
        if not supplementary_group.empty:
            # Save the original index and reset to a unique RangeIndex.
            # The data catalog index can contain duplicate labels (e.g. multiple
            # file entries for the same dataset) which causes pandas ``|=`` to
            # fail with "cannot reindex on an axis with duplicate labels".
            original_index = supplementary_group.index.copy()
            supplementary_group = supplementary_group.reset_index(drop=True)

            matching_facets = list(self.matching_facets)
            facets = matching_facets + list(self.optional_matching_facets)
            datasets = group[facets].drop_duplicates()
            select = pd.Series(False, index=supplementary_group.index)
            for i in range(len(datasets)):
                dataset = datasets.iloc[i]
                # Restrict the supplementary datasets to those that match the main dataset.
                supplementaries = supplementary_group[
                    (supplementary_group[matching_facets] == dataset[matching_facets]).all(axis="columns")
                ]
                if not supplementaries.empty:
                    # Select the best matching supplementary dataset based on the optional matching facets.
                    scores = (supplementaries[facets] == dataset).sum(axis="columns")
                    supplementaries = supplementaries[scores == scores.max()]
                    if "version" in supplementaries.columns:
                        # Select the latest version if there are multiple matches.
                        supplementaries = select_latest_version(supplementaries)
                    # Catalog order can change between solves, so break ties on the facet values.
                    first_supplementary_dataset = min(
                        supplementaries[facets].drop_duplicates().itertuples(index=False, name=None),
                        key=lambda values: [member_sort_key(value) for value in values],
                    )
                    # Unlike ==, isin matches missing values with each other.
                    chosen = {facet: [value] for facet, value in zip(facets, first_supplementary_dataset)}
                    matches = supplementaries[facets].isin(chosen).all(axis="columns")
                    select[supplementaries.index[matches]] = True

            supplementary_group = supplementary_group[select]
            # Restore the original index so downstream concatenation is consistent
            supplementary_group.index = original_index[list(select)]

        files = file_columns(group, supplementary_group)
        if "path" in files:
            selected = pd.MultiIndex.from_frame(group[files])
            supplementary_group = supplementary_group[
                ~pd.MultiIndex.from_frame(supplementary_group[files]).isin(selected)
            ]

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
            parent_values = {facet: [value] for facet, value in parent.items()}
            is_parent = data_catalog[list(parent)].isin(parent_values).all(axis="columns").to_numpy()
            # Labels can repeat, so identify the parents by position.
            parent_dataset = data_catalog[is_parent].set_axis(np.flatnonzero(is_parent))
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

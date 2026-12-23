"""Constraints that add related datasets from the data catalog."""

from collections import defaultdict
from collections.abc import Mapping
from typing import Self

import pandas as pd
from attrs import frozen
from loguru import logger

from climate_ref_core.constraints._helpers import member_sort_key
from climate_ref_core.constraints._rules import file_columns
from climate_ref_core.datasets import SourceDatasetType, select_latest_version


@frozen
class AddSupplementaryDataset:
    """
    Include e.g. a cell measure or ancillary variable in the selection.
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

    def apply(
        self,
        group: pd.DataFrame,
        data_catalog: pd.DataFrame,
    ) -> pd.DataFrame:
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
                    select |= (supplementaries[facets] == first_supplementary_dataset).all(axis="columns")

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
            return group
        # Drop all-NA columns before concat as the default behaviour will change in pandas 3
        return pd.concat(
            [
                group.dropna(axis="columns", how="all"),
                supplementary_group.dropna(axis="columns", how="all"),
            ]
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


@frozen
class AddParentDataset:
    """
    Include a dataset's parent in the selection.
    """

    parent_facet_map: dict[str, str]
    """
    Mapping from child to parent facets.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Include a dataset's parent in the selection.

        """
        all_parent_facets = sorted({*self.parent_facet_map.keys(), *self.parent_facet_map.values()})

        # Remove datasets that do not have all parent facets set.
        valid_group = group[all_parent_facets].dropna(axis="index")

        # Add the parent datasets from the data catalog.
        select = pd.Series(False, index=data_catalog.index)
        select.loc[valid_group.index] = True
        for _, child_dataset in valid_group.groupby(all_parent_facets):
            child_facets = {facet: child_dataset[facet].unique().tolist() for facet in all_parent_facets}
            parent_facets = {
                parent_facet: child_facets[child_facet]
                for parent_facet, child_facet in self.parent_facet_map.items()
            }
            parent_dataset = data_catalog[
                data_catalog[list(parent_facets)].isin(parent_facets).all(axis="columns")
            ]
            if parent_dataset.empty:
                # Drop the child dataset if no parent dataset is found.
                logger.debug(
                    f"Constraint {self} not satisfied because no parent dataset found for "
                    f"{', '.join(f'{k}={v}' for k, v in child_facets.items())}"
                )
                select.loc[child_dataset.index] = False
            else:
                # Add the latest version of the dataset to the selection.
                parent_dataset = select_latest_version(parent_dataset)
                select.loc[parent_dataset.index] = True

        return data_catalog[select]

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

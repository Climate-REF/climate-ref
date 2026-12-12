"""
Dataset selection constraints
"""

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from functools import total_ordering
from itertools import repeat
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd
from attrs import field, frozen
from loguru import logger

from climate_ref_core.datasets import SourceDatasetType, select_latest_version, version_sort_key


@runtime_checkable
class GroupConstraint(Protocol):
    """
    An operation to perform on a group of datasets resulting in a new group of datasets.

    This is applied to a group of datasets representing the inputs to a potential diagnostic execution.

    If the operation results in an empty group, the constraint is considered not satisfied.
    The group must satisfy all constraints to be processed.

    !! warning

        Operations should not mutate the input group, but instead return a new group.
        Mutating the input group may result in unexpected behaviour.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Perform an operation on the group of datasets.

        A new group of datasets should be returned if modifications are required,
        and the input group should not be modified. If no modifications are required,
        return the input group unchanged.
        If this operation fails, a ConstraintNotSatisfied exception should be raised.

        Parameters
        ----------
        group
            A group of datasets that is being validated.
        data_catalog
            The data catalog of datasets

        Raises
        ------
        ConstraintNotSatisfied
            The operation was not successful

        Returns
        -------
        :
            The updated group of datasets
        """
        ...


def apply_constraint(
    dataframe: pd.DataFrame,
    constraint: GroupConstraint,
    data_catalog: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Apply a constraint to a group of datasets

    Parameters
    ----------
    dataframe:
        The group of datasets to apply the constraint to.
    constraint
        The constraint to apply.
    data_catalog
        The data catalog of all datasets.

    Returns
    -------
    :
        The updated group of datasets or None if the constraint was not satisfied
    """
    updated_group = constraint.apply(dataframe, data_catalog)
    if updated_group.empty:
        logger.debug(
            "Constraint {} not satisfied for {} rows",
            constraint,
            len(dataframe),
        )
        return None

    return updated_group


def _to_tuple(value: str | tuple[str, ...] | None) -> tuple[str, ...]:
    """
    Normalize value to a tuple of strings.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _to_tuple_dict(value: dict[str, str | tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """
    Normalize value to a dict of tuples of strings.
    """
    return {k: _to_tuple(v) for k, v in value.items()}


@frozen
class RequireFacets:
    """
    A constraint that requires datasets to have certain facet values.
    """

    dimension: str
    """The name of the facet to filter on."""

    required_facets: tuple[str, ...] = field(converter=_to_tuple)
    "The required facet values."

    operator: Literal["all", "any"] = "all"
    """Whether all or any of the required facets must be present."""

    group_by: tuple[str, ...] | None = field(converter=_to_tuple, default=None)
    """
    The facets to group the datasets by.

    Each group created by `group_by` must contain at least one dataset where the
    value of the given dimension is in the list of required facet values.

    For example, if there are multiple models and variables in the selection,
    `group_by` can be used to make sure that only those models are selected that
    provide all required variables.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Filter out groups of datasets that do not provide the required facets
        """
        op = all if self.operator == "all" else any
        select = pd.Series(True, index=group.index)
        groups = [group] if not self.group_by else (g[1] for g in group.groupby(list(self.group_by)))
        for subgroup in groups:
            if not op(value in subgroup[self.dimension].values for value in self.required_facets):
                if self.operator == "all":
                    missing_values = [
                        f"'{value}'"
                        for value in self.required_facets
                        if value not in subgroup[self.dimension].values
                    ]
                    logger.debug(
                        f"Constraint {self} not satisfied because required facet values "
                        f"{', '.join(missing_values)} not found for group "
                        f"{', '.join(sorted(subgroup['path']))}"
                    )
                else:
                    logger.debug(
                        f"Constraint {self} not satisfied because none of the required facet values "
                        f"were found for group {', '.join(sorted(subgroup['path']))}"
                    )
                select.loc[subgroup.index] = False
        return group[select]


@frozen
class IgnoreFacets:
    """
    A constraint that ignores certain facet values.

    Datasets with these facet values are removed from the selection.
    """

    facets: dict[str, str | tuple[str, ...]] = field(converter=_to_tuple_dict)
    """The facet values to ignore."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Filter out datasets with the ignored facets.
        """
        mask = group[list(self.facets)].isin(self.facets).all(axis="columns")
        if mask.any():
            logger.debug(f"Ignoring files {', '.join(group.loc[mask, 'path'])} becauseof {self}")
        return group[~mask]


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
        return self.prepare(data_catalog).apply(group, data_catalog)

    def prepare(self, data_catalog: pd.DataFrame) -> GroupConstraint:
        """Index supplementary files once for all groups of a requirement."""
        return _SupplementaryIndex(self, data_catalog)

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
class _SupplementaryMatch:
    """Files with identical optional facets and numeric version rank together."""

    facets: tuple[str, ...]
    version: int

    def rank(self, requested: tuple[str, ...]) -> tuple[int, int]:
        score = sum(a == b for a, b in zip(self.facets, requested) if not pd.isna(a) and not pd.isna(b))
        return score, self.version


class _SupplementaryIndex:
    """A lookup local to one catalog snapshot, keyed by the required matching facets."""

    def __init__(self, constraint: AddSupplementaryDataset, catalog: pd.DataFrame):
        self.catalog = catalog
        self.required = len(constraint.matching_facets)
        self.facets = constraint.matching_facets + constraint.optional_matching_facets
        # Matching facets are supplied by the main dataset, even if also listed
        # among the fixed facets.
        mask = np.ones(len(catalog), dtype=bool)
        for facet, values in constraint.supplementary_facets.items():
            if facet not in constraint.matching_facets:
                mask &= catalog[facet].isin(_to_tuple(values)).to_numpy()

        # Positions, not labels: multiple files may share the same dataset index.
        self.candidates: dict[tuple[str, ...], dict[_SupplementaryMatch, list[int]]] = defaultdict(dict)
        positions = np.flatnonzero(mask)
        if not len(positions):
            return
        files = catalog.iloc[positions]
        versions = files["version"].map(version_sort_key) if "version" in files else [-1] * len(files)
        rows = self._rows(files)
        for row, version, position in zip(rows, versions, positions):
            key = row[: self.required]
            if not any(pd.isna(value) for value in key):
                match = _SupplementaryMatch(row[self.required :], version)
                self.candidates[key].setdefault(match, []).append(int(position))

    def _rows(self, frame: pd.DataFrame) -> Iterator[tuple[str, ...]]:
        if not self.facets:
            return repeat((), len(frame))
        return zip(*(frame[facet] for facet in self.facets))

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """Prefer the closest optional match, then newest version, then catalog order."""
        if data_catalog is not self.catalog:
            raise ValueError("Supplementary lookup belongs to a different catalog")
        if not self.candidates:
            return group
        selected: set[int] = set()
        for row in set(self._rows(group)):
            candidates = self.candidates.get(row[: self.required])
            if not candidates:
                continue
            # max keeps the first entry on ties, in original catalog order.
            requested = row[self.required :]
            winner = max(candidates, key=lambda match: match.rank(requested))
            # Missing facets do not equal themselves in the file selection.
            if not any(pd.isna(value) for value in winner.facets):
                selected.update(candidates[winner])

        if not selected:
            return group
        supplementary = data_catalog.iloc[sorted(selected)]
        return pd.concat(
            [group.dropna(axis="columns", how="all"), supplementary.dropna(axis="columns", how="all")]
        )


@frozen
@total_ordering
class PartialDateTime:  # noqa: PLW1641
    """
    A partial datetime object that can be used to compare datetimes.

    Only the specified fields are used for comparison.
    """

    year: int | None = None
    month: int | None = None
    day: int | None = None
    hour: int | None = None
    minute: int | None = None
    second: int | None = None

    @property
    def _attrs(self) -> dict[str, int]:
        """The attributes that are set."""
        return {
            a: v
            for a in self.__slots__  # type: ignore[attr-defined]
            if not a.startswith("_") and (v := getattr(self, a)) is not None
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({', '.join(f'{a}={v}' for a, v in self._attrs.items())})"

    def __eq__(self, other: object) -> bool:
        # Use duck typing to support both datetime.datetime and cftime.datetime
        for attr, value in self._attrs.items():
            other_value = getattr(other, attr, None)
            if other_value is None:
                msg = (
                    f"Cannot compare PartialDateTime: object {other} of type "
                    f"{type(other)} has no attribute '{attr}'"
                )
                raise TypeError(msg)
            if value != other_value:
                return False
        return True

    def __lt__(self, other: object) -> bool:
        # Use duck typing to support both datetime.datetime and cftime.datetime
        for attr, value in self._attrs.items():
            other_value = getattr(other, attr, None)
            if other_value is None:
                msg = (
                    f"Cannot compare PartialDateTime: object {other} of type "
                    f"{type(other)} has no attribute '{attr}'"
                )
                raise TypeError(msg)
            if value != other_value:
                return value < other_value  # type: ignore[no-any-return]
        return False


@frozen
class RequireTimerange:
    """
    A constraint that requires datasets to have a specific timerange.

    Specify the start and/or end of the required timerange using a precision
    that matches the frequency of the datasets.

    For example, to ensure that datasets at monthly frequency cover the period
    from 2000 to 2010, use start=PartialDateTime(year=2000, month=1) and
    end=PartialDateTime(year=2010, month=12).
    """

    group_by: tuple[str, ...]
    """
    The fields to group the datasets by. Groups that do not cover the timerange
    will be removed.
    """

    start: PartialDateTime | None = None
    """
    The start time of the required timerange. If None, no start time is required.
    """

    end: PartialDateTime | None = None
    """
    The end time of the required timerange. If None, no end time is required.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Check that all subgroups of the group have a contiguous timerange.
        """
        contiguous = RequireContiguousTimerange(group_by=self.group_by)
        select = pd.Series(True, index=group.index)
        for _, subgroup in group.dropna(subset=["start_time", "end_time"]).groupby(list(self.group_by)):
            start = subgroup["start_time"].min()
            end = subgroup["end_time"].max()
            result = True
            if self.start is not None and start > self.start:
                logger.debug(
                    f"Constraint {self} not satisfied because start time {start} "
                    f"is after required start time for {', '.join(subgroup['path'])}"
                )
                result = False
            if self.end is not None and end < self.end:
                logger.debug(
                    f"Constraint {self} not satisfied because end time {end} "
                    f"is before required end time for {', '.join(subgroup['path'])}"
                )
                result = False
            if not result or not contiguous.is_contiguous(subgroup):
                select.loc[subgroup.index] = False
        return group[select]


@frozen
class RequireContiguousTimerange:
    """
    A constraint that requires datasets to have a contiguous timerange.
    """

    group_by: tuple[str, ...]
    """
    The fields to group the datasets by. Groups that are not be contiguous in time
    are removed.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Check that all subgroups of the group have a contiguous timerange.
        """
        select = pd.Series(True, index=group.index)

        for _, subgroup in group.dropna(subset=["start_time", "end_time"]).groupby(list(self.group_by)):
            if not self.is_contiguous(subgroup):
                select.loc[subgroup.index] = False
        return group[select]

    def is_contiguous(self, subgroup: pd.DataFrame) -> bool:
        """Check a single, already grouped set of files with known start and end times."""
        if len(subgroup) < 2:  # noqa: PLR2004
            return True

        # Maximum allowed gap between the end of one file and the start of the
        # next. Assumes monthly frequency: 45 days clears a monthly step while
        # staying below two steps, so genuine month-sized holes still fail.
        max_timedelta = pd.Timedelta(days=45)

        if "calendar" in subgroup.columns and subgroup["calendar"].nunique() > 1:
            logger.debug(
                f"Constraint {self} not satisfied because subgroup contains multiple calendars: "
                f"{', '.join(subgroup['path'])}"
            )
            return False

        sorted_group = subgroup.sort_values("start_time", kind="stable")
        start_series = sorted_group["start_time"]
        end_series = sorted_group["end_time"]
        try:
            diff = start_series.values[1:] - end_series.values[:-1]  # type: ignore[operator]
        except TypeError:
            # Cross-calendar cftime comparison: fall back to string representation
            # This can happen with historical vs scenario datasets that use different calendars
            diff = pd.to_timedelta(
                pd.to_datetime(start_series.astype(str)).values[1:]  # type: ignore
                - pd.to_datetime(end_series.astype(str)).values[:-1]
            )
        gap_indices = diff > max_timedelta
        if gap_indices.any():
            paths = sorted_group["path"]
            for gap_idx in np.flatnonzero(gap_indices):
                logger.debug(
                    f"Constraint {self} not satisfied because gap larger "
                    f"than {max_timedelta} found between "
                    f"{paths.iloc[gap_idx]} and {paths.iloc[gap_idx + 1]}"
                )
            return False
        return True


@frozen
class RequireOverlappingTimerange:
    """
    A constraint that requires datasets to have an overlapping timerange.
    """

    group_by: tuple[str, ...]
    """
    The fields to group the datasets by. There must be overlap in time between
    the groups to fulfill the constraint.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Check that all subgroups of the group have an overlapping timerange.
        """
        group_with_time = group.dropna(subset=["start_time", "end_time"])
        if len(group_with_time) < 2:  # noqa: PLR2004
            return group

        starts = group_with_time.groupby(list(self.group_by))["start_time"].min()
        ends = group_with_time.groupby(list(self.group_by))["end_time"].max()
        try:
            result = starts.max() < ends.min()
        except TypeError:
            # Cross-calendar cftime comparison: fall back to string representation
            result = starts.apply(str).max() < ends.apply(str).min()
        if not result:
            logger.debug(
                f"Constraint {self} not satisfied because no overlapping timerange "
                f"found for groups in {', '.join(group['path'])}"
            )
            return group.loc[[]]
        return group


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
                "grid_label": "grid_label",
            },
        }
        return cls(parent_facet_map=parent_facet_options[source_type])


_MEMBER_RE = re.compile(r"r(\d+)i(\d+)p(\d+)f(\d+)")


def _member_sort_key(member: str) -> tuple[int, tuple[int, ...] | str]:
    """
    Sort key that orders CMIP ensemble members numerically.

    Members matching ``r<r>i<i>p<p>f<f>`` sort first, ordered by their numeric
    (realization, initialization, physics, forcing) indices, so ``r1i1p1f1`` precedes
    both ``r2i1p1f1`` and ``r10i1p1f1``. Members that do not match sort afterwards by
    their raw string, keeping the ordering deterministic.
    """
    match = _MEMBER_RE.fullmatch(str(member))
    if match:
        return (0, tuple(int(value) for value in match.groups()))
    return (1, str(member))


@frozen
class SelectFirstMember:
    """
    Keep a single ensemble member per group.

    Within each group defined by ``group_by``, only the datasets belonging to a single
    ensemble member are retained: the member with the lowest CMIP indices (``r1i1p1f1``
    when present, see :func:`_member_sort_key`).

    Some diagnostic scripts expect exactly one member per model and error when given
    several (e.g. ``None or too many matching files``). The REF otherwise passes every
    ingested member of a model into a single execution, so this constraint reduces each
    model to one representative member.
    """

    member_facet: str = "member_id"
    """The facet identifying the ensemble member (``member_id`` for CMIP6, ``variant_label`` for CMIP7)."""

    group_by: tuple[str, ...] = field(converter=_to_tuple, default=("source_id",))
    """The facets defining each model within which a single member is kept."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only the first ensemble member within each group.
        """
        if group.empty or self.member_facet not in group.columns:
            return group

        keep = pd.Series(False, index=group.index)
        for _, subgroup in group.groupby(list(self.group_by)):
            members = subgroup[self.member_facet].dropna().unique()
            if len(members) == 0:
                # No member information to select on; keep the subgroup unchanged.
                keep.loc[subgroup.index] = True
                continue
            first = min(members, key=_member_sort_key)
            keep.loc[subgroup.index[subgroup[self.member_facet] == first]] = True
        return group[keep]


@frozen
class SelectPreferredFacet:
    """
    Keep only the most preferred of several interchangeable facet values.

    Some diagnostics accept one of several variables, e.g. sea surface temperature as ``tos``
    or as the top level of ``thetao``.
    When a model publishes more than one of them,
    only the datasets of the first value in ``preference`` that is present are kept.
    Datasets whose ``dimension`` is not listed in ``preference`` (cell measures, other variables)
    are never removed.
    """

    dimension: str
    """The facet the preference is about, e.g. ``variable_id`` or ``branded_variable``."""

    preference: tuple[str, ...] = field(converter=_to_tuple)
    """The interchangeable facet values, most preferred first."""

    group_by: tuple[str, ...] | None = field(converter=_to_tuple, default=None)
    """
    The facets defining each subgroup within which one value is chosen.

    By default the choice is made once for the whole group.
    """

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Drop the datasets of the less preferred values.
        """
        if group.empty or self.dimension not in group.columns:
            return group

        keep = pd.Series(True, index=group.index)
        subgroups = [group] if not self.group_by else (g for _, g in group.groupby(list(self.group_by)))
        for subgroup in subgroups:
            values = subgroup[self.dimension]
            chosen = next((value for value in self.preference if (values == value).any()), None)
            if chosen is None:
                continue
            dropped = values.isin(self.preference) & (values != chosen)
            if dropped.any():
                logger.debug(
                    f"Using {self.dimension}={chosen!r} and dropping {sorted(set(values[dropped]))} "
                    f"because of {self}"
                )
            keep.loc[subgroup.index[dropped]] = False
        return group[keep]


_RESOLUTION_KM_RE = re.compile(r"\s*([0-9.]+)\s*km\s*")


@runtime_checkable
class GridPreference(Protocol):
    """
    A rule for choosing one grid when a variable is published on several.

    CMIP7 grids are described by the
    [Essential Model Documentation](https://github.com/WCRP-CMIP/Essential-Model-Documentation),
    which has a [grid viewer](https://emd.wcrp-cmip.org/docs/grid_viewer/horizontal/).
    A native grid is likely the one that is not regular lat/lon.
    """

    def choose(self, grids: pd.DataFrame, data_catalog: pd.DataFrame) -> str:
        """
        Choose the grid to keep.

        Parameters
        ----------
        grids
            The candidate grids, one row per ``grid_label``.
            Each row holds the facets of the first dataset on that grid.
        data_catalog
            The data catalog of datasets

        Returns
        -------
        :
            The ``grid_label`` of the chosen grid
        """
        ...


@frozen
class PreferNativeGrid:
    """
    Prefer the native grid, then the finest resolution.

    The CMIP6 native grid ``gn`` comes first, then the finest ``nominal_resolution``.

    CMIP7 grid labels carry no meaning, so for CMIP7 this picks the finest ``nominal_resolution``.
    Resolutions that are missing or not given in km sort last,
    and the grid label breaks any remaining tie.
    """

    def choose(self, grids: pd.DataFrame, data_catalog: pd.DataFrame) -> str:
        """
        Choose the native or finest grid.
        """
        resolutions = (
            grids["nominal_resolution"]
            if "nominal_resolution" in grids.columns
            else pd.Series(None, index=grids.index)
        )

        def sort_key(row: int) -> tuple[bool, float, str]:
            label = str(grids["grid_label"].iloc[row])
            match = _RESOLUTION_KM_RE.fullmatch(str(resolutions.iloc[row]))
            resolution = float(match.group(1)) if match else float("inf")
            return (label != "gn", resolution, label)

        return str(grids["grid_label"].iloc[min(range(len(grids)), key=sort_key)])


@frozen
class SelectSingleGrid:
    """
    Keep a single grid per variable within each group.

    A model may publish one variable on several grids, such as its native grid and a regridded copy.
    A group that spans realms cannot be split by ``grid_label``,
    because CMIP7 labels each realm's grid separately, so this constraint drops the extra copies instead.

    The ``preference`` decides which grid is kept (:class:`PreferNativeGrid` by default).
    """

    group_by: tuple[str, ...] = field(converter=_to_tuple)
    """The facets defining each variable of a model, within which a single grid is kept."""

    preference: GridPreference = field(factory=PreferNativeGrid)
    """The rule that chooses which grid to keep."""

    def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
        """
        Keep only the preferred grid within each group.
        """
        if group.empty or "grid_label" not in group.columns:
            return group

        keep = pd.Series(False, index=group.index)
        for _, subgroup in group.groupby(list(self.group_by), dropna=False):
            grids = subgroup.dropna(subset=["grid_label"]).drop_duplicates("grid_label")
            if len(grids) <= 1:
                keep.loc[subgroup.index] = True
                continue
            preferred = self.preference.choose(grids, data_catalog)
            keep.loc[subgroup.index[subgroup["grid_label"] == preferred]] = True
        return group[keep]

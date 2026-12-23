"""Discover dataset groups for one diagnostic independently of execution and storage."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Literal

import pandas as pd
from attrs import frozen

from climate_ref_core.catalog import Catalog, CatalogSource, DatasetCollection
from climate_ref_core.catalog._model import finalise_selection
from climate_ref_core.constraints import (
    ConstraintFailure,
    ConstraintResult,
    ExplainingConstraint,
    GroupConstraint,
)
from climate_ref_core.diagnostics import DataRequirement, Diagnostic
from climate_ref_core.matching import as_frame, catalog_for_requirement
from climate_ref_core.source_types import Selector, SourceDatasetType
from climate_ref_core.summary import normalize_requirement_sets

type Source = pd.DataFrame | CatalogSource
type Inputs = Catalog | Mapping[SourceDatasetType, Source]


@frozen
class Match:
    """One complete combination of groups from a zero-based alternative."""

    alternative: int
    datasets: Catalog


@frozen
class Rejection:
    """One constraint failure. Surviving rows may still contribute to a match."""

    alternative: int
    source: SourceDatasetType
    selector: Selector
    constraint: str
    reason: ConstraintFailure
    remaining: int


@frozen
class NoGroups:
    """A requirement formed no groups before constraints ran."""

    alternative: int
    source: SourceDatasetType
    code: Literal["missing_source", "empty_catalog", "filtered_out", "missing_group_keys"]


type Outcome = Match | Rejection | NoGroups
type _GroupEvent = tuple[Selector, pd.DataFrame] | Rejection | NoGroups


def _validate_requirement_columns(
    requirement: DataRequirement, columns_requiring_finalisation: frozenset[str]
) -> None:
    """
    Validate that a DataRequirement does not filter or group on unfinalised columns.

    Parameters
    ----------
    requirement
        The data requirement to validate
    columns_requiring_finalisation
        Set of column names that are unavailable before finalisation

    Raises
    ------
    ValueError
        If any filter facet key or group_by column requires finalisation
    """
    if not columns_requiring_finalisation:
        return

    # Check filter facet keys
    if requirement.filters:
        for facet_filter in requirement.filters:
            conflicting = set(facet_filter.facets.keys()) & columns_requiring_finalisation
            if conflicting:
                raise ValueError(
                    f"DataRequirement for {requirement.source_type.value} filters on columns "
                    f"that require finalisation: {sorted(conflicting)}. "
                    f"These columns are unavailable before datasets are finalised."
                )

    # Check group_by columns
    if requirement.group_by:
        conflicting = set(requirement.group_by) & columns_requiring_finalisation
        if conflicting:
            raise ValueError(
                f"DataRequirement for {requirement.source_type.value} groups by columns "
                f"that require finalisation: {sorted(conflicting)}. "
                f"These columns are unavailable before datasets are finalised."
            )


def _evaluate(constraint: GroupConstraint, group: pd.DataFrame, frame: pd.DataFrame) -> ConstraintResult:
    """Use an explanation when offered, otherwise run the original operation exactly once."""
    # A subclass that overrides apply must not be bypassed.
    if isinstance(constraint, ExplainingConstraint) and type(constraint).apply is ExplainingConstraint.apply:
        result = constraint.apply_with_reasons(group, frame)
    else:
        result = ConstraintResult(constraint.apply(group, frame))
    if result.remaining.empty and not result.reasons:
        return ConstraintResult(result.remaining, (ConstraintFailure("constraint_not_satisfied"),))
    return result


def _groups(source: Source, requirement: DataRequirement, alternative: int) -> Iterator[_GroupEvent]:
    # Validate before constructing the lazy product. An empty earlier source
    # must not hide an invalid filter or grouping on a later requirement.
    if not isinstance(source, pd.DataFrame):
        _validate_requirement_columns(requirement, source.columns_requiring_finalisation)
    return _iter_groups(source, requirement, alternative)


def _iter_groups(source: Source, requirement: DataRequirement, alternative: int) -> Iterator[_GroupEvent]:
    kind = requirement.source_type
    adapter = None if isinstance(source, pd.DataFrame) else source
    frame = as_frame(source)
    if not len(frame):
        yield NoGroups(alternative, kind, "empty_catalog")
        return
    subset = requirement.apply_filters(frame)
    # Keep the scoped source available for parent and supplementary lookups.
    if adapter is not None and len(subset):
        frame, subset = finalise_selection(adapter, frame, subset)

    if not len(subset):
        yield NoGroups(alternative, kind, "filtered_out")
        return

    keys = requirement.group_by or ()
    groups = subset.groupby(list(keys), observed=True) if requirement.group_by is not None else [((), subset)]
    found = False
    for values, initial in groups:
        group = initial
        found = True
        selector = tuple(zip(keys, map(str, values), strict=True))
        for constraint in requirement.constraints or ():
            result = _evaluate(constraint, group, frame)
            group = result.remaining
            reasons = result.reasons
            # A related file may leave the catalog scope once its metadata is known.
            if adapter is not None and not group.empty:
                group = adapter.finalise(group)
                if group.empty:
                    reasons = (*reasons, ConstraintFailure("filtered_out"))
            for reason in reasons:
                yield Rejection(alternative, kind, selector, type(constraint).__name__, reason, len(group))
            if group.empty:
                break
        else:
            yield selector, group
    if not found:
        yield NoGroups(alternative, kind, "missing_group_keys")


def extract_covered_datasets(
    data_catalog: Source, requirement: DataRequirement
) -> dict[Selector, pd.DataFrame]:
    """Return the passing groups for a single requirement."""
    return dict(event for event in _groups(data_catalog, requirement, 0) if isinstance(event, tuple))


@frozen
class _RequirementGroups:
    """Pass through failures once and replay only groups needed for later combinations."""

    source: SourceDatasetType
    slug_column: str
    events: Iterator[_GroupEvent]
    cache: list[DatasetCollection] | None

    def __iter__(self) -> Iterator[DatasetCollection | Rejection | NoGroups]:
        if self.cache is not None:
            yield from self.cache
        for event in self.events:
            if isinstance(event, tuple):
                selector, rows = event
                group = DatasetCollection(rows, self.slug_column, selector)
                if self.cache is not None:
                    self.cache.append(group)
                yield group
            else:
                yield event


def _combine(
    groups: list[_RequirementGroups], alternative: int, selected: dict[SourceDatasetType, DatasetCollection]
) -> Iterator[Outcome]:
    """Stream the ordered product without retaining combinations or the first source."""
    current = groups[len(selected)]
    for event in current:
        if isinstance(event, DatasetCollection):
            selected[current.source] = event
            if len(selected) == len(groups):
                yield Match(alternative, Catalog(selected))
            else:
                yield from _combine(groups, alternative, selected)
            del selected[current.source]
        else:
            yield event


def _unread_events(groups: list[_RequirementGroups]) -> Iterator[Rejection | NoGroups]:
    """Evaluate requirements that the product never reached, so their failures are still reported."""
    for group in groups:
        for event in group:
            if not isinstance(event, DatasetCollection):
                yield event


type _Alternative = tuple[list[_RequirementGroups], NoGroups | None]


def _alternative(
    catalog: Inputs, requirements: Sequence[DataRequirement], alternative: int, evaluate_first: bool
) -> _Alternative:
    """Prepare the groups for each requirement, up to the first source that is missing."""
    if not isinstance(requirements, Sequence):
        raise TypeError(f"Expected a sequence of DataRequirement, got {type(requirements)}")
    if not requirements:
        raise ValueError("An alternative must contain at least one data requirement")
    sources = catalog.sources() if isinstance(catalog, Catalog) else catalog
    groups: list[_RequirementGroups] = []
    seen = set()
    for requirement in requirements:
        if not isinstance(requirement, DataRequirement):
            raise TypeError(f"Expected a DataRequirement, got {type(requirement)}")
        kind = requirement.source_type
        if kind in seen:
            raise ValueError(f"Duplicate source in requirement set: {kind}")
        seen.add(kind)
        source = catalog_for_requirement(sources, requirement)
        if source is None:
            return groups, NoGroups(alternative, kind, "missing_source")
        slug_column = "instance_id"
        # Rows from a fallback only share the standard column with the primary source.
        if isinstance(catalog, Catalog) and isinstance(source, pd.DataFrame) and source is sources.get(kind):
            slug_column = catalog[kind].slug_column
        events = _groups(source, requirement, alternative)
        if evaluate_first:
            events = iter(list(events))
        groups.append(_RequirementGroups(kind, slug_column, events, [] if groups else None))
    return groups, None


def discover(catalog: Inputs, diagnostic: Diagnostic, *, evaluate_first: bool = False) -> Iterator[Outcome]:
    """Yield matches and explanations in requirement order, without scheduling work.

    Each alternative forms its own product. Exhaust the iterator for a complete report.
    A missing source ends its alternative, so requirements after it are not evaluated.
    Stopping early leaves later groups and alternatives unevaluated.

    Set `evaluate_first` to evaluate every group before the first outcome is yielded.
    Any error is then raised up front, and the combinations are still built one at a time.
    """
    requirements = diagnostic.data_requirements
    if not requirements:
        raise ValueError(f"Diagnostic {diagnostic.slug!r} has no data requirements")
    if not isinstance(requirements[0], (DataRequirement, Sequence)):
        raise TypeError(f"Expected a DataRequirement, got {type(requirements[0])}")
    alternatives: Iterable[_Alternative] = (
        _alternative(catalog, items, number, evaluate_first)
        for number, items in enumerate(normalize_requirement_sets(requirements))
    )
    if evaluate_first:
        alternatives = list(alternatives)
    for number, (groups, missing) in enumerate(alternatives):
        if missing is None:
            yield from _combine(groups, number, {})
            yield from _unread_events(groups[1:])
        else:
            yield from _unread_events(groups)
            yield missing


def collect(catalog: Inputs, diagnostic: Diagnostic) -> list[Outcome]:
    """Collect the same events as discover for a small catalog."""
    return list(discover(catalog, diagnostic))

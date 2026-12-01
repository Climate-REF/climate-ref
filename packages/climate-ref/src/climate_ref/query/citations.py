"""
Query builder for the citations of executions.
"""

from collections.abc import Collection
from typing import Any

from sqlalchemy import Select, distinct, func, select, union

from climate_ref.models.citation import Citation, dataset_citation, execution_citation
from climate_ref.models.dataset import Dataset
from climate_ref.models.execution import execution_datasets


def select_citations(
    execution_ids: Collection[int] | Select[Any], *, datasets: Collection[str] | None = None
) -> Select[tuple[Citation, int]]:
    """
    Build a ``Select`` of every citation of the given executions, with how many of them each applies to.

    An execution cites the citations of the datasets it used
    and the citations in its own ``citations.bib``.
    Each citation is selected once, with the number of the executions that cite it.

    Parameters
    ----------
    execution_ids
        Ids of the executions, or a ``Select`` of them
    datasets
        Slugs of the datasets whose citations to keep, such as those an output was made from.
        The citations of the executions' other datasets are left out.
        The citations from the executions' ``citations.bib`` are always kept.
        None keeps the citations of every dataset the executions used.

    Returns
    -------
    :
        A ``Select`` of ``(Citation, execution_count)``, ordered by kind, title and key
    """
    data = (
        select(dataset_citation.c.citation_id, execution_datasets.c.execution_id)
        .join(execution_datasets, execution_datasets.c.dataset_id == dataset_citation.c.dataset_id)
        .where(execution_datasets.c.execution_id.in_(execution_ids))
    )
    if datasets is not None:
        data = data.join(Dataset, Dataset.id == execution_datasets.c.dataset_id).where(
            Dataset.slug.in_(datasets)
        )
    other = select(execution_citation.c.citation_id, execution_citation.c.execution_id).where(
        execution_citation.c.execution_id.in_(execution_ids)
    )
    links = union(data, other).subquery("citation_links")
    return (
        select(Citation, func.count(distinct(links.c.execution_id)).label("execution_count"))
        .join(links, links.c.citation_id == Citation.id)
        .group_by(Citation.id)
        .order_by(Citation.kind, Citation.title, Citation.key)
    )

"""
Storing citations and linking them to datasets and executions, in the caller's transaction.

A work found to have a DOI is stored under ``doi:<doi>``,
and the row of its original key stays as an alias pointing to it.
"""

from collections import Counter
from collections.abc import Iterable
from typing import Any

from loguru import logger
from sqlalchemy import Table, delete, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from climate_ref.citations.keys import dataset_citation_keys
from climate_ref.models.citation import Citation, dataset_citation, execution_citation
from climate_ref.models.dataset import Dataset
from climate_ref_core.citations import SOFTWARE, CitationEntry, doi_key

__all__ = [
    "get_or_create_citation",
    "ingest_execution_citations",
    "most_common_doi",
    "move_links",
    "safely_link_dataset_citations",
]

_LINK_TABLES: tuple[tuple[Table, str], ...] = (
    (dataset_citation, "dataset_id"),
    (execution_citation, "execution_id"),
)


def _find_citation(session: Session, key: str) -> Citation | None:
    """Return the citation stored under ``key``, or None."""
    return session.execute(select(Citation).where(Citation.key == key)).scalar_one_or_none()


def get_or_create_citation(session: Session, key: str, kind: str, **values: Any) -> Citation:
    """
    Return the citation stored under ``key``, creating an unresolved one if there is none.

    Parameters
    ----------
    session
        The session to use
    key
        The citation key
    kind
        The kind of a new citation
    values
        Other columns of a new citation, such as ``doi`` or ``bibtex``
    """
    citation = _find_citation(session, key)
    if citation is not None:
        return citation
    try:
        with session.begin_nested():
            citation = Citation(key=key, kind=kind, **values)
            session.add(citation)
    except IntegrityError:
        citation = _find_citation(session, key)
        if citation is None:
            raise
    return citation


def _canonical_citation(session: Session, citation: Citation) -> Citation:
    """Return the citation of a citation's DOI if there is one, else the citation itself."""
    if citation.doi and not citation.key.startswith("doi:"):
        target = _find_citation(session, doi_key(citation.doi))
        if target is not None:
            return target
    return citation


def _link(
    session: Session, table: Table, column: str, owner_id: int, citation_id: int, **values: Any
) -> bool:
    """Link a dataset or execution to a citation, or update the ``values`` of an existing link."""
    where = (table.c[column] == owner_id, table.c.citation_id == citation_id)
    exists = session.execute(select(table.c.citation_id).where(*where)).first()
    if exists is not None:
        changes = {name: value for name, value in values.items() if value is not None}
        if changes:
            session.execute(update(table).where(*where).values(changes))
        return False
    session.execute(insert(table).values({column: owner_id, "citation_id": citation_id, **values}))
    return True


def most_common_doi(dois: Iterable[str | None], what: str) -> str | None:
    """
    Return the DOI given most often, logging when several are given.

    Parameters
    ----------
    dois
        The DOIs, one per file or dataset, None where none is given
    what
        What gave them, for the log, such as ``the files of <slug>``

    Returns
    -------
    :
        The most common DOI (on a tie the first in sort order), or None if none is given

    Examples
    --------
    >>> most_common_doi(["10.1/b", None, "10.1/a", "10.1/b"], "the files")
    '10.1/b'
    >>> most_common_doi([None], "the files") is None
    True
    """
    counts = Counter(doi for doi in dois if doi)
    if not counts:
        return None
    chosen = min(counts, key=lambda doi: (-counts[doi], doi))
    if len(counts) > 1:
        given = ", ".join(f"{doi} ({count})" for doi, count in counts.most_common())
        logger.warning(f"{what} give different DOIs for their citation: {given}; using {chosen}")
    return chosen


def move_links(session: Session, source: Citation, target: Citation) -> None:
    """Move every dataset and execution link from ``source`` to ``target``, without making duplicates."""
    if source.id == target.id:
        return
    for table, column in _LINK_TABLES:
        already = select(table.c[column]).where(table.c.citation_id == target.id).scalar_subquery()
        session.execute(
            update(table)
            .where(table.c.citation_id == source.id, table.c[column].not_in(already))
            .values(citation_id=target.id)
        )
        session.execute(delete(table).where(table.c.citation_id == source.id))


def _link_dataset_citations(
    session: Session, dataset: Dataset, file_doi: str | None = None
) -> list[Citation]:
    """
    Link a dataset to its citations, creating those that are not stored yet.

    Parameters
    ----------
    session
        The session to use
    dataset
        The dataset, flushed so that it has an id
    file_doi
        The DOI the dataset's files give for their citation, if any

    Returns
    -------
    :
        The citations the dataset is linked to
    """
    metadata = {
        column: getattr(dataset, column, None)
        for column in ("activity_id", "institution_id", "source_id", "experiment_id", "project")
    }
    citations = []
    for key, kind in dataset_citation_keys(dataset.dataset_type, metadata):
        citation = _canonical_citation(session, get_or_create_citation(session, key, kind))
        session.flush()
        _link(session, dataset_citation, "dataset_id", dataset.id, citation.id, doi=file_doi)
        citations.append(citation)
    return citations


def safely_link_dataset_citations(session: Session, dataset: Dataset, file_doi: str | None = None) -> None:
    """Link a dataset to its citations, logging rather than raising on failure."""
    try:
        with session.begin_nested():
            _link_dataset_citations(session, dataset, file_doi)
    except Exception:
        logger.opt(exception=True).warning(f"Could not record the citations of {dataset.slug}")


def ingest_execution_citations(
    session: Session, execution_id: int, entries: Iterable[CitationEntry]
) -> list[Citation]:
    """
    Store the entries of an execution's citations and link them to the execution.

    Existing citations only get the values they do not have yet.

    Parameters
    ----------
    session
        The session to use
    execution_id
        The execution
    entries
        The entries

    Returns
    -------
    :
        The citations the execution is linked to
    """
    citations = []
    for entry in entries:
        software_doi = entry.software_doi
        values = {
            "doi": entry.doi,
            "bibtex": entry.bibtex,
            "title": entry.field("title"),
            "version": entry.field("version") if entry.kind == SOFTWARE else None,
            "url": f"https://doi.org/{software_doi}" if software_doi else None,
        }
        citation = get_or_create_citation(session, entry.index_key, entry.kind, **values)
        for column, value in values.items():
            if value is not None and getattr(citation, column) is None:
                setattr(citation, column, value)
        citation = _canonical_citation(session, citation)
        session.flush()
        _link(session, execution_citation, "execution_id", execution_id, citation.id)
        citations.append(citation)
    return citations

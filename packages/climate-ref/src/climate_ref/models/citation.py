"""Citations of the data, software and methods behind REF results, linked to datasets and executions."""

import datetime
from typing import Any

from sqlalchemy import Column, ForeignKey, String, Table
from sqlalchemy.orm import Mapped, mapped_column

from climate_ref.models.base import Base
from climate_ref.models.mixins import CreatedUpdatedMixin


class Citation(CreatedUpdatedMixin, Base):
    """A work to credit, such as a CMIP6 dataset, a paper or a software release."""

    __tablename__ = "citation"

    id: Mapped[int] = mapped_column(primary_key=True)

    key: Mapped[str] = mapped_column(unique=True)
    """``doi:<lowercase doi>`` if a DOI is known, otherwise a local key such as ``obs:HadISST-1-1``."""

    kind: Mapped[str] = mapped_column(String(32), index=True)
    """``model-data``, ``reference-data``, ``software`` or ``method``."""

    doi: Mapped[str | None] = mapped_column(nullable=True, index=True)
    """The lowercase DOI of exactly this work, or None if it has none or it is not known yet."""

    url: Mapped[str | None] = mapped_column(nullable=True)
    """Landing page of the work, or for software the declared DOI as ``https://doi.org/<doi>``."""

    title: Mapped[str | None] = mapped_column(nullable=True)
    """Title of the work."""

    version: Mapped[str | None] = mapped_column(nullable=True)
    """Version of the work, such as of software or a CMIP7 citation record."""

    csl: Mapped[dict[str, Any] | None] = mapped_column(nullable=True)
    """The work as CSL-JSON."""

    bibtex: Mapped[str | None] = mapped_column(nullable=True)
    """The work as BibTeX."""

    resolved_at: Mapped[datetime.datetime | None] = mapped_column(nullable=True)
    """When the key was last looked up, or None if it was not looked up yet."""

    def __repr__(self) -> str:
        return f"<Citation key={self.key!r} kind={self.kind!r} doi={self.doi!r}>"


dataset_citation = Table(
    "dataset_citation",
    Base.metadata,
    Column("dataset_id", ForeignKey("dataset.id", ondelete="CASCADE"), primary_key=True),
    Column("citation_id", ForeignKey("citation.id", ondelete="CASCADE"), primary_key=True, index=True),
    Column("doi", String, nullable=True),
)
"""Links between datasets and their citations, with the lowercase DOI the dataset's files give, if any."""

execution_citation = Table(
    "execution_citation",
    Base.metadata,
    Column("execution_id", ForeignKey("execution.id", ondelete="CASCADE"), primary_key=True),
    Column("citation_id", ForeignKey("citation.id", ondelete="CASCADE"), primary_key=True, index=True),
)
"""Links between executions and their citations."""

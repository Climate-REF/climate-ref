"""
Citations: whom to credit for the data, software and methods behind REF results.

A citation is stored once, however many datasets and executions cite it,
and is linked to them through :data:`dataset_citation` and :data:`execution_citation`.
Input datasets cite the model output or reference data they hold.
Executions cite the software that produced their outputs and the methods it implements,
from the execution's ``citations.bib`` (see [climate_ref_core.citations]).

Citations are recorded without network access, under a key computed from what is known locally.
``ref citations resolve`` looks the keys up later and fills in the details
(see [climate_ref.citations.resolve]).
"""

import datetime
from typing import Any

from sqlalchemy import Column, ForeignKey, String, Table
from sqlalchemy.orm import Mapped, mapped_column

from climate_ref.models.base import Base
from climate_ref.models.mixins import CreatedUpdatedMixin


class Citation(CreatedUpdatedMixin, Base):
    """
    One work to credit, such as a CMIP6 dataset, a paper or a software release.
    """

    __tablename__ = "citation"

    id: Mapped[int] = mapped_column(primary_key=True)

    key: Mapped[str] = mapped_column(unique=True)
    """
    ``doi:<lowercase doi>`` when a DOI is known, so every source of the same work lands on one row.

    Otherwise a key computed from what is known locally,
    such as ``cmip6:CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2``,
    ``cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl``, ``obs:HadISST-1-1``
    or ``software:climate-ref==0.20.5``.
    A row with such a key whose DOI has been found keeps its key,
    so that it can be found again, but stands for the row of that DOI,
    which holds the links (see [climate_ref.citations.store]).
    """

    kind: Mapped[str] = mapped_column(String(32), index=True)
    """``model-data``, ``reference-data``, ``software`` or ``method``."""

    doi: Mapped[str | None] = mapped_column(nullable=True, index=True)
    """The DOI of exactly this work, in lowercase, or None if it has none or it is not known yet."""

    url: Mapped[str | None] = mapped_column(nullable=True)
    """
    Landing page of the work.

    For software ``software:<name>==<version>`` without a release DOI, ``https://doi.org/<doi>``
    of the software's DOI that its provider declared in the execution's ``citations.bib``,
    stored at ingest and kept by ``ref citations resolve``, which looks up the release that ran from it.
    """

    title: Mapped[str | None] = mapped_column(nullable=True)
    """Title of the work."""

    version: Mapped[str | None] = mapped_column(nullable=True)
    """
    Version of the work.

    Set for software, so that a chart that mixes versions lists each one,
    and for CMIP7 citation records, which are versioned.
    """

    csl: Mapped[dict[str, Any] | None] = mapped_column(nullable=True)
    """The work as CSL-JSON, for formatting it in any citation style."""

    bibtex: Mapped[str | None] = mapped_column(nullable=True)
    """The work as BibTeX."""

    resolved_at: Mapped[datetime.datetime | None] = mapped_column(nullable=True)
    """
    When the key was last looked up.

    NULL means the key is known but has not been looked up yet,
    which a reader shows as "citation pending".
    """

    def __repr__(self) -> str:
        return f"<Citation key={self.key!r} kind={self.kind!r} doi={self.doi!r}>"


dataset_citation = Table(
    "dataset_citation",
    Base.metadata,
    Column("dataset_id", ForeignKey("dataset.id", ondelete="CASCADE"), primary_key=True),
    Column("citation_id", ForeignKey("citation.id", ondelete="CASCADE"), primary_key=True, index=True),
    Column("doi", String, nullable=True),
)
"""
Which citations each dataset has, computed from its metadata when it is ingested.

``doi`` is the DOI the dataset's files give for the citation, in lowercase, or NULL.
Reference data is often cited in its files, by a ``doi`` or ``references`` attribute,
and ``ref citations resolve`` cites that DOI for a key with no packaged citation
(see [climate_ref.citations.resolve]).
It is kept with the link rather than on the citation,
so that datasets of one key that disagree can be counted.
"""

execution_citation = Table(
    "execution_citation",
    Base.metadata,
    Column("execution_id", ForeignKey("execution.id", ondelete="CASCADE"), primary_key=True),
    Column("citation_id", ForeignKey("citation.id", ondelete="CASCADE"), primary_key=True, index=True),
)
"""Which citations each execution has, from the ``citations.bib`` it wrote."""

"""
Read whom to credit for REF results through ``Reader(db).citations``.

An execution cites the datasets it used, such as CMIP6 and CMIP7 model output and observations,
and what its ``citations.bib`` names:
the software that produced its outputs, at the versions that ran, and the papers behind its methods.
A chart that combines values from many executions cites what all of them cite,
each work once, with how many of the executions cite it.

Citations are recorded without network access and looked up later with ``ref citations resolve``.
One that has not been looked up yet is ``pending``.

Examples
--------
Cite everything behind the values of a chart:

```python
from climate_ref.results import MetricValueFilter, Reader

filters = MetricValueFilter(
    provider_slug="esmvaltool", diagnostic_slug="transient-climate-response-emissions"
)

with Database.from_config(config, read_only=True) as db:
    citations = Reader(db).citations.for_values(filters)
print(citations.to_bibtex())
if citations.mixed_versions:
    print("The values come from several versions of", ", ".join(citations.mixed_versions))
```
"""

import datetime
from collections.abc import Collection, Iterator, Mapping
from typing import Any, Literal

import attrs
import pandas as pd
from sqlalchemy import Select
from sqlalchemy.orm import Session

from climate_ref.citations.formats import csl_to_bibtex, with_entry_key
from climate_ref.database import Database
from climate_ref.models.citation import Citation
from climate_ref.models.execution import ExecutionOutput
from climate_ref.query import MetricValueFilter
from climate_ref.query.citations import select_citations
from climate_ref.results.outliers import OutlierPolicy
from climate_ref.results.provenance import ProvenanceReader
from climate_ref.results.values import select_value_execution_ids
from climate_ref_core.citations import KIND_FIELD, SOFTWARE, set_bibtex_field
from climate_ref_core.provenance import software_name

__all__ = [
    "CitationCollection",
    "CitationItem",
    "CitationsReader",
]


@attrs.frozen(kw_only=True)
class CitationItem:
    """
    One work to credit, such as a dataset, a paper or a software release.

    Examples
    --------
    >>> item = CitationItem(
    ...     id=1,
    ...     key="software:climate-ref==0.20.5",
    ...     kind="software",
    ...     doi=None,
    ...     url=None,
    ...     title=None,
    ...     version="0.20.5",
    ...     csl=None,
    ...     bibtex=None,
    ...     resolved_at=None,
    ...     execution_count=2,
    ... )
    >>> item.pending, item.software_name
    (True, 'climate-ref')
    """

    id: int
    """Id of the citation in the REF database."""

    key: str
    """
    Key the citation is stored under, such as ``doi:10.22033/esgf/cmip6.7627``,
    ``cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl`` or ``software:climate-ref==0.20.5``.
    """

    kind: str
    """``model-data``, ``reference-data``, ``software`` or ``method``."""

    doi: str | None
    """The DOI, in lowercase, if the work has one."""

    url: str | None
    """Landing page of the work."""

    title: str | None
    """Title of the work."""

    version: str | None
    """Version of the work, set for software and CMIP7 citation records."""

    csl: Mapping[str, Any] | None
    """The work as CSL-JSON, once it has been looked up."""

    bibtex: str | None
    """The work as BibTeX."""

    resolved_at: datetime.datetime | None
    """When the citation was looked up, or None if it has not been yet."""

    execution_count: int
    """How many of the executions read cite this work."""

    @property
    def pending(self) -> bool:
        """Whether the citation has not been looked up yet, to show as "citation pending"."""
        return self.resolved_at is None

    @property
    def software_name(self) -> str | None:
        """Name of the software, for a software citation, without its version."""
        if self.kind != SOFTWARE:
            return None
        if self.key.startswith("software:"):
            return software_name(self.key.removeprefix("software:"))
        return self.title or self.key

    def to_bibtex(self) -> str:
        """
        Return the citation as one BibTeX entry, keyed by :attr:`key`.

        A citation without BibTeX of its own is written from its CSL-JSON or its columns.
        A software citation always carries its version.
        """
        entry = self._own_bibtex()
        if entry is None:
            entry_type = "software" if self.kind == SOFTWARE else "misc"
            entry = csl_to_bibtex(self.key, self.to_csl(), entry_type)
        if self.kind == SOFTWARE and self.version:
            entry = set_bibtex_field(entry, "version", self.version)
        return set_bibtex_field(entry, KIND_FIELD, self.kind)

    def _own_bibtex(self) -> str | None:
        """Return the stored BibTeX keyed by :attr:`key`, or None if there is none that can be read."""
        if not self.bibtex:
            return None
        try:
            return with_entry_key(self.bibtex, self.key)
        except ValueError:
            return None

    def to_csl(self) -> dict[str, Any]:
        """
        Return the citation as a CSL-JSON item, with :attr:`key` as its ``id``.

        A citation that has not been looked up is described by its title, DOI and URL only.
        """
        default_type = "dataset" if self.kind.endswith("-data") else "article"
        item: dict[str, Any] = dict(self.csl) if self.csl else {"type": default_type}
        if self.kind == SOFTWARE:
            item["type"] = "software"
        item["id"] = self.key
        for field, value in (("title", self.title or self.key), ("DOI", self.doi), ("URL", self.url)):
            if value and not item.get(field):
                item[field] = value
        if self.version and (self.kind == SOFTWARE or "version" not in item):
            item["version"] = self.version
        return item


@attrs.frozen(kw_only=True)
class CitationCollection:
    """
    The citations of a set of executions, each work once.

    Loop over it, or export it with :meth:`to_bibtex` or :meth:`to_csl_json`.
    """

    items: tuple[CitationItem, ...]
    """The citations, ordered by kind, title and key."""

    execution_ids: tuple[int, ...]
    """The executions whose citations these are."""

    def __iter__(self) -> Iterator[CitationItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def of_kind(self, kind: str) -> tuple[CitationItem, ...]:
        """Return the citations of one kind, such as ``model-data``."""
        return tuple(item for item in self.items if item.kind == kind)

    @property
    def pending(self) -> tuple[CitationItem, ...]:
        """The citations that have not been looked up yet."""
        return tuple(item for item in self.items if item.pending)

    @property
    def mixed_versions(self) -> Mapping[str, tuple[str, ...]]:
        """
        The software that appears in several versions, mapped to those versions.

        A chart whose values come from executions that ran different versions of the same software
        lists each version, so the reader can tell.
        """
        versions: dict[str, set[str]] = {}
        for item in self.items:
            name = item.software_name
            if name is not None and item.version:
                versions.setdefault(name, set()).add(item.version)
        return {name: tuple(sorted(found)) for name, found in sorted(versions.items()) if len(found) > 1}

    def to_bibtex(self) -> str:
        """Return every citation as BibTeX, one entry each (see :meth:`CitationItem.to_bibtex`)."""
        return "".join(f"{item.to_bibtex()}\n\n" for item in self.items)

    def to_csl_json(self) -> list[dict[str, Any]]:
        """Return every citation as a CSL-JSON item (see :meth:`CitationItem.to_csl`)."""
        return [item.to_csl() for item in self.items]

    def to_pandas(self) -> pd.DataFrame:
        """Return one row per citation, without its CSL-JSON and BibTeX."""
        columns = ["id", "key", "kind", "doi", "url", "title", "version", "resolved_at", "execution_count"]
        rows = [{column: getattr(item, column) for column in columns} for item in self.items]
        return pd.DataFrame(rows, columns=columns)


class CitationsReader:
    """
    Gets whom to credit for executions and for charts that combine the values of many executions.

    Use it as ``Reader(db).citations``.
    Pass ``session`` only if you manage the database session yourself.
    [for_output][climate_ref.results.citations.CitationsReader.for_output] reads the output's provenance,
    so it needs ``provenance``, which ``Reader`` passes when it has a results root.
    """

    def __init__(
        self,
        database: Database,
        *,
        session: Session | None = None,
        provenance: ProvenanceReader | None = None,
    ) -> None:
        self._db = database
        self._session = session
        self._provenance = provenance

    @property
    def session(self) -> Session:
        """The database session the reads use."""
        return self._session if self._session is not None else self._db.session

    def _collection(
        self, execution_ids: Select[Any] | tuple[int, ...], datasets: Collection[str] | None = None
    ) -> CitationCollection:
        if isinstance(execution_ids, Select):
            ids = tuple(self.session.execute(execution_ids).scalars().all())
        else:
            ids = execution_ids
        rows = self.session.execute(select_citations(execution_ids, datasets=datasets)).all() if ids else []
        items = tuple(_to_item(citation, count) for citation, count in rows)
        return CitationCollection(items=items, execution_ids=tuple(sorted(ids)))

    def for_execution(self, execution_id: int) -> CitationCollection:
        """
        Get the citations of one execution.

        Parameters
        ----------
        execution_id
            The execution

        Returns
        -------
        CitationCollection
            The citations of the datasets the execution used and of its ``citations.bib``
        """
        return self._collection((execution_id,))

    def for_output(self, output_id: int) -> CitationCollection | None:
        """
        Get the citations of one output of an execution, such as a figure.

        An execution may make each output from only some of its input datasets.
        The output cites the data of the datasets in its provenance
        (see [datasets_of_output][climate_ref.results.provenance.ProvenanceReader.datasets_of_output]),
        and everything else the execution cites, such as its software and methods.
        An output whose provenance was not recorded, or whose provenance links it to no dataset,
        cites everything its execution cites.
        The second happens for executions whose run logged no steps, such as one of the example provider
        built before the REF logged an ``execute`` step for it:
        their outputs were made from the execution's data, but the document does not say from which.

        Parameters
        ----------
        output_id
            Id of the output

        Returns
        -------
        CitationCollection | None
            The citations, or None if there is no output with that id

        Raises
        ------
        ValueError
            If this reader was built without a results root, to read provenance from
        """
        if self._provenance is None:
            raise ValueError(
                "citations.for_output reads provenance and requires a results root; construct "
                "Reader(database, results=config.paths.results)."
            )
        output = self.session.get(ExecutionOutput, output_id)
        if output is None:
            return None
        # An empty lineage is unknown rather than "no data", so the output cites every dataset
        datasets = self._provenance.datasets_of_output(output_id) or None
        return self._collection((output.execution_id,), datasets)

    def for_values(
        self,
        filters: MetricValueFilter | None = None,
        *,
        outliers: OutlierPolicy | None = None,
        include_unverified: bool = False,
        value_type: Literal["scalar", "series"] = "scalar",
    ) -> CitationCollection:
        """
        Get the citations of the executions behind a set of values, such as those in a chart.

        The values are chosen exactly as [ValuesReader][climate_ref.results.values.ValuesReader] chooses them,
        with the same filter and outlier policy, so the citations match what is plotted.

        Parameters
        ----------
        filters
            Which values, as for ``reader.values``.
        outliers
            Flags unusual scalar values, as for ``reader.values.scalar_values``.
        include_unverified
            Keep the executions whose only values are flagged as outliers.
            By default, values flagged as outliers are left out, as ``reader.values`` leaves them out.
        value_type
            Whether the chart shows scalar values or series.

        Returns
        -------
        CitationCollection
            The citations, each with how many of the executions cite it

        Raises
        ------
        ValueError
            If ``outliers`` is enabled for series, which have no outlier detection
        """
        execution_ids = select_value_execution_ids(
            filters, outliers=outliers, include_unverified=include_unverified, value_type=value_type
        )
        return self._collection(execution_ids)


def _to_item(citation: Citation, execution_count: int) -> CitationItem:
    return CitationItem(
        id=citation.id,
        key=citation.key,
        kind=citation.kind,
        doi=citation.doi,
        url=citation.url,
        title=citation.title,
        version=citation.version,
        csl=citation.csl,
        bibtex=citation.bibtex,
        resolved_at=citation.resolved_at,
        execution_count=int(execution_count),
    )

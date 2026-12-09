"""
Read how REF results were made through ``Reader(db, results=...).provenance``.

Each execution writes a W3C PROV document into its output folder
(see [climate_ref_core.provenance]), and its output bundle names it.
[ProvenanceReader][climate_ref.results.provenance.ProvenanceReader] loads that document
for an execution, cuts the part that explains one of its outputs,
and describes how the values of a chart were read.

Executions from before provenance was recorded have no document.
For them, the reads return ``None``, which means "not recorded" rather than an error.

Documents are served with the DOIs the database knows for their input datasets and software,
and the handles of their CMIP6 and CMIP7 datasets,
as ``dcterms:identifier`` (see :data:`_DCTERMS_IDENTIFIER`); the files on disk are not changed.

Write a document out with [to_prov_json][climate_ref.results.provenance.to_prov_json]
or [to_prov_xml][climate_ref.results.provenance.to_prov_xml].
PROV-XML needs [lxml](https://lxml.de), which climate-ref does not depend on;
install it with ``pip install "prov[xml]"``.
It comes with the ESMValTool provider.

Examples
--------
How was a figure made, and from which datasets?

```python
with Database.from_config(config, read_only=True) as db:
    reader = Reader(db, results=config.paths.results)
    document = reader.provenance.for_output(output_id)
    if document is None:
        print("Provenance not recorded")
    else:
        print(to_prov_json(document))
        print(reader.provenance.datasets_of_output(output_id))
```

Describe the values behind a chart, with the same filter as the chart:

```python
filters = MetricValueFilter(diagnostic_slug="transient-climate-response-emissions")
document = reader.provenance.for_values(filters)
```
"""

import datetime
import hashlib
import json
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

import attrs
from loguru import logger
from prov.constants import PROV_LABEL, PROV_TYPE
from prov.identifier import Namespace, QualifiedName
from prov.model import Literal as ProvLiteral
from prov.model import ProvAgent, ProvDocument, ProvElement, ProvEntity
from prov.serializers import DoNotExist
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from climate_ref.database import Database
from climate_ref.models.citation import Citation, dataset_citation
from climate_ref.models.dataset import Dataset
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.execution import Execution, ExecutionGroup, ExecutionOutput
from climate_ref.query import MetricValueFilter
from climate_ref.results.artifacts import ArtifactsReader
from climate_ref.results.outliers import OutlierPolicy
from climate_ref.results.values import select_value_execution_ids
from climate_ref_core.citations import software_key
from climate_ref_core.diagnostics import METRIC_BUNDLE_FILENAME, OUTPUT_BUNDLE_FILENAME, SERIES_FILENAME
from climate_ref_core.provenance import (
    DATASET_TYPE,
    DCTERMS,
    EXECUTION_PREFIX,
    HANDLE,
    ID_URI,
    REF,
    SCHEMA,
    SOFTWARE,
    encode_local_name,
    execution_namespaces,
    json_value,
    lineage,
    ref_agent,
    ref_label,
    run_of_namespace,
    software_attributes,
    software_identifier,
)
from climate_ref_core.pycmec.output import OutputCV

__all__ = [
    "ProvenanceReader",
    "to_prov_json",
    "to_prov_xml",
]

_QUERY_VALUES = "query-values"
"""
Name of the activity that reads the values of a chart, in :meth:`ProvenanceReader.for_values`,
which is ``ref-query:activity/query-values``, labelled ``ref/query-values``.
"""

_QUERY_URI = f"{ID_URI}query/"
"""
Base of the namespace of a chart read, which continues with ``<digest>/``
(see :func:`_query_namespace`).
"""

_QUERY_PREFIX = "ref-query"
"""Prefix of the namespace of a chart read."""

_DCTERMS_IDENTIFIER = DCTERMS["identifier"]
"""
Attribute holding a persistent identifier of an input dataset or a software agent,
added when a document is served.

The value is a string in the identifier's resolvable form:
``https://doi.org/<doi>`` for a DOI, which fills the ``var:doi`` of a provenance template
that has ``dcterms:identifier='var:doi'``,
and ``https://hdl.handle.net/<prefix>/<suffix>`` for the handle of a CMIP6 or CMIP7 dataset.
A dataset can have several: one for each resolved citation (``ref citations resolve``) with a DOI,
and its handle once ``ref citations resolve`` has found it.
The record's own identifier is not changed.
"""

_DOI_RESOLVER = "https://doi.org/"
"""Prefix of the DOIs in :data:`_DCTERMS_IDENTIFIER`."""

_HANDLE_RESOLVER = HANDLE.uri
"""Prefix of the handles in :data:`_DCTERMS_IDENTIFIER`, ``https://hdl.handle.net/``."""


def _query_namespace(digest: str) -> Namespace:
    """
    Return the namespace of one chart read, ``ref-query`` = ``https://climate-ref.org/id/query/<digest>/``.

    The digest is computed from the executions behind the values and the query
    (see :meth:`ProvenanceReader.for_values`), so the same chart over the same results
    always gets the same identifiers.

    Parameters
    ----------
    digest
        The digest of the executions and the query
    """
    return Namespace(_QUERY_PREFIX, f"{_QUERY_URI}{digest}/")


def _execution_namespace(document: ProvDocument) -> Namespace | None:
    """
    Return the ``ref-execution`` namespace a document declares.

    It is ``https://climate-ref.org/id/execution/<run uuid>/``.

    Parameters
    ----------
    document
        An execution's document

    Returns
    -------
    :
        The namespace, or None for a document that declares none, which is not an execution's
    """
    return next(
        (
            ns
            for ns in document.namespaces
            if ns.prefix == EXECUTION_PREFIX and run_of_namespace(ns.uri) is not None
        ),
        None,
    )


def _execution_run(document: ProvDocument) -> str | None:
    """
    Return the UUID of the run a document describes, which scopes the identifiers of the execution.

    It is read from the ``ref-execution`` namespace the document declares (see :func:`_execution_namespace`).

    Parameters
    ----------
    document
        An execution's document

    Returns
    -------
    :
        The run UUID, or None for a document that declares no ``ref-execution`` namespace
    """
    namespace = _execution_namespace(document)
    return run_of_namespace(namespace.uri) if namespace is not None else None


def _execution_file(run: str, filename: str) -> QualifiedName:
    """
    Return the identifier of a file of an execution, ``ref-entity:<filename>`` in the run's namespace.

    Parameters
    ----------
    run
        The run UUID (see :func:`_execution_run`)
    filename
        The file, relative to the execution's output folder
    """
    return execution_namespaces(run).entity[encode_local_name(filename)]


def to_prov_json(document: ProvDocument, *, indent: int | None = 2) -> str:
    """
    Return a document as PROV-JSON.

    Parameters
    ----------
    document
        The document
    indent
        Indentation, or None for one line
    """
    return str(document.serialize(format="json", indent=indent))


def to_prov_xml(document: ProvDocument) -> str:
    """
    Return a document as PROV-XML.

    Raises
    ------
    ImportError
        If [lxml](https://lxml.de) is not installed.
        climate-ref does not depend on it; install it with ``pip install "prov[xml]"``.
    """
    try:
        return str(document.serialize(format="xml"))
    except DoNotExist as exc:
        raise ImportError(
            "PROV-XML needs lxml, which climate-ref does not install. "
            'Install it with: pip install "prov[xml]"'
        ) from exc


def _json_default(value: Any) -> Any:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return str(value)


def _non_default_fields(instance: Any) -> dict[str, Any]:
    """Return the fields of an attrs instance that differ from their defaults, so new fields keep ids."""
    fields = {}
    for field in attrs.fields(type(instance)):
        value = getattr(instance, field.name)
        default = field.default
        if isinstance(default, attrs.Factory):  # type: ignore[arg-type]
            default = default.factory()
        if value != default:
            fields[field.name] = value
    return fields


def _dumps(value: Any) -> str:
    """Return a value as compact JSON, for the digest of a chart read."""
    return json.dumps(value, sort_keys=True, default=_json_default, separators=(",", ":"))


def _json(value: Any) -> ProvLiteral:
    """Return a value as a JSON attribute value, as every JSON attribute of the REF is written."""
    return json_value(value, default=_json_default)


class ProvenanceReader:
    """
    Gets the PROV documents of executions, of their outputs and of the values in a chart.

    Use it as ``Reader(db, results=config.paths.results).provenance``.
    Documents are read from the results folder through
    [ArtifactsReader][climate_ref.results.artifacts.ArtifactsReader],
    so a path that would leave the results root raises ``ValueError``.
    Pass ``session`` only if you manage the database session yourself.
    """

    def __init__(self, database: Database, results: Path, *, session: Session | None = None) -> None:
        self._db = database
        self._artifacts = ArtifactsReader(results)
        self._session = session

    @property
    def session(self) -> Session:
        """The database session the reads use."""
        return self._session if self._session is not None else self._db.session

    def _document(self, execution: Execution) -> ProvDocument | None:
        """Load an execution's document, or return None if it has none."""
        # Its provenance block names the PROV document under ``prov_document``
        bundle = self._artifacts.bundle(execution.output_fragment, OUTPUT_BUNDLE_FILENAME)
        if bundle is None or not bundle.is_file():
            return None
        try:
            block = json.loads(bundle.read_text(encoding="utf-8")).get("provenance") or {}
        except (OSError, ValueError, AttributeError):
            logger.opt(exception=True).warning(
                f"Could not read the output bundle of execution {execution.id}"
            )
            return None
        filename = block.get(OutputCV.PROV_DOCUMENT.value) if isinstance(block, dict) else None
        if not isinstance(filename, str):
            return None
        path = self._artifacts.output_file(execution.output_fragment, filename)
        if not path.is_file():
            return None
        try:
            return ProvDocument.deserialize(source=path, format="json")
        except Exception:
            logger.opt(exception=True).warning(
                f"Could not read the provenance document of execution {execution.id}"
            )
            return None

    def _with_identifiers(self, document: ProvDocument) -> ProvDocument:
        """
        Add the DOIs and handles of a document's input datasets and software agents as ``dcterms:identifier``.

        A dataset (``ref:Dataset``) is matched to the database by its ``ref:slug``
        and gets the DOIs of its citations that have one, and its handle if it has one
        (CMIP6 and CMIP7 datasets, once ``ref citations resolve`` has found it).
        A software agent ``software:<name>==<version>`` gets the DOI of the citation
        ``software:<name>==<version>`` once ``ref citations resolve`` has found one.
        Each is added in its resolvable form (see :data:`_DCTERMS_IDENTIFIER`).
        Records without a known DOI or handle are left as they are.
        """
        datasets: dict[str, list[ProvElement]] = {}
        software: dict[str, list[ProvElement]] = {}
        for record in document.get_records(ProvElement):
            identifier = record.identifier
            if isinstance(record, ProvEntity) and DATASET_TYPE in record.get_attribute(PROV_TYPE):
                for slug in record.get_attribute(REF["slug"]):
                    datasets.setdefault(str(slug), []).append(record)
            elif isinstance(record, ProvAgent) and identifier.namespace.uri == SOFTWARE.uri:
                software.setdefault(software_key(unquote(identifier.localpart)), []).append(record)

        found: list[tuple[list[ProvElement], str]] = []
        if datasets:
            rows = self.session.execute(
                select(Dataset.slug, Citation.doi)
                .join(dataset_citation, dataset_citation.c.dataset_id == Dataset.id)
                .join(Citation, Citation.id == dataset_citation.c.citation_id)
                .where(Dataset.slug.in_(datasets), Citation.doi.is_not(None))
            ).all()
            found += [(datasets[slug], f"{_DOI_RESOLVER}{doi}") for slug, doi in rows]
            # An empty handle means looked up and none found
            rows = self.session.execute(
                select(Dataset.slug, Dataset.handle).where(
                    Dataset.slug.in_(datasets), Dataset.handle.is_not(None), Dataset.handle != ""
                )
            ).all()
            found += [(datasets[slug], f"{_HANDLE_RESOLVER}{handle}") for slug, handle in rows]
        if software:
            rows = self.session.execute(
                select(Citation.key, Citation.doi).where(
                    Citation.key.in_(software), Citation.doi.is_not(None)
                )
            ).all()
            found += [(software[key], f"{_DOI_RESOLVER}{doi}") for key, doi in rows]
        if not found:
            return document

        # A dataset with several slugs, or a DOI found twice, gets each identifier once
        identifiers: dict[QualifiedName, tuple[ProvElement, set[str]]] = {}
        for records, value in found:
            for record in records:
                identifiers.setdefault(record.identifier, (record, set()))[1].add(value)
        document.add_namespace(DCTERMS)
        for record, values in identifiers.values():
            record.add_attributes([(_DCTERMS_IDENTIFIER, value) for value in sorted(values)])
        return document

    def for_execution(self, execution_id: int) -> ProvDocument | None:
        """
        Get the PROV document of one execution.

        Retracted executions are read too, as ``reader.executions.execution`` reads them.
        The document is served with the DOIs of its datasets and software (see :data:`_DCTERMS_IDENTIFIER`).

        Parameters
        ----------
        execution_id
            The execution

        Returns
        -------
        ProvDocument | None
            The document its output bundle names,
            or None if there is no such execution, or its provenance was not recorded

        Raises
        ------
        ValueError
            If the output bundle or the document would be outside the results root
        """
        execution = self.session.get(Execution, execution_id)
        document = self._document(execution) if execution is not None else None
        return self._with_identifiers(document) if document is not None else None

    def _output(self, output_id: int) -> tuple[ProvDocument, QualifiedName] | None:
        """Return the document of an output's execution and the output's identifier in it."""
        output = self.session.get(ExecutionOutput, output_id)
        if output is None or not output.filename:
            return None
        document = self._document(output.execution)
        run = _execution_run(document) if document is not None else None
        if document is None or run is None:
            return None
        identifier = _execution_file(run, output.filename)
        if not document.get_record(identifier):
            return None
        return document, identifier

    def for_output(self, output_id: int) -> ProvDocument | None:
        """
        Get the part of an execution's document that explains how one of its outputs was made.

        This is the output's [lineage][climate_ref_core.provenance.lineage]:
        the inputs it was derived from, the steps that made it and the software that ran them.
        Inputs that only other outputs of the execution were made from are left out.
        Like :meth:`for_execution`, it is served with the DOIs of its datasets and software.

        Parameters
        ----------
        output_id
            Id of the output, such as a figure

        Returns
        -------
        ProvDocument | None
            The output's lineage, or None if there is no such output,
            its execution's provenance was not recorded or names no run,
            or the document does not name the output

        Raises
        ------
        ValueError
            If the output bundle or the document would be outside the results root
        """
        found = self._output(output_id)
        return self._with_identifiers(lineage(*found)) if found is not None else None

    def datasets_of_output(self, output_id: int) -> tuple[str, ...] | None:
        """
        Get the input datasets an output was made from.

        These are the datasets (``ref:Dataset``) in the output's lineage (see :meth:`for_output`),
        found through the input files in it, as a dataset is a collection of its files.
        This is what the document records, and nothing more.

        An empty tuple means the document names the output but links it to no input dataset.
        It does not mean that the output was made without data:
        an execution whose run logged no steps, such as one whose ``execute`` was called without
        [Diagnostic.run][climate_ref_core.diagnostics.Diagnostic.run], records only that its result was built,
        so its outputs' lineage reaches no dataset.
        [CitationsReader.for_output][climate_ref.results.citations.CitationsReader.for_output]
        then cites every dataset of the execution.

        Parameters
        ----------
        output_id
            Id of the output, such as a figure

        Returns
        -------
        tuple[str, ...] | None
            The slugs of the datasets, sorted, which is empty if the lineage reaches no dataset,
            or None if the output's provenance was not recorded (see :meth:`for_output`)
        """
        found = self._output(output_id)
        if found is None:
            return None
        document = lineage(*found)
        slugs = {
            str(slug)
            for entity in document.get_records(ProvEntity)
            if DATASET_TYPE in entity.get_attribute(PROV_TYPE)
            for slug in entity.get_attribute(REF["slug"])
        }
        return tuple(sorted(slugs))

    def for_values(
        self,
        filters: MetricValueFilter | None = None,
        *,
        outliers: OutlierPolicy | None = None,
        include_unverified: bool = False,
        value_type: Literal["scalar", "series"] = "scalar",
    ) -> ProvDocument:
        """
        Describe how the values of a chart were read, as a PROV document.

        Parameters
        ----------
        filters
            Which values, as for ``reader.values``.
        outliers
            Flags unusual scalar values, as for ``reader.values.scalar_values``.
        include_unverified
            Keep the executions whose only values are flagged as outliers.
        value_type
            Whether the chart shows scalar values or series.

        Returns
        -------
        ProvDocument
            The document

        Raises
        ------
        ValueError
            If ``outliers`` is enabled for series, or an execution's files would be outside the results root
        """
        filters = filters or MetricValueFilter()
        policy = outliers or OutlierPolicy(method="off")
        execution_ids = select_value_execution_ids(
            filters, outliers=policy, include_unverified=include_unverified, value_type=value_type
        )
        executions = (
            self.session.execute(
                select(Execution)
                .where(Execution.id.in_(execution_ids))
                .options(
                    selectinload(Execution.execution_group)
                    .selectinload(ExecutionGroup.diagnostic)
                    .selectinload(Diagnostic.provider)
                )
                .order_by(Execution.id)
            )
            .scalars()
            .all()
        )

        query = {
            "filter": _non_default_fields(filters),
            "outliers": attrs.asdict(policy) if policy.enabled else None,
            "include_unverified": include_unverified if policy.enabled else None,
            "value_type": value_type,
        }
        digest = hashlib.sha256(
            _dumps({"executions": [e.id for e in executions], **query}).encode()
        ).hexdigest()[:32]

        versions: dict[str, set[int]] = {}
        for execution in executions:
            group = execution.execution_group
            versions.setdefault(group.diagnostic.full_slug(), set()).add(group.diagnostic_version)

        document = ProvDocument()
        query_ns = _query_namespace(digest)
        for ns in (REF, SCHEMA, SOFTWARE, query_ns):
            document.add_namespace(ns)
        retrieved_at = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
        attributes: dict[QualifiedName, Any] = {
            PROV_TYPE: REF["Query"],
            PROV_LABEL: ref_label(_QUERY_VALUES),
            REF["filter"]: _json(query["filter"]),
            REF["value_type"]: value_type,
            REF["diagnostic_versions"]: _json({k: sorted(v) for k, v in sorted(versions.items())}),
        }
        if policy.enabled:
            attributes[REF["outliers"]] = _json(query["outliers"])
            attributes[REF["include_unverified"]] = include_unverified

        unrecorded = []
        used = []
        for execution in executions:
            execution_document = self._document(execution)
            run = _execution_run(execution_document) if execution_document is not None else None
            if run is None:
                unrecorded.append(execution.id)
                continue
            for filename in (execution.path or METRIC_BUNDLE_FILENAME, SERIES_FILENAME):
                used.append(_execution_file(run, filename))
        if unrecorded:
            attributes[REF["unrecorded_executions"]] = _json(unrecorded)

        activity = document.activity(query_ns[f"activity/{_QUERY_VALUES}"], retrieved_at, None, attributes)
        software = ref_agent()
        agent = document.agent(software_identifier(software), software_attributes(software))
        document.wasAssociatedWith(activity, agent)
        for identifier in used:
            document.used(activity, document.entity(identifier))
        return self._with_identifiers(document)

"""
Reading the PROV documents of executions, of their outputs and of the values in a chart.

Executions from before provenance was recorded have no document, which the reads return as ``None``.
Writing PROV-XML needs [lxml](https://lxml.de), installed with ``pip install "prov[xml]"``.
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
"""Name of the activity that reads the values of a chart."""

_QUERY_URI = f"{ID_URI}query/"
"""Base URI of the namespace of a chart read, which continues with ``<digest>/``."""

_QUERY_PREFIX = "ref-query"
"""Prefix of the namespace of a chart read."""

_DCTERMS_IDENTIFIER = DCTERMS["identifier"]
"""Attribute holding the DOIs and handles of input datasets and software agents, as resolvable URLs."""

_DOI_RESOLVER = "https://doi.org/"
"""Prefix of the DOIs in :data:`_DCTERMS_IDENTIFIER`."""

_HANDLE_RESOLVER = HANDLE.uri
"""Prefix of the handles in :data:`_DCTERMS_IDENTIFIER`."""


def _query_namespace(digest: str) -> Namespace:
    """
    Return the ``ref-query`` namespace of one chart read.

    Parameters
    ----------
    digest
        The digest of the executions and the query
    """
    return Namespace(_QUERY_PREFIX, f"{_QUERY_URI}{digest}/")


def _execution_namespace(document: ProvDocument) -> Namespace | None:
    """
    Return the ``ref-execution`` namespace a document declares.

    Parameters
    ----------
    document
        An execution's document

    Returns
    -------
    :
        The namespace, or None if the document declares none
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
    Return the run UUID of the ``ref-execution`` namespace a document declares.

    Parameters
    ----------
    document
        An execution's document

    Returns
    -------
    :
        The run UUID, or None if the document declares no ``ref-execution`` namespace
    """
    namespace = _execution_namespace(document)
    return run_of_namespace(namespace.uri) if namespace is not None else None


def _execution_file(run: str, filename: str) -> QualifiedName:
    """
    Return the identifier of a file of an execution's run.

    Parameters
    ----------
    run
        The run UUID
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
    """Return the fields of an attrs instance that differ from their defaults."""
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
    """Return a value as a JSON attribute value."""
    return json_value(value, default=_json_default)


class ProvenanceReader:
    """
    Reads the PROV documents of executions, of their outputs and of the values in a chart.

    Use it as ``Reader(db, results=config.paths.results).provenance``.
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
        """Add the known DOIs and handles of the document's datasets and software as identifiers."""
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
        Get the PROV document of one execution, including retracted ones.

        Parameters
        ----------
        execution_id
            The execution

        Returns
        -------
        ProvDocument | None
            The document, or None if there is no such execution, or its provenance was not recorded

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

        Parameters
        ----------
        output_id
            Id of the output, such as a figure

        Returns
        -------
        ProvDocument | None
            The output's lineage, or None if there is no such output or its provenance was not recorded

        Raises
        ------
        ValueError
            If the output bundle or the document would be outside the results root
        """
        found = self._output(output_id)
        return self._with_identifiers(lineage(*found)) if found is not None else None

    def datasets_of_output(self, output_id: int) -> tuple[str, ...] | None:
        """
        Get the input datasets an output was made from according to its provenance.

        Parameters
        ----------
        output_id
            Id of the output, such as a figure

        Returns
        -------
        tuple[str, ...] | None
            The sorted slugs of the datasets,
            or None if the output's provenance was not recorded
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

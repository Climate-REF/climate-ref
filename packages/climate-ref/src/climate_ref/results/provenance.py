"""
Read how REF results were made through ``Reader(db, results=...).provenance``.

Each execution writes a W3C PROV document into its output folder
(see [climate_ref_core.provenance]), and its output bundle names it.
[ProvenanceReader][climate_ref.results.provenance.ProvenanceReader] loads that document
for an execution, cuts the part that explains one of its outputs,
and describes how the values of a chart were read.

Executions from before provenance was recorded have no document.
For them, the reads return ``None``, which means "not recorded" rather than an error.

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
from prov.constants import PROV, PROV_TYPE
from prov.identifier import Namespace, QualifiedName
from prov.model import ProvDocument, ProvEntity
from prov.serializers import DoNotExist
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from climate_ref.database import Database
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.execution import Execution, ExecutionGroup, ExecutionOutput
from climate_ref.query import MetricValueFilter
from climate_ref.results.artifacts import ArtifactsReader
from climate_ref.results.outliers import OutlierPolicy
from climate_ref.results.values import select_value_execution_ids
from climate_ref_core.provenance import (
    DATASET,
    EXECUTION_PREFIX,
    REF,
    SOFTWARE,
    base_uri,
    encode_local_name,
    lineage,
    ref_version,
    software_identifier,
)
from climate_ref_core.pycmec.output import OutputCV

OUTPUT_BUNDLE = "output.json"
"""
The output bundle, in an execution's output folder.

Its provenance block names the PROV document under ``prov_document``
(see [build_from_output_bundle][climate_ref_core.diagnostics.ExecutionResult.build_from_output_bundle]).
"""

SERIES_BUNDLE = "series.json"
"""The series values of an execution, in its output folder."""

QUERY_VALUES = "query-values"
"""Name of the activity that reads the values of a chart, in :meth:`ProvenanceReader.for_values`."""


def query_namespace() -> Namespace:
    """Return the namespace of chart reads, ``ref-query:``, below ``REF_PROVENANCE_BASE_URI``."""
    return Namespace("ref-query", f"{base_uri()}queries/")


def execution_namespace(document: ProvDocument) -> Namespace | None:
    """
    Return the namespace of everything that belongs to an execution, as its document declares it.

    The namespace depends on the deployment that ran the execution,
    so it is read from the document rather than computed again.

    Parameters
    ----------
    document
        An execution's document

    Returns
    -------
    :
        The ``ref-execution`` namespace, or None if the document declares none
    """
    return next((ns for ns in document.namespaces if ns.prefix == EXECUTION_PREFIX), None)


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
    return json.dumps(value, sort_keys=True, default=_json_default, separators=(",", ":"))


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
        bundle = self._artifacts.bundle(execution.output_fragment, OUTPUT_BUNDLE)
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

    def for_execution(self, execution_id: int) -> ProvDocument | None:
        """
        Get the PROV document of one execution.

        Retracted executions are read too, as ``reader.executions.execution`` reads them.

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
        return self._document(execution) if execution is not None else None

    def _output(self, output_id: int) -> tuple[ProvDocument, QualifiedName] | None:
        """Return the document of an output's execution and the output's identifier in it."""
        output = self.session.get(ExecutionOutput, output_id)
        if output is None or not output.filename:
            return None
        document = self._document(output.execution)
        namespace = execution_namespace(document) if document is not None else None
        if document is None or namespace is None:
            return None
        identifier = namespace[encode_local_name(output.filename)]
        if not document.get_record(identifier):
            return None
        return document, identifier

    def for_output(self, output_id: int) -> ProvDocument | None:
        """
        Get the part of an execution's document that explains how one of its outputs was made.

        This is the output's [lineage][climate_ref_core.provenance.lineage]:
        the inputs it was derived from, the steps that made it and the software that ran them.
        Inputs that only other outputs of the execution were made from are left out.

        Parameters
        ----------
        output_id
            Id of the output, such as a figure

        Returns
        -------
        ProvDocument | None
            The output's lineage, or None if there is no such output,
            its execution's provenance was not recorded, or the document does not name the output

        Raises
        ------
        ValueError
            If the output bundle or the document would be outside the results root
        """
        found = self._output(output_id)
        return lineage(*found) if found is not None else None

    def datasets_of_output(self, output_id: int) -> tuple[str, ...] | None:
        """
        Get the input datasets an output was made from.

        These are the ``ref-dataset:`` datasets in the output's lineage (see :meth:`for_output`),
        and the datasets of the input files in it.
        This is what the document records, and nothing more.

        An empty tuple means the document names the output but links it to no input dataset.
        It does not mean that the output was made without data:
        a diagnostic that computes its outputs in Python without logging steps, such as the example provider,
        records only that its result was built, so its outputs' lineage reaches no dataset.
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
        document = self.for_output(output_id)
        if document is None:
            return None
        slugs = set()
        for entity in document.get_records(ProvEntity):
            identifier = entity.identifier
            if identifier is None or identifier.namespace.uri != DATASET.uri:
                continue
            local = identifier.localpart
            if REF["Dataset"] not in entity.get_attribute(PROV_TYPE):
                # A file, ``<slug>/<file>``
                local = local.partition("/")[0]
            slugs.add(unquote(local))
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

        The values are chosen exactly as [ValuesReader][climate_ref.results.values.ValuesReader] chooses them,
        with the same filter and outlier policy.
        The document holds one ``query-values`` activity.
        It used the metric bundle (``diagnostic.json``) and the series (``series.json``)
        of every execution behind the values, named by their identifiers in the execution's document,
        so the documents can be combined with it.
        The executions' own documents are not copied in; get them with :meth:`for_execution`.
        Executions without a document are listed in the activity's ``ref:unrecorded_executions``.

        The activity's identifier is computed from the executions and the query,
        so the same chart over the same results always gets the same identifier.
        Its attributes hold the filter (``ref:filter``), the outlier policy (``ref:outliers``),
        the kind of values (``ref:value_type``), the time of the read (``ref:retrieved_at``, in UTC),
        and the diagnostic versions of the executions (``ref:diagnostic_versions``),
        which are the promoted versions unless the filter asks for others, each as JSON.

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
        namespace = query_namespace()
        for ns in (REF, SOFTWARE, namespace):
            document.add_namespace(ns)
        retrieved_at = datetime.datetime.now(datetime.UTC).replace(microsecond=0)
        attributes: dict[QualifiedName, Any] = {
            PROV_TYPE: REF["Query"],
            REF["filter"]: _dumps(query["filter"]),
            REF["value_type"]: value_type,
            REF["retrieved_at"]: retrieved_at.isoformat(),
            REF["diagnostic_versions"]: _dumps({k: sorted(v) for k, v in sorted(versions.items())}),
        }
        if policy.enabled:
            attributes[REF["outliers"]] = _dumps(query["outliers"])
            attributes[REF["include_unverified"]] = include_unverified

        unrecorded = []
        used = []
        for execution in executions:
            execution_document = self._document(execution)
            own = execution_namespace(execution_document) if execution_document is not None else None
            if own is None:
                unrecorded.append(execution.id)
                continue
            # Every execution's namespace has the same prefix, so each gets its own here
            scoped = document.add_namespace(Namespace(f"{EXECUTION_PREFIX}-{execution.id}", own.uri))
            for filename in (execution.path or "diagnostic.json", SERIES_BUNDLE):
                used.append(scoped[encode_local_name(filename)])
        if unrecorded:
            attributes[REF["unrecorded_executions"]] = _dumps(unrecorded)

        activity = document.activity(namespace[f"{QUERY_VALUES}/{digest}"], retrieved_at, None, attributes)
        agent = document.agent(
            software_identifier(f"climate-ref=={ref_version()}"), {PROV_TYPE: PROV["SoftwareAgent"]}
        )
        document.wasAssociatedWith(activity, agent)
        for identifier in used:
            document.used(activity, document.entity(identifier))
        return document

"""
Finding the handles of CMIP6 and CMIP7 datasets.

CMIP6 and CMIP7 datasets and their files are registered with the Handle service
(prefixes ``21.14100`` and ``21.14107``), and each file names its handle in its ``tracking_id``.
A file's handle record has ``AGGREGATION_LEVEL FILE``, ``FILE_NAME``, ``FILE_SIZE``
and ``IS_PART_OF hdl:<dataset handle>``.
The dataset's record has ``AGGREGATION_LEVEL DATASET``, its DRS id without version
(``DRS_ID`` for CMIP6, ``DATASET_ID`` for CMIP7, which starts with ``MIP-DRS7.``)
and its version (``VERSION_NUMBER`` for CMIP6, such as ``20191206``, ``DATASET_VERSION`` for CMIP7).

``ref citations resolve`` (:func:`resolve_dataset_handles`) looks up the handle of every CMIP6 and CMIP7
dataset that has none yet, from one of its files, and stores it in ``dataset.handle``.
A handle is only stored when the records match the local files:
the file's record must name the file's name and size, since files such as the REF's sample data are
reduced copies that keep the original's ``tracking_id``,
and the dataset's record must name the dataset's instance id and version.
Readers serve the stored handle as a ``dcterms:identifier`` of the dataset
(see [climate_ref.results.provenance]).

A lookup that fails, such as on a timeout or for a file that cannot be read,
leaves the dataset as it was, to be tried again on the next run.
"""

import re
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from attrs import define, frozen
from loguru import logger
from sqlalchemy import ColumnElement, Select, func, or_, select, update
from sqlalchemy.orm import Session

from climate_ref.citations.resolve import _http_session
from climate_ref.models.dataset import CMIP6Dataset, CMIP7Dataset, Dataset, DatasetFile

__all__ = [
    "HANDLE_RESOLVER",
    "HandleSummary",
    "resolve_dataset_handles",
]

HANDLE_RESOLVER = "https://hdl.handle.net/"
"""Resolver of handles, which makes a stored handle a resolvable URL, ``<resolver><prefix>/<suffix>``."""

_HANDLE_API_URL = "https://hdl.handle.net/api/handles/"
"""Records of the Handle service, as ``<url><prefix>/<suffix>``."""

_HANDLE_PREFIXES: dict[type[Dataset], str] = {
    CMIP6Dataset: "21.14100",
    CMIP7Dataset: "21.14107",
}
"""The datasets that have handles, with the prefix their files' handles are registered under."""

_CMIP7_DRS_SPECS = "MIP-DRS7."
"""Start of the ``DATASET_ID`` of a CMIP7 dataset's record, which the REF's instance ids leave out."""

_HANDLE = re.compile(r"^(?:hdl:)?(\d+(?:\.\d+)*/\S+)$")
"""A handle, with or without ``hdl:``, such as ``hdl:21.14100/194fe939-4d95-373b-b744-c035ba3a8927``."""

_HANDLE_FOUND = 1
"""``responseCode`` of a handle record that the service found."""

_HANDLE_NOT_FOUND = frozenset({100, 200})
"""``responseCode`` of a handle that is not registered (100), or has no values (200)."""

_DEFAULT_TIMEOUT = (10.0, 30.0)
"""Seconds to wait for a connection and for a response."""

_DEFAULT_WORKERS = 4
"""How many lookups run at once, to be polite to the service."""

_Timeout = float | tuple[float, float]


@frozen
class _Dataset:
    """A dataset to look up, with the file to start from."""

    id: int
    slug: str
    instance_id: str
    version: str
    path: str
    """The file's path."""
    file_handle: str
    """The handle in the file's ``tracking_id``, without ``hdl:``."""


@define
class HandleSummary:
    """What a run of :func:`resolve_dataset_handles` did."""

    looked_up: int = 0
    """Datasets looked up."""

    found: int = 0
    """Datasets whose handle was found and stored."""

    not_found: int = 0
    """
    Datasets without a matching handle, which are only looked up again with ``refresh``:
    the file's handle is not registered, its record names another file or size,
    or no dataset record it is part of names this dataset and version.
    """

    failed: int = 0
    """Lookups that failed, such as on a timeout or for a file that cannot be read, tried again next run."""


def _handle_record(
    http: requests.Session, handle: str, timeout: _Timeout = _DEFAULT_TIMEOUT
) -> dict[str, list[str]] | None:
    """
    Look up the record of a handle.

    Parameters
    ----------
    http
        The session to use
    handle
        The handle, as ``<prefix>/<suffix>``
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        The record's text values by type, such as ``{"FILE_NAME": ["tas_Amon_….nc"]}``,
        or None if the handle is not registered

    Raises
    ------
    requests.RequestException
        If the service cannot be reached, fails or answers with an error
    """
    response = http.get(f"{_HANDLE_API_URL}{handle}", timeout=timeout)
    if response.status_code == requests.codes.not_found:
        return None
    response.raise_for_status()
    body = response.json()
    code = body.get("responseCode")
    if code in _HANDLE_NOT_FOUND:
        return None
    if code != _HANDLE_FOUND:
        raise requests.RequestException(f"The Handle service answered {handle} with responseCode {code}")
    values: dict[str, list[str]] = {}
    for value in body.get("values") or []:
        data = value.get("data") if isinstance(value, Mapping) else None
        if isinstance(data, Mapping) and isinstance(data.get("value"), str):
            values.setdefault(str(value.get("type")), []).append(data["value"].strip())
    return values


def _value(record: Mapping[str, list[str]], *types: str) -> str | None:
    """Return the first value of the first of ``types`` the record has."""
    for name in types:
        if record.get(name):
            return record[name][0]
    return None


def _handles(value: str | None) -> list[str]:
    """
    Return the handles in an ``IS_PART_OF`` value, which can name several.

    Examples
    --------
    >>> _handles("hdl:21.14100/a; hdl:21.14100/b doi:10.22033/ESGF/CMIP6.4371")
    ['21.14100/a', '21.14100/b']
    """
    handles = []
    for token in re.split(r"[\s;,]+", value or ""):
        match = _HANDLE.match(token) if not token.startswith("doi:") else None
        if match:
            handles.append(match.group(1))
    return handles


def _without_version(instance_id: str, version: str) -> str:
    """
    Return a dataset's instance id without its version, as the Handle service names datasets.

    Examples
    --------
    >>> _without_version("CMIP6.CMIP.CCCma.CanESM5.1pctCO2.r1i1p1f1.Amon.tas.gn.v20190429", "v20190429")
    'CMIP6.CMIP.CCCma.CanESM5.1pctCO2.r1i1p1f1.Amon.tas.gn'
    """
    drs, _, last = instance_id.rpartition(".")
    return drs if drs and last == version else instance_id


def _matches_dataset(record: Mapping[str, list[str]], dataset: _Dataset) -> bool:
    """Whether a handle record is the record of a dataset, and of this dataset's version."""
    if (_value(record, "AGGREGATION_LEVEL") or "").upper() != "DATASET":
        return False
    drs = (_value(record, "DRS_ID", "DATASET_ID") or "").removeprefix(_CMIP7_DRS_SPECS)
    version = (_value(record, "VERSION_NUMBER", "DATASET_VERSION") or "").removeprefix("v")
    expected = _without_version(dataset.instance_id, dataset.version)
    return drs == expected and version == dataset.version.removeprefix("v")


def _matches_file(record: Mapping[str, list[str]], name: str, size: int) -> bool:
    """Whether a handle record is the record of a file, and of this file's name and size."""
    if (_value(record, "AGGREGATION_LEVEL") or "").upper() != "FILE":
        return False
    if _value(record, "FILE_NAME") != name:
        return False
    try:
        return int(_value(record, "FILE_SIZE") or "") == size
    except ValueError:
        return False


def _dataset_handle(http: requests.Session, dataset: _Dataset, timeout: _Timeout = _DEFAULT_TIMEOUT) -> str:
    """
    Find the handle of a dataset from the handle record of one of its files.

    Parameters
    ----------
    http
        The session to use
    dataset
        The dataset and the file to start from
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        The dataset's handle, as ``<prefix>/<suffix>``,
        or an empty string if no record matches the file and the dataset

    Raises
    ------
    OSError
        If the file cannot be read, so that its size cannot be compared
    requests.RequestException
        If the service cannot be reached or fails
    """
    path = Path(dataset.path)
    size = path.stat().st_size
    record = _handle_record(http, dataset.file_handle, timeout)
    if record is None:
        logger.debug(f"The handle {dataset.file_handle} of {path.name} is not registered")
        return ""
    if not _matches_file(record, path.name, size):
        # Such as a reduced copy of a file that keeps the original's tracking_id
        logger.debug(f"The handle {dataset.file_handle} names another file than {path}")
        return ""
    for handle in _handles(_value(record, "IS_PART_OF")):
        part_of = _handle_record(http, handle, timeout)
        if part_of is not None and _matches_dataset(part_of, dataset):
            return handle
    logger.debug(f"No dataset the file {path.name} is part of is {dataset.slug}")
    return ""


def _select_datasets(model: type[Dataset], refresh: bool) -> Select[Any]:
    """
    Select the datasets of one type to look up, each with its first file that has a registered handle.

    These are the datasets without a handle, and with ``refresh`` those found without one.
    """
    prefix = f"hdl:{_HANDLE_PREFIXES[model]}/"
    first_file = (
        select(DatasetFile.dataset_id, func.min(DatasetFile.id).label("file_id"))
        .where(DatasetFile.tracking_id.like(f"{prefix}%"))
        .group_by(DatasetFile.dataset_id)
        .subquery()
    )
    condition: ColumnElement[bool] = Dataset.handle.is_(None)
    if refresh:
        condition = or_(condition, Dataset.handle == "")
    return (
        select(
            model.id,
            model.slug,
            model.instance_id,  # type: ignore[attr-defined]
            model.version,  # type: ignore[attr-defined]
            DatasetFile.path,
            DatasetFile.tracking_id,
        )
        .join(first_file, first_file.c.dataset_id == model.id)
        .join(DatasetFile, DatasetFile.id == first_file.c.file_id)
        .where(condition)
        .order_by(model.id)
    )


def _datasets_to_look_up(session: Session, refresh: bool) -> list[_Dataset]:
    datasets = []
    for model in _HANDLE_PREFIXES:
        for row in session.execute(_select_datasets(model, refresh)):
            dataset_id, slug, instance_id, version, path, tracking_id = row
            datasets.append(
                _Dataset(
                    id=dataset_id,
                    slug=slug,
                    instance_id=instance_id,
                    version=version,
                    path=path,
                    file_handle=str(tracking_id).strip().removeprefix("hdl:"),
                )
            )
    return datasets


def resolve_dataset_handles(  # noqa: PLR0913
    session: Session,
    *,
    refresh: bool = False,
    workers: int = _DEFAULT_WORKERS,
    timeout: _Timeout = _DEFAULT_TIMEOUT,
    session_factory: Callable[[], requests.Session] = _http_session,
    progress: Callable[[str, str], None] | None = None,
) -> HandleSummary:
    """
    Look up the handle of every CMIP6 and CMIP7 dataset that has none yet.

    Lookups run ``workers`` at a time.
    Each result is stored in its own transaction as soon as it arrives,
    and a lookup that fails is logged and counted, and does not stop the others.

    Parameters
    ----------
    session
        The database session.
        Outside a transaction, each result is committed as it arrives.
        Inside one, each is stored in a savepoint, and the caller commits.
    refresh
        Also look up again the datasets that were found without a handle
    workers
        How many lookups run at once
    timeout
        Seconds to wait for each request, as for ``requests``
    session_factory
        Makes the HTTP session each worker thread uses
    progress
        Called with each dataset's slug and the outcome, ``"handle"``, ``"no handle"`` or ``"failed"``

    Returns
    -------
    :
        Counts of what was found
    """
    own_transactions = not session.in_transaction()
    datasets = _datasets_to_look_up(session, refresh)
    if own_transactions:
        # End the transaction the read began, so that each result is committed on its own
        session.commit()
    summary = HandleSummary()
    local = threading.local()
    opened: list[requests.Session] = []
    lock = threading.Lock()

    def look_up(dataset: _Dataset) -> str:
        http = getattr(local, "http", None)
        if http is None:
            http = local.http = session_factory()
            with lock:
                opened.append(http)
        return _dataset_handle(http, dataset, timeout)

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(look_up, dataset): dataset for dataset in datasets}
            for future in as_completed(futures):
                dataset = futures[future]
                outcome = _store(session, summary, dataset, future)
                if progress is not None:
                    progress(dataset.slug, outcome)
    finally:
        for http in opened:
            http.close()
    return summary


def _store(session: Session, summary: HandleSummary, dataset: _Dataset, future: Any) -> str:
    """Store the result of one lookup, and count it."""
    try:
        handle = future.result()
    except Exception as exc:
        logger.warning(f"Could not look up the handle of {dataset.slug}: {exc}")
        summary.failed += 1
        return "failed"
    summary.looked_up += 1
    try:
        with session.begin_nested() if session.in_transaction() else session.begin():
            # Keep updated_at: the dataset itself has not changed
            session.execute(
                update(Dataset)
                .where(Dataset.id == dataset.id)
                .values(handle=handle, updated_at=Dataset.updated_at)
            )
    except Exception:
        logger.exception(f"Could not store the handle of {dataset.slug}")
        summary.failed += 1
        return "failed"
    if handle:
        summary.found += 1
        return "handle"
    summary.not_found += 1
    return "no handle"

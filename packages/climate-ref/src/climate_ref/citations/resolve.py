"""
Looking up citations in the services that publish them.

Citations are recorded under keys computed without network access
(see [climate_ref.citations.keys] and [climate_ref_core.citations]).
``ref citations resolve`` (:func:`resolve_citations`) looks up every citation that has not been looked up yet:

- ``cmip7:<activity>.<institution>.<source>.<experiment>``: the CMIP7 citation service run by CEDA.
  A record without a DOI is stored with its landing page, and looked up again with ``--refresh``,
  because a record can get a DOI after it is first published.
- ``cmip6:<activity>.<institution>.<source>.<experiment>``: the CMIP6 citation service at DKRZ.
  Some CMIP6 citations have only a landing page and no DOI.
- ``obs:<source_id>`` and ``esmvaltool-obs:<project>.<source_id>``: the DOI or BibTeX
  in the packaged citations of reference data (``data/reference_data.yaml``),
  else the DOI the dataset's files give (``dataset_citation.doi``, read at ingest from their
  ``doi``, ``references`` or ``reference`` attribute; the most common one if datasets disagree).
  The packaged citation takes precedence, so it can correct a file's DOI.
  A key with neither stays unresolved.
- ``software:<name>==<version>``: the software's DOI that its provider declared in the execution's
  ``citations.bib``, stored at ingest as the citation's URL (``https://doi.org/<doi>``,
  see [climate_ref.citations.store]); climate-ref and its provider wrappers have the REF's DOI.
  When it is a Zenodo concept DOI, ``10.5281/zenodo.<concept record id>``,
  the DOI of the release of that version on Zenodo is cited.
  Otherwise the declared DOI is cited with the version set, and the citation gets no DOI of its own,
  so that ``--refresh`` looks for a release DOI again; the URL keeps the declared DOI for that.
  Software without a declared DOI stays unresolved.
- ``doi:<doi>``: doi.org.

Every DOI is looked up at doi.org with content negotiation, for CSL-JSON and BibTeX.
When a key turns out to have a DOI, the citation moves to the row of that DOI,
so that every source of the same work is cited once (see [climate_ref.citations.store]).

Each lookup is a small function that takes a ``requests.Session``,
so that it can be tested with recorded responses.
A failed lookup leaves the citation as it was, to be tried again on the next run.
"""

import datetime
import functools
import importlib.resources
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests
import yaml
from attrs import define, frozen
from loguru import logger
from sqlalchemy import ColumnElement, Select, or_, select
from sqlalchemy.orm import Session

from climate_ref import __version__
from climate_ref.citations.formats import csl_to_bibtex
from climate_ref.citations.keys import CMIP6_PREFIX, CMIP7_PREFIX, ESMVALTOOL_OBS_PREFIX, OBS_PREFIX
from climate_ref.citations.store import get_or_create_citation, most_common_doi, move_links
from climate_ref.models.citation import Citation, dataset_citation
from climate_ref_core.citations import (
    bibtex_field,
    doi_key,
    normalise_doi,
    set_bibtex_field,
    split_bibtex,
)

__all__ = [
    "ResolveSummary",
    "resolve_citations",
]

_USER_AGENT = f"climate-ref/{__version__} (+https://github.com/Climate-REF/climate-ref)"
"""User-Agent of every request, naming only the software."""

_CMIP7_API_URL = "https://cmip7-citations.ceda.ac.uk/api/citation/"
"""Records of the CMIP7 citation service, as ``<url>CMIP7.<key>?format=json``."""

_CMIP7_LANDING_URL = "https://cmip7-citations.ceda.ac.uk/citation/"
"""Landing pages of the CMIP7 citation service, as ``<url><record title>``."""

_CMIP7_PUBLISHER = "STFC"
"""Publisher of CMIP7 citation records, as their DOIs name it."""

_CMIP6_API_URL = "https://cera-www.dkrz.de/ui/cerarest/exportcmip6"
"""
CMIP6 citations at DKRZ, as ``<url>?input=CMIP6.<key>``.

It redirects to the current address of the service, and the old address
``https://cera-www.dkrz.de/WDCC/ui/cerasearch/cerarest/exportcmip6`` redirects to it.
"""

_DOI_URL = "https://doi.org/"
"""DOI resolver, which returns CSL-JSON or BibTeX for a DOI by content negotiation."""

_ZENODO_RECORDS_URL = "https://zenodo.org/api/records"
"""Search of Zenodo records, for the DOI of a software release."""

_ZENODO_DOI = re.compile(r"^10\.5281/zenodo\.(\d+)$")
"""A Zenodo DOI, ``10.5281/zenodo.<record id>``; for a concept DOI, the id is that of the concept."""

_SOFTWARE_PREFIX = "software:"
"""Prefix of the keys of software, ``software:<name>==<version>``."""

_CSL_JSON = "application/vnd.citationstyles.csl+json"
_BIBTEX = "application/x-bibtex"

_DEFAULT_TIMEOUT = (10.0, 30.0)
"""Seconds to wait for a connection and for a response."""

_DEFAULT_WORKERS = 4
"""How many lookups run at once, to be polite to the services."""

_Timeout = float | tuple[float, float]


@frozen
class _Resolution:
    """What a lookup found for a citation key."""

    found: bool = True
    """False if the service has no record of the key yet."""

    doi: str | None = None
    """The DOI of exactly this work, normalised, or None."""

    url: str | None = None
    title: str | None = None
    version: str | None = None
    csl: dict[str, Any] | None = None
    bibtex: str | None = None


_NOT_FOUND = _Resolution(found=False)


def _http_session() -> requests.Session:
    """Return a session that names climate-ref in its User-Agent."""
    session = requests.Session()
    session.headers["User-Agent"] = _USER_AGENT
    return session


@functools.cache
def _packaged(name: str) -> dict[str, Any]:
    text = (importlib.resources.files("climate_ref.citations") / "data" / name).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


def _reference_data_citations() -> dict[str, dict[str, dict[str, str]]]:
    """Return the packaged citations of reference data, by registry family and ``source_id``."""
    return _packaged("reference_data.yaml")


def _year(text: Any) -> list[int] | None:
    """Return ``[year, month, day]`` from an ISO 8601 time, or None."""
    if not text:
        return None
    try:
        when = datetime.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return [when.year, when.month, when.day]


def _fetch_doi(http: requests.Session, doi: str, timeout: _Timeout = _DEFAULT_TIMEOUT) -> _Resolution:
    """
    Look up a DOI at doi.org, for its CSL-JSON and BibTeX.

    Parameters
    ----------
    http
        The session to use
    doi
        The DOI
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        What doi.org knows, or :data:`_NOT_FOUND` for a DOI it does not know

    Raises
    ------
    requests.RequestException
        If doi.org cannot be reached or fails
    """
    normalised = normalise_doi(doi)
    if normalised is None:
        raise ValueError(f"Not a DOI: {doi!r}")
    url = f"{_DOI_URL}{normalised}"
    response = http.get(url, headers={"Accept": _CSL_JSON}, timeout=timeout)
    if response.status_code == requests.codes.not_found:
        return _NOT_FOUND
    response.raise_for_status()
    csl = response.json()
    response = http.get(url, headers={"Accept": _BIBTEX}, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.encoding or "utf-8"
    bibtex = response.text.strip() or None
    title = csl.get("title")
    return _Resolution(
        doi=normalised,
        url=url,
        title=title[0] if isinstance(title, list) and title else title,
        version=str(csl["version"]) if csl.get("version") else None,
        csl=csl,
        bibtex=bibtex,
    )


def _party_name(party: Mapping[str, Any]) -> dict[str, str] | None:
    family = str(party.get("last_name") or "").strip()
    if not family:
        return None
    given = " ".join(str(party.get(part) or "").strip() for part in ("first_name", "middle_names")).strip()
    return {"family": family, "given": given} if given else {"family": family}


def _cmip7_csl(record: Mapping[str, Any], url: str) -> dict[str, Any]:
    """
    Build CSL-JSON from a record of the CMIP7 citation service, for a record without a DOI.

    The authors are the primary party and the contacts, in that order, without repeats.
    """
    authors: list[dict[str, str]] = []
    parties = [record.get("primary"), *(record.get("contacts") or [])]
    for party in parties:
        name = _party_name(party) if isinstance(party, Mapping) else None
        if name is not None and name not in authors:
            authors.append(name)
    csl: dict[str, Any] = {
        "type": "dataset",
        "id": record.get("id") or record.get("title"),
        "title": record.get("title"),
        "author": authors,
        "publisher": _CMIP7_PUBLISHER,
        "URL": url,
    }
    if record.get("version") is not None:
        csl["version"] = str(record["version"])
    issued = _year(record.get("publication_timestamp"))
    if issued:
        csl["issued"] = {"date-parts": [issued]}
    if record.get("license"):
        csl["license"] = record["license"]
    return csl


def _resolve_cmip7(http: requests.Session, name: str, timeout: _Timeout = _DEFAULT_TIMEOUT) -> _Resolution:
    """
    Look up a CMIP7 citation in the CMIP7 citation service.

    Parameters
    ----------
    http
        The session to use
    name
        The key without its prefix, ``<activity>.<institution>.<source>.<experiment>``
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        The DOI's details if the record has a DOI.
        Otherwise the record's landing page, title, version and authors, without a DOI.
        :data:`_NOT_FOUND` if there is no record yet.
    """
    response = http.get(f"{_CMIP7_API_URL}CMIP7.{name}", params={"format": "json"}, timeout=timeout)
    if response.status_code == requests.codes.not_found:
        return _NOT_FOUND
    response.raise_for_status()
    record = response.json()
    title = record.get("title") or f"CMIP7.{name}"
    version = str(record["version"]) if record.get("version") is not None else None
    doi = normalise_doi(record.get("doi_url"))
    if doi is not None:
        found = _fetch_doi(http, doi, timeout)
        if found.found:
            return _Resolution(
                doi=doi,
                url=found.url,
                title=found.title or title,
                version=version,
                csl=found.csl,
                bibtex=found.bibtex,
            )
    url = f"{_CMIP7_LANDING_URL}{title}"
    csl = _cmip7_csl(record, url)
    return _Resolution(
        url=url,
        title=title,
        version=version,
        csl=csl,
        bibtex=csl_to_bibtex(f"{CMIP7_PREFIX}{name}", csl),
    )


def _cmip6_csl(record: Mapping[str, Any], url: str) -> dict[str, Any]:
    """Build CSL-JSON from a record of the CMIP6 citation service, for a record without a DOI."""
    authors = []
    for creator in record.get("creators") or []:
        family = creator.get("familyName")
        given = creator.get("givenName")
        if not family and creator.get("creatorName"):
            family, _, given = str(creator["creatorName"]).partition(", ")
        if family:
            authors.append({"family": family, "given": given} if given else {"family": family})
    titles = record.get("titles") or []
    csl: dict[str, Any] = {
        "type": "dataset",
        "title": titles[0] if titles else None,
        "author": authors,
        "publisher": record.get("publisher"),
        "URL": url,
    }
    if record.get("publicationYear"):
        csl["issued"] = {"date-parts": [[int(record["publicationYear"])]]}
    return csl


def _resolve_cmip6(http: requests.Session, name: str, timeout: _Timeout = _DEFAULT_TIMEOUT) -> _Resolution:
    """
    Look up a CMIP6 citation in the CMIP6 citation service at DKRZ.

    Parameters
    ----------
    http
        The session to use. Redirects are followed.
    name
        The key without its prefix, ``<activity>.<institution>.<source>.<experiment>``
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        The DOI's details if the citation has a DOI,
        otherwise its landing page, title and authors without a DOI,
        or :data:`_NOT_FOUND` if the service does not know it.
    """
    response = http.get(_CMIP6_API_URL, params={"input": f"CMIP6.{name}"}, timeout=timeout)
    if response.status_code == requests.codes.not_found:
        return _NOT_FOUND
    response.raise_for_status()
    record = response.json()
    identifier = record.get("identifier") or {}
    titles = record.get("titles") or []
    title = titles[0] if titles else f"CMIP6.{name}"
    if str(identifier.get("identifierType", "")).upper() == "DOI":
        doi = normalise_doi(identifier.get("id"))
        if doi is not None:
            found = _fetch_doi(http, doi, timeout)
            if found.found:
                return found
    url = identifier.get("id") if identifier.get("identifierType") == "URL" else None
    csl = _cmip6_csl(record, url or "")
    if not url:
        csl.pop("URL")
    return _Resolution(url=url, title=title, csl=csl, bibtex=csl_to_bibtex(f"{CMIP6_PREFIX}{name}", csl))


def _resolve_listed(
    http: requests.Session, entry: Mapping[str, str] | None, key: str, timeout: _Timeout = _DEFAULT_TIMEOUT
) -> _Resolution | None:
    """
    Resolve a citation from a packaged entry with a ``doi`` or ``bibtex``.

    Returns
    -------
    :
        The citation, or None if there is no entry, so that the key stays unresolved
    """
    if not entry:
        return None
    if entry.get("doi"):
        return _fetch_doi(http, entry["doi"], timeout)
    if entry.get("bibtex"):
        bibtex = split_bibtex(entry["bibtex"])
        if bibtex:
            return _Resolution(
                title=bibtex_field(bibtex[0], "title"),
                url=bibtex_field(bibtex[0], "url"),
                bibtex="\n\n".join(bibtex),
            )
    logger.warning(f"The packaged citation of {key} has neither a DOI nor BibTeX")
    return None


def _zenodo_release_doi(
    http: requests.Session, concept: str, version: str, timeout: _Timeout = _DEFAULT_TIMEOUT
) -> str | None:
    """Return the DOI of the Zenodo release of a version of a project, or None if there is none."""
    plain = version.removeprefix("v")
    query = f'conceptrecid:"{concept}" AND (metadata.version:"{plain}" OR metadata.version:"v{plain}")'
    response = http.get(
        _ZENODO_RECORDS_URL, params={"q": query, "all_versions": "true", "size": "5"}, timeout=timeout
    )
    response.raise_for_status()
    for hit in response.json().get("hits", {}).get("hits", []):
        if str(hit.get("metadata", {}).get("version", "")).removeprefix("v") == plain:
            return normalise_doi(hit.get("doi"))
    return None


def _resolve_software(
    http: requests.Session, name_version: str, doi: str | None, timeout: _Timeout = _DEFAULT_TIMEOUT
) -> _Resolution | None:
    """
    Look up the citation of a software release.

    Parameters
    ----------
    http
        The session to use
    name_version
        The software, as ``name==version``
    doi
        The software's DOI that its provider declared, such as the concept DOI of its Zenodo record
    timeout
        Seconds to wait, as for ``requests``

    Returns
    -------
    :
        The release's own DOI and details,
        if the declared DOI is a Zenodo concept with a release of the version.
        Otherwise the declared DOI's details with the version set and without a DOI,
        whose URL is the declared DOI's, so that it is kept for ``--refresh``.
        None if no DOI was declared, so that the key stays unresolved.
    """
    if doi is None:
        return None
    name, _, version = name_version.partition("==")
    concept = _ZENODO_DOI.match(doi)
    if version and concept is not None:
        release = _zenodo_release_doi(http, concept.group(1), version, timeout)
        if release is not None:
            found = _fetch_doi(http, release, timeout)
            if found.found:
                return _Resolution(
                    doi=found.doi,
                    url=found.url,
                    title=found.title,
                    version=version,
                    csl=found.csl,
                    bibtex=found.bibtex,
                )
    found = _fetch_doi(http, doi, timeout)
    if not found.found:
        return _NOT_FOUND
    csl = {**(found.csl or {}), "version": version} if version else found.csl
    bibtex = found.bibtex
    if bibtex and version:
        bibtex = set_bibtex_field(split_bibtex(bibtex)[0], "version", version)
    # The project's DOI does not identify this version, so the citation gets no DOI of its own
    return _Resolution(
        url=f"{_DOI_URL}{doi}", title=found.title or name, version=version or None, csl=csl, bibtex=bibtex
    )


def _resolve_obs(http: requests.Session, name: str, timeout: _Timeout) -> _Resolution | None:
    entry = _reference_data_citations().get("obs", {}).get(name)
    return _resolve_listed(http, entry, f"{OBS_PREFIX}{name}", timeout)


def _resolve_esmvaltool_obs(http: requests.Session, name: str, timeout: _Timeout) -> _Resolution | None:
    _, _, source_id = name.partition(".")
    entry = _reference_data_citations().get("esmvaltool-obs", {}).get(source_id)
    return _resolve_listed(http, entry, f"{ESMVALTOOL_OBS_PREFIX}{name}", timeout)


_RESOLVERS: dict[str, Callable[[requests.Session, str, _Timeout], _Resolution | None]] = {
    CMIP7_PREFIX: _resolve_cmip7,
    CMIP6_PREFIX: _resolve_cmip6,
    "doi:": _fetch_doi,
    OBS_PREFIX: _resolve_obs,
    ESMVALTOOL_OBS_PREFIX: _resolve_esmvaltool_obs,
}
"""
The lookup of each kind of key, by the key's prefix.

Software (``software:``) is looked up by :func:`_resolve_software`, from the DOI declared for it.
"""


def _resolve_key(
    http: requests.Session,
    key: str,
    timeout: _Timeout = _DEFAULT_TIMEOUT,
    file_doi: str | None = None,
    software_doi: str | None = None,
) -> _Resolution | None:
    """
    Look up a citation key in the service that knows it.

    Parameters
    ----------
    http
        The session to use
    key
        The citation key
    timeout
        Seconds to wait, as for ``requests``
    file_doi
        The DOI the files of the key's datasets give, cited when the service has no way to look the key up,
        such as reference data without a packaged citation
    software_doi
        For software, the DOI its provider declared (see :func:`_resolve_software`)

    Returns
    -------
    :
        What was found, or None if there is no way to look the key up,
        such as a reference dataset that is neither in the packaged citations nor cited by its files,
        or whose files give a DOI that doi.org does not know,
        or software without a declared DOI
    """
    prefix, separator, name = key.partition(":")
    if f"{prefix}{separator}" == _SOFTWARE_PREFIX:
        return _resolve_software(http, name, software_doi, timeout)
    resolver = _RESOLVERS.get(f"{prefix}{separator}")
    found = resolver(http, name, timeout) if resolver is not None else None
    if found is not None or file_doi is None:
        return found
    found = _fetch_doi(http, file_doi, timeout)
    if not found.found:
        logger.warning(
            f"The files of {key} give the DOI {file_doi}, which doi.org does not know; "
            "add the citation to the packaged citations of reference data"
        )
        return None
    logger.info(f"Citing {key} by the DOI its files give, {file_doi}")
    return found


def _fill(
    citation: Citation,
    resolution: _Resolution,
    when: datetime.datetime,
    columns: tuple[str, ...] = ("doi", "url", "title", "version", "csl", "bibtex"),
) -> None:
    for column in columns:
        value = getattr(resolution, column)
        if value is not None:
            setattr(citation, column, value)
    citation.resolved_at = when


def _apply_resolution(
    session: Session, citation: Citation, resolution: _Resolution, when: datetime.datetime | None = None
) -> Citation:
    """
    Store what a lookup found.

    A key that turns out to have a DOI is stored under ``doi:<doi>``, creating that row if needed,
    and its dataset and execution links move there.
    The row of the key keeps the DOI, as an alias
    (see ``_canonical_citation`` in [climate_ref.citations.store]).

    Parameters
    ----------
    session
        The session to use
    citation
        The citation that was looked up
    resolution
        What the lookup found
    when
        When it was looked up, now by default

    Returns
    -------
    :
        The row that now holds the citation
    """
    when = when or datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
    if not resolution.found:
        # Checked, so that it is only looked up again with --refresh
        citation.resolved_at = when
        return citation
    if resolution.doi is None or citation.key == doi_key(resolution.doi):
        _fill(citation, resolution, when)
        return citation
    target = get_or_create_citation(session, doi_key(resolution.doi), citation.kind)
    _fill(target, resolution, when)
    # The alias needs only the DOI to point to the target, and keeps a few details for reference
    _fill(citation, resolution, when, ("doi", "url", "title", "version"))
    session.flush()
    move_links(session, citation, target)
    return target


@define
class ResolveSummary:
    """What a run of :func:`resolve_citations` did."""

    looked_up: int = 0
    """Citations looked up."""

    with_doi: int = 0
    """Citations found with a DOI."""

    without_doi: int = 0
    """Citations found without a DOI, such as a CMIP7 record whose DOI is not minted yet."""

    not_found: int = 0
    """Citations the service has no record of yet."""

    merged: int = 0
    """Citations found with a DOI under another key, whose links moved to the row of the DOI."""

    unknown: int = 0
    """
    Citations there is no way to look up, such as reference data without a packaged citation
    whose files give no DOI.
    """

    failed: int = 0
    """Lookups that failed, such as on a timeout, which are tried again on the next run."""


def _select_unresolved(refresh: bool = False) -> Select[tuple[int, str, str | None]]:
    """
    Select the citations to look up: those never looked up, and with ``refresh`` those without a DOI.

    Each with its id, key and URL, which for software holds the DOI its provider declared.
    """
    condition: ColumnElement[bool] = Citation.resolved_at.is_(None)
    if refresh:
        condition = or_(condition, Citation.doi.is_(None))
    return select(Citation.id, Citation.key, Citation.url).where(condition).order_by(Citation.id)


def _software_dois(rows: Iterable[tuple[int, str, str | None]]) -> dict[int, str]:
    """
    Return the DOI declared for each software citation, by citation id.

    It is stored as the citation's URL, ``https://doi.org/<doi>``
    (see [climate_ref.citations.store.ingest_execution_citations]).
    """
    dois = {
        citation_id: normalise_doi(url) for citation_id, key, url in rows if key.startswith(_SOFTWARE_PREFIX)
    }
    return {citation_id: doi for citation_id, doi in dois.items() if doi is not None}


def _file_dois(session: Session, keys: Mapping[int, str]) -> dict[int, str]:
    """
    Return the DOI the files of each citation's datasets give, by citation id.

    Datasets of one key that give different DOIs are logged, and the most common DOI is used.

    Parameters
    ----------
    session
        The database session
    keys
        The citations to look up, their keys by id
    """
    rows = session.execute(
        select(dataset_citation.c.citation_id, dataset_citation.c.doi)
        .where(dataset_citation.c.doi.is_not(None))
        .order_by(dataset_citation.c.citation_id, dataset_citation.c.dataset_id)
    ).all()
    given: dict[int, list[str]] = {}
    for citation_id, doi in rows:
        if citation_id in keys:
            given.setdefault(citation_id, []).append(doi)
    chosen = {
        citation_id: most_common_doi(dois, f"The datasets of {keys[citation_id]}")
        for citation_id, dois in given.items()
    }
    return {citation_id: doi for citation_id, doi in chosen.items() if doi is not None}


def resolve_citations(  # noqa: PLR0913
    session: Session,
    *,
    refresh: bool = False,
    workers: int = _DEFAULT_WORKERS,
    timeout: _Timeout = _DEFAULT_TIMEOUT,
    session_factory: Callable[[], requests.Session] = _http_session,
    progress: Callable[[str, str], None] | None = None,
) -> ResolveSummary:
    """
    Look up every citation that has not been looked up yet.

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
        Also look up again the citations that were looked up but have no DOI,
        such as CMIP7 records whose DOI may have been minted since
    workers
        How many lookups run at once
    timeout
        Seconds to wait for each request, as for ``requests``
    session_factory
        Makes the HTTP session each worker thread uses
    progress
        Called with each key and the outcome, such as ``"doi"`` or ``"failed"``

    Returns
    -------
    :
        Counts of what was found
    """
    own_transactions = not session.in_transaction()
    rows = session.execute(_select_unresolved(refresh)).tuples().all()
    file_dois = _file_dois(session, {citation_id: key for citation_id, key, _ in rows})
    software_dois = _software_dois(rows)
    if own_transactions:
        # End the transaction the read began, so that each result is committed on its own
        session.commit()
    summary = ResolveSummary()
    local = threading.local()
    opened: list[requests.Session] = []
    lock = threading.Lock()

    def look_up(citation_id: int, key: str) -> _Resolution | None:
        http = getattr(local, "http", None)
        if http is None:
            http = local.http = session_factory()
            with lock:
                opened.append(http)
        return _resolve_key(http, key, timeout, file_dois.get(citation_id), software_dois.get(citation_id))

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(look_up, citation_id, key): (citation_id, key) for citation_id, key, _ in rows
            }
            for future in as_completed(futures):
                citation_id, key = futures[future]
                outcome = _store(session, summary, citation_id, key, future)
                if progress is not None:
                    progress(key, outcome)
    finally:
        for http in opened:
            http.close()
    return summary


def _store(  # noqa: PLR0911
    session: Session, summary: ResolveSummary, citation_id: int, key: str, future: Any
) -> str:
    """Store the result of one lookup, and count it."""
    try:
        resolution = future.result()
    except Exception as exc:
        logger.warning(f"Could not look up the citation {key}: {exc}")
        summary.failed += 1
        return "failed"
    if resolution is None:
        summary.unknown += 1
        return "unknown"
    summary.looked_up += 1
    try:
        with session.begin_nested() if session.in_transaction() else session.begin():
            citation = session.get(Citation, citation_id)
            if citation is None:  # Removed while it was looked up
                return "unknown"
            stored = _apply_resolution(session, citation, resolution)
            merged = stored.id != citation.id
    except Exception:
        logger.exception(f"Could not store the citation {key}")
        summary.failed += 1
        return "failed"
    if not resolution.found:
        summary.not_found += 1
        return "not found"
    if resolution.doi:
        summary.with_doi += 1
        summary.merged += int(merged)
        return "doi"
    summary.without_doi += 1
    return "no doi"

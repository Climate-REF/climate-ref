"""Looking up citations, against recorded responses of the live services."""

import datetime
import json
from pathlib import Path
from urllib.parse import unquote_plus

import pytest
import requests
from sqlalchemy import select

from climate_ref.citations.resolve import (
    _BIBTEX,
    _CMIP6_API_URL,
    _CMIP7_API_URL,
    _CSL_JSON,
    _DOI_URL,
    _NOT_FOUND,
    _USER_AGENT,
    _ZENODO_RECORDS_URL,
    _apply_resolution,
    _fetch_doi,
    _reference_data_citations,
    _Resolution,
    _resolve_cmip6,
    _resolve_cmip7,
    _resolve_key,
    _resolve_software,
    _zenodo_release_doi,
    resolve_citations,
)
from climate_ref.citations.store import (
    _link_dataset_citations,
    get_or_create_citation,
    ingest_execution_citations,
)
from climate_ref.models import Citation, dataset_citation, execution_citation
from climate_ref.models.dataset import CMIP6Dataset
from climate_ref_core.citations import (
    MODEL_DATA,
    REFERENCE_DATA,
    SOFTWARE,
    CitationEntry,
    _execution_citations,
    normalise_doi,
)

RECORDED = Path(__file__).parent / "recorded"
"""
Responses recorded from the live services on 2026-12-01, trimmed and without e-mail addresses.

The ESMValCore release, the RAPID dataset and the Handle records were recorded on 2026-12-09,
the ESMValTool, PMP and ilamb3 releases on 2026-12-10.
"""


def recorded_json(name):
    return json.loads((RECORDED / name).read_text(encoding="utf-8"))


def recorded_text(name):
    return (RECORDED / name).read_text(encoding="utf-8")


CMIP7_DOI_KEY = "CMIP.UKNCSP.UKCM2-0-LL.piControl"
CMIP7_DOI = "10.82965/byvk-wh18"
CMIP7_PLAIN_KEY = "CMIP.EC-Earth-Consortium.EC-Earth3-ESM-1-1.esm-hist"
CMIP6_DOI_KEY = "C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2"
CMIP6_DOI = "10.22033/esgf/cmip6.10736"
CMIP6_URL_KEY = "CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2"
WDC_URL = "https://www.wdc-climate.de/ui/cerarest/exportcmip6"
CLIMATE_REF_RELEASE_DOI = "10.5281/zenodo.24150257"
ESMVALCORE_RELEASE_DOI = "10.5281/zenodo.21367848"
ESMVALTOOL_RELEASE_DOI = "10.5281/zenodo.21029532"
PMP_RELEASE_DOI = "10.5281/zenodo.22313603"
ILAMB3_CONCEPT_DOI = "10.5281/zenodo.23890985"
REF_CONCEPT_DOI = "10.5281/zenodo.15103441"
RAPID_DOI = "10.5285/33826d6e-801c-b0a7-e063-7086abc0b9db"


def _cmip7_url(key):
    return f"{_CMIP7_API_URL}CMIP7.{key}?format=json"


def _cmip6_url(base, key):
    return f"{base}?input=CMIP6.{key}"


def add_doi(recorded, doi, name, *, csl=None):
    """Serve the recorded CSL-JSON and BibTeX of ``name`` for ``doi``, as doi.org does."""
    recorded.add(f"{_DOI_URL}{doi}", csl or recorded_json(f"csl_{name}.json"), accept=_CSL_JSON)
    recorded.add(f"{_DOI_URL}{doi}", recorded_text(f"bib_{name}.bib"), accept=_BIBTEX)


def add_cmip7(recorded, *, with_doi=True, plain=True):
    if with_doi:
        recorded.add(_cmip7_url(CMIP7_DOI_KEY), recorded_json("cmip7_with_doi.json"))
        add_doi(recorded, CMIP7_DOI, "10.82965_byvk-wh18")
    if plain:
        recorded.add(_cmip7_url(CMIP7_PLAIN_KEY), recorded_json("cmip7_without_doi.json"))


def add_cmip6(recorded):
    """The CMIP6 service redirects to its current address, as it does live."""
    for key, name in ((CMIP6_DOI_KEY, "cmip6_with_doi.json"), (CMIP6_URL_KEY, "cmip6_url_only.json")):
        recorded.add(
            _cmip6_url(_CMIP6_API_URL, key), status=302, headers={"Location": _cmip6_url(WDC_URL, key)}
        )
        recorded.add(_cmip6_url(WDC_URL, key), recorded_json(name))
    add_doi(recorded, CMIP6_DOI, "10.22033_ESGF_CMIP6.10736")


class TestDoi:
    def test_content_negotiation(self, http, recorded):
        add_doi(recorded, CMIP7_DOI, "10.82965_byvk-wh18")

        found = _fetch_doi(http, "https://doi.org/10.82965/BYVK-WH18")

        assert found.doi == CMIP7_DOI
        assert found.url == f"{_DOI_URL}{CMIP7_DOI}"
        assert found.title == "ESGF-NG CMIP7.CMIP.UKNCSP.UKCM2-0-LL.piControl version 1"
        assert found.csl["publisher"] == "STFC"
        assert found.bibtex.startswith("@misc{https://doi.org/10.82965/byvk-wh18,")
        accepts = [request.headers["Accept"] for request in recorded.requests]
        assert accepts == [_CSL_JSON, _BIBTEX]
        # The requests name climate-ref only
        assert {request.headers["User-Agent"] for request in recorded.requests} == {_USER_AGENT}
        assert _USER_AGENT.startswith("climate-ref/")

    def test_unknown_doi(self, http, recorded):
        recorded.add(f"{_DOI_URL}10.1/unknown", status=404, accept=_CSL_JSON)

        assert _fetch_doi(http, "10.1/unknown") == _NOT_FOUND

    def test_doi_key(self, http, recorded):
        add_doi(recorded, CMIP6_DOI, "10.22033_ESGF_CMIP6.10736")

        found = _resolve_key(http, f"doi:{CMIP6_DOI}")

        assert found.doi == CMIP6_DOI
        assert found.title == "MPI-M MPI-ESM1.2-LR model output prepared for CMIP6 C4MIP esm-1pctCO2"


class TestCMIP7:
    def test_record_with_doi(self, http, recorded):
        add_cmip7(recorded, plain=False)

        found = _resolve_cmip7(http, CMIP7_DOI_KEY)

        assert found.found
        assert found.doi == CMIP7_DOI
        assert found.version == "1"
        assert found.title == "ESGF-NG CMIP7.CMIP.UKNCSP.UKCM2-0-LL.piControl version 1"
        assert found.csl["publisher"] == "STFC"
        assert recorded.requests[0].url == _cmip7_url(CMIP7_DOI_KEY)

    def test_record_without_doi(self, http, recorded):
        add_cmip7(recorded, with_doi=False)

        found = _resolve_cmip7(http, CMIP7_PLAIN_KEY)

        title = f"CMIP7.{CMIP7_PLAIN_KEY}"
        assert found.found
        assert found.doi is None
        assert found.url == f"https://cmip7-citations.ceda.ac.uk/citation/{title}"
        assert found.title == title
        assert found.version == "1"
        assert found.csl["publisher"] == "STFC"
        assert found.csl["type"] == "dataset"
        assert found.csl["author"] == [{"family": "Support", "given": "Citation"}]
        # The record has no publication time yet
        assert "issued" not in found.csl
        assert found.bibtex.startswith(f"@misc{{cmip7:{CMIP7_PLAIN_KEY},")
        # Only the record was requested, not doi.org
        assert len(recorded.requests) == 1

    def test_authors_from_primary_and_contacts(self, http, recorded):
        record = recorded_json("cmip7_with_doi.json") | {
            "doi_url": "",
            "publication_timestamp": "2026-11-25T18:17:56Z",
        }
        recorded.add(_cmip7_url(CMIP7_DOI_KEY), record)

        found = _resolve_cmip7(http, CMIP7_DOI_KEY)

        assert found.doi is None
        assert found.csl["author"][0] == {"family": "Bodas-Salcedo", "given": "Alejandro"}
        assert found.csl["author"][1] == {"family": "Mizielinski", "given": "Matthew"}
        assert len(found.csl["author"]) == 1 + len(record["contacts"])
        assert found.csl["issued"] == {"date-parts": [[2026, 11, 25]]}

    def test_missing_record(self, http, recorded):
        recorded.add(_cmip7_url("CMIP.NOPE.NOPE.piControl"), "<html>Resource not found</html>", status=404)

        assert _resolve_cmip7(http, "CMIP.NOPE.NOPE.piControl") == _NOT_FOUND

    def test_outage_raises(self, http, recorded):
        recorded.add(_cmip7_url(CMIP7_DOI_KEY), "Bad gateway", status=502)

        with pytest.raises(requests.HTTPError):
            _resolve_cmip7(http, CMIP7_DOI_KEY)


class TestCMIP6:
    def test_doi_after_redirect(self, http, recorded):
        add_cmip6(recorded)

        found = _resolve_cmip6(http, CMIP6_DOI_KEY)

        assert found.doi == CMIP6_DOI
        assert found.title == "MPI-M MPI-ESM1.2-LR model output prepared for CMIP6 C4MIP esm-1pctCO2"
        assert [request.url for request in recorded.requests[:2]] == [
            _cmip6_url(_CMIP6_API_URL, CMIP6_DOI_KEY),
            _cmip6_url(WDC_URL, CMIP6_DOI_KEY),
        ]

    def test_url_only(self, http, recorded):
        add_cmip6(recorded)

        found = _resolve_cmip6(http, CMIP6_URL_KEY)

        assert found.found
        assert found.doi is None
        assert found.url == f"http://cera-www.dkrz.de/WDCC/meta/CMIP6/CMIP6.{CMIP6_URL_KEY}"
        assert found.title == "MPI-M MPI-ESM1.2-LR model output prepared for CMIP6 CDRMIP esm-1pctCO2"
        assert found.csl["author"][0] == {"family": "Brovkin", "given": "Victor"}
        assert found.csl["issued"] == {"date-parts": [[2019]]}
        assert found.csl["publisher"] == "Earth System Grid Federation"

    def test_missing(self, http, recorded):
        recorded.add(
            _cmip6_url(_CMIP6_API_URL, "CMIP.X.Y.historical"),
            {"error": "No such input available", "status": 404},
            status=404,
        )

        assert _resolve_cmip6(http, "CMIP.X.Y.historical") == _NOT_FOUND


class TestSoftwareAndReferenceData:
    """Software is looked up from the DOI its provider declared, stored as the citation's URL."""

    def test_release_doi_from_zenodo(self, http, recorded):
        recorded.add(_ZENODO_RECORDS_URL, recorded_json("zenodo_climate_ref_0.20.5.json"))
        add_doi(recorded, CLIMATE_REF_RELEASE_DOI, "10.5281_zenodo.15103441")

        found = _resolve_software(http, "climate-ref-esmvaltool==0.20.5", REF_CONCEPT_DOI)

        assert found.doi == CLIMATE_REF_RELEASE_DOI
        assert found.version == "0.20.5"
        assert found.title == "Rapid Evaluation Framework"
        query = recorded.requests[0].url
        assert "conceptrecid" in query
        assert "15103441" in query

    def test_project_doi_with_version(self, http, recorded):
        recorded.add(_ZENODO_RECORDS_URL, {"hits": {"total": 0, "hits": []}})
        add_doi(recorded, REF_CONCEPT_DOI, "10.5281_zenodo.15103441")

        found = _resolve_software(http, "climate-ref==0.1.0", REF_CONCEPT_DOI)

        # The project's DOI does not identify the version, so the citation gets none
        assert found.doi is None
        assert found.url == f"{_DOI_URL}{REF_CONCEPT_DOI}"
        assert found.version == "0.1.0"
        assert found.csl["version"] == "0.1.0"
        assert "version = {0.1.0}" in found.bibtex

    def test_software_without_a_declared_doi_stays_unresolved(self, http, recorded):
        assert _resolve_software(http, "some-tool==1.0", None) is None
        assert _resolve_key(http, "software:some-tool==1.0") is None
        assert recorded.requests == []

    def test_a_doi_that_is_not_zenodo_is_cited_with_the_version(self, http, recorded):
        """Only a Zenodo DOI names a concept whose releases can be searched."""
        add_doi(recorded, RAPID_DOI, RAPID_DOI.replace("/", "_"))

        found = _resolve_key(http, "software:some-tool==1.0", software_doi=RAPID_DOI)

        assert found.doi is None
        assert found.url == f"{_DOI_URL}{RAPID_DOI}"
        assert found.version == "1.0"
        assert [request.url for request in recorded.requests] == [f"{_DOI_URL}{RAPID_DOI}"] * 2

    @pytest.mark.parametrize(
        "credited, release, concept, title",
        [
            ("esmvalcore==2.15.0", ESMVALCORE_RELEASE_DOI, "3387139", "ESMValCore"),
            ("esmvaltool==2.15.0", ESMVALTOOL_RELEASE_DOI, "3401363", "ESMValTool"),
            ("pcmdi_metrics==4.2.1", PMP_RELEASE_DOI, "592790", "PCMDI Metrics Package"),
        ],
    )
    def test_tool_release_doi_from_zenodo(self, http, recorded, credited, release, concept, title):
        """The tools' releases are on Zenodo as ``v<version>``, matching the credited ``<version>``."""
        recorded.add(_ZENODO_RECORDS_URL, recorded_json(f"zenodo_{credited.replace('==', '_')}.json"))
        add_doi(recorded, release, release.replace("/", "_"))

        found = _resolve_key(http, f"software:{credited}", software_doi=f"10.5281/zenodo.{concept}")

        assert found.doi == release
        assert found.version == credited.partition("==")[2]
        assert found.title == title
        query = unquote_plus(recorded.requests[0].url)
        assert f'conceptrecid:"{concept}"' in query
        assert f'metadata.version:"v{found.version}"' in query

    def test_release_matches_with_or_without_a_v(self, http, recorded):
        hit = recorded_json("zenodo_pcmdi_metrics_4.2.1.json")["hits"]["hits"][0]
        other = {**hit, "doi": "10.5281/zenodo.1", "metadata": {"version": "4.2.10"}}
        recorded.add(_ZENODO_RECORDS_URL, {"hits": {"total": 2, "hits": [other, hit]}})

        # Zenodo has ``v4.2.1``: both spellings of the version find it, and only it
        assert _zenodo_release_doi(http, "592790", "4.2.1") == PMP_RELEASE_DOI
        assert _zenodo_release_doi(http, "592790", "v4.2.1") == PMP_RELEASE_DOI
        assert _zenodo_release_doi(http, "592790", "4.2") is None

    def test_ilamb3_without_a_release_cites_the_concept(self, http, recorded):
        """ilamb3 2026.6.15 has no release on Zenodo, so the project's concept is cited with the version."""
        recorded.add(_ZENODO_RECORDS_URL, recorded_json("zenodo_ilamb3_2026.6.15.json"))
        add_doi(recorded, ILAMB3_CONCEPT_DOI, ILAMB3_CONCEPT_DOI.replace("/", "_"))

        found = _resolve_software(http, "ilamb3==2026.6.15", ILAMB3_CONCEPT_DOI)

        assert found.doi is None
        assert found.url == f"{_DOI_URL}{ILAMB3_CONCEPT_DOI}"
        assert found.title == "ilamb3"
        assert found.version == "2026.6.15"
        assert found.csl["version"] == "2026.6.15"
        assert "version = {2026.6.15}" in found.bibtex
        assert 'conceptrecid:"23890985"' in unquote_plus(recorded.requests[0].url)

    def test_reference_data(self, http, recorded):
        add_doi(recorded, "10.1029/2002jd002670", "10.22033_ESGF_CMIP6.10736")

        found = _resolve_key(http, "obs:HadISST-1-1")

        assert found.doi == "10.1029/2002jd002670"
        assert _resolve_key(http, "obs:Not-Listed-1-0") is None
        assert _resolve_key(http, "unknown:key") is None


@pytest.mark.parametrize(
    "family, name, entry",
    [
        pytest.param(family, name, entry, id=f"{family}:{name}")
        for family, entries in _reference_data_citations().items()
        for name, entry in entries.items()
    ],
)
def test_packaged_citations_are_well_formed(family, name, entry):
    """Every packaged citation names a DOI (each checked at doi.org when added) or gives BibTeX."""
    assert set(entry) <= {"doi", "bibtex"}
    assert normalise_doi(entry.get("doi")) is not None or entry.get("bibtex")


def _citation(session, key, kind=MODEL_DATA, **values):
    citation = get_or_create_citation(session, key, kind, **values)
    session.flush()
    return citation


def _linked_keys(session, table, column, owner_id):
    return sorted(
        session.execute(
            select(Citation.key)
            .join(table, table.c.citation_id == Citation.id)
            .where(table.c[column] == owner_id)
        ).scalars()
    )


def _cmip6_dataset(session, activity_id):
    dataset = CMIP6Dataset(
        slug=f"CMIP6.{activity_id}.x",
        instance_id=f"CMIP6.{activity_id}.x",
        activity_id=activity_id,
        institution_id="MPI-M",
        source_id="MPI-ESM1-2-LR",
        experiment_id="esm-1pctCO2",
        member_id="r1i1p1f1",
        table_id="Amon",
        variable_id="tas",
        grid_label="gn",
        variant_label="r1i1p1f1",
        version="v20190815",
    )
    session.add(dataset)
    session.flush()
    _link_dataset_citations(session, dataset)
    return dataset


@pytest.fixture
def factory(http):
    return lambda: http


class TestResolveCitations:
    def test_resolves_and_reports(self, db, recorded, factory):
        add_cmip7(recorded)
        add_cmip6(recorded)
        recorded.add(_cmip7_url("CMIP.NOPE.NOPE.piControl"), status=404)
        recorded.add(_cmip7_url("CMIP.DOWN.DOWN.piControl"), status=503)
        recorded.add(_cmip7_url("CMIP.SLOW.SLOW.piControl"), error=requests.ConnectTimeout("timed out"))
        with db.session.begin():
            for key in (CMIP7_DOI_KEY, CMIP7_PLAIN_KEY, "CMIP.NOPE.NOPE.piControl"):
                _citation(db.session, f"cmip7:{key}")
            for key in ("CMIP.DOWN.DOWN.piControl", "CMIP.SLOW.SLOW.piControl"):
                _citation(db.session, f"cmip7:{key}")
            _citation(db.session, "obs:Not-Listed-1-0", REFERENCE_DATA)
            _cmip6_dataset(db.session, "C4MIP CDRMIP")

        summary = resolve_citations(db.session, session_factory=factory, workers=2)

        assert (summary.looked_up, summary.with_doi, summary.without_doi, summary.not_found) == (5, 2, 2, 1)
        assert (summary.merged, summary.unknown, summary.failed) == (2, 1, 2)
        with db.session.begin():
            rows = {c.key: c for c in db.session.execute(select(Citation)).scalars()}
            assert rows[f"doi:{CMIP7_DOI}"].version == "1"
            assert rows[f"doi:{CMIP7_DOI}"].resolved_at is not None
            # The key stays, as an alias of the DOI's row
            assert rows[f"cmip7:{CMIP7_DOI_KEY}"].doi == CMIP7_DOI
            plain = rows[f"cmip7:{CMIP7_PLAIN_KEY}"]
            assert plain.doi is None
            assert plain.resolved_at is not None
            assert plain.url.endswith(f"/citation/CMIP7.{CMIP7_PLAIN_KEY}")
            # Checked, but there is no record yet
            missing = rows["cmip7:CMIP.NOPE.NOPE.piControl"]
            assert missing.resolved_at is not None
            assert missing.doi is None
            assert missing.csl is None
            # Failures stay unresolved, to be tried again
            assert rows["cmip7:CMIP.DOWN.DOWN.piControl"].resolved_at is None
            assert rows["cmip7:CMIP.SLOW.SLOW.piControl"].resolved_at is None
            assert rows["obs:Not-Listed-1-0"].resolved_at is None
            # The two-activity CMIP6 dataset cites the C4MIP DOI and the CDRMIP landing page
            dataset_id = db.session.execute(select(CMIP6Dataset.id)).scalar_one()
            assert _linked_keys(db.session, dataset_citation, "dataset_id", dataset_id) == [
                f"cmip6:{CMIP6_URL_KEY}",
                f"doi:{CMIP6_DOI}",
            ]

    def test_refresh_upgrades_a_record_when_its_doi_is_minted(self, db, recorded, factory):
        record = recorded_json("cmip7_with_doi.json") | {"doi_url": ""}
        recorded.add(_cmip7_url(CMIP7_DOI_KEY), record)
        with db.session.begin():
            citation = _citation(db.session, f"cmip7:{CMIP7_DOI_KEY}")
            db.session.execute(execution_citation.insert().values(execution_id=1, citation_id=citation.id))

        first = resolve_citations(db.session, session_factory=factory)
        again = resolve_citations(db.session, session_factory=factory)
        # The DOI is minted
        add_cmip7(recorded, plain=False)
        refreshed = resolve_citations(db.session, session_factory=factory, refresh=True)

        assert (first.without_doi, again.looked_up, refreshed.with_doi) == (1, 0, 1)
        with db.session.begin():
            assert _linked_keys(db.session, execution_citation, "execution_id", 1) == [f"doi:{CMIP7_DOI}"]
            # Nothing is left to refresh
            assert resolve_citations(db.session, session_factory=factory, refresh=True).looked_up == 0

    def test_two_keys_with_the_same_doi_share_a_row(self, db):
        found = _Resolution(doi="10.1/same", title="Same", url="https://doi.org/10.1/same")
        with db.session.begin():
            first = _citation(db.session, "cmip6:A.I.S.e")
            second = _citation(db.session, "cmip6:B.I.S.e")
            for execution_id, citation in ((1, first), (2, second), (3, first), (3, second)):
                db.session.execute(
                    execution_citation.insert().values(execution_id=execution_id, citation_id=citation.id)
                )
            when = datetime.datetime(2026, 12, 1)
            target = _apply_resolution(db.session, first, found, when)
            again = _apply_resolution(db.session, second, found, when)

            assert target.id == again.id
            assert target.key == "doi:10.1/same"
            assert target.kind == MODEL_DATA
            for execution_id in (1, 2, 3):
                assert _linked_keys(db.session, execution_citation, "execution_id", execution_id) == [
                    "doi:10.1/same"
                ]

    def test_software_resolution_keeps_the_version(self, db, recorded, factory):
        recorded.add(_ZENODO_RECORDS_URL, {"hits": {"total": 0, "hits": []}})
        add_doi(recorded, REF_CONCEPT_DOI, "10.5281_zenodo.15103441")
        with db.session.begin():
            _citation(
                db.session,
                "software:climate-ref==0.1.0",
                SOFTWARE,
                version="0.1.0",
                url=f"{_DOI_URL}{REF_CONCEPT_DOI}",
            )

        summary = resolve_citations(db.session, session_factory=factory)

        assert summary.without_doi == 1
        with db.session.begin():
            citation = db.session.execute(select(Citation)).scalar_one()
            assert citation.version == "0.1.0"
            assert citation.doi is None
            assert citation.title == "Rapid Evaluation Framework"

    def test_software_from_citations_bib(self, db, recorded, factory):
        """
        The DOIs providers declare reach the resolver through the citations' URLs:
        a release on Zenodo is cited by its DOI, a version without one by the declared DOI,
        which ``--refresh`` searches again, and software without a declared DOI stays pending.
        """
        credited = {"esmvaltool==2.15.0", "ilamb3==2026.6.15", "some-tool==1.0"}
        declared = [
            CitationEntry.for_software("esmvaltool", doi="10.5281/zenodo.3401363"),
            CitationEntry.for_software("ilamb3", doi=ILAMB3_CONCEPT_DOI),
        ]
        zenodo = {
            "3401363": recorded_json("zenodo_esmvaltool_2.15.0.json"),
            "23890985": recorded_json("zenodo_ilamb3_2026.6.15.json"),
        }
        # Zenodo answers each concept's search with its recorded response
        recorded.routes[(_ZENODO_RECORDS_URL, None)] = lambda request: _json_response(
            request, next(body for concept, body in zenodo.items() if concept in unquote_plus(request.url))
        )
        add_doi(recorded, ESMVALTOOL_RELEASE_DOI, ESMVALTOOL_RELEASE_DOI.replace("/", "_"))
        add_doi(recorded, ILAMB3_CONCEPT_DOI, ILAMB3_CONCEPT_DOI.replace("/", "_"))
        with db.session.begin():
            ingest_execution_citations(db.session, 1, _execution_citations(credited, declared))

        summary = resolve_citations(db.session, session_factory=factory)
        refreshed = resolve_citations(db.session, session_factory=factory, refresh=True)

        assert (summary.with_doi, summary.without_doi, summary.unknown) == (1, 1, 1)
        # Only ilamb3 is looked up again; the unknown tool is still pending, and so also tried
        assert (refreshed.looked_up, refreshed.without_doi, refreshed.unknown) == (1, 1, 1)
        searches = [unquote_plus(r.url) for r in recorded.requests if r.url.startswith(_ZENODO_RECORDS_URL)]
        assert sum('conceptrecid:"23890985"' in search for search in searches) == 2
        with db.session.begin():
            rows = {c.key: c for c in db.session.execute(select(Citation)).scalars()}
            assert rows["software:esmvaltool==2.15.0"].doi == ESMVALTOOL_RELEASE_DOI
            ilamb3 = rows["software:ilamb3==2026.6.15"]
            assert (ilamb3.doi, ilamb3.version) == (None, "2026.6.15")
            assert ilamb3.url == f"{_DOI_URL}{ILAMB3_CONCEPT_DOI}"
            assert ilamb3.resolved_at is not None
            assert rows["software:some-tool==1.0"].url is None
            assert rows["software:some-tool==1.0"].resolved_at is None
            assert _linked_keys(db.session, execution_citation, "execution_id", 1) == [
                f"doi:{ESMVALTOOL_RELEASE_DOI}",
                "software:ilamb3==2026.6.15",
                "software:some-tool==1.0",
            ]


def _json_response(request, body):
    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(body).encode()
    response.headers["Content-Type"] = "application/json"
    response.url = request.url
    response.request = request
    return response


class TestDoiOfTheFiles:
    """Reference data without a packaged citation is cited by the DOI its files give."""

    def test_used_when_nothing_else_knows_the_key(self, http, recorded):
        add_doi(recorded, RAPID_DOI, f"{RAPID_DOI.replace('/', '_')}")

        found = _resolve_key(http, "obs:Not-Listed-1-0", file_doi=RAPID_DOI)

        assert found.doi == RAPID_DOI
        assert found.title.startswith("Atlantic meridional overturning circulation observed by the RAPID")

    def test_the_packaged_citation_takes_precedence(self, http, recorded):
        add_doi(recorded, "10.1029/2002jd002670", "10.22033_ESGF_CMIP6.10736")

        found = _resolve_key(http, "obs:HadISST-1-1", file_doi=RAPID_DOI)

        assert found.doi == "10.1029/2002jd002670"
        assert [request.url for request in recorded.requests] == [f"{_DOI_URL}10.1029/2002jd002670"] * 2

    def test_a_doi_that_doi_org_does_not_know_stays_unresolved(self, http, recorded, caplog):
        recorded.add(f"{_DOI_URL}10.5285/223b34a32dc5c945e0637086abc0f274", status=404, accept=_CSL_JSON)

        assert (
            _resolve_key(http, "obs:Not-Listed-1-0", file_doi="10.5285/223b34a32dc5c945e0637086abc0f274")
            is None
        )
        assert "which doi.org does not know" in caplog.text

    def test_not_used_for_keys_a_service_knows(self, http, recorded):
        recorded.add(_cmip7_url("CMIP.NOPE.NOPE.piControl"), status=404)

        assert _resolve_key(http, "cmip7:CMIP.NOPE.NOPE.piControl", file_doi=RAPID_DOI) == _NOT_FOUND

    def test_resolve_uses_the_most_common_doi_of_the_datasets(self, db, recorded, factory, caplog):
        add_doi(recorded, RAPID_DOI, f"{RAPID_DOI.replace('/', '_')}")
        with db.session.begin():
            citation = _citation(db.session, "obs:Not-Listed-1-0", REFERENCE_DATA)
            for dataset_id, doi in ((1, RAPID_DOI), (2, "10.1/other"), (3, RAPID_DOI), (4, None)):
                db.session.execute(
                    dataset_citation.insert().values(dataset_id=dataset_id, citation_id=citation.id, doi=doi)
                )

        summary = resolve_citations(db.session, session_factory=factory)

        assert (summary.looked_up, summary.with_doi, summary.merged, summary.unknown) == (1, 1, 1, 0)
        assert "The datasets of obs:Not-Listed-1-0 give different DOIs" in caplog.text
        with db.session.begin():
            rows = {c.key: c for c in db.session.execute(select(Citation)).scalars()}
            assert rows["obs:Not-Listed-1-0"].doi == RAPID_DOI
            assert rows[f"doi:{RAPID_DOI}"].kind == REFERENCE_DATA
            linked = db.session.execute(
                select(dataset_citation.c.dataset_id).where(
                    dataset_citation.c.citation_id == rows[f"doi:{RAPID_DOI}"].id
                )
            ).scalars()
            assert sorted(linked) == [1, 2, 3, 4]

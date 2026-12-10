"""Unit tests for :mod:`climate_ref_core.citations`."""

import json

import pandas as pd
import pytest

from climate_ref_core.citations import (
    CITATIONS_FILE,
    METHOD,
    MODEL_DATA,
    REFERENCE_DATA,
    SOFTWARE,
    CitationEntry,
    _execution_citations,
    _write_citations,
    bibtex_field,
    doi_key,
    merge_citations,
    normalise_doi,
    parse_citations,
    read_citations,
    split_bibtex,
    without_esgf_data,
)
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement, Diagnostic, ExecutionDefinition
from climate_ref_core.diagnostics import ExecutionResult as Result
from climate_ref_core.provenance import ExecutionProvenance, ProvenanceStep, ref_agent
from climate_ref_core.providers import DiagnosticProvider
from climate_ref_core.pycmec.output import CMECOutput, OutputCV

# The format ESMValTool writes next to each output: tab-indented fields, URL keys, bare years and months
ESMVALTOOL_BIBTEX = """@article{righi20gmd,
\tdoi = {10.5194/gmd-13-1179-2020},
\turl = {https://doi.org/10.5194/gmd-13-1179-2020},
\tyear = {2020},
\tmonth = mar,
\tpublisher = {Copernicus {GmbH}},
\tauthor = {Mattia Righi and Bouwe Andela and Bj"{o}rn Br"{o}tz},
\ttitle = {Earth System Model Evaluation Tool (ESMValTool) v2.0 -- technical overview},
\tjournal = {Geoscientific Model Development}
}

@misc{https://doi.org/10.22033/ESGF/CMIP6.7627,
\turl = {https://doi.org/10.22033/ESGF/CMIP6.7627},
\ttitle = {NCAR CESM2 model output prepared for CMIP6 CMIP historical},
\tpublisher = {Earth System Grid Federation},
\tyear = 2019,
\tauthor = {Danabasoglu, Gokhan},
\tdoi = {10.22033/ESGF/CMIP6.7627},
}
"""

# The format of ILAMB's reference files: upper case types, DOIs as URLs, quoted values
ILAMB_BIBTEX = """
@ARTICLE{Harris2014,
  author = {Harris, I., P.D. Jones, T.J. Osborn and D.H. Lister},
  title = {Updated high-resolution grids of monthly climatic observations - the CRU TS3.10 Dataset},
  doi = { https://doi.org/10.1002/joc.3711}
}
@ARTICLE{Wang2021a,
  author = "Yaoping Wang and Jiafu Mao",
  title = "Global Multi-layer Soil {M}oisture"
}
"""


class TestNormaliseDoi:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("10.5194/GMD-13-1179-2020", "10.5194/gmd-13-1179-2020"),
            ("https://doi.org/10.5194/gmd-13-1179-2020", "10.5194/gmd-13-1179-2020"),
            ("http://dx.doi.org/10.1002/joc.3711", "10.1002/joc.3711"),
            ("doi:10.1002/joc.3711", "10.1002/joc.3711"),
            (" https://doi.org/10.1002/joc.3711 ", "10.1002/joc.3711"),
            ("", None),
            (None, None),
            ("not a doi", None),
        ],
    )
    def test_normalise(self, value, expected):
        assert normalise_doi(value) == expected

    def test_doi_key_rejects_non_doi(self):
        with pytest.raises(ValueError, match="Not a DOI"):
            doi_key("nothing")


class TestSplitBibtex:
    def test_esmvaltool_format(self):
        entries = split_bibtex(ESMVALTOOL_BIBTEX)

        assert len(entries) == 2
        assert entries[0].startswith("@article{righi20gmd,")
        assert entries[0].endswith("}")
        assert entries[1].startswith("@misc{https://doi.org/10.22033/ESGF/CMIP6.7627,")

    def test_nested_braces_and_at_signs_stay_in_their_entry(self):
        text = "@misc{a, title = {An @misc{b, title} inside {braces}}}\n@misc{c, year = 2020}"

        entries = split_bibtex(text)

        assert entries == ["@misc{a, title = {An @misc{b, title} inside {braces}}}", "@misc{c, year = 2020}"]

    def test_unclosed_entry_ends_at_the_next(self):
        entries = split_bibtex("@misc{a, title = {never closed\n@misc{b, year = 2020}")

        assert entries == ["@misc{a, title = {never closed", "@misc{b, year = 2020}"]

    def test_comments_and_strings_are_skipped(self):
        text = '@comment{ignored}\n@string{jgr = "J. Geophys. Res."}\nsome text\n@book{k, year = 1}'

        assert split_bibtex(text) == ["@book{k, year = 1}"]

    def test_empty(self):
        assert split_bibtex("") == []
        assert split_bibtex("Just a sentence about data.") == []


class TestBibtexField:
    def test_fields_of_esmvaltool_entries(self):
        righi, cesm = split_bibtex(ESMVALTOOL_BIBTEX)

        assert bibtex_field(righi, "doi") == "10.5194/gmd-13-1179-2020"
        assert bibtex_field(righi, "month") == "mar"
        assert bibtex_field(righi, "publisher") == "Copernicus {GmbH}"
        assert bibtex_field(righi, "author").startswith("Mattia Righi")
        assert bibtex_field(cesm, "year") == "2019"
        assert bibtex_field(cesm, "missing") is None

    def test_quoted_values(self):
        _, wang = split_bibtex(ILAMB_BIBTEX)

        assert bibtex_field(wang, "author") == "Yaoping Wang and Jiafu Mao"
        assert bibtex_field(wang, "TITLE") == "Global Multi-layer Soil {M}oisture"

    def test_a_field_name_inside_another_is_not_matched(self):
        assert bibtex_field("@misc{k, bdoi = {x}, doi = {10.1/y}}", "doi") == "10.1/y"


class TestCitationEntry:
    def test_kind_is_added_once(self):
        (bibtex,) = split_bibtex("@article{k,\n  doi = {10.1/X}\n}")

        entry = CitationEntry.from_bibtex(bibtex, METHOD)
        again = CitationEntry.from_bibtex(entry.bibtex, REFERENCE_DATA)

        assert entry.field("refkind") == METHOD
        assert again.field("refkind") == REFERENCE_DATA
        assert again.bibtex.count("refkind") == 1
        assert again.key == "k"
        assert again.doi == "10.1/x"
        assert again.index_key == "doi:10.1/x"

    def test_entry_without_doi_keeps_its_key(self):
        _, wang = split_bibtex(ILAMB_BIBTEX)

        entry = CitationEntry.from_bibtex(wang, REFERENCE_DATA)

        assert entry.doi is None
        assert entry.index_key == "Wang2021a"
        assert entry.entry_type == "article"

    def test_from_doi(self):
        entry = CitationEntry.from_doi("https://doi.org/10.5194/GMD-17-3919-2024", METHOD)

        assert entry.key == "doi:10.5194/gmd-17-3919-2024"
        assert entry.field("url") == "https://doi.org/10.5194/gmd-17-3919-2024"
        assert entry.kind == METHOD

    def test_for_software(self):
        entry = CitationEntry.for_software("climate-ref==0.20.5")

        assert entry.entry_type == "software"
        assert entry.key == "software:climate-ref==0.20.5"
        assert entry.field("title") == "climate-ref"
        assert entry.field("version") == "0.20.5"
        assert entry.kind == SOFTWARE
        assert entry.index_key == entry.key
        assert entry.field("url") is None
        assert entry.software_doi is None

    def test_for_software_with_a_doi(self):
        """The software's DOI is its URL, so the entry stays keyed by name and version."""
        entry = CitationEntry.for_software("esmvaltool==2.15.0", doi="https://doi.org/10.5281/ZENODO.3401363")

        assert entry.field("url") == "https://doi.org/10.5281/zenodo.3401363"
        assert entry.software_doi == "10.5281/zenodo.3401363"
        assert entry.doi is None
        assert entry.index_key == "software:esmvaltool==2.15.0"
        assert parse_citations(entry.bibtex) == [entry]

    def test_for_software_needs_a_doi(self):
        with pytest.raises(ValueError, match="Not a DOI"):
            CitationEntry.for_software("esmvaltool", doi="not a doi")

    def test_only_software_has_a_software_doi(self):
        entry = CitationEntry.from_doi("10.5194/gmd-17-3919-2024", METHOD)

        assert entry.field("url") == "https://doi.org/10.5194/gmd-17-3919-2024"
        assert entry.software_doi is None

    def test_unknown_kind(self):
        with pytest.raises(ValueError, match="Unknown citation kind"):
            CitationEntry.from_bibtex("@misc{k, year = 1}", "paper")


class TestParseAndFilter:
    def test_esgf_entries_are_left_out(self):
        entries = parse_citations(ESMVALTOOL_BIBTEX)

        kept = without_esgf_data(entries)

        assert [entry.key for entry in entries] == ["righi20gmd", "https://doi.org/10.22033/ESGF/CMIP6.7627"]
        assert [entry.key for entry in kept] == ["righi20gmd"]

    def test_kind_is_read_back(self):
        entries = [
            CitationEntry.for_software("ilamb3==2026.6.15"),
            *parse_citations(ILAMB_BIBTEX, REFERENCE_DATA),
        ]

        parsed = parse_citations("".join(f"{entry.bibtex}\n" for entry in entries))

        assert [entry.kind for entry in parsed] == [SOFTWARE, REFERENCE_DATA, REFERENCE_DATA]
        assert parsed == entries

    def test_merge_keeps_the_first_of_each_doi_and_sorts(self):
        full = parse_citations(ESMVALTOOL_BIBTEX)[0]
        stub = CitationEntry.from_doi("10.5194/gmd-13-1179-2020", METHOD)
        data = CitationEntry.from_doi("10.1/data", MODEL_DATA)
        software = CitationEntry.for_software("esmvaltool==2.15.0")

        merged = merge_citations([data, full, stub, software, full])

        assert merged == [software, full, data]

    def test_write_and_read(self, tmp_path):
        entries = merge_citations(parse_citations(ILAMB_BIBTEX, REFERENCE_DATA))

        assert _write_citations(tmp_path / "out", entries) == CITATIONS_FILE
        assert read_citations(tmp_path / "out" / CITATIONS_FILE) == entries


class CitedDiagnostic(Diagnostic):
    name = "Cited"
    slug = "cited"
    data_requirements = (DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None),)

    def execute(self, definition):
        """No-op execute."""

    def build_execution_result(self, definition):
        """Unused."""


TOOL_DOI = "10.5281/zenodo.3401363"
REF_DOI = "10.5281/zenodo.15103441"

# What a provider passes: its tool's paper and the tool's software DOI
PROVIDER_CITATIONS = (
    CitationEntry.from_doi("10.1000/PROVIDER", METHOD),
    CitationEntry.for_software("tool", doi=TOOL_DOI),
)


@pytest.fixture
def definition(tmp_path):
    provider = DiagnosticProvider("Cited", "1.0")
    provider.register(CitedDiagnostic())
    datasets = ExecutionDatasetCollection(
        {
            SourceDatasetType.CMIP6: DatasetCollection(
                pd.DataFrame([{"instance_id": "CMIP6.tas", "path": str(tmp_path / "tas.nc")}]), "instance_id"
            )
        }
    )
    return ExecutionDefinition(
        diagnostic=provider.get("cited"),
        key="key",
        datasets=datasets,
        root_directory=tmp_path / "scratch",
        output_directory=tmp_path / "scratch" / "cited" / "key",
    )


def _bundles():
    output = CMECOutput.create_template()
    output["plots"] = {"plot.png": {"filename": "plot.png", "long_name": "plot", "description": ""}}
    return output, {"DIMENSIONS": {"json_structure": []}, "RESULTS": {}}


class TestExecutionCitations:
    def test_software_methods_and_extras(self):
        extra = [*parse_citations(ILAMB_BIBTEX, REFERENCE_DATA), *PROVIDER_CITATIONS]

        entries = _execution_citations({"tool==2.0", "climate-ref==1.0"}, extra)

        assert [(entry.index_key, entry.kind) for entry in entries] == [
            ("software:climate-ref==1.0", SOFTWARE),
            ("software:tool==2.0", SOFTWARE),
            ("doi:10.1000/provider", METHOD),
            ("Wang2021a", REFERENCE_DATA),
            ("doi:10.1002/joc.3711", REFERENCE_DATA),
        ]

    def test_declared_software_dois(self):
        """
        A software entry without a version gives its DOI to every credited version of that software,
        and is not cited itself; the REF's own software has the REF's DOI.
        """
        extra = [
            *PROVIDER_CITATIONS,
            # Names compare as Python distributions do
            CitationEntry.for_software("PCMDI-Metrics", doi="10.5281/zenodo.592790"),
            # Software that did not run is not cited
            CitationEntry.for_software("unused", doi="10.5281/zenodo.1"),
            # The first declaration wins, and one without a DOI declares nothing
            CitationEntry.for_software("tool", doi="10.5281/zenodo.2"),
            CitationEntry.for_software("other"),
        ]
        credited = {
            "tool==2.0",
            "tool==2.1",
            "tool",
            "pcmdi_metrics==4.2.1",
            "other==1.0",
            "climate-ref==1.0",
            "climate-ref-cited==1.0",
        }

        entries = _execution_citations(credited, extra)

        dois = {entry.index_key: entry.software_doi for entry in entries if entry.kind == SOFTWARE}
        assert dois == {
            "software:climate-ref-cited==1.0": REF_DOI,
            "software:climate-ref==1.0": REF_DOI,
            "software:other==1.0": None,
            "software:pcmdi_metrics==4.2.1": "10.5281/zenodo.592790",
            "software:tool": TOOL_DOI,
            "software:tool==2.0": TOOL_DOI,
            "software:tool==2.1": TOOL_DOI,
        }
        assert entries[-1].index_key == "doi:10.1000/provider"

    def test_written_with_the_result(self, definition):
        provenance = ExecutionProvenance(definition)
        provenance.add_step(ProvenanceStep(name="run", agent="climate-ref-cited==1.0", tools=["tool==2.0"]))
        output, metric = _bundles()

        result = Result.build_from_output_bundle(
            definition,
            cmec_output_bundle=output,
            cmec_metric_bundle=metric,
            provenance=provenance,
            citations=[*parse_citations(ESMVALTOOL_BIBTEX), *PROVIDER_CITATIONS],
        )

        bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
        assert bundle["provenance"][OutputCV.CITATIONS.value] == CITATIONS_FILE
        entries = read_citations(result.to_output_path(CITATIONS_FILE))
        keys = {entry.index_key for entry in entries}
        # The build step only repackages results, so the versions it ran are not credited twice
        software = {entry.index_key: entry.software_doi for entry in entries if entry.kind == SOFTWARE}
        assert software == {
            "software:climate-ref-cited==1.0": REF_DOI,
            f"software:{ref_agent()}": REF_DOI,
            "software:tool==2.0": TOOL_DOI,
        }
        assert {"doi:10.1000/provider", "doi:10.5194/gmd-13-1179-2020"} <= keys

    def test_failure_does_not_fail_the_result(self, definition, mocker):
        mocker.patch("climate_ref_core.diagnostics._write_citations", side_effect=OSError("disk full"))
        output, metric = _bundles()

        result = Result.build_from_output_bundle(
            definition, cmec_output_bundle=output, cmec_metric_bundle=metric
        )

        assert result.successful
        bundle = json.loads(result.to_output_path(result.output_bundle_filename).read_text())
        assert OutputCV.CITATIONS.value not in bundle["provenance"]
        # The provenance document does not depend on the citations
        assert OutputCV.PROV_DOCUMENT.value in bundle["provenance"]

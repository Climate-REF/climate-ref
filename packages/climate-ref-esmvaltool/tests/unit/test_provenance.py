from pathlib import Path

import pandas as pd
import pytest
from climate_ref_esmvaltool.provenance import (
    ESMVALTOOL_URI,
    esmvaltool_versions,
    read_esmvaltool_provenance,
    rename_esmvaltool_identifiers,
    staged_input_links,
)
from prov.identifier import Namespace

from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.provenance import DATASET, ExecutionProvenance, encode_local_name


def _esmvaltool(kind: str) -> Namespace:
    return Namespace(kind, f"{ESMVALTOOL_URI}{kind}")


def _document(*records: str) -> str:
    namespaces = " ".join(
        f'xmlns:{kind}="{ESMVALTOOL_URI}{kind}"' for kind in ("file", "task", "recipe", "software", "author")
    )
    return (
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        f'<prov:document {namespaces} xmlns:prov="http://www.w3.org/ns/prov#">\n'
        + "\n".join(records)
        + "\n</prov:document>\n"
    )


def test_staged_input_links():
    datasets = ExecutionDatasetCollection(
        {
            SourceDatasetType.CMIP6: DatasetCollection(
                pd.DataFrame(
                    {
                        "instance_id": [
                            "CMIP6.C4MIP CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.v1"
                        ],
                        "source_id": ["MPI-ESM1-2-LR"],
                        "path": ["/data/cmip6/tas_1.nc"],
                    }
                ),
                "instance_id",
            ),
            SourceDatasetType.obs4MIPs: DatasetCollection(
                pd.DataFrame(
                    {
                        "instance_id": ["obs4MIPs.NASA-JPL.AIRS-2-1.mon.ta.gn.v20201110"],
                        "source_id": ["AIRS-2-1"],
                        "path": ["/data/obs4mips/ta_1.nc"],
                    }
                ),
                "instance_id",
            ),
            SourceDatasetType.ESMValToolReference: DatasetCollection(
                pd.DataFrame(
                    {
                        "instance_id": ["esmvaltool-reference.OBS.CERES-EBAF.mon.rlut.Ed4.2"],
                        "path": ["/registry/ESMValTool/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc"],
                    }
                ),
                "instance_id",
            ),
        }
    )

    assert staged_input_links(datasets) == {
        "climate_data/CMIP6/C4MIP CDRMIP/MPI-M/MPI-ESM1-2-LR/esm-1pctCO2/r1i1p1f1/Amon/tas/gn/v1/tas_1.nc": (
            "/data/cmip6/tas_1.nc"
        ),
        "climate_data/obs4MIPs/AIRS-2-1/v20201110/ta_1.nc": "/data/obs4mips/ta_1.nc",
        "reference_data/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc": (
            "/registry/ESMValTool/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc"
        ),
    }


def test_rename_esmvaltool_identifiers(metric_definition):
    provenance = ExecutionProvenance(metric_definition)
    rename = rename_esmvaltool_identifiers(provenance)
    output = metric_definition.output_directory
    file = _esmvaltool("file")

    # A staged file, whose activity directory holds a space, is the file in the output directory
    staged = "climate_data/CMIP6/C4MIP CDRMIP/x.nc"
    assert rename(file[encode_local_name(f"{output}/{staged}")]) == provenance.id(staged)
    # An input file read in place is the dataset's file
    input_path = metric_definition.datasets[SourceDatasetType.CMIP6].datasets["path"].iloc[0]
    renamed_input = rename(file[encode_local_name(input_path)])
    assert renamed_input.namespace == DATASET
    assert renamed_input == provenance.input_files[input_path]
    # The recipe is the recipe the REF wrote
    assert rename(_esmvaltool("recipe")["recipe.yml"]) == provenance.id("recipe.yml")
    # Tasks and preprocessors are scoped to the execution
    assert rename(_esmvaltool("task")["diag/script1"]) == provenance.id("esmvaltool/task/diag/script1")
    assert rename(_esmvaltool("preprocessor")["pp"]) == provenance.id("esmvaltool/preprocessor/pp")
    # ESMValTool's run is named after its version, which becomes an agent instead
    run = _esmvaltool("software")[encode_local_name("esmvaltool==2.15.0")]
    assert rename(run) == provenance.id("esmvaltool/run")
    # Other identifiers keep their namespace
    author = _esmvaltool("author")[encode_local_name("Doe, Jane")]
    assert rename(author) == author
    # Strings lose the output directory, and other values are kept
    assert rename(f"{output}/executions/recipe/work/x.nc") == "executions/recipe/work/x.nc"
    assert rename(1.5) == 1.5


def test_read_esmvaltool_provenance_merges_and_encodes(tmp_path):
    shared = [
        '<prov:activity prov:id="software:esmvaltool==2.15.0"/>',
        '<prov:entity prov:id="file:/data/C4MIP CDRMIP/in &amp; out.nc"/>',
    ]
    for name in ("a", "b"):
        path = tmp_path / "work" / "diag" / "script1" / f"{name}_provenance.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            _document(
                *shared,
                f'<prov:entity prov:id="file:/out/{name}.nc"/>',
                "<prov:wasDerivedFrom>"
                f'<prov:generatedEntity prov:ref="file:/out/{name}.nc"/>'
                '<prov:usedEntity prov:ref="file:/data/C4MIP CDRMIP/in &amp; out.nc"/>'
                "</prov:wasDerivedFrom>",
            ),
            encoding="utf-8",
        )
    # Other XML files, and files outside work and plots, are not read
    (tmp_path / "work" / "diag" / "script1" / "other.xml").write_text("not xml", encoding="utf-8")
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "x_provenance.xml").write_text("not xml", encoding="utf-8")

    document = read_esmvaltool_provenance(tmp_path)

    assert document is not None
    records = list(document.get_records())
    # The shared activity and input are merged, so each appears once
    assert len(records) == len(set(records)) == 6
    identifiers = {record.identifier for record in records if record.identifier is not None}
    assert _esmvaltool("file")[encode_local_name("/data/C4MIP CDRMIP/in & out.nc")] in identifiers
    assert esmvaltool_versions(document) == ["2.15.0"]


def test_read_esmvaltool_provenance_without_documents(tmp_path):
    assert read_esmvaltool_provenance(tmp_path) is None


def test_read_esmvaltool_provenance_raises_for_a_broken_document(tmp_path):
    path = tmp_path / "plots" / "diag" / "script1" / "x_provenance.xml"
    path.parent.mkdir(parents=True)
    path.write_text("<prov:document", encoding="utf-8")
    with pytest.raises(Exception):
        read_esmvaltool_provenance(tmp_path)


def test_esmvaltool_versions_ignores_other_activities(tmp_path):
    path = Path(tmp_path) / "work" / "x_provenance.xml"
    path.parent.mkdir(parents=True)
    path.write_text(
        _document(
            '<prov:activity prov:id="task:diag/script1"/>',
            '<prov:activity prov:id="software:esmvaltool==2.15.0.dev47+gd7569120c"/>',
        ),
        encoding="utf-8",
    )
    document = read_esmvaltool_provenance(tmp_path)
    assert document is not None
    assert esmvaltool_versions(document) == ["2.15.0.dev47+gd7569120c"]

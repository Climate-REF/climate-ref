"""Tests of the provenance documents of PMP executions."""

import json
import shutil
from pathlib import Path

import pytest
from climate_ref_pmp import __version__
from climate_ref_pmp import provider as pmp_provider
from climate_ref_pmp.diagnostics import ENSO, AnnualCycle, ExtratropicalModesOfVariability
from climate_ref_pmp.diagnostics import annual_cycle as annual_cycle_module
from climate_ref_pmp.pmp_driver import pmp_versions

from climate_ref.solver import solve_executions
from climate_ref_core.citations import CITATIONS_FILE, METHOD, read_citations
from climate_ref_core.citations import SOFTWARE as SOFTWARE_KIND
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.provenance import (
    DATASET,
    PROVENANCE_DOCUMENT,
    REF,
    SOFTWARE,
    STEP_LOG,
    ExecutionProvenance,
    ProvenanceStep,
)

AGENT = f"climate-ref-pmp=={__version__}"

PMP_PROVENANCE = {
    "commandLine": "/home/secret-user/conda/bin/mean_climate_driver.py -p params.py",
    "conda": {"Platform": "secret-conda-platform"},
    "date": "2026-11-30 10:00:00",
    "openGL": {"GLX": {"client": {"vendor": "secret-gl-vendor"}}},
    "osAccess": False,
    "packages": {
        "PMP": "4.2.1",
        "PMPObs": "See 'References' key below, for detailed obs provenance information.",
        "cdat_info": None,
        "numpy": "2.5.3",
        "xarray": "2026.7.0",
    },
    "platform": {"Name": "secret-host", "OS": "secret-os", "Version": "secret-os-version"},
    "userId": "secret-user",
}


def _strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _assert_portable(document, *roots):
    leaked = [text for text in _strings(document) for root in roots if str(root) in text]
    assert not leaked
    for text in _strings(document):
        assert not text.startswith("/"), text
        assert " /" not in text, text


def _logged_steps(definition):
    lines = definition.to_output_path(STEP_LOG).read_text(encoding="utf-8").splitlines()
    return {step.name: step for step in (ProvenanceStep.from_record(json.loads(line)) for line in lines)}


def _associated(document, activity):
    return {
        association["prov:agent"]
        for association in document.get("wasAssociatedWith", {}).values()
        if association["prov:activity"] == activity
    }


class TestPMPVersions:
    def test_reads_only_versions(self):
        version, dependencies = pmp_versions(PMP_PROVENANCE)

        assert version == "4.2.1"
        assert dependencies == {"numpy": "2.5.3", "xarray": "2026.7.0"}

    @pytest.mark.parametrize("block", [None, {}, {"packages": None}, {"packages": {"PMP": None}}])
    def test_without_versions(self, block):
        assert pmp_versions(block) == (None, {})


@pytest.fixture
def annual_cycle_run(mocker, solved_definition_factory):
    """Run the annual cycle with PMP's commands mocked, and build its result."""
    diagnostic = AnnualCycle()
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    output_dir = definition.output_directory
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = definition.datasets[SourceDatasetType.CMIP6].datasets
    variable_id = datasets["variable_id"].unique()[0]
    source_id = datasets["source_id"].unique()[0]
    stem = f"{variable_id}_{source_id}_historical_r1i1p1f1_clims.198101-200512"
    climatology = f"{stem}.AC.v{diagnostic.version}.nc"
    plot = f"{variable_id}/{variable_id}_{source_id}_r1i1p1f1_interpolated_regrid2_global_AC_basicTest.png"
    cmec_file = output_dir / f"{variable_id}_cmec.json"

    def fake_run(cmd):
        if cmd[0] == "pcmdi_compute_climatologies.py":
            (output_dir / climatology).write_text("climatology")
        else:
            (output_dir / plot).parent.mkdir(parents=True, exist_ok=True)
            (output_dir / plot).write_text("plot")
            cmec_file.write_text(
                json.dumps(
                    {
                        "DIMENSIONS": {
                            "json_structure": ["region", "statistic"],
                            "region": {"global": {}},
                            "statistic": {"rmse": {}},
                        },
                        "RESULTS": {"global": {"rmse": 1.0}},
                        "provenance": PMP_PROVENANCE,
                    }
                )
            )

    mocker.patch.object(pmp_provider, "run", side_effect=fake_run)
    mocker.patch.object(annual_cycle_module, "transform_results_files", return_value=([cmec_file], []))
    build_provenance = mocker.spy(annual_cycle_module, "build_pmp_provenance")

    diagnostic.execute(definition)
    result = diagnostic.build_execution_result(definition)
    assert result.successful
    return {
        "definition": definition,
        "climatology": climatology,
        "plot": plot,
        "cmec_file": cmec_file,
        "provenance": build_provenance.spy_return,
    }


def test_annual_cycle_steps(annual_cycle_run):
    definition = annual_cycle_run["definition"]
    climatology = annual_cycle_run["climatology"]
    datasets = definition.datasets[SourceDatasetType.CMIP6].datasets

    steps = _logged_steps(definition)
    assert list(steps) == ["compute-climatology", "compute-metrics"]
    reference_files = [
        str(path) for path in definition.datasets[SourceDatasetType.PMPClimatology].datasets["path"]
    ]
    assert steps["compute-climatology"].generated == [climatology]
    assert steps["compute-climatology"].used == [
        *(str(path) for path in datasets["path"]),
        f"package:{AGENT}/params/pmp_param_annualcycle_1-clims.py",
    ]
    assert steps["compute-metrics"].used == [
        climatology,
        *reference_files,
        "obs_dict.json",
        f"package:{AGENT}/params/pmp_param_annualcycle_2-metrics.py",
    ]
    assert sorted(steps["compute-metrics"].generated) == sorted(
        [annual_cycle_run["cmec_file"].name, annual_cycle_run["plot"]]
    )


def test_annual_cycle_document(annual_cycle_run, tmp_path):
    definition = annual_cycle_run["definition"]
    climatology = annual_cycle_run["climatology"]
    reference_files = [
        str(path) for path in definition.datasets[SourceDatasetType.PMPClimatology].datasets["path"]
    ]
    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    provenance = annual_cycle_run["provenance"]
    assert isinstance(provenance, ExecutionProvenance)
    climatology_id = str(provenance.id(climatology))
    climatology_step = str(provenance.id("ref/compute-climatology"))
    metrics_step = str(provenance.id("ref/compute-metrics"))

    generations = document["wasGeneratedBy"].values()
    assert {"prov:entity": climatology_id, "prov:activity": climatology_step} in [
        {key: value for key, value in generation.items() if key in ("prov:entity", "prov:activity")}
        for generation in generations
    ]
    used_by_metrics = {
        usage["prov:entity"] for usage in document["used"].values() if usage["prov:activity"] == metrics_step
    }
    assert climatology_id in used_by_metrics
    assert str(provenance.id("obs_dict.json")) in used_by_metrics
    assert str(SOFTWARE[f"package/{AGENT}/params/pmp_param_annualcycle_2-metrics.py"]) in used_by_metrics
    for path in reference_files:
        assert str(provenance.reference(path)) in used_by_metrics
        assert provenance.reference(path).namespace == DATASET

    # PMP is credited on the metrics step, with the versions of its libraries
    pmp = str(SOFTWARE["pcmdi_metrics==4.2.1"])
    assert pmp in _associated(document, metrics_step)
    assert pmp not in _associated(document, climatology_step)
    assert "pcmdi_metrics==4.2.1" in provenance.credited
    agent = document["agent"][pmp]
    assert agent[str(REF["dependency/numpy"])] == "2.5.3"
    assert agent[str(REF["dependency/xarray"])] == "2026.7.0"

    # Nothing about the user, the host or the graphics is copied
    text = json.dumps(document)
    for secret in ("secret-user", "secret-host", "secret-os", "secret-gl-vendor", "secret-conda-platform"):
        assert secret not in text
    for key in ("userId", "platform", "openGL", "conda", "PMPObs", "cdat_info"):
        assert key not in text
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)


def test_annual_cycle_citations(annual_cycle_run):
    """The citations credit PMP at the version that ran, the wrappers and the PMP paper."""
    definition = annual_cycle_run["definition"]

    entries = {entry.index_key: entry for entry in read_citations(definition.to_output_path(CITATIONS_FILE))}

    assert entries["software:pcmdi_metrics==4.2.1"].kind == SOFTWARE_KIND
    assert entries["software:pcmdi_metrics==4.2.1"].field("version") == "4.2.1"
    assert entries[f"software:{AGENT}"].kind == SOFTWARE_KIND
    assert entries["doi:10.5194/gmd-17-3919-2024"].kind == METHOD


def test_annual_cycle_provenance_failure_falls_back(mocker, solved_definition_factory):
    diagnostic = AnnualCycle()
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    output_dir = definition.output_directory
    output_dir.mkdir(parents=True, exist_ok=True)
    cmec_file = output_dir / "ts_cmec.json"
    cmec_file.write_text(
        json.dumps(
            {
                "DIMENSIONS": {
                    "json_structure": ["region", "statistic"],
                    "region": {"global": {}},
                    "statistic": {"rmse": {}},
                },
                "RESULTS": {"global": {"rmse": 1.0}},
                "provenance": PMP_PROVENANCE,
            }
        )
    )
    mocker.patch.object(annual_cycle_module, "transform_results_files", return_value=([cmec_file], []))
    mocker.patch("climate_ref_pmp.pmp_driver.pmp_versions", side_effect=ValueError("unreadable"))

    result = diagnostic.build_execution_result(definition)

    assert result.successful
    # The default document, without PMP's version
    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    assert "pcmdi_metrics" not in json.dumps(document)
    assert any(name.endswith("ref/build-result") for name in document["activity"])


def test_variability_modes_command_is_portable(
    data_catalog, config, mocker, pdo_example_dir, provider, tmp_path
):
    diagnostic = ExtratropicalModesOfVariability("PDO")
    diagnostic.provider = provider
    execution = next(solve_executions(data_catalog=data_catalog, diagnostic=diagnostic, provider=provider))
    definition = execution.build_execution_definition(output_root=config.paths.scratch)

    def mock_run_fn(cmd, *args, **kwargs):
        shutil.copytree(pdo_example_dir, definition.output_directory)

    mocker.patch.object(provider, "run", autospec=True, spec_set=True, side_effect=mock_run_fn)
    result = diagnostic.run(definition)
    assert result.successful

    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    (run,) = [
        activity
        for identifier, activity in document["activity"].items()
        if identifier.endswith("ref/run-provider")
    ]
    command = run[str(REF["command"])]
    assert f"-p package:{AGENT}/params/pmp_param_MoV-ts.py" in command
    assert "--results_dir . " in command
    assert "--modpath ref-dataset:" in command
    assert "--reference_data_path ref-dataset:" in command
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)


def test_enso_command_is_portable(mocker, solved_definition_factory, tmp_path):
    diagnostic = ENSO("ENSO_tel")
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    definition.output_directory.mkdir(parents=True, exist_ok=True)
    mocker.patch.object(pmp_provider, "run")

    diagnostic.execute(definition)

    provenance = ExecutionProvenance(definition)
    provenance.add_logged_steps()
    provenance.write()
    document = json.loads(definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8"))
    command = document["activity"][str(provenance.id("ref/run-provider"))][str(REF["command"])]
    assert command.startswith(f"python package:{AGENT}/drivers/enso_driver.py ")
    assert command.endswith("--output_directory .")
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)


def test_provenance_roots_name_the_climatology_registry():
    roots = pmp_provider.provenance_roots()
    data_root = dataset_registry_manager["pmp-climatology"].abspath
    assert roots[f"{data_root}/"] == "registry:pmp-climatology/"
    assert roots[f"{Path(annual_cycle_module.__file__).parents[1]}/"] == f"package:{AGENT}/"

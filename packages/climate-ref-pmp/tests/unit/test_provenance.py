"""Tests of the provenance documents of PMP executions."""

import json
import shutil
from pathlib import Path

import attrs
import pytest
from climate_ref_pmp import __version__
from climate_ref_pmp import provider as pmp_provider
from climate_ref_pmp.diagnostics import ENSO, AnnualCycle, ExtratropicalModesOfVariability
from climate_ref_pmp.diagnostics import annual_cycle as annual_cycle_module
from climate_ref_pmp.diagnostics import enso as enso_module
from climate_ref_pmp.pmp_driver import PMP_CITATIONS, _pmp_versions, build_pmp_provenance

from climate_ref.solver import solve_executions
from climate_ref_core.citations import CITATIONS_FILE, METHOD, read_citations
from climate_ref_core.citations import SOFTWARE as SOFTWARE_KIND
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.provenance import (
    Attribute,
    ExecutionProvenance,
    Ns,
    OutputFile,
    Parameter,
    ProvenanceStep,
    ToolActivity,
)
from climate_ref_core.pycmec.output import CMECOutput
from climate_ref_core.software_environment import SoftwareEnvironment

AGENT = f"climate-ref-pmp=={__version__}"

ENVIRONMENT = SoftwareEnvironment(
    reference="software:conda/pmp-0123abcd",
    platform="linux-64",
    python="3.10.10",
    packages={"pcmdi_metrics": "4.2.1", "numpy": "2.5.3", "python": "3.10.10"},
    selected=("numpy", "pcmdi_metrics", "python"),
)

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
    lines = definition.to_output_path(OutputFile.STEP_LOG).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    return {
        step.name: step
        for step in (ProvenanceStep.from_record(record) for record in records if "name" in record)
    }


def _types(document, identifier):
    types = document["entity"][identifier].get("prov:type", [])
    return {value["$"] for value in (types if isinstance(types, list) else [types])}


def _activity(document, label):
    """The identifier of the activity with a label, which is the label in the run's activities."""
    (identifier,) = [
        name for name, activity in document["activity"].items() if activity["prov:label"] == label
    ]
    assert identifier == f"ref-activity:{label}"
    return identifier


def _associated(document, activity):
    return {
        association["prov:agent"]
        for association in document.get("wasAssociatedWith", {}).values()
        if association["prov:activity"] == activity
    }


class TestPMPVersions:
    def test_reads_only_versions(self):
        version, dependencies = _pmp_versions(PMP_PROVENANCE)

        assert version == "4.2.1"
        assert dependencies == {"numpy": "2.5.3", "xarray": "2026.7.0"}

    @pytest.mark.parametrize("block", [None, {}, {"packages": None}, {"packages": {"PMP": None}}])
    def test_without_versions(self, block):
        assert _pmp_versions(block) == (None, {})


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
            # PMP also draws the climatology, which the metrics driver does not read
            (output_dir / climatology).with_suffix(".png").write_text("figure")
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
    mocker.patch.object(pmp_provider, "software_environment", return_value=ENVIRONMENT)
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
    # Each REF step records its command and made one call into a PMP driver
    assert steps["compute-climatology"].parameters["command"].startswith("pcmdi_compute_climatologies.py ")
    assert (steps["compute-climatology"].used, steps["compute-climatology"].generated) == ([], [])
    (climatology_run,) = steps["compute-climatology"].activities
    assert climatology_run.name == "pmp/pcmdi_compute_climatologies"
    assert climatology_run.tools == ["pcmdi_metrics==4.2.1"]
    assert climatology_run.environment == "software:conda/pmp-0123abcd"
    figure = Path(climatology).with_suffix(".png").name
    assert sorted(climatology_run.generated) == sorted([climatology, figure])
    assert climatology_run.used == [
        *(str(path) for path in datasets["path"]),
        f"package:{AGENT}/params/pmp_param_annualcycle_1-clims.py",
    ]
    # The REF writes obs_dict.json for the metrics driver
    assert steps["compute-metrics"].generated == ["obs_dict.json"]
    (metrics_run,) = steps["compute-metrics"].activities
    assert metrics_run.name == "pmp/mean_climate_driver"
    assert metrics_run.used == [
        climatology,
        *reference_files,
        "obs_dict.json",
        f"package:{AGENT}/params/pmp_param_annualcycle_2-metrics.py",
    ]
    assert sorted(metrics_run.generated) == sorted(
        [annual_cycle_run["cmec_file"].name, annual_cycle_run["plot"]]
    )


def test_annual_cycle_metrics_read_data_not_figures(annual_cycle_run):
    climatology = annual_cycle_run["climatology"]
    provenance = annual_cycle_run["provenance"]
    document = json.loads(
        annual_cycle_run["definition"]
        .to_output_path(OutputFile.PROVENANCE_DOCUMENT)
        .read_text(encoding="utf-8")
    )
    metrics_run = _activity(document, "pmp/mean_climate_driver")
    used_by_metrics = {
        usage["prov:entity"] for usage in document["used"].values() if usage["prov:activity"] == metrics_run
    }
    parameters = str(Ns.PACKAGE[f"{AGENT}/params/pmp_param_annualcycle_2-metrics.py"])

    # The driver read the climatology, not the figure PMP drew of it
    assert str(provenance.id(climatology)) in used_by_metrics
    assert str(provenance.id(Path(climatology).with_suffix(".png").as_posix())) not in used_by_metrics
    # Outputs derive from the data the driver read, not from its parameter file, which it also used
    assert parameters in used_by_metrics
    plot_sources = {
        derivation["prov:usedEntity"]
        for derivation in document["wasDerivedFrom"].values()
        if derivation["prov:generatedEntity"] == str(provenance.id(annual_cycle_run["plot"]))
    }
    assert str(provenance.id(climatology)) in plot_sources
    assert not any(source.startswith("ref-package:") for source in plot_sources)


def test_annual_cycle_document(annual_cycle_run, tmp_path):
    definition = annual_cycle_run["definition"]
    climatology = annual_cycle_run["climatology"]
    reference_files = [
        str(path) for path in definition.datasets[SourceDatasetType.PMPClimatology].datasets["path"]
    ]
    document = json.loads(
        definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
    )
    provenance = annual_cycle_run["provenance"]
    assert isinstance(provenance, ExecutionProvenance)
    climatology_id = str(provenance.id(climatology))
    climatology_step = _activity(document, "ref/compute-climatology")
    metrics_step = _activity(document, "ref/compute-metrics")
    climatology_run = _activity(document, "pmp/pcmdi_compute_climatologies")
    metrics_run = _activity(document, "pmp/mean_climate_driver")
    # Each driver run was started by the REF step that ran its command
    assert {(c["prov:activity"], c["prov:starter"]) for c in document["wasStartedBy"].values()} == {
        (climatology_run, climatology_step),
        (metrics_run, metrics_step),
    }
    assert "wasInformedBy" not in document

    generations = [
        {key: value for key, value in generation.items() if key in ("prov:entity", "prov:activity")}
        for generation in document["wasGeneratedBy"].values()
    ]
    assert {"prov:entity": climatology_id, "prov:activity": climatology_run} in generations
    assert {"prov:entity": str(provenance.id("obs_dict.json")), "prov:activity": metrics_step} in generations
    used_by_metrics = {
        usage["prov:entity"] for usage in document["used"].values() if usage["prov:activity"] == metrics_run
    }
    assert climatology_id in used_by_metrics
    assert str(provenance.id("obs_dict.json")) in used_by_metrics
    # Both drivers ran in the conda environment
    environment = str(Ns.SOFTWARE["conda/pmp-0123abcd"])
    assert environment in used_by_metrics
    assert json.loads(document["entity"][environment]["ref:packages"]["$"])["pcmdi_metrics"] == "4.2.1"
    assert str(Ns.PACKAGE[f"{AGENT}/params/pmp_param_annualcycle_2-metrics.py"]) in used_by_metrics
    for path in reference_files:
        assert str(provenance.reference(path)) in used_by_metrics
        # The climatology of the reference is a dataset of the REF's registry, not ESGF
        assert provenance.reference(path).namespace == Ns.REGISTRY
        assert _types(document, str(provenance.reference(path))) == set()
    # The climatology PMP computed on the way to the metrics is not typed by its role:
    # that one driver generated it and the other used it says it
    assert _types(document, climatology_id) == set()

    # PMP is credited on its driver runs, with the versions of its libraries, and the REF on its steps
    pmp = str(Ns.SOFTWARE["pcmdi_metrics==4.2.1"])
    assert _associated(document, metrics_run) == _associated(document, climatology_run) == {pmp}
    assert pmp not in _associated(document, climatology_step) | _associated(document, metrics_step)
    assert "pcmdi_metrics==4.2.1" in provenance.credited
    agent = document["agent"][pmp]
    assert agent["ref:software_name"] == "pcmdi_metrics"
    assert agent["ref:software_version"] == "4.2.1"
    dependencies = agent[str(Attribute.DEPENDENCIES)]
    assert dependencies["type"] == "rdf:JSON"
    assert json.loads(dependencies["$"]) == {"numpy": "2.5.3", "xarray": "2026.7.0"}

    # Every REF step follows the diagnostic's plan and records the run
    plan = f"ref-diagnostic:pmp/{definition.diagnostic.slug}@{definition.diagnostic.version}"
    assert document["entity"][plan]["ref:diagnostic"] == definition.diagnostic.slug
    for step in (climatology_step, metrics_step, _activity(document, "ref/build-result")):
        assert document["activity"][step]["ref:run"] == str(provenance.run_uuid)
        assert document["activity"][step]["ref:output_fragment"] == definition.output_fragment().as_posix()
        assert {
            association.get("prov:plan")
            for association in document["wasAssociatedWith"].values()
            if association["prov:activity"] == step
        } == {plan, None}
    assert climatology_id == f"ref-entity:{climatology}"
    assert provenance.id(climatology).uri.startswith(
        f"https://climate-ref.org/id/execution/{provenance.run_uuid}/"
    )

    # Nothing about the user, the host or the graphics is copied
    text = json.dumps(document)
    for secret in ("secret-user", "secret-host", "secret-os", "secret-gl-vendor", "secret-conda-platform"):
        assert secret not in text
    for key in ("userId", "platform", "openGL", "conda", "PMPObs", "cdat_info"):
        # As a key of its own: the environment's platform is ``ref:platform``
        assert f'"{key}"' not in text
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)


PMP_PAPER = "doi:10.5194/gmd-17-3919-2024"


def test_pmp_citations():
    """PMP passes its paper and its software DOI, the concept DOI of PMP on Zenodo."""
    assert {(entry.index_key, entry.kind, entry.software_doi) for entry in PMP_CITATIONS} == {
        (PMP_PAPER, METHOD, None),
        ("software:pcmdi_metrics", SOFTWARE_KIND, "10.5281/zenodo.592790"),
    }


def test_annual_cycle_citations(annual_cycle_run):
    """
    The citations credit PMP at the version that ran, with PMP's software DOI,
    the wrappers with the REF's, and the PMP paper.
    """
    definition = annual_cycle_run["definition"]

    entries = {entry.index_key: entry for entry in read_citations(definition.to_output_path(CITATIONS_FILE))}

    assert entries["software:pcmdi_metrics==4.2.1"].kind == SOFTWARE_KIND
    assert entries["software:pcmdi_metrics==4.2.1"].field("version") == "4.2.1"
    assert entries["software:pcmdi_metrics==4.2.1"].software_doi == "10.5281/zenodo.592790"
    assert entries[f"software:{AGENT}"].kind == SOFTWARE_KIND
    assert entries[f"software:{AGENT}"].software_doi == "10.5281/zenodo.15103441"
    assert entries[PMP_PAPER].kind == METHOD
    # The software DOI is given to the version that ran, and not cited on its own
    assert "software:pcmdi_metrics" not in entries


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
    mocker.patch("climate_ref_pmp.pmp_driver._pmp_versions", side_effect=ValueError("unreadable"))

    result = diagnostic.build_execution_result(definition)

    assert result.successful
    # The default document, without PMP's version
    document = json.loads(
        definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
    )
    assert "pcmdi_metrics" not in json.dumps(document)
    _activity(document, "ref/build-result")


def test_variability_modes_command_is_portable(
    data_catalog, config, mocker, pdo_example_dir, provider, tmp_path
):
    diagnostic = ExtratropicalModesOfVariability("PDO")
    diagnostic.provider = provider
    execution = next(solve_executions(data_catalog=data_catalog, diagnostic=diagnostic, provider=provider))
    definition = execution.build_execution_definition(output_root=config.paths.scratch)

    def mock_run_fn(cmd, *args, **kwargs):
        shutil.copytree(pdo_example_dir, definition.output_directory, dirs_exist_ok=True)

    mocker.patch.object(provider, "run", autospec=True, spec_set=True, side_effect=mock_run_fn)
    result = diagnostic.run(definition)
    assert result.successful

    document = json.loads(
        definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
    )
    run = document["activity"][_activity(document, "ref/run-provider")]
    _activity(document, "pmp/variability_modes_driver")
    command = run[str(Ns.PARAMETER[Parameter.COMMAND])]
    assert f"-p package:{AGENT}/params/pmp_param_MoV-ts.py" in command
    assert "--results_dir . " in command
    assert "--modpath esgf:CMIP6." in command
    # obs4REF data stands in for obs4MIPs, but is served from the REF's registry rather than ESGF
    assert "--reference_data_path registry:obs4ref/obs4REF." in command
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)
    citations = {entry.index_key for entry in read_citations(definition.to_output_path(CITATIONS_FILE))}
    assert PMP_PAPER in citations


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
    document = json.loads(
        definition.to_output_path(OutputFile.PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
    )
    command = document["activity"][str(provenance.steps["run-provider"])][
        str(Ns.PARAMETER[Parameter.COMMAND])
    ]
    assert command.startswith(f"python package:{AGENT}/drivers/enso_driver.py ")
    assert provenance.document.get_record(provenance.activity_id("pmp/enso_driver"))
    assert command.endswith("--output_directory .")
    _assert_portable(document, tmp_path, Path.home(), definition.output_directory)


def test_enso_citations(mocker, solved_definition_factory):
    """ENSO results cite the PMP paper too."""
    diagnostic = ENSO("ENSO_tel")
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    definition.output_directory.mkdir(parents=True, exist_ok=True)
    datasets = definition.datasets[SourceDatasetType.CMIP6].datasets
    name = "_".join(datasets[facet].unique()[0] for facet in ("source_id", "experiment_id", "member_id"))
    (definition.output_directory / f"ENSO_tel_{name}_cmec.json").write_text("{}")
    metric = mocker.MagicMock()
    metric.remove_dimensions.return_value.prepend_dimensions.return_value = {
        "DIMENSIONS": {"json_structure": []},
        "RESULTS": {},
    }
    output = CMECOutput.create_template()
    mocker.patch.object(enso_module, "process_json_result", return_value=(output, metric))

    result = diagnostic.build_execution_result(definition)

    assert result.successful
    citations = {entry.index_key for entry in read_citations(definition.to_output_path(CITATIONS_FILE))}
    assert PMP_PAPER in citations


def test_provenance_roots_name_the_climatology_registry():
    roots = pmp_provider._provenance_roots()
    data_root = dataset_registry_manager["pmp-climatology"].abspath
    assert roots[f"{data_root}/"] == "registry:pmp-climatology/"
    assert roots[f"{Path(annual_cycle_module.__file__).parents[1]}/"] == f"package:{AGENT}/"


@pytest.mark.parametrize("diagnostic", pmp_provider.diagnostics(), ids=lambda diagnostic: diagnostic.slug)
def test_driver_runs_are_named_after_the_driver(diagnostic):
    name = diagnostic._tool_activity_name

    assert name(["mean_climate_driver.py", "-p", "x.py"]) == "pmp/mean_climate_driver"
    assert name(["python", "/pkg/drivers/enso_driver.py", "-p"]) == "pmp/enso_driver"


@pytest.mark.parametrize("logged", [[], ["pcmdi_metrics==<VERSION>"], ["pcmdi_metrics==3.9.2"]])
def test_pmp_version_falls_back_to_its_own_record(solved_definition_factory, logged):
    """A driver run whose version was not logged, or was redacted, gets the version PMP reports."""
    diagnostic = AnnualCycle()
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    step = ProvenanceStep(
        name="compute-metrics",
        agent=AGENT,
        activities=[ToolActivity(name="pmp/mean_climate_driver", tools=logged)],
    )
    definition.output_directory.mkdir(parents=True, exist_ok=True)
    definition.to_output_path(OutputFile.STEP_LOG).write_text(json.dumps(attrs.asdict(step)) + "\n")
    cmec_output = CMECOutput.create_template()
    cmec_output["provenance"] = {**cmec_output["provenance"], **PMP_PROVENANCE}

    provenance = build_pmp_provenance(definition, CMECOutput(**cmec_output))

    assert provenance is not None
    version = "3.9.2" if logged == ["pcmdi_metrics==3.9.2"] else "4.2.1"
    assert provenance.credited >= {f"pcmdi_metrics=={version}"}
    (agent,) = provenance.document.unified().get_record(Ns.SOFTWARE[f"pcmdi_metrics=={version}"])
    (dependencies,) = agent.get_attribute(Attribute.DEPENDENCIES)
    assert json.loads(dependencies.value)["numpy"] == "2.5.3"

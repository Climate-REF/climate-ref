"""Tests of the provenance documents of ILAMB executions."""

import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import ilamb3
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from climate_ref_ilamb import provider, standard
from climate_ref_ilamb.provenance import (
    ILAMB_ACTIVITY,
    PREPARE_STEP,
    SETUP,
    build_ilamb_provenance,
    cache_provenance_path,
    input_references,
    note_transform,
    output_derivations,
    portable_reference,
    reference_citations,
    resolve_reference_files,
)
from climate_ref_ilamb.standard import ILAMBStandard, _CoarsenSpatial, _RelationshipTimeTransform
from prov.model import ProvActivity

from climate_ref_core.citations import CITATIONS_FILE, METHOD, REFERENCE_DATA, read_citations
from climate_ref_core.citations import SOFTWARE as SOFTWARE_KIND
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.provenance import (
    CALLBACK_ROLE,
    PROVENANCE_DOCUMENT,
    REF,
    REGISTRY,
    SOFTWARE,
    STEP_LOG,
    ProvenanceStep,
    ToolActivity,
    current_step,
    provenance_step,
    read_run_uuid,
    read_step_log,
    tool_activity,
)

ILAMB3 = f"ilamb3=={importlib.metadata.version('ilamb3')}"
WRAPPER = f"climate-ref-ilamb=={importlib.metadata.version('climate-ref-ilamb')}"
BIBTEX = "@article{example2026,\n  title = {An example reference},\n  year = {2026}\n}"
OBS_SLUG = "obs4REF.NOAA-NCEI.LAI-AVHRR-5-0.mon.lai.gn.v20250101"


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


def _assert_portable(text: str, *roots):
    for root in roots:
        assert str(root) not in text
    for value in _strings(json.loads(text)):
        assert not value.startswith("/"), value
        assert " /" not in value, value


def _logged_steps(output_directory: Path) -> list[ProvenanceStep]:
    return read_step_log(output_directory)


def _logged_call(output_directory: Path) -> ToolActivity:
    """The one call into ilamb3 that the one logged step made."""
    (step,) = _logged_steps(output_directory)
    (call,) = step.activities
    return call


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """Isolate the coarsening cache in a temporary directory."""
    monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("REF_ILAMB_COARSEN_NO_CACHE", raising=False)
    return tmp_path / "cache" / _CoarsenSpatial._CACHE_NAME


@pytest.fixture
def fine_reference(tmp_path) -> Path:
    """A reference file finer than the coarsening target, carrying BibTeX like ILAMB's references."""
    lat = np.arange(0, 2, 0.1)
    lon = np.arange(0, 2, 0.1)
    time = pd.date_range("2000-01-01", periods=3, freq="MS")
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {"lai": (("time", "lat", "lon"), rng.random((len(time), len(lat), len(lon))))},
        coords={"time": time, "lat": lat, "lon": lon},
        attrs={"references": BIBTEX},
    )
    path = tmp_path / "data" / OBS_SLUG / "lai_mon_gn.nc"
    path.parent.mkdir(parents=True)
    ds.to_netcdf(path)
    return path


def _definition(tmp_path, name: str, reference: Path) -> ExecutionDefinition:
    obs = pd.DataFrame(
        [
            {
                "instance_id": OBS_SLUG,
                "variable_id": "lai",
                "source_id": "LAI-AVHRR-5-0",
                "path": str(reference),
            }
        ]
    )
    return ExecutionDefinition(
        diagnostic=provider.get("lai-avh15c1"),
        key=name,
        datasets=ExecutionDatasetCollection(
            {SourceDatasetType.obs4MIPs: DatasetCollection(obs, "instance_id")}
        ),
        root_directory=tmp_path / "scratch",
        output_directory=tmp_path / "scratch" / "ilamb" / "lai-avh15c1" / name,
    )


def _run_coarsening(definition: ExecutionDefinition, reference: Path) -> xr.Dataset:
    """Coarsen the reference inside a call into ilamb3, as ilamb3 would."""
    with (
        provenance_step(definition, PREPARE_STEP, agent=WRAPPER) as step,
        input_references(definition.datasets),
        tool_activity(definition, step, ILAMB_ACTIVITY, tools=[ILAMB3]) as call,
    ):
        call.used = [str(reference)]
        with xr.open_dataset(reference) as ds:
            return _CoarsenSpatial("lai", resolution=0.5)(ds)


class TestCoarsenSpatialProvenance:
    def test_cold_and_warm_cache_both_show_the_coarsening(self, tmp_path, cache_dir, fine_reference):
        documents = {}
        for name in ("cold", "warm"):
            definition = _definition(tmp_path, name, fine_reference)
            _run_coarsening(definition, fine_reference)

            (cache_file,) = cache_dir.glob("*.nc")
            call = _logged_call(definition.output_directory)
            reference = f"cache:ilamb-coarsened/{cache_file.name}"
            assert reference in call.used
            assert json.loads(call.parameters["transform.climate_ref_coarsen_spatial"]) == [
                {"resolution": 0.5, "variable_id": "lai"}
            ]
            # ilamb3 ran the REF's transform
            assert call.callbacks == [WRAPPER]

            provenance = build_ilamb_provenance(definition)
            assert provenance is not None
            provenance.write()
            text = definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
            _assert_portable(text, tmp_path, Path.home())
            documents[name] = (json.loads(text), provenance, reference)

        coarsenings = set()
        for document, provenance, reference in documents.values():
            cached = str(provenance.reference(reference))
            (coarsen,) = [
                name
                for name, activity in document["activity"].items()
                if activity["prov:label"] == "ref/climate_ref_coarsen_spatial"
            ]
            # The cached file outlives the execution, so its activity is named after the file
            (cache_file,) = cache_dir.glob("*.nc")
            assert coarsen == str(REF[f"cache/ilamb-coarsened/{cache_file.name}/activity"])
            assert document["activity"][coarsen][str(REF["transform"])] == "climate_ref_coarsen_spatial"
            coarsenings.add(coarsen)
            # obs4REF data is served from the REF's registry, not ESGF
            source = str(REGISTRY[f"obs4ref/{OBS_SLUG}/{fine_reference.name}"])
            types = {value["$"] for value in document["entity"][cached]["prov:type"]}
            assert types == {"ref:CachedFile", "ref:IntermediateData"}
            assert float(document["entity"][cached][str(REF["resolution"])]["$"]) == 0.5
            assert (
                int(document["entity"][cached][str(REF["cache_version"])]["$"])
                == _CoarsenSpatial._CACHE_VERSION
            )
            assert document["entity"][cached][str(REF["wrapper"])] == WRAPPER
            assert {
                (generation["prov:entity"], generation["prov:activity"])
                for generation in document["wasGeneratedBy"].values()
            } >= {(cached, coarsen)}
            assert {
                (derivation["prov:generatedEntity"], derivation["prov:usedEntity"])
                for derivation in document["wasDerivedFrom"].values()
            } >= {(cached, source)}
            analysis = str(provenance.tool_activities[ILAMB_ACTIVITY])
            assert analysis == "ref-activity:ilamb3/run_single_block"
            assert {
                (usage["prov:activity"], usage["prov:entity"]) for usage in document["used"].values()
            } >= {(analysis, cached)}
            assert {
                "prov:activity": analysis,
                "prov:agent": str(SOFTWARE[WRAPPER]),
                "prov:role": {"$": str(CALLBACK_ROLE), "type": "xsd:QName"},
            } in list(document["wasAssociatedWith"].values())
            # The BibTeX of the reference file the analysis used is on its entity
            assert document["entity"][source][str(REF["references"])] == BIBTEX
            assert str(SOFTWARE[ILAMB3]) in {
                association["prov:agent"]
                for association in document["wasAssociatedWith"].values()
                if association["prov:activity"] == coarsen
            }
        # The warm run read the cached file, so it shows the coarsening that made it, with the same identifier
        assert len(coarsenings) == 1

    def test_sidecar_is_portable(self, tmp_path, cache_dir, fine_reference):
        _run_coarsening(_definition(tmp_path, "cold", fine_reference), fine_reference)

        (cache_file,) = cache_dir.glob("*.nc")
        sidecar = cache_provenance_path(cache_file)
        assert sidecar.name == f"{cache_file.name}.prov.json"
        _assert_portable(sidecar.read_text(encoding="utf-8"), tmp_path, Path.home())
        labels = [activity["prov:label"] for activity in json.loads(sidecar.read_text())["activity"].values()]
        assert labels == ["ref/climate_ref_coarsen_spatial"]

    def test_older_sidecar_is_labelled_on_import(self, tmp_path, cache_dir, fine_reference):
        """A record written before the REF's labels were prefixed gets the prefix, and the file is kept."""
        definition = _definition(tmp_path, "cold", fine_reference)
        _run_coarsening(definition, fine_reference)
        (cache_file,) = cache_dir.glob("*.nc")
        sidecar = cache_provenance_path(cache_file)
        older = sidecar.read_text().replace(
            '"ref/climate_ref_coarsen_spatial"', '"climate_ref_coarsen_spatial"'
        )
        sidecar.write_text(older)

        provenance = build_ilamb_provenance(definition)

        assert provenance is not None
        labels = {
            str(label)
            for record in provenance.document.get_records(ProvActivity)
            for label in record.get_attribute("prov:label")
        }
        assert "ref/climate_ref_coarsen_spatial" in labels
        assert "climate_ref_coarsen_spatial" not in labels
        assert sidecar.read_text() == older

    def test_source_without_portable_reference_is_named_by_file(self, tmp_path, cache_dir, fine_reference):
        # Outside an execution the source is neither an input nor a registry file
        with xr.open_dataset(fine_reference) as ds:
            _CoarsenSpatial("lai", resolution=0.5)(ds)

        (cache_file,) = cache_dir.glob("*.nc")
        text = cache_provenance_path(cache_file).read_text(encoding="utf-8")
        _assert_portable(text, tmp_path, Path.home())
        assert fine_reference.name in text

    def test_missing_sidecar_is_skipped(self, tmp_path, cache_dir, fine_reference):
        definition = _definition(tmp_path, "cold", fine_reference)
        _run_coarsening(definition, fine_reference)
        for sidecar in cache_dir.glob("*.prov.json"):
            sidecar.unlink()

        provenance = build_ilamb_provenance(definition)

        assert provenance is not None
        assert not any(
            "ref/climate_ref_coarsen_spatial" in {str(label) for label in record.get_attribute("prov:label")}
            for record in provenance.document.get_records(ProvActivity)
        )

    def test_disabled_cache_records_the_transform_only(self, tmp_path, monkeypatch, fine_reference):
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setenv("REF_ILAMB_COARSEN_NO_CACHE", "1")
        definition = _definition(tmp_path, "cold", fine_reference)

        _run_coarsening(definition, fine_reference)

        call = _logged_call(definition.output_directory)
        assert call.used == [str(fine_reference)]
        assert "transform.climate_ref_coarsen_spatial" in call.parameters
        assert not list((tmp_path / "cache").rglob("*.prov.json"))


class TestTransformsReport:
    def test_outside_a_step_nothing_is_recorded(self):
        assert current_step.get() is None
        note_transform("anything", {"a": 1})

    def test_settings_are_recorded_once(self, tmp_path):
        definition = SimpleNamespace(output_directory=tmp_path)
        ds = xr.Dataset(
            {"pr": ("time", [1.0, 2.0])}, coords={"time": pd.date_range("2000-01-01", periods=2, freq="MS")}
        )
        with (
            provenance_step(definition, PREPARE_STEP, agent=WRAPPER) as step,
            tool_activity(definition, step, ILAMB_ACTIVITY),
        ):
            transform = _RelationshipTimeTransform("pr")
            transform(ds)
            transform(ds)

        call = _logged_call(tmp_path)
        assert json.loads(call.parameters["transform.climate_ref_relationship_time"]) == [
            {"variable_id": "pr"}
        ]
        assert call.callbacks == [WRAPPER]
        assert "transform.climate_ref_relationship_time" not in _logged_steps(tmp_path)[0].parameters

    def test_a_failure_does_not_fail_the_transform(self, tmp_path):
        definition = SimpleNamespace(output_directory=tmp_path)
        with provenance_step(definition, PREPARE_STEP, agent=WRAPPER) as step:
            step.parameters["transform.climate_ref_relationship_time"] = "not json"
            note_transform("climate_ref_relationship_time", {"variable_id": "pr"})
        assert step.parameters["transform.climate_ref_relationship_time"] == "not json"


class TestPreparationAndCall:
    def _diagnostic(self) -> ILAMBStandard:
        return ILAMBStandard(
            realm="ocean",
            metric_name="test-amoc-provenance",
            sources={
                "amoc": {"obs_source": "obs4ref", "source_id": "RAPID-2023-1a", "variable_id": "msftmz"}
            },
            analysis_variable="amoc",
            related_vars=["msftmz"],
            transforms=["climate_ref_msftmz_to_rapid"],
        )

    def _definition(self, tmp_path):
        obs = pd.DataFrame(
            [
                {"instance_id": "obs4REF.rapid", "variable_id": "msftmz", "path": f"/data/rapid_{i}.nc"}
                for i in range(2)
            ]
        ).set_index("instance_id")
        model = pd.DataFrame(
            {
                "instance_id": ["CMIP6.model"],
                "variable_id": ["msftmz"],
                "source_id": ["CanESM5"],
                "path": ["/data/model.nc"],
            }
        )
        datasets = ExecutionDatasetCollection(
            {
                SourceDatasetType.obs4MIPs: DatasetCollection(obs, "instance_id"),
                SourceDatasetType.CMIP6: DatasetCollection(model, "instance_id"),
            }
        )
        return SimpleNamespace(datasets=datasets, output_directory=tmp_path)

    def test_records_tool_options_and_transforms(self, tmp_path, monkeypatch):
        time = pd.date_range("2000-01-01", periods=2, freq="MS")
        msftm = xr.Dataset(
            {"msftm": (("time", "depth", "lat"), np.full((2, 2, 1), 1.0e10))},
            coords={"time": time, "depth": [100.0, 1000.0], "lat": [26.5]},
        )
        msftm["msftm"].attrs["units"] = "kg s-1"

        def run_single_block(slug, ref_datasets, model_datasets, output_directory, **kwargs):
            for transform in kwargs["transforms"]:
                ilamb3.transform.ALL_TRANSFORMS[transform]()(msftm)
            (output_directory / "CanESM5.csv").write_text("scalars")

        monkeypatch.setattr(standard.run, "run_single_block", run_single_block)
        monkeypatch.setattr(standard.run, "set_model_colors", lambda _: None)

        self._diagnostic().execute(self._definition(tmp_path))

        # The REF's preparation wrote nothing, so it generated the settings of the call
        (step,) = _logged_steps(tmp_path)
        assert step.name == PREPARE_STEP
        assert step.agent == WRAPPER
        assert (step.tools, step.used, step.generated) == ([], [], [])
        setup = step.settings[SETUP]
        options = json.loads(setup["options"])
        assert options["transforms"] == ["climate_ref_msftmz_to_rapid"]
        assert options["sources"] == {"amoc": r"^obs4REF\.rapid#\d+$"}
        assert json.loads(setup["configuration"]) == json.loads(
            json.dumps(dict(ilamb3.conf), default=str, sort_keys=True)
        )
        # The call into ilamb3 used the files, the settings and the environment, and ran the REF's transform
        (call,) = step.activities
        assert call.name == ILAMB_ACTIVITY
        assert call.tools == [ILAMB3]
        assert call.used == ["/data/model.nc", "/data/rapid_0.nc", "/data/rapid_1.nc", f"execution:{SETUP}"]
        assert call.environment.startswith("software:python/")
        assert call.generated == ["CanESM5.csv"]
        assert call.derivations == [
            ("CanESM5.csv", "/data/model.nc"),
            ("CanESM5.csv", "/data/rapid_0.nc"),
            ("CanESM5.csv", "/data/rapid_1.nc"),
        ]
        assert json.loads(call.parameters["transform.climate_ref_msftmz_to_rapid"]) == [
            {"added_basin_dimension": True, "renamed_msftm_to_msftmz": True}
        ]
        assert call.callbacks == [WRAPPER]

    def test_failed_analysis_logs_nothing(self, tmp_path, monkeypatch):
        def run_single_block(*args, **kwargs):
            raise RuntimeError("ilamb3 failed")

        monkeypatch.setattr(standard.run, "run_single_block", run_single_block)
        monkeypatch.setattr(standard.run, "set_model_colors", lambda _: None)

        with pytest.raises(RuntimeError):
            self._diagnostic().execute(self._definition(tmp_path))
        assert not (tmp_path / STEP_LOG).exists()


class TestResolveReferenceFiles:
    def test_keys_and_patterns(self):
        reference_data = pd.DataFrame(
            {
                "key": ["obs.v1#0", "obs.v1#1", "obs.v10#0", "ilamb/tas/CRU/tas.nc"],
                "path": ["/d/a.nc", "/d/b.nc", "/d/c.nc", "/r/tas.nc"],
            }
        )

        files, unresolved = resolve_reference_files(
            reference_data,
            {
                "pr": r"^obs\.v1#\d+$",
                "tas": "ilamb/tas/CRU/tas.nc",
                "gpp": "ilamb/missing.nc",
                "amoc": {"source_id": "RAPID"},
                "bad": "[",
            },
        )

        assert files == ["/d/a.nc", "/d/b.nc", "/r/tas.nc"]
        assert unresolved == {"gpp": "ilamb/missing.nc", "amoc": '{"source_id": "RAPID"}', "bad": "["}

    def test_registry_files_are_named_by_key(self):
        registry = dataset_registry_manager["ilamb-test"]
        path = str(Path(registry.abspath) / "ilamb/test/Site/tas.nc")

        assert portable_reference(path) == "registry:ilamb-test/ilamb/test/Site/tas.nc"
        assert portable_reference("/elsewhere/tas.nc") is None


class TestReferenceCitations:
    BIBTEX = """
@ARTICLE{Martens2017,
  title = {GLEAM v3: satellite-based land evaporation and root-zone soil moisture},
  doi = {https://doi.org/10.5194/gmd-10-1903-2017}
}
@ARTICLE{Wang2021a,
  author = "Yaoping Wang and Jiafu Mao",
  title = "Global Multi-layer Soil Moisture"
}"""

    def test_bibtex_of_the_reference_files(self, tmp_path, fine_reference):
        definition = _definition(tmp_path, "citations", fine_reference)
        provenance = build_ilamb_provenance(definition)
        provenance.document.entity(provenance.reference("registry:ilamb/a.nc"), {REF["references"]: BIBTEX})
        provenance.document.entity(
            provenance.reference("registry:ilamb/b.nc"), {REF["references"]: self.BIBTEX}
        )
        # The same reference in two files is cited once
        provenance.document.entity(
            provenance.reference("registry:ilamb/c.nc"), {REF["references"]: self.BIBTEX}
        )

        entries = reference_citations(provenance)

        assert [(entry.index_key, entry.kind) for entry in entries] == [
            ("Wang2021a", REFERENCE_DATA),
            ("doi:10.5194/gmd-10-1903-2017", REFERENCE_DATA),
            ("example2026", REFERENCE_DATA),
        ]

    def test_without_provenance(self):
        assert reference_citations(None) == []


def test_provenance_roots():
    roots = provider.provenance_roots()

    assert roots[f"{dataset_registry_manager['ilamb'].abspath}/"] == "registry:ilamb/"
    assert roots[f"{dataset_registry_manager['ilamb-test'].abspath}/"] == "registry:ilamb-test/"
    assert "cache:ilamb-coarsened/" in roots.values()
    assert f"package:{WRAPPER}/" in roots.values()


def test_standard_site_document(cmip6_data_catalog, definition_factory, tmp_path):
    diagnostic = ILAMBStandard(
        realm="land",
        metric_name="test-site-tas",
        sources={"tas": "ilamb/test/Site/tas.nc"},
        ilamb_registry="ilamb-test",
    )
    diagnostic.provider = provider
    _, ds = next(
        iter(
            cmip6_data_catalog[
                (cmip6_data_catalog["experiment_id"] == "historical")
                & (cmip6_data_catalog["variable_id"] == "tas")
            ].groupby("instance_id")
        )
    )
    definition = definition_factory(
        diagnostic=diagnostic,
        cmip6=DatasetCollection(
            ds,
            "instance_id",
            selector=(
                ("experiment_id", "historical"),
                ("variable_id", "tas"),
                ("source_id", "CanESM5"),
                ("member_id", "r1i1p1f1"),
                ("grid_label", "gn"),
            ),
        ),
    )
    definition.output_directory.mkdir(parents=True, exist_ok=True)

    result = diagnostic.run(definition)

    assert result.successful
    text = definition.to_output_path(PROVENANCE_DOCUMENT).read_text(encoding="utf-8")
    _assert_portable(text, tmp_path, Path.home(), definition.output_directory)
    document = json.loads(text)
    (analysis,) = [
        name for name, activity in document["activity"].items() if activity["prov:label"] == ILAMB_ACTIVITY
    ]
    assert analysis == "ref-activity:ilamb3/run_single_block"
    prepare = "ref-activity:ref/prepare-inputs"
    assert document["activity"][prepare]["prov:label"] == "ref/prepare-inputs"
    assert [(c["prov:informed"], c["prov:informant"]) for c in document["wasInformedBy"].values()] == [
        (analysis, prepare)
    ]
    used = {usage["prov:entity"] for usage in document["used"].values() if usage["prov:activity"] == analysis}
    assert str(REGISTRY["ilamb-test/ilamb/test/Site/tas.nc"]) in used
    # The settings the preparation generated, and the REF's environment, in which ilamb3 ran
    assert "ref-execution:ilamb/setup" in used
    assert document["entity"]["ref-execution:ilamb/setup"]["prov:type"]["$"] == "ref:Settings"
    (environment,) = [entity for entity in used if entity.startswith("software:python/")]
    assert document["entity"][environment]["ref:package/ilamb3"] == ILAMB3.partition("==")[2]
    assert str(SOFTWARE[ILAMB3]) in {
        association["prov:agent"]
        for association in document["wasAssociatedWith"].values()
        if association["prov:activity"] == analysis
    }
    generated = {
        generation["prov:entity"]
        for generation in document["wasGeneratedBy"].values()
        if generation["prov:activity"] == analysis
    }
    assert any(entity.endswith("index.html") for entity in generated)
    # The run's UUID scopes its files and is on every REF step; ilamb3 and the REF follow the plan
    run = str(read_run_uuid(definition.output_directory))
    assert all(entity.startswith("ref-entity:") for entity in generated)
    assert document["prefix"]["ref-entity"] == f"https://climate-ref.org/execution/{run}/entity/"
    plan = f"ref-diagnostic:ilamb/{diagnostic.slug}@{diagnostic.version}"
    assert document["entity"][plan]["prov:type"]["$"] == "prov:Plan"
    assert document["activity"][prepare]["ref:run"] == run
    assert {
        (association["prov:agent"], association.get("prov:plan"))
        for association in document["wasAssociatedWith"].values()
        if association["prov:activity"] == analysis and "prov:role" not in association
    } == {(str(SOFTWARE[ILAMB3]), plan)}

    citations = {
        entry.index_key: entry.kind for entry in read_citations(definition.to_output_path(CITATIONS_FILE))
    }
    assert citations[f"software:{ILAMB3}"] == SOFTWARE_KIND
    assert citations[f"software:{WRAPPER}"] == SOFTWARE_KIND
    assert citations["doi:10.1029/2018ms001354"] == METHOD


def test_output_derivations():
    """ilamb3's file names tell which source an output shows, and so which inputs it comes from."""
    call = ToolActivity(
        name=ILAMB_ACTIVITY,
        used=[
            "/m/a.nc",
            "/m/b.nc",
            "/m/a2.nc",
            "/r/ref.nc",
            "cache:ilamb-coarsened/c.nc",
            "execution:ilamb/setup",
        ],
        generated=[
            "Reference.nc",
            "Reference_global_mean.png",
            "CanESM5.csv",
            "CanESM5_global_bias.png",
            "CanESM5-1.nc",
            "None_global_taylor.png",
            "index.html",
        ],
    )
    models = {"CanESM5": ["/m/a.nc", "/m/b.nc"], "CanESM5-1": ["/m/a2.nc"]}

    derivations = output_derivations(call, models)

    sources: dict[str, list[str]] = {}
    for generated, used in derivations:
        sources.setdefault(generated, []).append(used)
    reference = ["/r/ref.nc", "cache:ilamb-coarsened/c.nc"]
    every_file = ["/m/a.nc", "/m/b.nc", "/m/a2.nc", *reference]
    assert sources == {
        "Reference.nc": reference,
        "Reference_global_mean.png": reference,
        "CanESM5.csv": ["/m/a.nc", "/m/b.nc", *reference],
        "CanESM5_global_bias.png": ["/m/a.nc", "/m/b.nc", *reference],
        "CanESM5-1.nc": ["/m/a2.nc", *reference],
        "None_global_taylor.png": every_file,
        "index.html": every_file,
    }

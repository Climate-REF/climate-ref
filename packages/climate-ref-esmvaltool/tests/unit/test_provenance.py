import json
import os
from pathlib import Path
from urllib.parse import unquote

import attrs
import pandas as pd
import pytest
from climate_ref_esmvaltool.provenance import (
    _ESMVALTOOL_URI,
    ESMVALCORE,
    ESMVALTOOL,
    ESMVALTOOL_RUN,
    _esmvaltool_kind,
    _esmvaltool_software,
    _native_parts,
    _rename_esmvaltool_identifiers,
    _staged_input_links,
    _staged_inputs,
    import_esmvaltool_provenance,
    native_tracking_ids,
    read_esmvaltool_provenance,
    read_esmvaltool_versions,
    staged_file_table,
)
from prov.constants import PROV, PROV_LABEL, PROV_TYPE
from prov.identifier import Namespace
from prov.model import ProvDocument, ProvGeneration, ProvSpecialization, ProvUsage

from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.provenance import (
    ESGF,
    HANDLE,
    REF,
    REGISTRY,
    SOFTWARE,
    ExecutionProvenance,
    encode_local_name,
    lineage,
    provenance_step,
    tool_activity,
)


def _esmvaltool(kind: str) -> Namespace:
    return Namespace(kind, f"{_ESMVALTOOL_URI}{kind}")


def _document(*records: str) -> str:
    namespaces = " ".join(
        f'xmlns:{kind}="{_ESMVALTOOL_URI}{kind}"' for kind in ("file", "task", "recipe", "software", "author")
    )
    return (
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        f'<prov:document {namespaces} xmlns:prov="http://www.w3.org/ns/prov#">\n'
        + "\n".join(records)
        + "\n</prov:document>\n"
    )


def _datasets() -> ExecutionDatasetCollection:
    """Model, obs4MIPs and ESMValTool reference data, with a space in the CMIP6 activity directory."""
    return ExecutionDatasetCollection(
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


def test_staged_input_links():
    assert _staged_input_links(_datasets()) == {
        "climate_data/CMIP6/C4MIP CDRMIP/MPI-M/MPI-ESM1-2-LR/esm-1pctCO2/r1i1p1f1/Amon/tas/gn/v1/tas_1.nc": (
            "/data/cmip6/tas_1.nc"
        ),
        "climate_data/obs4MIPs/AIRS-2-1/v20201110/ta_1.nc": "/data/obs4mips/ta_1.nc",
        "reference_data/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc": (
            "/registry/ESMValTool/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc"
        ),
    }


def _native(output, *files, tracking_id=None):
    """ESMValTool's records of the files it read from the output directory, each derived into ``out.nc``."""
    native = ProvDocument()
    file = native.add_namespace("file", f"{_ESMVALTOOL_URI}file")
    attribute = native.add_namespace("attribute", f"{_ESMVALTOOL_URI}attribute")
    task = native.add_namespace("task", f"{_ESMVALTOOL_URI}task")
    native.activity(task["diag/script1"])
    for path in files:
        attributes = {attribute["short_name"]: "tas"}
        if tracking_id is not None:
            attributes[attribute["tracking_id"]] = tracking_id
        native.entity(file[encode_local_name(f"{output}/{path}")], attributes)
        native.wasDerivedFrom(
            file[encode_local_name(f"{output}/out.nc")], file[encode_local_name(f"{output}/{path}")]
        )
    return native


def test_staged_inputs_without_staged_directories(metric_definition):
    """Without staged directories, the links are recomputed."""
    definition = attrs.evolve(metric_definition, datasets=_datasets())
    assert not (definition.output_directory / "climate_data").exists()

    assert _staged_inputs(definition) == _staged_input_links(definition.datasets)
    assert staged_file_table(definition, None) == _staged_input_links(definition.datasets)


def test_staged_inputs_reads_the_links(metric_definition):
    """Existing links are read where they are, and a staged directory that is gone is recomputed."""
    definition = attrs.evolve(metric_definition, datasets=_datasets())
    output = definition.output_directory
    # Staged by older code, at a path today's staging would not choose, and with a relative target
    old_link = output / "climate_data/CMIP6/C4MIP CDRMIP/old/tas_1.nc"
    old_link.parent.mkdir(parents=True)
    old_link.symlink_to(Path(os.path.relpath("/data/cmip6/tas_1.nc", old_link.parent)))
    # A link to a file that is not an input of the execution
    (output / "climate_data/extra.nc").symlink_to(output / "elsewhere/extra.nc")

    reference_link = "reference_data/OBS/Tier2/CERES-EBAF/OBS_CERES-EBAF_rlut.nc"
    recomputed = _staged_input_links(definition.datasets)[reference_link]
    assert _staged_inputs(definition) == {
        "climate_data/CMIP6/C4MIP CDRMIP/old/tas_1.nc": "/data/cmip6/tas_1.nc",
        "climate_data/extra.nc": str(output / "elsewhere/extra.nc"),
        # reference_data/ does not exist, so its link is recomputed
        reference_link: recomputed,
    }
    # Only links to input files are renamed
    assert staged_file_table(definition, None) == {
        "climate_data/CMIP6/C4MIP CDRMIP/old/tas_1.nc": "/data/cmip6/tas_1.nc",
        reference_link: recomputed,
    }


def test_staged_file_table_matches_by_name(metric_definition):
    """A staged file without a link is the input file of the same name, if no other input has that name."""
    rows = pd.DataFrame(
        {
            "instance_id": ["CMIP6.a.tas", "CMIP6.b.tas", "CMIP6.a.pr"],
            "path": ["/data/a/tas.nc", "/data/b/tas.nc", "/data/a/pr.nc"],
        }
    )
    definition = attrs.evolve(
        metric_definition,
        datasets=ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(rows, "instance_id")}
        ),
    )
    staged = {link: path for link, path in _staged_input_links(definition.datasets).items()}
    native = _native(
        definition.output_directory,
        "climate_data/x/tas.nc",
        "climate_data/x/pr.nc",
        "reference_data/y/pr.nc",
        "executions/pr.nc",
    )

    table = staged_file_table(definition, native)

    assert table == {
        **staged,
        "climate_data/x/pr.nc": "/data/a/pr.nc",
        "reference_data/y/pr.nc": "/data/a/pr.nc",
        # tas.nc is ambiguous, and executions/ is not staged
    }


def test_staged_files_are_renamed_to_the_input_files(metric_definition):
    """
    A staged file is renamed to the input file, a handle or the fallback, with ESMValTool's attributes on it.
    No alias is left, and an output still explains itself through the input file and its dataset.
    """
    datasets = _datasets()
    frame = datasets[SourceDatasetType.CMIP6].datasets.copy()
    frame["tracking_id"] = ["hdl:21.14100/tas-1"]
    datasets = ExecutionDatasetCollection(
        {**dict(datasets.items()), SourceDatasetType.CMIP6: DatasetCollection(frame, "instance_id")}
    )
    definition = attrs.evolve(metric_definition, datasets=datasets)
    links = {path: link for link, path in _staged_input_links(definition.datasets).items()}
    output = definition.output_directory
    native = _native(output, *links.values())
    staged = staged_file_table(definition, native)
    provenance = ExecutionProvenance(definition)

    import_esmvaltool_provenance(provenance, native, staged)

    document = provenance.document.unified()
    entities = {record.identifier for record in document.get_records() if record.identifier is not None}
    cmip6 = HANDLE["21.14100/tas-1"]
    obs4mips = ESGF["obs4MIPs.NASA-JPL.AIRS-2-1.mon.ta.gn.v20201110/ta_1.nc"]
    reference = REGISTRY[
        "esmvaltool-reference/esmvaltool-reference.OBS.CERES-EBAF.mon.rlut.Ed4.2/OBS_CERES-EBAF_rlut.nc"
    ]
    assert {cmip6, obs4mips, reference} <= entities
    assert provenance.input_files["/data/cmip6/tas_1.nc"] == cmip6
    # No entity is left at a staged path, and no alias relates them
    assert not [
        identifier
        for identifier in entities
        if "climate_data" in str(identifier) or "reference_data" in str(identifier)
    ]
    assert not list(document.get_records(ProvSpecialization))
    # ESMValTool's attributes are on the input file, which is not typed by its role
    (record,) = document.get_record(cmip6)
    assert record.get_attribute(Namespace("attribute", f"{_ESMVALTOOL_URI}attribute")["short_name"]) == {
        "tas"
    }
    assert record.get_attribute(PROV_TYPE) == set()
    explained = {record.identifier for record in lineage(document, provenance.id("out.nc")).get_records()}
    assert {cmip6, ESGF[encode_local_name(frame["instance_id"].iloc[0])]} <= explained


def test_tracking_ids_from_esmvaltool(metric_definition):
    """A file whose row has no tracking id takes the one ESMValTool recorded, before identifiers are made."""
    definition = attrs.evolve(metric_definition, datasets=_datasets())
    links = {path: link for link, path in _staged_input_links(definition.datasets).items()}
    native = _native(
        definition.output_directory, links["/data/cmip6/tas_1.nc"], tracking_id="hdl:21.14100/abc"
    )
    staged = staged_file_table(definition, native)

    tracking_ids = native_tracking_ids(definition, native, staged)
    provenance = ExecutionProvenance(definition, tracking_ids=tracking_ids)
    import_esmvaltool_provenance(provenance, native, staged)

    assert tracking_ids == {"/data/cmip6/tas_1.nc": "hdl:21.14100/abc"}
    assert provenance.input_files["/data/cmip6/tas_1.nc"] == HANDLE["21.14100/abc"]
    assert HANDLE["21.14100/abc"] in {record.identifier for record in provenance.document.get_records()}


def test_tracking_ids_from_esmvaltool_name_only_cmip_files(metric_definition):
    """An obs4MIPs file keeps its ESGF identifier, whatever tracking id ESMValTool recorded."""
    definition = attrs.evolve(metric_definition, datasets=_datasets())
    links = {path: link for link, path in _staged_input_links(definition.datasets).items()}
    native = _native(
        definition.output_directory, links["/data/obs4mips/ta_1.nc"], tracking_id="hdl:21.14102/abc"
    )
    staged = staged_file_table(definition, native)

    tracking_ids = native_tracking_ids(definition, native, staged)
    provenance = ExecutionProvenance(definition, tracking_ids=tracking_ids)

    assert tracking_ids == {"/data/obs4mips/ta_1.nc": "hdl:21.14102/abc"}
    assert (
        provenance.input_files["/data/obs4mips/ta_1.nc"]
        == ESGF["obs4MIPs.NASA-JPL.AIRS-2-1.mon.ta.gn.v20201110/ta_1.nc"]
    )


def test_rename_esmvaltool_identifiers(metric_definition):
    provenance = ExecutionProvenance(metric_definition)
    staged = {"climate_data/CMIP6/C4MIP CDRMIP/x.nc": next(iter(provenance.input_files))}
    rename = _rename_esmvaltool_identifiers(provenance, staged)
    output = metric_definition.output_directory
    file = _esmvaltool("file")

    # A staged file, whose activity directory holds a space, is the input file it links to
    staged_path = "climate_data/CMIP6/C4MIP CDRMIP/x.nc"
    assert (
        rename(file[encode_local_name(f"{output}/{staged_path}")])
        == provenance.input_files[staged[staged_path]]
    )
    # Another file in the output directory is the execution's
    assert rename(file[encode_local_name(f"{output}/climate_data/other.nc")]) == provenance.id(
        "climate_data/other.nc"
    )
    # An input file read in place is the dataset's file
    input_path = metric_definition.datasets[SourceDatasetType.CMIP6].datasets["path"].iloc[0]
    renamed_input = rename(file[encode_local_name(input_path)])
    assert renamed_input == provenance.input_files[input_path]
    # The recipe is the recipe the REF wrote
    assert rename(_esmvaltool("recipe")["recipe.yml"]) == provenance.id("recipe.yml")
    # Tasks and the run are activities of the run, and preprocessors are scoped to the execution
    task = rename(_esmvaltool("task")["diag/script1"])
    assert task == provenance.activity_id("esmvaltool/task/diag/script1")
    assert str(task) == "ref-activity:esmvaltool/task/diag/script1"
    assert task.namespace == provenance.namespaces.activity
    assert rename(_esmvaltool("preprocessor")["pp"]) == provenance.execution_id("esmvaltool/preprocessor/pp")
    # ESMValTool's run is named after its version, which becomes an agent instead
    run = _esmvaltool("software")[encode_local_name("esmvaltool==2.15.0")]
    assert rename(run) == provenance.activity_id(ESMVALTOOL_RUN)
    # Other identifiers keep their namespace
    author = _esmvaltool("author")[encode_local_name("Doe, Jane")]
    assert rename(author) == author
    # Strings lose the output directory, and other values are kept
    assert rename(f"{output}/executions/recipe/work/x.nc") == "executions/recipe/work/x.nc"
    assert rename(1.5) == 1.5


def _associations(document):
    return {
        tuple(value for _, value in relation.formal_attributes)[:3]
        for relation in document.get_records()
        if relation.get_type().localpart == "Association"
    }


def test_import_labels_activities_and_associates_the_run_with_the_plan(metric_definition):
    """
    Without a step log, ESMValTool's run is still associated with ESMValTool, ESMValCore and the plan,

    and every task with both, without a plan, unless it only preprocessed data.
    """
    provenance = ExecutionProvenance(metric_definition)
    output = metric_definition.output_directory
    native = ProvDocument()
    file = native.add_namespace("file", f"{_ESMVALTOOL_URI}file")
    software = native.add_namespace("software", f"{_ESMVALTOOL_URI}software")
    task = native.add_namespace("task", f"{_ESMVALTOOL_URI}task")
    preprocessor = native.add_namespace("preprocessor", f"{_ESMVALTOOL_URI}preprocessor")
    author = native.add_namespace("author", f"{_ESMVALTOOL_URI}author")
    project = native.add_namespace("project", f"{_ESMVALTOOL_URI}project")
    native.add_namespace("recipe", f"{_ESMVALTOOL_URI}recipe")
    run = native.activity(software["esmvaltool==2.15.0"])
    for name in ("tcre/tas", "tcre/calculate", "tcre/plot"):
        native.activity(task[name])
        native.wasStartedBy(task[name], "recipe:recipe.yml", run)
    preproc = native.entity(
        file[f"{output}/executions/recipe/preproc/tcre/tas/tas.nc"], {preprocessor["regrid"]: "1x1"}
    )
    native.wasDerivedFrom(preproc, file[f"{output}/climate_data/tas.nc"], task["tcre/tas"])
    native.wasDerivedFrom(file[f"{output}/executions/recipe/work/out.nc"], preproc, task["tcre/calculate"])
    for agent in (author[encode_local_name("Doe, Jane")], project["crescendo"]):
        native.wasAttributedTo("recipe:recipe.yml", native.agent(agent))

    import_esmvaltool_provenance(provenance, native)
    provenance.write()

    document = provenance.document.unified()
    run_id = provenance.activity_id(ESMVALTOOL_RUN)
    (activity,) = document.get_record(run_id)
    assert activity.get_attribute(PROV_LABEL) == {"esmvaltool/run"}
    associations = _associations(document)
    # ESMValTool names its run after ESMValCore's version, and ESMValTool's own is unknown
    esmvalcore, esmvaltool = SOFTWARE["esmvalcore==2.15.0"], SOFTWARE["esmvaltool"]
    assert {(run_id, esmvalcore, provenance.plan), (run_id, esmvaltool, provenance.plan)} <= associations
    assert provenance.credited == {"esmvalcore==2.15.0", "esmvaltool"}
    # Tasks keep ESMValTool's names as labels, and are associated without a plan
    for name, agents in (
        ("tcre/tas", {esmvalcore}),
        ("tcre/calculate", {esmvalcore, esmvaltool}),
        ("tcre/plot", {esmvalcore, esmvaltool}),
    ):
        task_id = provenance.activity_id(f"esmvaltool/task/{name}")
        (task_activity,) = document.get_record(task_id)
        assert task_activity.get_attribute(PROV_LABEL) == {name}
        assert {(agent, plan) for activity, agent, plan in associations if activity == task_id} == {
            (agent, None) for agent in agents
        }
    # A preprocessed file is not typed by its role
    (preprocessed,) = document.get_record(provenance.id("executions/recipe/preproc/tcre/tas/tas.nc"))
    assert preprocessed.get_attribute(PROV_TYPE) == set()
    # Authors are people and projects organisations
    (person,) = document.get_record(author[encode_local_name("Doe, Jane")])
    assert person.get_attribute(PROV_TYPE) == {PROV["Person"]}
    (organisation,) = document.get_record(project["crescendo"])
    assert organisation.get_attribute(PROV_TYPE) == {PROV["Organization"]}

    # ESMValTool's namespaces whose identifiers are all renamed are not declared, so no prefix collides
    prefixes = json.loads((output / "provenance.json").read_text())["prefix"]
    assert prefixes["software"] == SOFTWARE.uri
    assert not {"file", "task", "recipe"} & set(prefixes)
    assert not [prefix for prefix in prefixes if "_" in prefix]
    # Preprocessor settings are attributes named in ESMValTool's namespace
    assert prefixes["preprocessor"] == f"{_ESMVALTOOL_URI}preprocessor"


def test_import_credits_the_logged_tools_and_commits(metric_definition, tmp_path):
    """The logged versions win over the log and the records, and only the step log gives commits."""
    with provenance_step(metric_definition, "run-provider", agent="climate-ref-esmvaltool==1.0") as step:
        with tool_activity(metric_definition, step, ESMVALTOOL_RUN) as run:
            run.tools = ["esmvaltool==2.16.0"]
            run.commits = {ESMVALTOOL: "edddf5f", ESMVALCORE: "3e9a372"}
    session = tmp_path / "session"
    (session / "run").mkdir(parents=True)
    (session / "run" / "main_log.txt").write_text("Package versions\nESMValCore: 2.16.1\nESMValTool: 2.0\n")
    native = ProvDocument()
    native.activity(_esmvaltool("software")["esmvaltool==2.16.2"])
    provenance = ExecutionProvenance(metric_definition)
    provenance.add_logged_steps()

    parts = _native_parts(native)
    software = _esmvaltool_software(provenance, parts, session)
    import_esmvaltool_provenance(provenance, native, session_dir=session)

    assert parts.versions == {ESMVALCORE: "2.16.2"}
    assert software == {ESMVALTOOL: ("2.16.0", "edddf5f"), ESMVALCORE: ("2.16.1", "3e9a372")}
    assert _esmvaltool_software(provenance, parts) == {
        ESMVALTOOL: ("2.16.0", "edddf5f"),
        ESMVALCORE: ("2.16.2", "3e9a372"),
    }
    document = provenance.document.unified()
    for name_version, commit in (("esmvaltool==2.16.0", "edddf5f"), ("esmvalcore==2.16.1", "3e9a372")):
        (agent,) = document.get_record(SOFTWARE[name_version])
        assert agent.get_attribute(REF["git_commit"]) == {commit}
    run = provenance.activity_id(ESMVALTOOL_RUN)
    # The logged tool activity and ESMValTool's run are one activity
    assert not document.get_record(provenance.activity_id(f"{ESMVALTOOL_RUN}-2"))
    assert len(document.get_record(run)) == 1
    # The REF step started ESMValTool's run
    assert (run, provenance.steps["run-provider"]) in {
        (values[0], values[2])
        for values in (
            tuple(value for _, value in relation.formal_attributes)
            for relation in document.get_records()
            if relation.get_type().localpart == "Start"
        )
    }


@pytest.mark.parametrize("name", ["main_log.txt", "main_log_debug.txt"])
def test_read_esmvaltool_versions(tmp_path, name):
    log = tmp_path / "run" / name
    log.parent.mkdir()
    log.write_text(
        "ESMValTool: not the block\n"
        "2026-12-03 10:30:30,615 UTC [178614] INFO    esmvalcore._main:796 Package versions\n"
        "2026-12-03 10:30:30,615 UTC [178614] INFO    esmvalcore._main:797 ----------------\n"
        "2026-12-03 10:30:30,615 UTC [178614] INFO    esmvalcore._main:798 ESMValCore: 2.15.0\n"
        "2026-12-03 10:30:30,615 UTC [178614] INFO    esmvalcore._main:800 ESMValTool: 2.14.0.dev65\n"
        "2026-12-03 10:30:30,615 UTC [178614] INFO    esmvalcore._main:802 ----------------\n"
    )

    assert read_esmvaltool_versions(tmp_path) == {ESMVALCORE: "2.15.0", ESMVALTOOL: "2.14.0.dev65"}


def test_read_esmvaltool_versions_without_a_log(tmp_path):
    assert read_esmvaltool_versions(tmp_path) == {}
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "main_log.txt").write_text("No versions here\n")
    assert read_esmvaltool_versions(tmp_path) == {}


def test_esmvaltool_kind():
    assert _esmvaltool_kind(_esmvaltool("file")["x"]) == "file"
    for uri in (
        "http://esmvaltool.org/task",
        "https://esmvaltool.org/task/",
        "https://www.esmvaltool.org/task",
    ):
        assert _esmvaltool_kind(Namespace("t", uri)["x"]) == "task"
    assert _esmvaltool_kind(SOFTWARE["x"]) is None
    assert _esmvaltool_kind("file:x") is None


def test_authors_already_typed_are_not_typed_twice(metric_definition):
    native = ProvDocument()
    author = native.add_namespace("author", f"{_ESMVALTOOL_URI}author")
    native.agent(author["Doe"], {PROV_TYPE: PROV["Person"]})
    provenance = ExecutionProvenance(metric_definition)

    import_esmvaltool_provenance(provenance, native)
    provenance.write()

    document = json.loads((metric_definition.output_directory / "provenance.json").read_text())
    assert document["agent"]["author:Doe"]["prov:type"]["$"] == "prov:Person"


def test_future_formats_are_recognised(metric_definition):
    """
    Synthetic records in formats ESMValTool might adopt: software as agents, activities and files
    with globally unique identifiers, and namespaces the import does not know.
    """
    output = metric_definition.output_directory
    native = ProvDocument()
    file = native.add_namespace("file", "http://esmvaltool.org/file/")
    software = native.add_namespace("software", f"{_ESMVALTOOL_URI}software")
    uuid_ns = native.add_namespace("uuid", "urn:uuid:")
    handle = native.add_namespace("handle", "http://hdl.handle.net/")
    other = native.add_namespace("orcid", "https://orcid.org/")
    core = native.agent(software["esmvalcore==3.0.0"], {PROV_TYPE: PROV["SoftwareAgent"]})
    native.agent("software:esmvaltool==3.1.0")
    native.agent("software:iris==3.12")
    run = native.activity(uuid_ns["11111111-2222-4333-8444-555555555555"])
    task = native.activity(
        uuid_ns["66666666-7777-4888-9999-000000000000"], other_attributes={PROV_LABEL: "d/s"}
    )
    native.wasAssociatedWith(run, core)
    native.wasStartedBy(task, starter=run)
    data = native.entity(handle["21.14100/in"])
    out = native.entity(file["hdl:21.14100/out"])
    native.wasDerivedFrom(out, data, task)
    native.wasAttributedTo(out, native.agent(other["0000-0001"], {PROV_TYPE: PROV["Person"]}))
    provenance = ExecutionProvenance(metric_definition)

    parts = _native_parts(native)
    import_esmvaltool_provenance(provenance, native)

    assert parts.runs == {run.identifier}
    assert parts.tasks == {task.identifier}
    assert parts.versions == {ESMVALCORE: "3.0.0", ESMVALTOOL: "3.1.0", "iris": "3.12"}
    assert set(parts.software.values()) == {"esmvalcore==3.0.0", "esmvaltool==3.1.0", "iris==3.12"}
    document = provenance.document.unified()
    identifiers = {record.identifier for record in document.get_records() if record.identifier is not None}
    # The run is the REF's tool activity, and other globally meaningful identifiers are kept
    run_id = provenance.activity_id(ESMVALTOOL_RUN)
    task_id = uuid_ns["66666666-7777-4888-9999-000000000000"]
    assert {
        run_id,
        task_id,
        HANDLE["21.14100/in"],
        HANDLE["21.14100/out"],
        SOFTWARE["esmvalcore==3.0.0"],
        SOFTWARE["esmvaltool==3.1.0"],
        SOFTWARE["iris==3.12"],
        other["0000-0001"],
    } <= identifiers
    assert uuid_ns["11111111-2222-4333-8444-555555555555"] not in identifiers
    associations = _associations(document)
    assert (run_id, SOFTWARE["esmvaltool==3.1.0"], provenance.plan) in associations
    assert (task_id, SOFTWARE["esmvalcore==3.0.0"], None) in associations
    # ESMValTool's own labels are kept
    (task_record,) = document.get_record(task_id)
    assert task_record.get_attribute(PROV_LABEL) == {"d/s"}
    (run_record,) = document.get_record(run_id)
    assert run_record.get_attribute(PROV_LABEL) == {"esmvaltool/run"}
    assert str(output) not in provenance.document.serialize(format="json")


def test_relative_file_identifiers_are_read_as_paths(metric_definition):
    """Files named relative to the session, or to the output directory, are the execution's files."""
    output = metric_definition.output_directory
    session = output / "executions" / "recipe_1"
    (session / "work").mkdir(parents=True)
    (output / "climate_data" / "CMIP6").mkdir(parents=True)
    (output / "climate_data" / "CMIP6" / "tas.nc").touch()
    (session / "work" / "x_provenance.xml").write_text(
        _document(
            '<prov:entity prov:id="file:work/out.nc"/>',
            '<prov:entity prov:id="file:preproc/a b/pp.nc"/>',
            '<prov:entity prov:id="file:CMIP6/tas.nc"/>',
            '<prov:entity prov:id="file:climate_data/obs.nc"/>',
            '<prov:entity prov:id="file:elsewhere/x.nc"/>',
            '<prov:entity prov:id="file:/abs/in.nc"/>',
        ),
        encoding="utf-8",
    )

    native = read_esmvaltool_provenance(session)

    paths = {unquote(record.identifier.localpart) for record in native.get_records() if record.identifier}
    assert paths == {
        f"{session}/work/out.nc",
        f"{session}/preproc/a b/pp.nc",
        f"{output}/climate_data/CMIP6/tas.nc",
        f"{output}/climate_data/obs.nc",
        f"{output}/elsewhere/x.nc",
        "/abs/in.nc",
    }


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
    assert _native_parts(document).versions == {ESMVALCORE: "2.15.0"}


def test_read_esmvaltool_provenance_without_documents(tmp_path):
    assert read_esmvaltool_provenance(tmp_path) is None


def test_read_esmvaltool_provenance_raises_for_a_broken_document(tmp_path):
    path = tmp_path / "plots" / "diag" / "script1" / "x_provenance.xml"
    path.parent.mkdir(parents=True)
    path.write_text("<prov:document", encoding="utf-8")
    with pytest.raises(Exception):
        read_esmvaltool_provenance(tmp_path)


def test_recorded_versions_ignore_other_activities(tmp_path):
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
    # ESMValTool names its run after ESMValCore's version
    assert _native_parts(document).versions == {ESMVALCORE: "2.15.0.dev47+gd7569120c"}


def test_import_states_what_derivations_imply(metric_definition):
    """A derivation that names its task implies that the task used the source and generated the output."""
    provenance = ExecutionProvenance(metric_definition)
    output = metric_definition.output_directory
    native = ProvDocument()
    file = native.add_namespace("file", f"{_ESMVALTOOL_URI}file")
    task = native.add_namespace("task", f"{_ESMVALTOOL_URI}task")
    source = file[f"{output}/executions/recipe/preproc/tcre/tas/tas.nc"]
    out = file[f"{output}/executions/recipe/work/out.nc"]
    native.wasDerivedFrom(out, source, task["tcre/calculate"])
    # Without an activity, a derivation implies neither
    native.wasDerivedFrom(file[f"{output}/executions/recipe/work/other.nc"], source)

    import_esmvaltool_provenance(provenance, native)

    document = provenance.document.unified()
    calculate = provenance.activity_id("esmvaltool/task/tcre/calculate")
    source_id = provenance.id("executions/recipe/preproc/tcre/tas/tas.nc")

    def pairs(cls):
        records = document.get_records(cls)
        return {tuple(value for _, value in record.formal_attributes[:2]) for record in records}

    assert pairs(ProvGeneration) == {(provenance.id("executions/recipe/work/out.nc"), calculate)}
    assert pairs(ProvUsage) == {(calculate, source_id)}

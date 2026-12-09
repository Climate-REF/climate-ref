"""Unit tests for :mod:`climate_ref_core.regression.capture`."""

import json
from pathlib import Path

import pytest

from climate_ref_core.citations import CITATIONS_FILE
from climate_ref_core.logging import EXECUTION_LOG_FILENAME
from climate_ref_core.output_files import (
    PLACEHOLDER_OUTPUT_DIR,
    PLACEHOLDER_SOFTWARE_ROOT_DIR,
    PLACEHOLDER_TEST_DATA_DIR,
    PlaceholderMap,
)
from climate_ref_core.provenance import PROVENANCE_DOCUMENT, STEP_LOG
from climate_ref_core.provenance.vocabulary import (
    _COMMIT_PLACEHOLDER,
    _ENVIRONMENT_PLACEHOLDER,
    _FRAGMENT_PLACEHOLDER,
    _TIME_PLACEHOLDER,
    _UUID_PLACEHOLDER,
)
from climate_ref_core.pycmec.output import CMECOutput, OutputCV
from climate_ref_core.regression.capture import (
    _redact_source_paths,
    build_native_snapshot,
    copy_native_outputs,
    materialise_native,
    native_output_files,
    redact_step_log,
    strip_provenance_artefact_keys,
    write_committed_bundle,
)
from climate_ref_core.regression.manifest import COMMITTED_BUNDLE_FILES, NativeEntry, sha256_file
from climate_ref_core.regression.store import NativeStore
from climate_ref_core.software_environment import ENVIRONMENT_FILE


def _seed_execution(scratch, fragment, *, output_dir, test_data_dir):
    """Write a minimal committed bundle + log into scratch/fragment."""
    base = scratch / fragment
    base.mkdir(parents=True, exist_ok=True)
    (base / EXECUTION_LOG_FILENAME).write_text("ran ok\n")
    # diagnostic.json (metric bundle) embeds an absolute path -> must be sanitised.
    (base / "diagnostic.json").write_text(
        json.dumps({"provenance": {"path": str(output_dir), "data": str(test_data_dir)}})
    )
    # output.json is a valid (empty) CMEC output bundle so copy can introspect it.
    (base / "output.json").write_text(json.dumps(CMECOutput.create_template()))
    (base / "series.json").write_text(json.dumps([{"v": str(output_dir)}]))
    return base


def test_write_committed_bundle_sanitises_and_digests(tmp_path):
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    source = _seed_execution(tmp_path / "scratch", "frag", output_dir=output_dir, test_data_dir=test_data_dir)
    regression_dir = tmp_path / "regression"

    digests = write_committed_bundle(
        source,
        regression_dir,
        placeholders=PlaceholderMap.for_baseline(test_data_dir=test_data_dir).with_output(output_dir),
    )

    assert set(digests) == {"series.json", "diagnostic.json", "output.json"}
    written = (regression_dir / "diagnostic.json").read_text()
    assert str(output_dir) not in written
    assert PLACEHOLDER_OUTPUT_DIR in written
    assert PLACEHOLDER_TEST_DATA_DIR in written
    # Digest is over the sanitised bytes as they sit on disk.
    assert digests["diagnostic.json"] == sha256_file(regression_dir / "diagnostic.json")


def test_write_committed_bundle_rejects_unbound_placeholders(tmp_path):
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    source = _seed_execution(tmp_path / "scratch", "frag", output_dir=output_dir, test_data_dir=test_data_dir)
    regression_dir = tmp_path / "regression"

    with pytest.raises(ValueError, match="with_output"):
        write_committed_bundle(
            source, regression_dir, placeholders=PlaceholderMap.for_baseline(test_data_dir=test_data_dir)
        )


def _sig_figs(value: float) -> int:
    """Count the significant figures in ``value``'s shortest round-trip repr."""
    # ``repr`` gives Python's shortest decimal that round-trips to the same float,
    # so it reflects the value's true precision rather than padding it out.
    text = repr(value)
    mantissa = text.lstrip("-").split("e")[0]
    digits = mantissa.replace(".", "").lstrip("0").rstrip("0")
    return len(digits) if digits else 1


def _assert_floats_rounded(obj, max_sig_figs=7):
    """Recursively assert every float in ``obj`` has at most ``max_sig_figs`` figures."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, float):
        assert _sig_figs(obj) <= max_sig_figs, f"{obj!r} exceeds {max_sig_figs} sig figs"
    elif isinstance(obj, dict):
        for value in obj.values():
            _assert_floats_rounded(value, max_sig_figs)
    elif isinstance(obj, list):
        for item in obj:
            _assert_floats_rounded(item, max_sig_figs)


def test_write_committed_bundle_rounds_floats(tmp_path):
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    source = tmp_path / "scratch" / "frag"
    source.mkdir(parents=True)
    # Full-precision floats that round to fewer sig figs at write time.
    source_diag = {"PROVENANCE": {"score": 1.843240715970751, "rmse": 2.813496471229112}}
    (source / "diagnostic.json").write_text(json.dumps(source_diag))
    source_series = [{"dimensions": {"region": "global"}, "values": [1.761333624017425, 9.87654321]}]
    (source / "series.json").write_text(json.dumps(source_series))
    regression_dir = tmp_path / "regression"

    write_committed_bundle(
        source,
        regression_dir,
        placeholders=PlaceholderMap.for_baseline(test_data_dir=test_data_dir).with_output(output_dir),
    )

    diag = json.loads((regression_dir / "diagnostic.json").read_text())
    series = json.loads((regression_dir / "series.json").read_text())
    _assert_floats_rounded(diag)
    _assert_floats_rounded(series)
    # The actual rounded values, not merely "<= 7 figures".
    assert diag["PROVENANCE"]["score"] == 1.843241
    assert series[0]["values"] == [1.761334, 9.876543]


def test_write_committed_bundle_canonicalises_every_file(tmp_path):
    # Every committed file is re-dumped into one canonical form (sorted keys, rounded floats), so the
    # committed bytes are deterministic regardless of how the diagnostic originally serialised them,
    # and a re-mint is byte-identical (stable digests across machines).
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    source = tmp_path / "scratch" / "frag"
    source.mkdir(parents=True)
    # output.json written the native (Pydantic) way: indent=2, keys NOT sorted, no floats.
    CMECOutput.model_validate(CMECOutput.create_template()).dump_to_json(source / "output.json")
    # Float-bearing artefacts that rounding must rewrite.
    (source / "diagnostic.json").write_text(json.dumps({"PROVENANCE": {"score": 1.843240715970751}}))
    (source / "series.json").write_text(
        json.dumps([{"dimensions": {"region": "global"}, "values": [1.761333624017425]}])
    )
    regression_dir = tmp_path / "regression"

    def _mint() -> dict[str, bytes]:
        write_committed_bundle(
            source,
            regression_dir,
            placeholders=PlaceholderMap.for_baseline(test_data_dir=test_data_dir).with_output(output_dir),
        )
        return {name: (regression_dir / name).read_bytes() for name in COMMITTED_BUNDLE_FILES}

    first = _mint()

    # output.json keys are sorted canonically (not left in native Pydantic order)...
    out = json.loads(first["output.json"])
    assert list(out.keys()) == sorted(out.keys())
    # ...the float-bearing artefacts are rounded...
    assert json.loads(first["diagnostic.json"])["PROVENANCE"]["score"] == 1.843241
    assert json.loads(first["series.json"])[0]["values"] == [1.761334]
    # ...and a re-mint produces byte-identical committed bytes.
    assert _mint() == first


def _leaky_provenance(software_root: Path, output_dir: Path) -> dict:
    """A CMEC provenance block: host/user fields to redact + absolute paths to placeholder."""
    return {
        "commandLine": (
            f"{software_root}/conda/pmp/bin/mean_climate_driver.py "
            f"-p {software_root}/params/pmp_param.py "
            f"--test_data_path {output_dir} --cmec"
        ),
        "date": "2026-06-24 12:30:54",
        "userId": "jared",
        "platform": {"Name": "gus", "OS": "Linux", "Version": "6.12.88+deb13-amd64"},
        "conda": {"Platform": "osx-64"},
    }


def test_write_committed_bundle_redacts_and_placeholders_provenance(tmp_path):
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    software_root = (tmp_path / "software").resolve()
    source = tmp_path / "scratch" / "frag"
    source.mkdir(parents=True)
    # Metric bundle: leaky uppercase PROVENANCE + a float so rounding also runs.
    (source / "diagnostic.json").write_text(
        json.dumps(
            {"PROVENANCE": _leaky_provenance(software_root, output_dir), "RESULTS": {"score": 1.2345678901}}
        )
    )
    # Output bundle: leaky lowercase provenance, float-free, native indent=2 layout.
    output_obj = CMECOutput.create_template()
    output_obj["provenance"].update(_leaky_provenance(software_root, output_dir))
    (source / "output.json").write_text(json.dumps(output_obj, indent=2))
    (source / "series.json").write_text(json.dumps([]))
    regression_dir = tmp_path / "regression"

    digests = write_committed_bundle(
        source,
        regression_dir,
        placeholders=PlaceholderMap.for_baseline(
            test_data_dir=test_data_dir, software_root_dir=software_root
        ).with_output(output_dir),
    )

    for filename in ("diagnostic.json", "output.json"):
        text = (regression_dir / filename).read_text()
        # date and userId are redacted as structured fields...
        assert '"userId": "<USER>"' in text
        assert '"date": "<DATE>"' in text
        # ...the command line is kept but made portable via path placeholders (not nuked)...
        assert "<COMMAND_LINE>" not in text
        assert "mean_climate_driver.py" in text
        assert PLACEHOLDER_SOFTWARE_ROOT_DIR in text
        assert PLACEHOLDER_OUTPUT_DIR in text
        # ...and no personal / host / absolute-path / timestamp data survives.
        assert "jared" not in text
        assert "gus" not in text  # hostname (platform.Name) redacted
        assert "6.12.88+deb13-amd64" not in text  # kernel version (platform.Version) redacted
        assert "osx-64" not in text  # conda platform (conda.Platform) redacted
        assert str(software_root) not in text
        assert str(output_dir) not in text
        assert "2026-06-24 12:30:54" not in text
        # Digest is taken over the sanitised bytes exactly as they sit on disk.
        assert digests[filename] == sha256_file(regression_dir / filename)

    # Structured redaction survives float-rounding in the metric bundle.
    diag = json.loads((regression_dir / "diagnostic.json").read_text())
    assert diag["PROVENANCE"]["userId"] == "<USER>"
    assert diag["PROVENANCE"]["date"] == "<DATE>"
    # Host and platform fields redacted so a baseline stays portable across machines and OSes.
    assert diag["PROVENANCE"]["platform"]["Name"] == "<HOSTNAME>"
    assert diag["PROVENANCE"]["platform"]["Version"] == "<HOST_VERSION>"
    assert diag["PROVENANCE"]["platform"]["OS"] == "<OS>"
    assert diag["PROVENANCE"]["conda"]["Platform"] == "<CONDA_PLATFORM>"
    assert diag["RESULTS"]["score"] == 1.234568

    # output.json is re-dumped canonically (sorted keys); every provenance key is still present.
    out = json.loads((regression_dir / "output.json").read_text())
    assert list(out["provenance"].keys()) == sorted(output_obj["provenance"].keys())


def test_redaction_leaves_clean_provenance_untouched(tmp_path):
    # A bundle whose provenance carries no host/user fields gains no redaction placeholders;
    # canonicalisation still applies and produces valid sorted-key JSON.
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    test_data_dir = (tmp_path / "test-data").resolve()
    source = tmp_path / "scratch" / "frag"
    source.mkdir(parents=True)
    (source / "output.json").write_text(json.dumps(CMECOutput.create_template(), indent=2))
    (source / "diagnostic.json").write_text(json.dumps({"RESULTS": {"score": 1.0}}))
    (source / "series.json").write_text(json.dumps([]))
    regression_dir = tmp_path / "regression"

    write_committed_bundle(
        source,
        regression_dir,
        placeholders=PlaceholderMap.for_baseline(test_data_dir=test_data_dir).with_output(output_dir),
    )

    text = (regression_dir / "output.json").read_text()
    # No redaction placeholders introduced for an already-clean bundle.
    assert "<USER>" not in text
    assert "<HOSTNAME>" not in text
    # The committed file is valid canonical JSON with sorted keys.
    out = json.loads(text)
    assert list(out.keys()) == sorted(out.keys())


def test_redact_source_paths_is_checkout_agnostic():
    # A committed baseline minted on one machine and re-derived on another must redact the in-repo
    # driver/param path prefix to the same token regardless of the checkout root.
    suffix = "packages/climate-ref-pmp/src/climate_ref_pmp/drivers/enso_driver.py --mc ENSO"
    mac = f"python /Users/jane/code/climate-ref/{suffix}"
    linux = f"python /home/ci/work/climate-ref/{suffix}"
    expected = f"python <SOURCE_DIR>/{suffix}"
    assert _redact_source_paths(mac) == expected
    assert _redact_source_paths(linux) == expected


def test_redact_source_paths_leaves_other_tokens_untouched():
    # Already-portable placeholders (conda software root, test data, output dir) are not in-repo
    # package paths and must survive the source-path redaction unchanged.
    for token_path in (
        "<SOFTWARE_ROOT_DIR>/conda/pmp-abc/bin/mean_climate_driver",
        "<TEST_DATA_DIR>/enso_tel/cmip6/regression",
        "<OUTPUT_DIR>/input_ENSO.json",
    ):
        assert _redact_source_paths(token_path) == token_path


class _FakeResult:
    def __init__(self, metric_bundle_filename, output_bundle_filename=None, series_filename=None):
        self.metric_bundle_filename = metric_bundle_filename
        self.output_bundle_filename = output_bundle_filename
        self.series_filename = series_filename


def _touch(base, *names):
    for name in names:
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).touch()


def test_native_output_files_leaves_out_run_artefacts(tmp_path):
    # Logs and other files the bundles do not name change between runs, so they are not stored
    base = _seed_execution(tmp_path, "frag", output_dir=tmp_path, test_data_dir=tmp_path)
    _touch(base, "run/main_log.txt")
    result = _FakeResult("diagnostic.json", "output.json", "series.json")

    files = native_output_files(base, result)

    assert [p.as_posix() for p in files] == ["diagnostic.json", "output.json", "series.json"]


def test_native_output_files_includes_reconstruction_inputs(tmp_path):
    _touch(
        tmp_path,
        "bundle.json",
        "run/a/provenance.yml",
        "run/b/provenance.yml",
        "a/b/c/deep_cmec.json",
        "leave_me_alone.log",
    )
    result = _FakeResult("bundle.json")

    files = native_output_files(tmp_path, result, ("run/*/provenance.yml", "**/*_cmec.json"))

    assert [p.as_posix() for p in files] == [
        "bundle.json",
        "run/a/provenance.yml",
        "run/b/provenance.yml",
        "a/b/c/deep_cmec.json",
    ]


def test_native_output_files_dedupes_and_skips_directories(tmp_path):
    _touch(tmp_path, "bundle.json", "series.json", "run/keep.yml")
    result = _FakeResult("bundle.json", series_filename="series.json")

    files = native_output_files(tmp_path, result, ("*.json", "run", "run/*"))

    assert [p.as_posix() for p in files] == ["bundle.json", "series.json", "run/keep.yml"]


def test_copy_native_outputs(tmp_path):
    source = tmp_path / "execution"
    _touch(source, "bundle.json", "run/a/provenance.yml", "run/main_log.txt")
    destination = tmp_path / "slot"

    copied = copy_native_outputs(source, destination, _FakeResult("bundle.json"), ("run/*/provenance.yml",))

    assert [p.as_posix() for p in copied] == ["bundle.json", "run/a/provenance.yml"]
    assert sorted(p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()) == [
        "bundle.json",
        "run/a/provenance.yml",
    ]


def test_native_output_files_leaves_out_provenance_document(tmp_path):
    # The PROV document is rebuilt from the other native files on replay, so it is not stored,
    # although the output bundle names it and the results copy requires it
    base = _seed_execution(tmp_path, "frag", output_dir=tmp_path, test_data_dir=tmp_path)
    bundle = CMECOutput.create_template()
    bundle["provenance"][OutputCV.PROV_DOCUMENT.value] = PROVENANCE_DOCUMENT
    bundle["provenance"][OutputCV.CITATIONS.value] = CITATIONS_FILE
    (base / "output.json").write_text(json.dumps(bundle))
    _touch(base, PROVENANCE_DOCUMENT)
    _touch(base, CITATIONS_FILE)
    result = _FakeResult("diagnostic.json", "output.json", "series.json")

    files = native_output_files(base, result, ("*.json", "*.bib"))

    assert PROVENANCE_DOCUMENT not in [p.as_posix() for p in files]
    assert CITATIONS_FILE not in [p.as_posix() for p in files]
    assert [p.as_posix() for p in files] == ["diagnostic.json", "output.json", "series.json"]


def _step_record(started, ended):
    return {
        "name": "run-provider",
        "agent": "climate-ref-example==1.0",
        "started": started,
        "ended": ended,
        "used": ["/data/tas.nc"],
    }


def test_redact_step_log(tmp_path):
    log = tmp_path / STEP_LOG
    log.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                _step_record("2026-11-30T10:00:00+00:00", "2026-11-30T10:05:00+00:00"),
                _step_record("2026-11-30T10:05:00+00:00", ""),
            )
        )
        + "\n\n"
    )

    redact_step_log(log)

    records = [json.loads(line) for line in log.read_text().splitlines()]
    expected = _step_record(_TIME_PLACEHOLDER, _TIME_PLACEHOLDER) | {
        "agent": "climate-ref-example==<VERSION>"
    }
    assert records == [expected] * 2
    assert log.read_text().endswith("}\n")


def test_redact_step_log_tool_activities(tmp_path):
    # Tool activities nested in a step change from run to run like the step itself
    log = tmp_path / STEP_LOG
    # A call the tool made back into the REF is redacted like the call itself
    callback = {
        "name": "ref/coarsen",
        "started": "2026-11-30T10:00:10+00:00",
        "ended": "2026-11-30T10:00:20+00:00",
        "tools": ["climate-ref-ilamb==0.20.5"],
    }
    activity = {
        "name": "pmp/mean_climate_driver",
        "started": "2026-11-30T10:00:00+00:00",
        "ended": "2026-11-30T10:01:00+00:00",
        "tools": ["pcmdi_metrics==3.9.2"],
        "commits": {"pcmdi_metrics": "abc"},
        "environment": "software:conda/pmp-a0cd98ec",
        "generated": ["out.nc"],
        "activities": [callback],
    }
    log.write_text(json.dumps(_step_record("", "") | {"activities": [activity]}) + "\n")

    redact_step_log(log)

    (redacted,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert redacted["activities"] == [
        activity
        | {
            "started": _TIME_PLACEHOLDER,
            "ended": _TIME_PLACEHOLDER,
            "tools": ["pcmdi_metrics==<VERSION>"],
            "commits": {"pcmdi_metrics": _COMMIT_PLACEHOLDER},
            "environment": _ENVIRONMENT_PLACEHOLDER,
            "activities": [
                callback
                | {
                    "started": _TIME_PLACEHOLDER,
                    "ended": _TIME_PLACEHOLDER,
                    "tools": ["climate-ref-ilamb==<VERSION>"],
                }
            ],
        }
    ]


def test_redact_step_log_run_and_commits(tmp_path):
    # Every run mints a new run UUID, and pinned commits change with the provider, like versions
    log = tmp_path / STEP_LOG
    step = _step_record("", "") | {"tools": ["esmvaltool==2.15.0"], "commits": {"esmvaltool": "edddf5f"}}
    run_record = {"run": "0b0a3d4e-5f1f-4c3a-9d6e-2f6b1e8c7a90", "output_fragment": "pmp/x/abc"}
    log.write_text(json.dumps(run_record) + "\n" + json.dumps(step) + "\n")

    redact_step_log(log)

    run, redacted = [json.loads(line) for line in log.read_text().splitlines()]
    assert run == {"run": _UUID_PLACEHOLDER, "output_fragment": _FRAGMENT_PLACEHOLDER}
    assert redacted["commits"] == {"esmvaltool": _COMMIT_PLACEHOLDER}


def test_redact_step_log_versions(tmp_path):
    # A release bump changes these, which must not change the stored step log
    log = tmp_path / STEP_LOG
    record = _step_record("", "") | {
        "ref_version": "0.20.5",
        "tools": ["esmvaltool==2.12.0", "no-version"],
    }
    log.write_text(json.dumps(record) + "\n")

    redact_step_log(log)

    (redacted,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert redacted["ref_version"] == "<VERSION>"
    assert redacted["agent"] == "climate-ref-example==<VERSION>"
    assert redacted["tools"] == ["esmvaltool==<VERSION>", "no-version"]
    assert redacted["used"] == record["used"]


def test_copy_native_outputs_redacts_step_log(tmp_path):
    # Two runs that differ only in their step times and versions store identical step logs
    digests = []
    runs = (("2026-11-30T10:00:00+00:00", "0.20.5"), ("2026-12-01T09:00:00+00:00", "0.21.0"))
    for run, (started, version) in enumerate(runs):
        source = tmp_path / f"execution{run}"
        _touch(source, "bundle.json")
        record = _step_record(started, started) | {
            "agent": f"climate-ref-example=={version}",
            "ref_version": version,
        }
        (source / STEP_LOG).write_text(json.dumps(record) + "\n")
        # The environment's snapshot differs between machines, so it is left out even when a glob matches it
        (source / ENVIRONMENT_FILE).write_text(
            json.dumps({"software:python/x": {"packages": {"a": version}}})
        )
        destination = tmp_path / f"slot{run}"

        copied = copy_native_outputs(
            source, destination, _FakeResult("bundle.json"), (STEP_LOG, ENVIRONMENT_FILE)
        )

        assert [p.as_posix() for p in copied] == ["bundle.json", STEP_LOG]
        assert not (destination / ENVIRONMENT_FILE).exists()
        # The execution's own log keeps its times
        assert started in (source / STEP_LOG).read_text()
        digests.append(sha256_file(destination / STEP_LOG))
    assert digests[0] == digests[1]


class TestStripProvenanceArtefactKeys:
    def test_removes_only_artefact_keys_from_provenance_block(self):
        bundle = CMECOutput.create_template()
        bundle["provenance"][OutputCV.PROV_DOCUMENT.value] = PROVENANCE_DOCUMENT
        bundle["provenance"][OutputCV.CITATIONS.value] = CITATIONS_FILE
        bundle["provenance"]["custom"] = "kept"
        bundle["data"] = {"d": {"filename": "x.nc", OutputCV.PROV_DOCUMENT.value: "kept too"}}
        expected = json.loads(json.dumps(bundle))
        del expected["provenance"][OutputCV.PROV_DOCUMENT.value]
        del expected["provenance"][OutputCV.CITATIONS.value]

        assert strip_provenance_artefact_keys(bundle)
        assert bundle == expected

    @pytest.mark.parametrize(
        "bundle",
        [
            CMECOutput.create_template(),
            {"PROVENANCE": {OutputCV.PROV_DOCUMENT.value: PROVENANCE_DOCUMENT}},
            {"provenance": "not a block"},
            [{"provenance": {OutputCV.PROV_DOCUMENT.value: PROVENANCE_DOCUMENT}}],
            None,
        ],
    )
    def test_leaves_other_objects_unchanged(self, bundle):
        before = json.dumps(bundle)

        assert not strip_provenance_artefact_keys(bundle)
        assert json.dumps(bundle) == before


def test_write_committed_bundle_leaves_out_provenance_artefact_keys(tmp_path):
    output_dir = (tmp_path / "scratch" / "frag").resolve()
    source = _seed_execution(tmp_path / "scratch", "frag", output_dir=output_dir, test_data_dir=tmp_path)
    bundle = CMECOutput.create_template()
    bundle["provenance"][OutputCV.PROV_DOCUMENT.value] = PROVENANCE_DOCUMENT
    bundle["provenance"][OutputCV.CITATIONS.value] = CITATIONS_FILE
    (source / "output.json").write_text(json.dumps(bundle))
    without_key = tmp_path / "without"
    (without_key / "frag").mkdir(parents=True)
    for filename in ("diagnostic.json", "series.json"):
        (without_key / "frag" / filename).write_bytes((source / filename).read_bytes())
    (without_key / "frag" / "output.json").write_text(json.dumps(CMECOutput.create_template()))
    placeholders = PlaceholderMap.for_baseline(test_data_dir=tmp_path).with_output(output_dir)

    digests = write_committed_bundle(source, tmp_path / "regression", placeholders=placeholders)
    digests_without_key = write_committed_bundle(
        without_key / "frag", tmp_path / "regression-without", placeholders=placeholders
    )

    committed = json.loads((tmp_path / "regression" / "output.json").read_text())
    assert OutputCV.PROV_DOCUMENT.value not in committed["provenance"]
    assert OutputCV.CITATIONS.value not in committed["provenance"]
    # A bundle that names the PROV document gives the same committed bytes as one from before the key
    assert digests["output.json"] == digests_without_key["output.json"]


def test_build_native_snapshot_digests_relpaths(tmp_path):
    base = tmp_path / "results" / "frag"
    base.mkdir(parents=True)
    (base / "a.nc").write_bytes(b"data-a")
    (base / "sub").mkdir()
    (base / "sub" / "b.png").write_bytes(b"data-b")

    snapshot = build_native_snapshot(base, [Path("a.nc"), Path("sub/b.png")])

    assert set(snapshot) == {"a.nc", "sub/b.png"}
    assert snapshot["a.nc"].size == len(b"data-a")
    assert snapshot["a.nc"].sha256 == sha256_file(base / "a.nc")


def test_materialise_native_round_trip(tmp_path):
    # Put two blobs into a local store, snapshot them, then materialise.
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.nc").write_bytes(b"alpha")
    (src / "b.png").write_bytes(b"beta")
    store = NativeStore(url=str(tmp_path / "store"))

    snapshot = build_native_snapshot(src, [Path("a.nc"), Path("b.png")])
    for relpath, entry in snapshot.items():
        digest = store.put(src / relpath)
        assert digest == entry.sha256

    dest = tmp_path / "dest"
    materialise_native(snapshot, store, dest)

    assert (dest / "a.nc").read_bytes() == b"alpha"
    assert (dest / "b.png").read_bytes() == b"beta"


@pytest.mark.parametrize(
    "relpath",
    ["../escape.nc", "../../etc/passwd", "/abs/path.nc", "sub/../../escape.nc"],
)
def test_materialise_native_rejects_path_traversal(tmp_path, relpath):
    store = NativeStore(url=str(tmp_path / "store"))
    native = {relpath: NativeEntry(sha256="0" * 64, size=1)}
    with pytest.raises(ValueError, match=r"Unsafe native path"):
        materialise_native(native, store, tmp_path / "dest")

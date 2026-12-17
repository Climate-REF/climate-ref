"""Exercise the controller and a disposable xdist worker, without exhausting memory."""

import json
import os
import subprocess
import sys
import textwrap


def test_worker_failure_report(tmp_path):
    (tmp_path / "conftest.py").write_text(
        textwrap.dedent("""
        from pathlib import Path
        from climate_ref_core import resources

        resources._cgroup_directory = lambda: Path.cwd()
        """)
    )
    (tmp_path / "memory.max").write_text(str(2**30))
    (tmp_path / "memory.current").write_text(str(2**29))
    (tmp_path / "memory.events").write_text("max 0\noom 0\noom_kill 3\n")
    (tmp_path / "io.stat").write_text("8:0 wbytes=7")
    (tmp_path / "test_sample.py").write_text(
        textwrap.dedent("""
        import os
        import time
        from pathlib import Path
        import pytest

        def test_crash():
            os._exit(9)

        def test_oom():
            Path("io.stat").write_text("8:0 rbytes=100 wbytes=7\\n8:1 wbytes=1073741824")
            Path("memory.current").write_text(str(2**30))
            Path("memory.events").write_text("max 6\\noom 2\\noom_kill 4\\n")
            os._exit(9)

        @pytest.mark.timeout(0.2)
        def test_hang():
            time.sleep(5)

        def test_recovered():
            pass
        """)
    )
    summary = tmp_path / "summary.md"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "xdist.plugin",
            "-p",
            "pytest_timeout",
            "-p",
            "climate_ref.pytest_resources",
            "-n",
            "1",
            "--timeout-method=signal",
            "--junitxml=report.xml",
            "-q",
        ],
        cwd=tmp_path,
        check=False,
        env={**env, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "GITHUB_STEP_SUMMARY": str(summary)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1, result.stdout
    rows = [json.loads(line) for line in (tmp_path / "test-resources.jsonl").read_text().splitlines()]
    cases = {row["nodeid"].split("::")[-1]: row for row in rows}
    assert len(rows) == 4, result.stdout
    assert {name: row["outcome"] for name, row in cases.items()} == {
        "test_crash": "crashed",
        "test_oom": "crashed",
        "test_hang": "failed",
        "test_recovered": "passed",
    }, result.stdout
    assert cases["test_crash"]["events"]["oom_kill"] == 0
    oom = cases["test_oom"]
    assert cases["test_crash"]["written_bytes"] == 0
    assert oom["written_bytes"] == 2**30
    assert cases["test_hang"]["written_bytes"] == 0
    assert cases["test_recovered"]["written_bytes"] == 0
    assert "| 1.00 GiB |" in summary.read_text()
    assert oom["events"] == {"max": 6, "oom": 2, "oom_kill": 1}
    assert oom["cgroup_peak_bytes"] == oom["limit_bytes"] == 2**30
    assert cases["test_hang"]["events"]["oom_kill"] == 0
    assert result.stdout.count("::warning::OOM kill in runner") == 1
    assert "runner memory reached" in result.stdout
    assert "test_recovered" in summary.read_text()
    assert "Timeout" in (tmp_path / "report.xml").read_text()


def test_block_writes_unavailable(tmp_path):
    from climate_ref.pytest_resources import _written_bytes  # noqa: PLC0415

    assert _written_bytes(None) is None
    assert _written_bytes(tmp_path) is None
    (tmp_path / "io.stat").write_text("8:0 rbytes=0 wbytes=unknown")
    assert _written_bytes(tmp_path) is None

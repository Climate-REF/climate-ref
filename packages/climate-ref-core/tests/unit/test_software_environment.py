"""Unit tests for :mod:`climate_ref_core.software_environment`."""

import importlib.metadata
import json
import shutil
import subprocess

import pytest

from climate_ref_core.providers import CondaDiagnosticProvider, DiagnosticProvider
from climate_ref_core.software_environment import (
    ENVIRONMENT_FILE,
    SoftwareEnvironment,
    _git_head,
    _read_environments,
    _record_environment,
    _ref_commits,
    conda_environment,
    distribution_commit,
    python_environment,
)


def _dist_info(site_packages, name, version, *, requires=(), direct_url=None):
    """Write a minimal dist-info directory and return its distribution."""
    path = site_packages / f"{name}-{version}.dist-info"
    path.mkdir(parents=True)
    metadata = [f"Name: {name}", f"Version: {version}", *(f"Requires-Dist: {r}" for r in requires)]
    (path / "METADATA").write_text("\n".join(metadata) + "\n")
    if direct_url is not None:
        (path / "direct_url.json").write_text(json.dumps(direct_url))
    return importlib.metadata.PathDistribution(path)


def _git(checkout, *args):
    command = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@example.org", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603


class TestDistributionCommit:
    def test_vcs_install(self, tmp_path):
        distribution = _dist_info(
            tmp_path,
            "tool",
            "1.0",
            direct_url={
                "url": "https://example.org/tool.git",
                "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
            },
        )

        assert distribution_commit(distribution) == "a" * 40

    def test_local_version(self, tmp_path):
        distribution = _dist_info(tmp_path, "esmvalcore", "2.15.0.dev47+gd7569120c")

        assert distribution_commit(distribution) == "d7569120c"

    def test_package_without_a_commit(self, tmp_path):
        # A wheel from an index, or a conda build from a feedstock directory
        plain = _dist_info(tmp_path, "ilamb3", "2026.6.15")
        conda = _dist_info(
            tmp_path, "pcmdi_metrics", "3.9.2", direct_url={"url": "file:///feedstock/work", "dir_info": {}}
        )

        assert distribution_commit(plain) is None
        assert distribution_commit(conda) is None

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_editable_checkout(self, tmp_path):
        checkout = tmp_path / "checkout"
        checkout.mkdir()
        _git(checkout, "init", "-q")
        (checkout / "a.py").write_text("a = 1\n")
        _git(checkout, "add", "a.py")
        _git(checkout, "commit", "-q", "-m", "a")
        head = _git(checkout, "rev-parse", "HEAD")
        distribution = _dist_info(
            tmp_path / "site",
            "pkg",
            "1.0",
            direct_url={"url": checkout.as_uri(), "dir_info": {"editable": True}},
        )

        _git_head.cache_clear()
        assert distribution_commit(distribution) == head

        (checkout / "a.py").write_text("a = 2\n")
        _git_head.cache_clear()
        assert distribution_commit(distribution) == f"{head}-dirty"
        _git_head.cache_clear()

    def test_editable_outside_a_checkout(self, tmp_path):
        directory = tmp_path / "not-a-checkout"
        directory.mkdir()
        distribution = _dist_info(
            tmp_path / "site",
            "pkg",
            "1.0",
            direct_url={"url": directory.as_uri(), "dir_info": {"editable": True}},
        )

        _git_head.cache_clear()
        assert distribution_commit(distribution) is None
        _git_head.cache_clear()

    def test_ref_commits_leaves_out_unknown_packages(self, mocker):
        mocker.patch(
            "climate_ref_core.software_environment._installed_commit", side_effect={"climate-ref": "abc"}.get
        )

        assert _ref_commits(["climate-ref", "climate-ref-missing"]) == {"climate-ref": "abc"}


def _conda_package(prefix, name, version, depends=(), subdir="linux-64"):
    meta = prefix / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "version": version, "depends": list(depends), "subdir": subdir}
    (meta / f"{name}-{version}-0.json").write_text(json.dumps(record))


@pytest.fixture
def conda_prefix(tmp_path):
    prefix = tmp_path / "conda" / "tool-0123abcd"
    _conda_package(prefix, "python", "3.12.1")
    _conda_package(prefix, "numpy", "2.1.0", ["python >=3.10"])
    _conda_package(prefix, "tool", "2.0", ["numpy >=1.24", "dep", "python"], subdir="noarch")
    _conda_package(prefix, "dep", "0.5")
    _conda_package(prefix, "unrelated", "9")
    (prefix / "conda-meta" / "history").write_text("not a package")
    site_packages = prefix / "lib" / "python3.12" / "site-packages"
    # A conda package's own metadata, and a package conda does not know
    _dist_info(site_packages, "tool", "2.0")
    _dist_info(
        site_packages,
        "pip_tool",
        "1.0+gabc1234",
        requires=["requests>=2", "pytest; extra == 'test'"],
    )
    _dist_info(site_packages, "requests", "2.32.0")
    _dist_info(site_packages, "pytest", "8.0")
    return prefix


class TestCondaEnvironment:
    def test_snapshot(self, conda_prefix):
        environment = conda_environment(conda_prefix, ("tool", "pip-tool"))

        assert environment.reference == "software:conda/tool-0123abcd"
        assert environment.platform == "linux-64"
        assert environment.python == "3.12.1"
        assert environment.packages == {
            "python": "3.12.1",
            "numpy": "2.1.0",
            "tool": "2.0",
            "dep": "0.5",
            "unrelated": "9",
            "pip_tool": "1.0+gabc1234",
            "requests": "2.32.0",
            "pytest": "8.0",
        }
        # The tools, their direct dependencies (not those of an extra) and the core packages
        assert environment.selected == ("dep", "numpy", "pip_tool", "python", "requests", "tool")
        assert environment.commits == {"pip-tool": "abc1234"}
        assert environment.version("PIP-TOOL") == "1.0+gabc1234"
        assert environment.version("missing") is None

    def test_provider(self, conda_prefix, mocker):
        provider = CondaDiagnosticProvider("Tool", "1.0")
        provider.prefix = conda_prefix.parent
        mocker.patch.object(CondaDiagnosticProvider, "env_path", new=conda_prefix)

        environment = provider.software_environment(("tool",))

        assert environment is not None
        assert environment.reference == "software:conda/tool-0123abcd"
        mocker.patch.object(CondaDiagnosticProvider, "env_path", new=conda_prefix.parent / "missing")
        assert provider.software_environment(("tool",)) is None

    def test_provider_failure_gives_none(self, mocker):
        provider = CondaDiagnosticProvider("Tool", "1.0")
        # No prefix is configured

        assert provider.software_environment(("tool",)) is None


class TestPythonEnvironment:
    def test_snapshot(self):
        environment = python_environment(("climate-ref-core",))

        assert environment.reference == f"software:python/{environment.packages_sha256[:16]}"
        assert environment.packages["climate-ref-core"] == importlib.metadata.version("climate-ref-core")
        assert {"climate-ref-core", "python", "attrs"} <= set(environment.selected)
        assert len(environment.selected) < len(environment.packages)
        # The snapshot is cached
        assert python_environment(("climate-ref-core",)) is environment

    def test_provider(self):
        environment = DiagnosticProvider("In-process", "1.0").software_environment(())

        assert environment is not None
        assert environment.reference.startswith("software:python/")


def test_record_and_read_environments(tmp_path, conda_prefix):
    output = tmp_path / "out"
    assert _read_environments(output) == {}

    first = conda_environment(conda_prefix, ("tool",))
    second = SoftwareEnvironment(
        reference="software:python/abc", platform="x", python="3", packages={"a": "1"}
    )
    _record_environment(output, first)
    _record_environment(output, second)

    environments = _read_environments(output)
    assert set(environments) == {first.reference, second.reference}
    assert environments[first.reference] == json.loads(json.dumps(first.to_record()))
    assert environments[first.reference]["packages_sha256"] == first.packages_sha256

    (output / ENVIRONMENT_FILE).write_text("not json")
    assert _read_environments(output) == {}

"""
Snapshots of the software environments tools run in, and git commits of installed software.

Environments are identified by ``software:conda/<environment directory name>`` for a provider's
conda environment, or ``software:python/<hash of the installed distributions>`` for the REF's own.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sysconfig
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import attrs
from loguru import logger

__all__ = [
    "ENVIRONMENT_FILE",
    "SoftwareEnvironment",
    "conda_environment",
    "distribution_commit",
    "python_environment",
]

ENVIRONMENT_FILE = "ref_environment.json"
"""File in the output directory that holds the snapshots of the environments the tools ran in."""

_CONDA_PREFIX = "software:conda/"
"""Prefix of the references of conda environments."""

_PYTHON_PREFIX = "software:python/"
"""Prefix of the references of the REF's Python environment."""

_CORE_PACKAGES = frozenset(
    {
        "python",
        "numpy",
        "scipy",
        "pandas",
        "xarray",
        "dask",
        "netcdf4",
        "h5netcdf",
        "cftime",
        "libnetcdf",
        "hdf5",
        "matplotlib",
    }
)
"""Packages whose versions are recorded for every environment, besides the tools and their dependencies."""

_GIT_TIMEOUT = 5
"""Seconds to wait for ``git`` when reading the commit of an editable install."""

_DIRTY_SUFFIX = "-dirty"
"""Suffix of a commit whose checkout had uncommitted changes."""

_LOCAL_GIT_VERSION = re.compile(r"\+g([0-9a-f]{7,40})(?:\.|$)")
"""The commit in a local version such as ``2.15.0.dev47+gd7569120c``."""

_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _normalise_name(name: str) -> str:
    """Return a package name normalised as in PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


@functools.cache
def _git_head(directory: str) -> str | None:
    """
    Return the commit checked out in the git repository holding ``directory``, or None.

    ``-dirty`` is appended when tracked files have uncommitted changes.
    """
    try:
        head = subprocess.run(  # noqa: S603
            ["git", "-C", directory, "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
            check=True,
        ).stdout.strip()
        status = subprocess.run(  # noqa: S603
            ["git", "-C", directory, "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not re.fullmatch(r"[0-9a-f]{40,64}", head):
        return None
    return f"{head}{_DIRTY_SUFFIX}" if status else head


def distribution_commit(distribution: importlib.metadata.Distribution) -> str | None:
    """
    Return the git commit an installed distribution was built from, or None if it records none.

    The commit is read from its ``direct_url.json``, its local version (``+g<hash>``),
    or for an editable install the git repository it was installed from.

    Parameters
    ----------
    distribution
        The installed distribution
    """
    direct_url: Any = None
    try:
        text = distribution.read_text("direct_url.json")
        direct_url = json.loads(text) if text else None
    except (OSError, ValueError):
        direct_url = None
    if isinstance(direct_url, dict):
        vcs_info = direct_url.get("vcs_info")
        if isinstance(vcs_info, dict) and isinstance(vcs_info.get("commit_id"), str):
            return str(vcs_info["commit_id"])
    match = _LOCAL_GIT_VERSION.search(distribution.version or "")
    if match:
        return match.group(1)
    if isinstance(direct_url, dict):
        dir_info = direct_url.get("dir_info")
        url = urlparse(str(direct_url.get("url", "")))
        if isinstance(dir_info, dict) and dir_info.get("editable") and url.scheme == "file":
            directory = Path(unquote(url.path))
            if directory.is_dir():
                return _git_head(str(directory))
    return None


@functools.cache
def _installed_commit(name: str) -> str | None:
    """Return the git commit of a distribution installed in the running Python, or None."""
    try:
        return distribution_commit(importlib.metadata.distribution(name))
    except Exception:
        return None


def _ref_commits(names: Iterable[str]) -> dict[str, str]:
    """Return the git commits of installed REF packages, by name, for those that record one."""
    commits = {}
    for name in names:
        commit = _installed_commit(name)
        if commit is not None:
            commits[name] = commit
    return commits


def _requirement_names(requirements: Iterable[str]) -> set[str]:
    """Return the normalised names of requirements, leaving out those of extras."""
    names = set()
    for requirement in requirements:
        if "extra ==" in requirement.replace("extra==", "extra =="):
            continue
        match = _REQUIREMENT_NAME.match(requirement)
        if match:
            names.add(_normalise_name(match.group(1)))
    return names


@attrs.frozen
class SoftwareEnvironment:
    """A snapshot of the software environment a tool ran in."""

    reference: str
    """Portable reference of the environment, such as ``software:conda/<name>``."""

    platform: str
    """The platform the environment is built for, such as ``linux-64``."""

    python: str
    """Version of Python in the environment, or empty if it has none."""

    packages: dict[str, str]
    """Every installed package, by name, mapped to its version."""

    selected: tuple[str, ...] = ()
    """Names of the packages whose versions are listed in provenance documents."""

    commits: dict[str, str] = attrs.field(factory=dict)
    """Git commits of the tools, by name, for those whose install records one."""

    @property
    def packages_sha256(self) -> str:
        """SHA-256 of the sorted ``name==version`` lines of every package."""
        lines = "\n".join(f"{name}=={version}" for name, version in sorted(self.packages.items()))
        return hashlib.sha256(lines.encode()).hexdigest()

    def version(self, name: str) -> str | None:
        """Return the version of a package, or None if it is not installed."""
        wanted = _normalise_name(name)
        return next((v for n, v in self.packages.items() if _normalise_name(n) == wanted), None)

    def to_record(self) -> dict[str, Any]:
        """Return the snapshot as JSON for :data:`ENVIRONMENT_FILE`."""
        return {
            "platform": self.platform,
            "python": self.python,
            "packages": dict(sorted(self.packages.items())),
            "packages_sha256": self.packages_sha256,
            "selected": list(self.selected),
            "commits": dict(sorted(self.commits.items())),
        }


def _select(
    packages: Mapping[str, str], focus: Sequence[str], dependencies: Mapping[str, set[str]]
) -> tuple[str, ...]:
    """Return the installed packages among the tools, their direct dependencies and the core packages."""
    wanted = {_normalise_name(name) for name in (*focus, *_CORE_PACKAGES)}
    for name in focus:
        wanted |= dependencies.get(_normalise_name(name), set())
    return tuple(sorted(name for name in packages if _normalise_name(name) in wanted))


def _focus_commits(
    distributions: Mapping[str, importlib.metadata.Distribution], focus: Sequence[str]
) -> dict[str, str]:
    commits = {}
    for name in focus:
        distribution = distributions.get(_normalise_name(name))
        commit = distribution_commit(distribution) if distribution is not None else None
        if commit is not None:
            commits[name] = commit
    return commits


@functools.cache
def _python_environment(focus: tuple[str, ...]) -> SoftwareEnvironment:
    distributions: dict[str, importlib.metadata.Distribution] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            distributions.setdefault(_normalise_name(name), distribution)
    packages = {str(d.metadata["Name"]): str(d.version) for d in distributions.values()}
    dependencies = {name: _requirement_names(d.requires or ()) for name, d in distributions.items()}
    environment = SoftwareEnvironment(
        reference="",
        platform=sysconfig.get_platform(),
        python=platform.python_version(),
        packages={**packages, "python": platform.python_version()},
        selected=(),
        commits=_focus_commits(distributions, focus),
    )
    return attrs.evolve(
        environment,
        reference=f"{_PYTHON_PREFIX}{environment.packages_sha256[:16]}",
        selected=_select(environment.packages, focus, dependencies),
    )


def python_environment(focus: Sequence[str] = ()) -> SoftwareEnvironment:
    """
    Return a snapshot of the Python environment the REF runs in.

    Parameters
    ----------
    focus
        The tools that run in it, whose dependencies and commits are recorded
    """
    return _python_environment(tuple(focus))


def _site_packages(prefix: Path) -> list[Path]:
    """Return the ``site-packages`` directories of a conda environment."""
    return sorted(
        path
        for path in (*prefix.glob("lib/python*/site-packages"), prefix / "Lib" / "site-packages")
        if path.is_dir()
    )


def _conda_records(prefix: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted((prefix / "conda-meta").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("name") and record.get("version"):
            records.append(record)
    return records


@functools.cache
def _conda_environment(prefix: Path, focus: tuple[str, ...], modified: int) -> SoftwareEnvironment:
    del modified  # Only part of the cache key
    packages: dict[str, str] = {}
    dependencies: dict[str, set[str]] = {}
    subdirs = set()
    for record in _conda_records(prefix):
        name = str(record["name"])
        packages[name] = str(record["version"])
        dependencies[_normalise_name(name)] = _requirement_names(str(d) for d in record.get("depends") or ())
        if record.get("subdir") and record["subdir"] != "noarch":
            subdirs.add(str(record["subdir"]))

    distributions: dict[str, importlib.metadata.Distribution] = {}
    known = {_normalise_name(name) for name in packages}
    paths = [str(path) for path in _site_packages(prefix)]
    for distribution in importlib.metadata.distributions(path=paths) if paths else ():
        name = distribution.metadata["Name"]
        if not name:
            continue
        key = _normalise_name(name)
        distributions.setdefault(key, distribution)
        if key not in known:
            # Installed with pip, so conda does not know it
            known.add(key)
            packages[str(name)] = str(distribution.version)
        dependencies.setdefault(key, set()).update(_requirement_names(distribution.requires or ()))

    return SoftwareEnvironment(
        reference=f"{_CONDA_PREFIX}{prefix.name}",
        platform=sorted(subdirs)[0] if subdirs else sysconfig.get_platform(),
        python=packages.get("python", ""),
        packages=packages,
        selected=_select(packages, focus, dependencies),
        commits=_focus_commits(distributions, focus),
    )


def conda_environment(prefix: Path, focus: Sequence[str] = ()) -> SoftwareEnvironment:
    """
    Return a snapshot of the conda environment in ``prefix``, including packages installed with pip.

    Parameters
    ----------
    prefix
        The environment's directory
    focus
        The tools that run in it, whose dependencies and commits are recorded
    """
    meta = prefix / "conda-meta"
    modified = meta.stat().st_mtime_ns if meta.is_dir() else 0
    return _conda_environment(prefix, tuple(focus), modified)


def _record_environment(output_directory: Path, environment: SoftwareEnvironment) -> None:
    """Add an environment's snapshot to the output directory's :data:`ENVIRONMENT_FILE`."""
    environments = _read_environments(output_directory)
    environments[environment.reference] = environment.to_record()
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / ENVIRONMENT_FILE).write_text(
        json.dumps(dict(sorted(environments.items())), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read_environments(output_directory: Path) -> dict[str, dict[str, Any]]:
    """Read the environment snapshots in an output directory, by reference."""
    path = output_directory / ENVIRONMENT_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.opt(exception=True).warning(f"Could not read {path}")
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)} if isinstance(data, dict) else {}

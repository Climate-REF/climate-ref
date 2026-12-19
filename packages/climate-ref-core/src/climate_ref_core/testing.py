"""
Test infrastructure for diagnostic testing.

Define test scenarios with TestCase and TestDataSpecification.

"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from attrs import field, frozen
from loguru import logger

from climate_ref_core import catalog_yaml
from climate_ref_core.data import resolve_cache_dir
from climate_ref_core.datasets import (
    Catalog,
    SourceDatasetType,
)
from climate_ref_core.esgf.base import ESGFRequest
from climate_ref_core.paths import safe_path
from climate_ref_core.regression.manifest import COMMITTED_DIRNAME, Manifest

if TYPE_CHECKING:
    from _pytest.mark.structures import ParameterSet

    from climate_ref_core.diagnostics import Diagnostic
    from climate_ref_core.providers import DiagnosticProvider


# Deprecated re-exports. Use Catalog.save and Catalog.load for portable snapshots.
# Import the sidecar helpers from climate_ref_core.catalog_yaml until these aliases are removed.
load_datasets_from_yaml = catalog_yaml.load_datasets_from_yaml
save_datasets_to_yaml = catalog_yaml.save_datasets_to_yaml


def excluded_test_case_diagnostics() -> set[str]:
    """
    Diagnostic identifiers to skip when fetching or running test cases.

    Reads the ``REF_TEST_CASES_SKIP`` environment variable
    as a comma-separated list of ``diagnostic`` slugs or ``provider/diagnostic`` pairs.
    """
    raw = os.environ.get("REF_TEST_CASES_SKIP", "")
    return {token.strip() for token in raw.split(",") if token.strip()}


def is_test_case_excluded(provider_slug: str, diagnostic_slug: str) -> bool:
    """Return True if the diagnostic is excluded via ``REF_TEST_CASES_SKIP``."""
    excluded = excluded_test_case_diagnostics()
    return diagnostic_slug in excluded or f"{provider_slug}/{diagnostic_slug}" in excluded


@frozen
class TestCase:
    """
    A single test case for a diagnostic.

    Test cases define scenarios for testing, with data resolved via:
    - `requests`: ESGF requests to fetch data (use `ref test-cases fetch`)
    - `datasets_file`: Path to a pre-built catalog YAML file
    """

    name: str
    """Name of the test case (e.g., 'default', 'short-timeseries')."""

    description: str
    """Human-readable description of what this test case covers."""

    requests: tuple[ESGFRequest, ...] | None = None
    """Optional ESGF requests to fetch data for this test case."""

    datasets_file: str | None = None
    """Path to YAML file with dataset specification (relative to package)."""

    xfail: str | None = None
    """
    Why this test case is expected to fail, e.g. because no matching data is published yet.

    Fetching tolerates its data not being found, ``mint``, ``run`` and ``replay`` skip it,
    and its regression test is marked as a strict ``xfail``.
    Without a baseline that test cannot pass, so fetching reports when data resolves
    for a case that has no committed catalog, and ``--strict`` fails on it.
    Remove it then, or once the reason it fails is fixed.
    """


@frozen
class TestDataSpecification:
    """
    Test data specification for a diagnostic.

    Contains multiple named test cases for testing different input datasets.
    """

    test_cases: tuple[TestCase, ...] = field(factory=tuple)
    """Collection of test cases for this diagnostic."""

    def get_case(self, name: str) -> TestCase:
        """
        Get a test case by name.

        Parameters
        ----------
        name
            Name of the test case to retrieve

        Returns
        -------
        TestCase
            The matching test case

        Raises
        ------
        StopIteration
            If no test case with that name exists
        """
        return next(tc for tc in self.test_cases if tc.name == name)

    def has_case(self, name: str) -> bool:
        """
        Check if a test case with the given name exists.

        Parameters
        ----------
        name
            Name of the test case to check

        Returns
        -------
        bool
            True if the test case exists
        """
        return any(tc.name == name for tc in self.test_cases)

    @property
    def case_names(self) -> list[str]:
        """Get names of all test cases."""
        return [tc.name for tc in self.test_cases]


@frozen
class TestCasePaths:
    """
    Path resolver for test case data.

    Provides access to all paths within a test case directory:
    - catalog.yaml: Dataset metadata (tracked in git)
    - regression/: Regression outputs (tracked in git)

    The local-paths sidecar (``catalog.paths.yaml``) is the exception: it lives under the
    dataset cache rather than in the package tree. The paths it records are machine-specific
    and point into the various caches (the dataset cache, the intake-esgf cache), so the
    sidecar belongs with those caches rather than with a checkout. It is shared by every
    checkout on the machine, and a fresh checkout cannot lose it.

    Can be constructed from:
    - A diagnostic + test case name (auto-resolves provider's test-data dir)
    - An explicit test_data_dir + provider slug + diagnostic slug + test case name
    """

    root: Path
    """The test case directory (test_data_dir / diagnostic_slug / test_case_name)."""

    provider_slug: str
    """Slug of the provider owning the diagnostic, used to namespace the paths sidecar."""

    @classmethod
    def from_diagnostic(cls, diagnostic: Diagnostic, test_case: str) -> TestCasePaths | None:
        """
        Create from a diagnostic, auto-resolving the provider's test-data directory.

        Returns None if the provider's test-data directory cannot be determined
        (e.g., not a development checkout).

        Parameters
        ----------
        diagnostic
            The diagnostic to get paths for
        test_case
            Test case name (e.g., 'default')
        """
        test_data_dir = _get_provider_test_data_dir(diagnostic)
        if test_data_dir is None:
            return None
        return cls(
            root=test_data_dir / diagnostic.slug / test_case,
            provider_slug=diagnostic.provider.slug,
        )

    @classmethod
    def from_test_data_dir(
        cls,
        test_data_dir: Path,
        diagnostic_slug: str,
        test_case: str,
        provider_slug: str,
    ) -> TestCasePaths:
        """
        Create from an explicit test data directory.

        Use this when you have a test_data_dir fixture (in tests) or
        know the base path explicitly.

        Parameters
        ----------
        test_data_dir
            Base test data directory (e.g., from test fixture)
        diagnostic_slug
            The diagnostic slug
        test_case
            Test case name (e.g., 'default')
        provider_slug
            The provider slug, used to namespace the paths sidecar
        """
        return cls(root=test_data_dir / diagnostic_slug / test_case, provider_slug=provider_slug)

    @property
    def catalog(self) -> Path:
        """Path to catalog.yaml."""
        return self.root / "catalog.yaml"

    @property
    def catalog_paths(self) -> Path:
        """
        Path to catalog.paths.yaml, under the dataset cache rather than the package tree.

        The sidecar maps each dataset to its local file, so it is a property of the machine,
        not of the checkout. Namespaced by provider because diagnostic slugs are only unique
        within a provider.
        """
        return (
            resolve_cache_dir("test-case-paths")
            / self.provider_slug
            / self.root.parent.name
            / self.root.name
            / "catalog.paths.yaml"
        )

    @property
    def regression(self) -> Path:
        """Path to regression/ directory."""
        return self.root / COMMITTED_DIRNAME

    @property
    def manifest(self) -> Path:
        """Path to manifest.json (the regression bundle manifest, tracked in git)."""
        return self.root / "manifest.json"

    @property
    def output(self) -> Path:
        """Path to the output/ directory (gitignored; holds materialised native slots)."""
        return self.root / "output"

    def output_slot(self, label: str = "latest") -> Path:
        """
        Path to a named output slot under ``output/`` (gitignored).

        A slot is a self-contained, inspectable snapshot of one execute/materialise:
        the curated native set (flat, at manifest-relative paths) plus a ``regression/``
        subdirectory holding the rebuilt committed bundle.
        ``latest`` (the default) is overwritten on every run; named slots persist so two
        runs can be diffed (e.g. ``--label before`` vs ``--label after``).

        Parameters
        ----------
        label
            Slot name. Must be a single path segment (no separators or ``..``).
        """
        return safe_path(label, self.output, label="output slot label", single_segment=True)

    @property
    def test_data_dir(self) -> Path:
        """Path to the test-data directory (parent of diagnostic slug dir)."""
        return self.root.parent.parent

    def exists(self) -> bool:
        """Check if the test case directory exists."""
        return self.root.exists()

    def create(self) -> None:
        """Create the test case directory if it doesn't exist."""
        self.root.mkdir(parents=True, exist_ok=True)


def _get_provider_test_data_dir(diag: Diagnostic) -> Path | None:
    """
    Get the test-data directory for a provider's package.

    Returns packages/climate-ref-{provider}/tests/test-data/ or None if unavailable.
    This will only work if working in a development checkout of the package.

    Parameters
    ----------
    diag
        The diagnostic to get the test data dir for
    """
    # TODO: Simplify once providers are in their own packages

    # Use the diagnostic's module to determine the provider package
    diagnostic_module_name = diag.__class__.__module__.split(".")[0]
    logger.debug(f"Looking up test data dir for diagnostic module: {diagnostic_module_name}")

    if diagnostic_module_name not in sys.modules:
        logger.debug(f"Module {diagnostic_module_name} not in sys.modules")
        return None

    diagnostic_module = sys.modules[diagnostic_module_name]
    if not hasattr(diagnostic_module, "__file__") or diagnostic_module.__file__ is None:
        logger.debug(f"Module {diagnostic_module_name} has no __file__ attribute")
        return None

    # Module: packages/climate-ref-{slug}/src/climate_ref_{slug}/__init__.py
    # Target: packages/climate-ref-{slug}/tests/test-data/
    module_path = Path(diagnostic_module.__file__)
    package_root = module_path.parent.parent.parent  # src -> climate-ref-{slug}
    tests_dir = package_root / "tests"

    # Only return path if tests/ exists (dev checkout)
    if not tests_dir.exists():
        logger.debug(f"Tests dir does not exist (not a dev checkout): {tests_dir}")
        return None

    test_data_dir = tests_dir / "test-data"
    logger.debug(f"Diagnostic module path: {module_path}")
    logger.debug(f"Derived test data dir: {test_data_dir} (exists: {test_data_dir.exists()})")

    return test_data_dir


def load_catalog_datasets(path: Path) -> dict[str, tuple[dict[str, Any], ...]]:
    """
    Read the datasets recorded in a catalog YAML file.

    These are the exact datasets a test case's regression baseline was built from, so a
    request can be pinned to them and fetch that data again instead of re-resolving the
    facets it declares (see
    :meth:`~climate_ref_core.esgf.ESGFRequest.pin_to_datasets`).

    Parameters
    ----------
    path
        Path to the catalog YAML file

    Returns
    -------
    :
        The records of each source type, keyed by :class:`SourceDatasetType` name (e.g.
        ``"CMIP6"``), which is how a request names its source type. A dataset spanning
        several files is returned once. Source types without any recorded datasets are
        left out.
    """
    data = catalog_yaml.read_catalog_data(path) or {}

    datasets: dict[str, tuple[dict[str, Any], ...]] = {}
    for source_type_str, source_data in data.items():
        if source_type_str == "_metadata":
            continue

        slug_column = source_data.get("slug_column", "instance_id")
        # A dataset spanning several files is recorded once per file
        recorded: dict[str, dict[str, Any]] = {}
        for dataset in source_data.get("datasets", []):
            slug = dataset.get(slug_column)
            if slug:
                recorded.setdefault(slug, dataset)

        if recorded:
            datasets[SourceDatasetType(source_type_str).name] = tuple(recorded.values())

    return datasets


def validate_catalog_paths(path: Path, paths_file: Path) -> Catalog:
    """Load a catalog and check that every row resolves to a local file.

    Loading remains permissive because callers also use catalogs for metadata-only
    operations. Fetch and execution entry points can call this function when they
    require usable input files.

    Parameters
    ----------
    path
        Path to the catalog YAML file.
    paths_file
        Path to the machine-local paths sidecar.

    Returns
    -------
    :
        The loaded datasets, so callers need not parse the catalog a second time.

    Raises
    ------
    DatasetResolutionError
        If the sidecar is absent for a non-empty catalog, incomplete, or points to missing files.
    """
    from climate_ref_core.exceptions import DatasetResolutionError  # noqa: PLC0415

    try:
        datasets = catalog_yaml.load_datasets_from_yaml(path, paths_file)
    except Exception as e:
        raise DatasetResolutionError(f"Could not load catalog paths for {path}: {e}") from e

    has_rows = any(len(collection.datasets) for collection in datasets.values())
    if has_rows and not paths_file.exists():
        raise DatasetResolutionError(
            f"Paths file is missing for catalog {path}: {paths_file}. "
            "Run `ref test-cases fetch` to rebuild it."
        )

    missing_entries: list[str] = []
    missing_files: list[str] = []
    for source_type, collection in datasets.items():
        for _, dataset in collection.datasets.iterrows():
            instance_id = dataset.get(collection.slug_column)
            filename = dataset.get("filename")
            key = catalog_yaml.paths_key(instance_id, filename) if instance_id and filename else instance_id
            resolved_path = dataset.get("path")
            label = f"{source_type.value}:{key or '<unknown dataset>'}"
            if not isinstance(resolved_path, (str, Path)) or not str(resolved_path):
                missing_entries.append(label)
            elif not Path(resolved_path).is_file():
                missing_files.append(f"{label} -> {resolved_path}")

    if missing_entries or missing_files:
        problems = []
        if missing_entries:
            problems.append(f"missing path entries: {', '.join(missing_entries)}")
        if missing_files:
            problems.append(f"files not found: {', '.join(missing_files)}")
        raise DatasetResolutionError(
            f"Catalog paths are incomplete for {path} ({'. '.join(problems)}). "
            "Run `ref test-cases fetch` to rebuild the paths file."
        )
    return datasets


def get_catalog_hash(path: Path) -> str | None:
    """
    Get the hash stored in an existing catalog file.

    Parameters
    ----------
    path
        Path to the catalog YAML file

    Returns
    -------
    :
        The hash string if found, None if file doesn't exist or has no hash
    """
    if not path.exists():
        return None
    with open(path) as f:
        data = yaml.safe_load(f)
    if data is None:
        return None
    hash_value = data.get("_metadata", {}).get("hash")
    return str(hash_value) if hash_value is not None else None


def catalog_changed_since_regression(paths: TestCasePaths) -> bool:
    """
    Check if the catalog has changed since regression data was generated.

    The baseline's input hash is read from ``manifest.json`` (``catalog_hash``),
    the single coupling record; there is no separate sidecar.

    Returns True if:
    - No regression data exists (new test case)
    - No manifest, or the manifest records no ``catalog_hash`` (legacy regression data)
    - No catalog file exists
    - The current catalog hash differs from the one recorded in the manifest

    Parameters
    ----------
    paths
        TestCasePaths for the test case

    Returns
    -------
    :
        True if regression should be regenerated, False otherwise
    """
    if not paths.regression.exists():
        return True  # No regression data, needs to run
    if not paths.catalog.exists():
        return True  # No catalog file, needs to run
    if not paths.manifest.exists():
        return True  # No manifest, needs to run

    stored_hash = Manifest.load(paths.manifest).catalog_hash
    if stored_hash is None:
        return True  # Legacy manifest without a recorded catalog hash, needs to run

    return stored_hash != get_catalog_hash(paths.catalog)


def collect_test_case_params(provider: DiagnosticProvider) -> list[ParameterSet]:
    """
    Collect all diagnostic/test_case pairs from a provider for parameterized testing.

    Returns a list of pytest.param objects with (diagnostic, test_case_name) tuples,
    each with an id of "{diagnostic.slug}/{test_case.name}".

    Parameters
    ----------
    provider
        The diagnostic provider to collect test cases from

    Returns
    -------
    :
        List of pytest.param objects for use with @pytest.mark.parametrize

    Example
    -------
    ```python
    from climate_ref_core.testing import collect_test_case_params
    from my_provider import provider

    test_case_params = collect_test_case_params(provider)


    @pytest.mark.parametrize("diagnostic,test_case_name", test_case_params)
    def test_my_test(diagnostic, test_case_name): ...
    ```
    """
    import pytest  # noqa: PLC0415

    params: list[ParameterSet] = []
    for diagnostic in provider.diagnostics():
        if diagnostic.test_data_spec is None:
            continue
        for test_case in diagnostic.test_data_spec.test_cases:
            marks = [pytest.mark.xfail(reason=test_case.xfail, strict=True)] if test_case.xfail else []
            params.append(
                pytest.param(
                    diagnostic,
                    test_case.name,
                    id=f"{diagnostic.slug}/{test_case.name}",
                    marks=marks,
                )
            )
    return params

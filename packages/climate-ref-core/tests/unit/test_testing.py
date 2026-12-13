from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml

from climate_ref_core import testing
from climate_ref_core.catalog_yaml import load_datasets_from_yaml, save_datasets_to_yaml
from climate_ref_core.datasets import DatasetCollection, ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.exceptions import DatasetResolutionError
from climate_ref_core.regression.manifest import SCHEMA_VERSION, Manifest
from climate_ref_core.testing import (
    TestCase,
    TestCasePaths,
    TestDataSpecification,
    _get_provider_test_data_dir,
    catalog_changed_since_regression,
    collect_test_case_params,
    get_catalog_hash,
    load_catalog_datasets,
    validate_catalog_paths,
)


def test_legacy_catalog_imports():
    assert testing.load_datasets_from_yaml is load_datasets_from_yaml
    assert testing.save_datasets_to_yaml is save_datasets_to_yaml


def _paths_file(catalog: Path) -> Path:
    """Sidecar location for tests that keep the catalog and its paths side by side."""
    return catalog.with_suffix(".paths.yaml")


class TestTestCase:
    """Tests for TestCase class."""

    def test_init_basic(self):
        """Test basic initialization with required fields only."""
        test_case = TestCase(
            name="default",
            description="Default test case",
        )
        assert test_case.name == "default"
        assert test_case.description == "Default test case"
        assert test_case.requests is None
        assert test_case.datasets_file is None

    def test_init_with_requests(self):
        """Test initialization with ESGF requests."""
        mock_request = MagicMock()
        test_case = TestCase(
            name="default",
            description="Test with requests",
            requests=(mock_request,),
        )
        assert test_case.requests == (mock_request,)

    def test_init_with_datasets_file(self):
        """Test initialization with datasets file path."""
        test_case = TestCase(
            name="default",
            description="Test with file",
            datasets_file="tests/data/datasets.yaml",
        )
        assert test_case.datasets_file == "tests/data/datasets.yaml"


class TestTestDataSpecification:
    """Tests for TestDataSpecification class."""

    def test_init_empty(self):
        """Test initialization with no test cases."""
        spec = TestDataSpecification()
        assert spec.test_cases == ()
        assert spec.case_names == []

    def test_init_with_cases(self):
        """Test initialization with multiple test cases."""
        case1 = TestCase(name="default", description="Default")
        case2 = TestCase(name="edge-case", description="Edge case")

        spec = TestDataSpecification(test_cases=(case1, case2))

        assert len(spec.test_cases) == 2
        assert spec.case_names == ["default", "edge-case"]

    def test_get_case(self):
        """Test getting a test case by name."""
        case1 = TestCase(name="default", description="Default")
        case2 = TestCase(name="edge-case", description="Edge case")

        spec = TestDataSpecification(test_cases=(case1, case2))

        assert spec.get_case("default") == case1
        assert spec.get_case("edge-case") == case2

    def test_get_case_missing(self):
        """Test error when requested case doesn't exist."""
        case1 = TestCase(name="default", description="Default")

        spec = TestDataSpecification(test_cases=(case1,))

        with pytest.raises(StopIteration):
            spec.get_case("nonexistent")

    def test_has_case(self):
        """Test checking if a case exists."""
        case1 = TestCase(name="default", description="Default")

        spec = TestDataSpecification(test_cases=(case1,))

        assert spec.has_case("default") is True
        assert spec.has_case("nonexistent") is False

    def test_case_names(self):
        """Test getting list of case names."""
        case1 = TestCase(name="default", description="Default")
        case2 = TestCase(name="edge-case", description="Edge case")
        case3 = TestCase(name="minimal", description="Minimal")

        spec = TestDataSpecification(test_cases=(case1, case2, case3))

        assert spec.case_names == ["default", "edge-case", "minimal"]


class TestTestCasePaths:
    """Tests for TestCasePaths class."""

    def test_from_test_data_dir(self, tmp_path):
        """Test creating from explicit test data dir."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")

        assert paths.root == tmp_path / "my-diag" / "default"
        assert paths.catalog == tmp_path / "my-diag" / "default" / "catalog.yaml"
        assert paths.regression == tmp_path / "my-diag" / "default" / "regression"

    def test_catalog_paths_lives_under_the_dataset_cache(self, tmp_path, monkeypatch):
        """The paths sidecar tracks the cache, not the checkout."""
        cache = tmp_path / "cache"
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(cache))
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")

        assert paths.catalog_paths == (
            cache / "test-case-paths" / "my-provider" / "my-diag" / "default" / "catalog.paths.yaml"
        )
        # It must not sit in the package tree, or a fresh checkout loses it.
        assert paths.root not in paths.catalog_paths.parents

    def test_catalog_paths_namespaced_by_provider(self, tmp_path, monkeypatch):
        """Diagnostic slugs are only unique within a provider, so sidecars must not collide."""
        monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path / "cache"))
        a = TestCasePaths.from_test_data_dir(tmp_path, "example", "default", "provider-a")
        b = TestCasePaths.from_test_data_dir(tmp_path, "example", "default", "provider-b")

        assert a.catalog_paths != b.catalog_paths

    def test_test_data_dir_property(self, tmp_path):
        """Test that test_data_dir returns the base directory."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        assert paths.test_data_dir == tmp_path

    def test_exists_false_when_not_created(self, tmp_path):
        """Test exists returns False when directory doesn't exist."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        assert not paths.exists()

    def test_create_makes_directory(self, tmp_path):
        """Test create makes the test case directory."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        assert not paths.root.exists()

        paths.create()

        assert paths.root.exists()
        assert paths.root.is_dir()

    def test_different_test_cases(self, tmp_path):
        """Test different test case names produce different paths."""
        default = TestCasePaths.from_test_data_dir(tmp_path, "diag", "default", "my-provider")
        custom = TestCasePaths.from_test_data_dir(tmp_path, "diag", "custom", "my-provider")

        assert default.root != custom.root
        assert default.regression != custom.regression


class TestYamlSerialization:
    """Tests for YAML serialization functions."""

    def test_save_and_load_roundtrip(self, tmp_path):
        """Test that saving and loading datasets preserves data."""
        # Create test data
        df = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset1", "CMIP6.test.dataset2"],
                "source_id": ["MODEL1", "MODEL2"],
                "variable_id": ["tas", "tas"],
                "path": ["/path/to/file1.nc", "/path/to/file2.nc"],
            }
        )

        collection = DatasetCollection(
            datasets=df,
            slug_column="instance_id",
            selector=(("source_id", "MODEL1"),),
        )

        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        # Save to YAML
        yaml_path = tmp_path / "test_datasets.yaml"
        save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))

        assert yaml_path.exists()

        # Load from YAML
        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        # Verify
        assert SourceDatasetType.CMIP6 in loaded
        loaded_collection = loaded[SourceDatasetType.CMIP6]
        assert loaded_collection.slug_column == "instance_id"
        assert len(loaded_collection.datasets) == 2

    def test_save_and_load_multifile_dataset(self, tmp_path):
        """Test that multi-file datasets (same instance_id, different files) are preserved."""
        # Create test data with multiple files per dataset (e.g., time-chunked data)
        df = pd.DataFrame(
            {
                "instance_id": [
                    "CMIP6.test.dataset1",
                    "CMIP6.test.dataset1",
                    "CMIP6.test.dataset1",
                ],
                "source_id": ["MODEL1", "MODEL1", "MODEL1"],
                "variable_id": ["tas", "tas", "tas"],
                "start_time": ["1850-01-01", "1870-01-01", "1890-01-01"],
                "end_time": ["1869-12-31", "1889-12-31", "1909-12-31"],
                "path": [
                    "/path/to/tas_1850-1869.nc",
                    "/path/to/tas_1870-1889.nc",
                    "/path/to/tas_1890-1909.nc",
                ],
            }
        )

        collection = DatasetCollection(
            datasets=df,
            slug_column="instance_id",
            selector=(("source_id", "MODEL1"),),
        )

        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        # Save to YAML
        yaml_path = tmp_path / "test_datasets.yaml"
        save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))

        # Check that paths file has 3 entries with composite keys
        paths_file = yaml_path.with_suffix(".paths.yaml")
        assert paths_file.exists()

        with open(paths_file) as f:
            paths_map = yaml.safe_load(f)
        assert len(paths_map) == 3
        # Verify composite keys are used
        assert "CMIP6.test.dataset1::tas_1850-1869.nc" in paths_map
        assert "CMIP6.test.dataset1::tas_1870-1889.nc" in paths_map
        assert "CMIP6.test.dataset1::tas_1890-1909.nc" in paths_map

        # Load from YAML
        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        # Verify all 3 rows are preserved
        loaded_collection = loaded[SourceDatasetType.CMIP6]
        assert len(loaded_collection.datasets) == 3

        # Verify paths are correctly matched back
        loaded_df = loaded_collection.datasets
        paths = loaded_df["path"].tolist()
        assert "/path/to/tas_1850-1869.nc" in paths
        assert "/path/to/tas_1870-1889.nc" in paths
        assert "/path/to/tas_1890-1909.nc" in paths

    def test_save_creates_parent_dirs(self, tmp_path):
        """Test that save creates parent directories if needed."""
        df = pd.DataFrame({"instance_id": ["test"], "path": ["/test.nc"]})
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        yaml_path = tmp_path / "nested" / "deep" / "test.yaml"
        assert not yaml_path.parent.exists()

        save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))

        assert yaml_path.exists()
        assert yaml_path.parent.exists()

    @pytest.mark.parametrize("invalid_path", [None, float("nan"), 42, ""])
    def test_save_rejects_resolved_dataset_without_valid_path(self, tmp_path, invalid_path):
        collection = DatasetCollection(
            datasets=pd.DataFrame({"instance_id": ["CMIP6.test"], "path": [invalid_path]}),
            slug_column="instance_id",
            selector=(),
        )
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        with pytest.raises(ValueError, match="missing the required 'path' field"):
            save_datasets_to_yaml(datasets, tmp_path / "catalog.yaml", tmp_path / "paths.yaml")

    def test_save_rejects_dataset_without_identity(self, tmp_path):
        collection = DatasetCollection(
            datasets=pd.DataFrame({"instance_id": [None], "path": ["/data/test.nc"]}),
            slug_column="instance_id",
            selector=(),
        )
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        with pytest.raises(ValueError, match="missing the required 'instance_id' identity field"):
            save_datasets_to_yaml(datasets, tmp_path / "catalog.yaml", tmp_path / "paths.yaml")

    def test_regenerates_missing_paths_when_catalog_unchanged(self, tmp_path):
        """A fresh checkout has the committed catalog.yaml but not the gitignored paths file.

        Re-saving the same (unchanged) datasets must regenerate the missing paths file without
        rewriting the version-controlled catalog — so a plain ``fetch`` (no ``--force``) is enough.
        """
        df = pd.DataFrame({"instance_id": ["CMIP6.test.ds"], "path": ["/path/to/file.nc"]})
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        yaml_path = tmp_path / "catalog.yaml"
        paths_file = yaml_path.with_suffix(".paths.yaml")
        assert save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path)) is True
        assert paths_file.exists()

        # Simulate a cold cache: committed catalog present, paths sidecar absent.
        catalog_bytes_before = yaml_path.read_bytes()
        paths_file.unlink()

        # Unchanged catalog → returns False (catalog not rewritten) but the paths file is restored.
        assert save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path)) is False
        assert paths_file.exists()
        # The version-controlled catalog must be byte-identical (no spurious diff).
        assert yaml_path.read_bytes() == catalog_bytes_before
        # And the regenerated paths must round-trip.
        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))
        assert loaded[SourceDatasetType.CMIP6].datasets["path"].tolist() == ["/path/to/file.nc"]

    def test_refreshes_incomplete_paths_when_catalog_unchanged(self, tmp_path):
        """An existing partial sidecar is replaced even when the catalog hash matches."""
        file_one = tmp_path / "file-one.nc"
        file_two = tmp_path / "file-two.nc"
        file_one.touch()
        file_two.touch()
        df = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.one", "CMIP6.test.two"],
                "path": [str(file_one), str(file_two)],
            }
        )
        datasets = ExecutionDatasetCollection(
            {SourceDatasetType.CMIP6: DatasetCollection(datasets=df, slug_column="instance_id", selector=())}
        )
        yaml_path = tmp_path / "catalog.yaml"
        paths_file = _paths_file(yaml_path)
        save_datasets_to_yaml(datasets, yaml_path, paths_file)
        paths_file.write_text(f"CMIP6.test.one::file-one.nc: {file_one}\n")

        assert save_datasets_to_yaml(datasets, yaml_path, paths_file) is False

        validate_catalog_paths(yaml_path, paths_file)
        assert len(yaml.safe_load(paths_file.read_text())) == 2

    def test_writes_metadata_changes_to_the_same_datasets(self, tmp_path):
        """
        A recorded field changing is a change, even though the datasets are the same.

        The stored hash identifies which datasets were selected and deliberately ignores
        their metadata, so it cannot answer whether the file needs rewriting: a new column,
        or a corrected value, leaves it identical.
        """
        yaml_path = tmp_path / "catalog.yaml"

        def _save(**extra):
            df = pd.DataFrame({"instance_id": ["CMIP6.test.ds"], "path": ["/path/to/file.nc"], **extra})
            datasets = ExecutionDatasetCollection(
                {
                    SourceDatasetType.CMIP6: DatasetCollection(
                        datasets=df, slug_column="instance_id", selector=()
                    )
                }
            )
            return save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))

        assert _save() is True
        assert _save(version=["v20190429"]) is True

        recorded = yaml.safe_load(yaml_path.read_text())
        assert recorded["cmip6"]["datasets"][0]["version"] == "v20190429"
        # The selection did not change, so the identity the hash stands for did not either
        assert _save(version=["v20190429"]) is False

    def test_validate_catalog_paths_accepts_empty_catalog_without_sidecar(self, tmp_path):
        yaml_path = tmp_path / "catalog.yaml"
        yaml_path.write_text("_metadata:\n  hash: abc123\n")

        validate_catalog_paths(yaml_path, _paths_file(yaml_path))

    def test_validate_catalog_paths_requires_sidecar_for_rows(self, tmp_path):
        yaml_path = tmp_path / "catalog.yaml"
        yaml_path.write_text(
            """cmip6:
  slug_column: instance_id
  datasets:
    - instance_id: CMIP6.test.one
      filename: one.nc
"""
        )

        with pytest.raises(DatasetResolutionError, match="Paths file is missing"):
            validate_catalog_paths(yaml_path, _paths_file(yaml_path))

    @pytest.mark.parametrize("invalid_path", [None, 42, [], ""])
    def test_validate_catalog_paths_reports_all_problems(self, tmp_path, invalid_path):
        yaml_path = tmp_path / "catalog.yaml"
        paths_file = _paths_file(yaml_path)
        yaml_path.write_text(
            """cmip6:
  slug_column: instance_id
  datasets:
    - instance_id: CMIP6.test.missing-entry
      filename: missing-entry.nc
    - instance_id: CMIP6.test.missing-file
      filename: missing-file.nc
"""
        )
        paths_file.write_text(
            yaml.safe_dump(
                {
                    "CMIP6.test.missing-entry::missing-entry.nc": invalid_path,
                    "CMIP6.test.missing-file::missing-file.nc": str(tmp_path / "missing-file.nc"),
                }
            )
        )

        with pytest.raises(
            DatasetResolutionError,
            match=r"missing path entries: cmip6:CMIP6.test.missing-entry::missing-entry.nc.*"
            r"files not found: cmip6:CMIP6.test.missing-file::missing-file.nc",
        ):
            validate_catalog_paths(yaml_path, paths_file)

    def test_paths_resolve_across_workspaces(self, tmp_path):
        """A sidecar written by one checkout must resolve a catalog read from another.

        This is the CI failure: ``populate-cache`` wrote the sidecar into its own ephemeral
        workspace, then the ``test-cases`` jobs checked out fresh trees and found no paths.
        Holding the sidecar outside the tree is what makes the two halves meet.
        """
        df = pd.DataFrame({"instance_id": ["CMIP6.test.ds"], "path": ["/data/cache/file.nc"]})
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        # The writer job: catalog in its workspace, sidecar in the shared cache.
        writer_catalog = tmp_path / "writer-workspace" / "catalog.yaml"
        sidecar = tmp_path / "shared-cache" / "catalog.paths.yaml"
        save_datasets_to_yaml(datasets, writer_catalog, sidecar)

        # The reader job: same committed catalog, brand new workspace, no sibling sidecar.
        reader_catalog = tmp_path / "reader-workspace" / "catalog.yaml"
        reader_catalog.parent.mkdir(parents=True)
        reader_catalog.write_bytes(writer_catalog.read_bytes())
        assert not reader_catalog.with_suffix(".paths.yaml").exists()

        loaded = load_datasets_from_yaml(reader_catalog, sidecar)
        assert loaded[SourceDatasetType.CMIP6].datasets["path"].tolist() == ["/data/cache/file.nc"]

    def test_load_with_selector(self, tmp_path):
        """Test loading YAML with selector information."""
        yaml_content = """
cmip6:
  slug_column: instance_id
  selector:
    source_id: ACCESS-ESM1-5
    experiment_id: historical
  datasets:
    - instance_id: CMIP6.test.dataset
      path: /path/to/file.nc
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        collection = loaded[SourceDatasetType.CMIP6]
        # Selector is stored as sorted tuple of tuples
        selector_dict = dict(collection.selector)
        assert selector_dict["source_id"] == "ACCESS-ESM1-5"
        assert selector_dict["experiment_id"] == "historical"

    def test_load_multiple_source_types(self, tmp_path):
        """Test loading YAML with multiple source types."""
        yaml_content = """
cmip6:
  slug_column: instance_id
  selector: {}
  datasets:
    - instance_id: CMIP6.test
      path: /cmip6.nc
obs4mips:
  slug_column: instance_id
  selector: {}
  datasets:
    - instance_id: obs4MIPs.test
      path: /obs.nc
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        assert SourceDatasetType.CMIP6 in loaded
        assert SourceDatasetType.obs4MIPs in loaded

    def test_load_empty_datasets(self, tmp_path):
        """Test loading YAML with empty datasets list."""
        yaml_content = """
cmip6:
  slug_column: instance_id
  selector: {}
  datasets: []
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        collection = loaded[SourceDatasetType.CMIP6]
        assert len(collection.datasets) == 0

    def test_load_without_paths_file(self, tmp_path):
        """Test loading YAML when paths file does not exist."""
        yaml_content = """
cmip6:
  slug_column: instance_id
  selector: {}
  datasets:
    - instance_id: CMIP6.test
      variable_id: tas
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        # Ensure paths file does not exist
        paths_file = tmp_path / "test.paths.yaml"
        assert not paths_file.exists()

        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        collection = loaded[SourceDatasetType.CMIP6]
        assert len(collection.datasets) == 1
        # No path should be set since paths file doesn't exist
        assert "path" not in collection.datasets.columns or pd.isna(
            collection.datasets.iloc[0].get("path", None)
        )

    def test_save_stores_hash_in_metadata(self, tmp_path):
        """Test that save_datasets_to_yaml stores hash in _metadata section."""
        df = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset"],
                "path": ["/path/to/file.nc"],
            }
        )
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        yaml_path = tmp_path / "test.yaml"
        save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))

        # Check hash is stored
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        assert "_metadata" in data
        assert "hash" in data["_metadata"]
        assert data["_metadata"]["hash"] == datasets.hash

    def test_save_skips_write_when_unchanged(self, tmp_path):
        """Test that save_datasets_to_yaml skips write when hash matches."""
        df = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset"],
                "path": ["/path/to/file.nc"],
            }
        )
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        yaml_path = tmp_path / "test.yaml"

        # First write
        result1 = save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))
        assert result1 is True

        # Get modification time
        mtime1 = yaml_path.stat().st_mtime

        # Second write with same data should skip
        result2 = save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))
        assert result2 is False

        # File should not have been modified
        mtime2 = yaml_path.stat().st_mtime
        assert mtime1 == mtime2

    def test_save_writes_when_changed(self, tmp_path):
        """Test that save_datasets_to_yaml writes when hash differs."""
        df1 = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset1"],
                "path": ["/path/to/file1.nc"],
            }
        )
        collection1 = DatasetCollection(datasets=df1, slug_column="instance_id", selector=())
        datasets1 = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection1})

        df2 = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset2"],
                "path": ["/path/to/file2.nc"],
            }
        )
        collection2 = DatasetCollection(datasets=df2, slug_column="instance_id", selector=())
        datasets2 = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection2})

        yaml_path = tmp_path / "test.yaml"

        # First write
        result1 = save_datasets_to_yaml(datasets1, yaml_path, _paths_file(yaml_path))
        assert result1 is True

        # Second write with different data should write
        result2 = save_datasets_to_yaml(datasets2, yaml_path, _paths_file(yaml_path))
        assert result2 is True

        # Verify the new data is in the file
        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))
        assert "CMIP6.test.dataset2" in loaded[SourceDatasetType.CMIP6].datasets["instance_id"].values

    def test_save_force_overwrites_even_when_unchanged(self, tmp_path):
        """Test that force=True writes even when hash matches."""
        df = pd.DataFrame(
            {
                "instance_id": ["CMIP6.test.dataset"],
                "path": ["/path/to/file.nc"],
            }
        )
        collection = DatasetCollection(datasets=df, slug_column="instance_id", selector=())
        datasets = ExecutionDatasetCollection({SourceDatasetType.CMIP6: collection})

        yaml_path = tmp_path / "test.yaml"

        # First write
        result1 = save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path))
        assert result1 is True

        # Force write with same data
        result2 = save_datasets_to_yaml(datasets, yaml_path, _paths_file(yaml_path), force=True)
        assert result2 is True

    def test_load_ignores_metadata_section(self, tmp_path):
        """Test that load_datasets_from_yaml ignores _metadata section."""
        yaml_content = """
_metadata:
  hash: abc123
cmip6:
  slug_column: instance_id
  selector: {}
  datasets:
    - instance_id: CMIP6.test
      variable_id: tas
      path: /path/to/file.nc
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        loaded = load_datasets_from_yaml(yaml_path, _paths_file(yaml_path))

        # Should only have cmip6, not _metadata
        assert SourceDatasetType.CMIP6 in loaded
        assert len(list(loaded.keys())) == 1


class TestGetCatalogHash:
    """Tests for get_catalog_hash function."""

    def test_returns_none_for_nonexistent_file(self, tmp_path):
        """Test returns None when file doesn't exist."""
        yaml_path = tmp_path / "nonexistent.yaml"
        result = get_catalog_hash(yaml_path)
        assert result is None

    def test_returns_none_when_no_metadata(self, tmp_path):
        """Test returns None when file has no _metadata section."""
        yaml_content = """
cmip6:
  slug_column: instance_id
  selector: {}
  datasets: []
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        result = get_catalog_hash(yaml_path)
        assert result is None

    def test_returns_hash_when_present(self, tmp_path):
        """Test returns hash when _metadata.hash is present."""
        yaml_content = """
_metadata:
  hash: abc123def456
cmip6:
  slug_column: instance_id
  selector: {}
  datasets: []
"""
        yaml_path = tmp_path / "test.yaml"
        yaml_path.write_text(yaml_content)

        result = get_catalog_hash(yaml_path)
        assert result == "abc123def456"

    def test_returns_none_for_empty_file(self, tmp_path):
        """Test returns None for empty YAML file."""
        yaml_path = tmp_path / "empty.yaml"
        yaml_path.write_text("")

        result = get_catalog_hash(yaml_path)
        assert result is None


class TestLoadCatalogDatasets:
    """Tests for load_catalog_datasets function."""

    def _write(self, tmp_path, content):
        yaml_path = tmp_path / "catalog.yaml"
        yaml_path.write_text(content)
        return yaml_path

    def test_returns_records_keyed_by_source_type_name(self, tmp_path):
        """A request names its source type by the enum name, so the keys match it."""
        yaml_path = self._write(
            tmp_path,
            """
_metadata:
  hash: abc123
cmip6:
  slug_column: instance_id
  selector: {}
  datasets:
  - instance_id: CMIP6.one
    variable_id: tas
obs4mips:
  slug_column: instance_id
  selector: {}
  datasets:
  - instance_id: obs4MIPs.one
    variable_id: psl
""",
        )

        recorded = load_catalog_datasets(yaml_path)

        assert set(recorded) == {"CMIP6", "obs4MIPs"}
        assert recorded["CMIP6"] == ({"instance_id": "CMIP6.one", "variable_id": "tas"},)

    def test_multi_file_dataset_is_returned_once(self, tmp_path):
        """A dataset spanning several files is recorded once per file."""
        yaml_path = self._write(
            tmp_path,
            """
cmip6:
  slug_column: instance_id
  selector: {}
  datasets:
  - instance_id: CMIP6.one
    filename: tas_185001-189912.nc
  - instance_id: CMIP6.one
    filename: tas_190001-194912.nc
""",
        )

        recorded = load_catalog_datasets(yaml_path)

        assert len(recorded["CMIP6"]) == 1
        assert recorded["CMIP6"][0]["filename"] == "tas_185001-189912.nc"

    def test_source_type_without_datasets_is_omitted(self, tmp_path):
        yaml_path = self._write(
            tmp_path,
            """
_metadata:
  hash: abc123
cmip6:
  slug_column: instance_id
  selector: {}
  datasets: []
""",
        )

        assert load_catalog_datasets(yaml_path) == {}


class TestCatalogChangedSinceRegression:
    """Tests for catalog_changed_since_regression function."""

    @staticmethod
    def _seed_manifest(paths, catalog_hash):
        """Write a minimal manifest recording ``catalog_hash`` for the test case."""
        paths.regression.mkdir(parents=True, exist_ok=True)
        Manifest(
            schema=SCHEMA_VERSION,
            test_case_version=1,
            diagnostic_version=1,
            committed={},
            native={},
            catalog_hash=catalog_hash,
        ).dump(paths.manifest)

    def test_returns_true_when_no_regression_exists(self, tmp_path):
        """Test returns True when regression directory doesn't exist."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        paths.catalog.write_text("_metadata:\n  hash: abc123\ncmip6:\n  datasets: []\n")

        result = catalog_changed_since_regression(paths)
        assert result is True

    def test_returns_true_when_no_manifest(self, tmp_path):
        """Test returns True when manifest.json doesn't exist."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        paths.catalog.write_text("_metadata:\n  hash: abc123\ncmip6:\n  datasets: []\n")
        paths.regression.mkdir(parents=True)
        # No manifest.json

        result = catalog_changed_since_regression(paths)
        assert result is True

    def test_returns_true_when_manifest_has_no_catalog_hash(self, tmp_path):
        """Test returns True for a legacy manifest with no recorded catalog hash."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        paths.catalog.write_text("_metadata:\n  hash: abc123\ncmip6:\n  datasets: []\n")
        self._seed_manifest(paths, catalog_hash=None)

        result = catalog_changed_since_regression(paths)
        assert result is True

    def test_returns_true_when_no_catalog_file(self, tmp_path):
        """Test returns True when catalog file doesn't exist."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        self._seed_manifest(paths, catalog_hash="abc123")
        # No catalog file

        result = catalog_changed_since_regression(paths)
        assert result is True

    def test_returns_true_when_hash_differs(self, tmp_path):
        """Test returns True when catalog hash differs from the manifest hash."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        paths.catalog.write_text("_metadata:\n  hash: new_hash_456\ncmip6:\n  datasets: []\n")
        self._seed_manifest(paths, catalog_hash="old_hash_123")

        result = catalog_changed_since_regression(paths)
        assert result is True

    def test_returns_false_when_hash_matches(self, tmp_path):
        """Test returns False when catalog hash matches the manifest hash."""
        paths = TestCasePaths.from_test_data_dir(tmp_path, "my-diag", "default", "my-provider")
        paths.create()
        paths.catalog.write_text("_metadata:\n  hash: same_hash_789\ncmip6:\n  datasets: []\n")
        self._seed_manifest(paths, catalog_hash="same_hash_789")

        result = catalog_changed_since_regression(paths)
        assert result is False


class TestTestCasePathsFromDiagnostic:
    """Tests for TestCasePaths.from_diagnostic() and _get_provider_test_data_dir()."""

    def test_from_diagnostic_returns_none_when_module_not_loaded(self):
        """Test returns None when provider module is not in sys.modules."""
        mock_diag = MagicMock()
        mock_diag.__class__.__module__ = "nonexistent_module.diagnostics"

        result = TestCasePaths.from_diagnostic(mock_diag, "default")
        assert result is None

    def test_from_diagnostic_returns_correct_paths(self, tmp_path):
        """Test returns correct paths for loaded provider."""
        mock_module = MagicMock()
        mock_module.__file__ = str(tmp_path / "src" / "test_provider" / "__init__.py")

        mock_diag = MagicMock()
        mock_diag.__class__.__module__ = "test_provider.diagnostics"
        mock_diag.slug = "my-diag"

        # Create tests directory (indicates dev checkout)
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir(parents=True)

        with patch.dict("sys.modules", {"test_provider": mock_module}):
            paths = TestCasePaths.from_diagnostic(mock_diag, "default")
            assert paths is not None
            assert paths.root == tmp_path / "tests" / "test-data" / "my-diag" / "default"

    def test_from_diagnostic_returns_none_when_tests_dir_missing(self, tmp_path):
        """Test returns None when tests/ directory doesn't exist."""
        mock_module = MagicMock()
        mock_module.__file__ = str(tmp_path / "src" / "test_provider" / "__init__.py")

        mock_diag = MagicMock()
        mock_diag.__class__.__module__ = "test_provider.diagnostics"
        mock_diag.slug = "my-diag"

        # Don't create tests/ directory
        with patch.dict("sys.modules", {"test_provider": mock_module}):
            result = TestCasePaths.from_diagnostic(mock_diag, "default")
            assert result is None

    def test_get_provider_test_data_dir_module_no_file(self):
        """Test _get_provider_test_data_dir returns None when module has no __file__."""
        mock_module = MagicMock()
        mock_module.__file__ = None

        mock_diag = MagicMock()
        mock_diag.__class__.__module__ = "test_provider.diagnostics"

        with patch.dict("sys.modules", {"test_provider": mock_module}):
            result = _get_provider_test_data_dir(mock_diag)
            assert result is None


class TestCollectTestCaseParams:
    def test_marks_expected_failures_as_strict_xfail(self):
        diagnostic = MagicMock(slug="diag")
        diagnostic.test_data_spec = TestDataSpecification(
            test_cases=(
                TestCase(name="cmip6", description="works"),
                TestCase(name="cmip7", description="no data yet", xfail="no CMIP7 data yet"),
            )
        )
        provider = MagicMock()
        provider.diagnostics.return_value = [diagnostic]

        params = {param.id: param for param in collect_test_case_params(provider)}

        assert not params["diag/cmip6"].marks
        (mark,) = params["diag/cmip7"].marks
        assert mark.name == "xfail"
        assert mark.kwargs == {"reason": "no CMIP7 data yet", "strict": True}

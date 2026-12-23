from unittest import mock

import pandas as pd
import pytest

from climate_ref.data_catalog import DataCatalog, catalog_from_database
from climate_ref.datasets.base import DatasetAdapter
from climate_ref.datasets.mixins import FinaliseableDatasetAdapterMixin
from climate_ref.solver import apply_dataset_filters, extract_covered_datasets
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement


@pytest.fixture
def mock_adapter():
    """A mock adapter that does NOT implement FinaliseableDatasetAdapterMixin."""
    adapter = mock.MagicMock(spec=DatasetAdapter)
    adapter.load_catalog.return_value = pd.DataFrame(
        {"variable_id": ["tas", "pr"], "finalised": [True, True]}
    )
    return adapter


@pytest.fixture
def mock_finaliseable_adapter():
    """A mock adapter that implements FinaliseableDatasetAdapterMixin."""

    class _MockAdapter(FinaliseableDatasetAdapterMixin, DatasetAdapter):
        pass

    adapter = mock.MagicMock(spec=_MockAdapter)
    # Make isinstance checks work for FinaliseableDatasetAdapterMixin
    adapter.__class__ = _MockAdapter
    adapter.load_catalog.return_value = pd.DataFrame(
        {
            "variable_id": ["tas", "pr"],
            "instance_id": ["tas", "pr"],
            "path": ["tas.nc", "pr.nc"],
            "finalised": [False, True],
        }
    )
    return adapter


@pytest.fixture
def mock_db():
    return mock.MagicMock()


class TestColumnsRequiringFinalisation:
    def test_returns_adapter_value(self, mock_db, mock_adapter):
        mock_adapter.columns_requiring_finalisation = frozenset({"realm", "units"})
        catalog = DataCatalog(database=mock_db, adapter=mock_adapter)

        assert catalog.columns_requiring_finalisation == frozenset({"realm", "units"})

    def test_returns_empty_frozenset_when_no_adapter(self):
        catalog = DataCatalog.from_frame(pd.DataFrame({"variable_id": ["tas"]}))

        assert catalog.columns_requiring_finalisation == frozenset()


class TestDataCatalogToFrame:
    def test_lazy_loads_on_first_access(self, mock_db, mock_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_adapter)

        result = catalog.to_frame()

        mock_adapter.load_catalog.assert_called_once_with(mock_db)
        assert len(result) == 2

    def test_caches_after_first_load(self, mock_db, mock_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_adapter)

        first = catalog.to_frame()
        second = catalog.to_frame()

        # Only one call to load_catalog despite two to_frame() calls
        mock_adapter.load_catalog.assert_called_once()
        assert first is second


class TestDataCatalogFinalise:
    @pytest.mark.parametrize("preload", [False, True])
    def test_dataset_filters_survive_finalisation(self, mock_db, mock_finaliseable_adapter, preload):
        source = SourceDatasetType.CMIP6
        catalog = DataCatalog(database=mock_db, adapter=mock_finaliseable_adapter)
        if preload:
            catalog.to_frame()

        filtered = apply_dataset_filters({source: catalog}, {"variable_id": ["tas"]})[source]
        assert isinstance(filtered, DataCatalog)
        if not preload:
            mock_finaliseable_adapter.load_catalog.assert_not_called()
        subset = filtered.to_frame()
        assert subset["variable_id"].tolist() == ["tas"]
        assert not subset["finalised"].any()

        # The adapter always reloads the entire catalog after finalisation.
        mock_finaliseable_adapter.finalise_datasets.return_value = subset.assign(finalised=True)
        mock_finaliseable_adapter.load_catalog.return_value = pd.DataFrame(
            {"variable_id": ["pr", "tas"], "finalised": [True, True]}
        )
        filtered.finalise(subset)

        reloaded = filtered.to_frame()
        assert reloaded["variable_id"].tolist() == ["tas"]
        assert reloaded["finalised"].all()
        assert mock_finaliseable_adapter.load_catalog.call_count == 2
        assert set(catalog.to_frame()["variable_id"]) == {"tas", "pr"}

    def test_returns_subset_unchanged_for_non_finaliseable_adapter(self, mock_db, mock_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_adapter)
        subset = pd.DataFrame({"variable_id": ["tas"], "finalised": [False]})

        result = catalog.finalise(subset)

        pd.testing.assert_frame_equal(result, subset)

    def test_returns_subset_unchanged_when_all_finalised(self, mock_db, mock_finaliseable_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_finaliseable_adapter)
        subset = pd.DataFrame({"variable_id": ["tas"], "finalised": [True]})

        result = catalog.finalise(subset)

        pd.testing.assert_frame_equal(result, subset)
        mock_finaliseable_adapter.finalise_datasets.assert_not_called()

    def test_returns_subset_unchanged_when_no_finalised_column(self, mock_db, mock_finaliseable_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_finaliseable_adapter)
        subset = pd.DataFrame({"variable_id": ["tas"]})

        result = catalog.finalise(subset)

        pd.testing.assert_frame_equal(result, subset)
        mock_finaliseable_adapter.finalise_datasets.assert_not_called()

    def test_calls_finalise_datasets_with_unfinalised_data(self, mock_db, mock_finaliseable_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_finaliseable_adapter)
        subset = pd.DataFrame(
            {
                "variable_id": ["tas", "pr"],
                "instance_id": ["tas", "pr"],
                "path": ["tas.nc", "pr.nc"],
                "finalised": [False, True],
            }
        )

        finalised_result = subset.copy()
        finalised_result["finalised"] = True
        mock_finaliseable_adapter.finalise_datasets.return_value = finalised_result

        result = catalog.finalise(subset)

        mock_finaliseable_adapter.finalise_datasets.assert_called_once_with(mock_db, subset)
        assert result["finalised"].all()

    def test_updates_cached_dataframe(self, mock_db, mock_finaliseable_adapter):
        catalog = DataCatalog(database=mock_db, adapter=mock_finaliseable_adapter)

        # First load to populate cache
        cached_df = catalog.to_frame()
        assert not cached_df["finalised"].all()

        # Now finalise a subset
        subset = cached_df[cached_df["finalised"] == False].copy()  # noqa: E712
        finalised_result = subset.copy()
        finalised_result["finalised"] = True
        mock_finaliseable_adapter.finalise_datasets.return_value = finalised_result

        # After finalise_datasets writes to DB, subsequent load_catalog
        # calls should return the updated state
        mock_finaliseable_adapter.load_catalog.return_value = pd.DataFrame(
            {"variable_id": ["tas", "pr"], "finalised": [True, True]}
        )

        catalog.finalise(subset)

        # The cache was invalidated, so to_frame() reloads from DB
        # which now reflects the finalised state
        updated_cache = catalog.to_frame()
        assert updated_cache["finalised"].all()


def test_database_catalog_scopes_before_reading(config, db_seeded, mocker, tmp_path):
    catalog = catalog_from_database(config, db_seeded)
    sources = catalog.sources()
    model = sources[SourceDatasetType.CMIP6]
    read = mocker.spy(model.adapter, "load_catalog")
    other = mocker.spy(sources[SourceDatasetType.obs4REF].adapter, "load_catalog")
    scoped = catalog.select("cmip6").filter(variable_id="tas")
    with pytest.raises(ValueError, match="materialize"):
        scoped.save(tmp_path / "catalog.yaml")
    read.assert_not_called()
    pinned = scoped.materialize()
    assert set(pinned.to_pandas()["variable_id"]) == {"tas"}
    read.assert_called_once()
    other.assert_not_called()


@pytest.mark.parametrize(
    ("source_type", "facet"), [("cmip6", "calendar"), ("cmip6", "source_type"), ("cmip7", "tracking_id")]
)
def test_catalog_rejects_lazy_filters_that_require_file_metadata(config, mock_db, mocker, source_type, facet):
    catalog = catalog_from_database(config, mock_db).select(source_type)
    source = catalog.sources()[SourceDatasetType(source_type)]
    read = mocker.spy(source.adapter, "load_catalog")
    with pytest.raises(ValueError, match=rf"{source_type}.*finalisation.*{facet}"):
        catalog.filter(**{facet: "pending"})
    read.assert_not_called()


@pytest.mark.parametrize("remaining", [[], ["b"]])
def test_finalisation_can_change_catalog_membership(mock_db, mock_finaliseable_adapter, remaining):
    rows = pd.DataFrame(
        {"instance_id": ["a", "b"], "path": ["a.nc", "b.nc"], "member_id": "r1", "finalised": False}
    )
    parsed = rows.assign(member_id=["r2", "r1" if remaining else "r2"], finalised=True)
    adapter = mock_finaliseable_adapter
    adapter.columns_requiring_finalisation = frozenset()
    adapter.finalise_datasets.return_value = parsed
    adapter.load_catalog.return_value = parsed
    scoped = DataCatalog(database=mock_db, adapter=adapter, df=rows).filtered({"member_id": ["r1"]})
    requirement = DataRequirement(source_type=SourceDatasetType.CMIP6, filters=(), group_by=None)

    groups = extract_covered_datasets(scoped, requirement)

    assert {key: group.instance_id.tolist() for key, group in groups.items()} == (
        {(): remaining} if remaining else {}
    )


def test_constraint_cannot_create_an_empty_execution_after_finalisation(mock_db, mock_finaliseable_adapter):
    class SelectRelatedFile:
        def apply(self, group, data_catalog):
            return data_catalog.loc[data_catalog.instance_id == "related"]

    rows = pd.DataFrame(
        {
            "instance_id": ["primary", "related"],
            "path": ["a.nc", "b.nc"],
            "member_id": "r1",
            "finalised": [True, False],
        }
    )
    adapter = mock_finaliseable_adapter
    adapter.columns_requiring_finalisation = frozenset()
    adapter.finalise_datasets.return_value = rows.iloc[1:].assign(member_id="r2", finalised=True)
    scoped = DataCatalog(database=mock_db, adapter=adapter, df=rows).filtered({"member_id": ["r1"]})
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=(FacetFilter({"instance_id": "primary"}),),
        group_by=None,
        constraints=(SelectRelatedFile(),),
    )

    assert extract_covered_datasets(scoped, requirement) == {}


@pytest.mark.parametrize("has_database", [True, False], ids=["database", "in memory"])
def test_file_shared_by_several_groups_is_read_once(mock_db, mock_finaliseable_adapter, has_database):
    class AddShared:
        def apply(self, group, data_catalog):
            return pd.concat([group, data_catalog[data_catalog.instance_id == "shared"]])

    rows = pd.DataFrame(
        {
            "instance_id": ["a", "b", "shared"],
            "path": ["a.nc", "b.nc", "shared.nc"],
            "calendar": ["noleap", "noleap", None],
            "finalised": [True, True, False],
        }
    )
    adapter = mock_finaliseable_adapter
    adapter.columns_requiring_finalisation = frozenset()
    adapter.finalise_datasets.side_effect = lambda db, subset: subset.assign(
        calendar="noleap", finalised=True
    )
    catalog = DataCatalog(database=mock_db if has_database else None, adapter=adapter, df=rows)
    requirement = DataRequirement(
        source_type=SourceDatasetType.CMIP6,
        filters=(FacetFilter({"instance_id": ("a", "b")}),),
        group_by=("instance_id",),
        constraints=(AddShared(),),
    )

    groups = extract_covered_datasets(catalog, requirement)

    adapter.finalise_datasets.assert_called_once()
    assert [group.instance_id.tolist() for group in groups.values()] == [["a", "shared"], ["b", "shared"]]
    assert all(group.finalised.all() and group.calendar.eq("noleap").all() for group in groups.values())


def test_reused_metadata_respects_the_catalog_filters(mock_db, mock_finaliseable_adapter):
    rows = pd.DataFrame(
        {"instance_id": "a", "path": ["a.nc", "b.nc"], "member_id": "r1", "finalised": False}, index=[7, 7]
    )
    adapter = mock_finaliseable_adapter
    adapter.finalise_datasets.side_effect = lambda db, subset: subset.assign(
        member_id=subset["path"].map({"a.nc": "r1", "b.nc": "r2"}), finalised=True
    )
    catalog = DataCatalog(database=mock_db, adapter=adapter, df=rows).filtered({"member_id": ["r1"]})

    first = catalog.finalise(rows)
    second = catalog.finalise(rows)

    adapter.finalise_datasets.assert_called_once()
    assert first["path"].tolist() == ["a.nc"]
    pd.testing.assert_frame_equal(first, second)


def test_unreadable_file_is_retried(mock_db, mock_finaliseable_adapter):
    rows = pd.DataFrame({"instance_id": "a", "path": ["a.nc", "b.nc"], "finalised": False})
    adapter = mock_finaliseable_adapter
    adapter.finalise_datasets.side_effect = lambda db, subset: subset.assign(finalised=subset.path == "a.nc")
    catalog = DataCatalog(database=mock_db, adapter=adapter, df=rows)

    catalog.finalise(rows)
    catalog.finalise(rows)

    retried = adapter.finalise_datasets.call_args.args[1]
    assert retried["finalised"].tolist() == [True, False]


def test_correction_to_a_finalised_sibling_is_kept_in_memory(mock_finaliseable_adapter):
    rows = pd.DataFrame(
        {
            "instance_id": "a",
            "path": ["1.nc", "2.nc"],
            "parent_variant_label": ["wrong", None],
            "finalised": [True, False],
        }
    )
    adapter = mock_finaliseable_adapter
    adapter.finalise_datasets.side_effect = lambda db, subset: subset.assign(
        parent_variant_label="right", finalised=True
    )
    catalog = DataCatalog(database=None, adapter=adapter, df=rows)

    catalog.finalise(rows)

    assert catalog.to_frame()["parent_variant_label"].tolist() == ["right", "right"]


def test_datasets_that_share_a_path_keep_their_own_metadata(mock_db, mock_finaliseable_adapter):
    rows = pd.DataFrame({"instance_id": ["a", "b"], "path": "shared.nc", "finalised": False})
    adapter = mock_finaliseable_adapter
    adapter.finalise_datasets.side_effect = lambda db, subset: subset.assign(finalised=True)
    catalog = DataCatalog(database=mock_db, adapter=adapter, df=rows)

    results = [catalog.finalise(rows.iloc[[i]]) for i in range(2)]

    assert [result["instance_id"].tolist() for result in results] == [["a"], ["b"]]

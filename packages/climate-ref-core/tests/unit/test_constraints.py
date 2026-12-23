import itertools
import operator
from collections.abc import Callable
from datetime import datetime

import cftime
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from climate_ref_core import constraints
from climate_ref_core.constraints import (
    AddParentDataset,
    AddSupplementaryDataset,
    ConstraintFailure,
    ExplainingConstraint,
    GroupConstraint,
    IgnoreFacets,
    PartialDateTime,
    PreferNativeGrid,
    RequireContiguousTimerange,
    RequireFacets,
    RequireOverlappingTimerange,
    RequireTimerange,
    SelectFirstMember,
    SelectPreferredFacet,
    SelectSingleGrid,
    apply_constraint,
)
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.exceptions import ConstraintRuleError


class TestRequireFacets:
    constraint = RequireFacets(dimension="variable_id", required_facets=["tas", "pr"])

    @pytest.mark.parametrize(
        "data, expected",
        [
            (pd.DataFrame(columns=["variable_id", "path"]), False),
            (pd.DataFrame({"variable_id": ["tas", "pr"], "path": ["tas.nc", "pr.nc"]}), True),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "pr"],
                        "extra": ["a", "b"],
                        "path": ["tas.nc", "pr.nc"],
                    }
                ),
                True,
            ),
            (pd.DataFrame({"variable_id": ["tas"], "path": ["tas.nc"]}), False),
            (pd.DataFrame({"variable_id": ["tas"], "extra": ["a"], "path": ["tas.nc"]}), False),
        ],
    )
    def test_apply(self, data, expected):
        empty = data.loc[[]]
        expected_data = data if expected else empty
        assert_frame_equal(self.constraint.apply(data, empty), expected_data)

    @pytest.mark.parametrize(
        "data, expected",
        [
            (pd.DataFrame(columns=["variable_id", "path"]), False),
            (pd.DataFrame({"variable_id": ["tas", "tos"], "path": ["tas.nc", "tos.nc"]}), True),
        ],
    )
    def test_apply_any(self, data, expected):
        constraint = RequireFacets(
            dimension="variable_id",
            required_facets=("tas", "pr"),
            operator="any",
        )
        empty = data.loc[[]]
        expected_data = data if expected else empty
        assert_frame_equal(constraint.apply(data, empty), expected_data)

    @pytest.mark.parametrize(
        "variables, expected",
        [
            (["tas", "pr", "tas"], [0, 1]),
            (["tas", "tas", "tas"], []),
            (["tas", "tas", "tas", "pr"], [2, 3]),
        ],
        ids=["only the null group fails", "every group fails", "only the null group passes"],
    )
    def test_null_group_by_value_is_its_own_group(self, variables, expected):
        members = ["r1", "r1", None, None][: len(variables)]
        data = pd.DataFrame({"variable_id": variables, "member_id": members})
        constraint = RequireFacets("variable_id", ("tas", "pr"), group_by=("member_id",))

        assert constraint.apply(data, data).index.tolist() == expected

    def test_invalid_dimension(self):
        data = pd.DataFrame({"invalid": ["tas", "pr"], "path": ["tas.nc", "pr.nc"]})
        with pytest.raises(KeyError):
            self.constraint.apply(data, data)

    @pytest.mark.parametrize(
        "data, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": [],
                        "source_id": [],
                        "path": [],
                    }
                ),
                [],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tos", "areacello", "tos"],
                        "source_id": ["A", "B", "B"],
                        "path": ["tos_A.nc", "areacello_B.nc", "tas_B.nc"],
                    }
                ),
                [1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tos", "areacello", "tos", "areacello"],
                        "source_id": ["A", "A", "B", "B"],
                        "path": ["tos_A.nc", "areacello_A.nc", "tos_B.nc", "areacello_B.nc"],
                    }
                ),
                [0, 1, 2, 3],
            ),
        ],
    )
    def test_apply_group_by(self, data, expected_rows):
        constraint = RequireFacets(
            dimension="variable_id",
            required_facets=("tos", "areacello"),
            group_by="source_id",
        )
        result = constraint.apply(group=data, data_catalog=data)
        expected = data.loc[expected_rows]
        assert_frame_equal(result, expected)


class TestIgnoreFacets:
    @pytest.mark.parametrize(
        "data, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": [],
                        "path": [],
                    }
                ),
                [],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "pr", "tas", "rsut"],
                        "path": ["tas.nc", "pr.nc", "tas2.nc", "rsut.nc"],
                    }
                ),
                [1, 3],
            ),
        ],
    )
    def test_apply_single(self, data, expected_rows):
        constraint = IgnoreFacets(facets={"variable_id": "tas"})
        result = constraint.apply(group=data, data_catalog=data.loc[[]])
        expected = data.iloc[expected_rows]
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        "data, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "pr", "tas", "rsut"],
                        "source_id": ["A", "B", "C", "C"],
                        "path": ["A_tas.nc", "B_pr.nc", "C_tas.nc", "C_rsut.nc"],
                    }
                ),
                [0, 1, 3],
            ),
        ],
    )
    def test_apply_multiple(self, data, expected_rows):
        constraint = IgnoreFacets(facets={"variable_id": ("tas", "pr"), "source_id": "C"})
        result = constraint.apply(group=data, data_catalog=data.loc[[]])
        expected = data.iloc[expected_rows]
        assert_frame_equal(result, expected)


class TestAddSupplementaryDataset:
    constraint = AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6)

    def test_from_defaults_cmip7(self):
        """Test from_defaults factory method with CMIP7 source type."""
        constraint = AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7)
        assert constraint.supplementary_facets == {"variable_id": "areacella"}
        # CMIP7 uses variant_label instead of member_id
        assert "variant_label" in constraint.optional_matching_facets
        assert "member_id" not in constraint.optional_matching_facets
        assert "source_id" in constraint.matching_facets
        assert "grid_label" in constraint.matching_facets

    def test_from_defaults_cmip7_matching_facets(self):
        """Test that CMIP7 has correct matching facets."""
        constraint = AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP7)
        # CMIP7 matching facets
        assert constraint.matching_facets == ("source_id", "grid_label")
        # CMIP7 optional matching facets
        assert constraint.optional_matching_facets == ("experiment_id", "variant_label")

    @pytest.mark.parametrize(
        "data_catalog, expected_rows",
        [
            (
                # Test that missing supplementary files are handled gracefully.
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "source_id": ["ACCESS-ESM1-5"],
                        "grid_label": ["gn"],
                        "table_id": ["Amon"],
                        "experiment_id": ["historical"],
                        "member_id": ["r1i1p1f1"],
                        "version": ["v20210316"],
                    }
                ),
                [0],
            ),
            (
                # Test that missing supplementary files are handled gracefully.
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "areacella", "areacella", "tas"],
                        "source_id": ["X", "X", "X", "Y"],
                        "grid_label": ["gn"] * 4,
                        "table_id": ["Amon", "fx", "fx", "Amon"],
                        "experiment_id": ["historical"] * 4,
                        "member_id": ["r1i1p1f1", "r1i1p1f1", "r2i1p1f1", "r2i1p1f1"],
                        "version": ["v20210316", "v20210316", "v20210317", "v20210317"],
                    }
                ),
                [0, 3, 1],
            ),
            (
                # Test that the grid_label matches.
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "areacella", "areacella"],
                        "source_id": ["ACCESS-ESM1-5"] * 3,
                        "grid_label": ["gn", "gn", "gr"],
                        "table_id": ["Amon", "fx", "fx"],
                        "experiment_id": ["historical", "piControl", "historical"],
                        "member_id": ["r1i1p1f1", "r2i1p1f1", "r1i1p1f1"],
                        "version": ["v20210316"] * 3,
                    }
                ),
                [0, 1],
            ),
            (
                # Test that the source_id matches.
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "areacella", "areacella"],
                        "source_id": ["ACCESS-ESM1-5", "X", "ACCESS-ESM1-5"],
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon", "fx", "fx"],
                        "experiment_id": ["historical"] * 3,
                        "member_id": ["r1i1p1f1", "r1i1p1f1", "r2i1p1f1"],
                        "version": ["v20210316"] * 3,
                    }
                ),
                [0, 2],
            ),
            (
                # Test that the latest version is selected.
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "areacella", "areacella"],
                        "source_id": ["ACCESS-ESM1-5"] * 3,
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon", "fx", "fx"],
                        "experiment_id": ["historical"] * 3,
                        "member_id": ["r1i1p1f1"] * 3,
                        "version": ["v20210316", "v20220101", "v20230101"],
                    }
                ),
                [0, 2],
            ),
            (
                # Test that the best match for each "tas" dataset is selected.
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "areacella", "tas", "areacella"],
                        "source_id": ["ACCESS-ESM1-5"] * 4,
                        "grid_label": ["gn"] * 4,
                        "table_id": ["Amon", "fx", "Amon", "fx"],
                        "experiment_id": ["historical", "historical", "ssp585", "ssp585"],
                        "member_id": ["r1i1p1f1", "r1i1p1f1", "r2i1p1f1", "r1i1p1f1"],
                        "version": ["v20210316", "v20220101", "v20210316", "v20210316"],
                    }
                ),
                [0, 2, 1, 3],
            ),
        ],
    )
    def test_add_cell_area(self, data_catalog, expected_rows):
        group = data_catalog[data_catalog["variable_id"] == "tas"]
        result = self.constraint.apply(group=group, data_catalog=data_catalog)
        expected = data_catalog.loc[expected_rows]
        assert_frame_equal(result, expected)

    def test_tied_matches_do_not_depend_on_catalog_order(self):
        catalog = pd.DataFrame(
            {
                "variable_id": ["tas", *["areacella"] * 4],
                "source_id": "X",
                "grid_label": "gn",
                "table_id": ["Amon", *["fx"] * 4],
                "experiment_id": ["ssp585", "piControl", "historical", "historical", "historical"],
                "member_id": ["r3i1p1f1", "r1i1p1f1", "r10i1p1f1", "r2i1p1f1", "r11i1p1f1"],
                "version": "v20210316",
            }
        )
        for order in itertools.permutations(catalog.index):
            shuffled = catalog.loc[list(order)]
            group = shuffled[shuffled["variable_id"] == "tas"]
            result = self.constraint.apply(group=group, data_catalog=shuffled)
            assert result.index.tolist() == [0, 3]

    @pytest.mark.parametrize(
        "data_catalog, group_index, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"] * 3,
                        "source_id": ["A"] * 3,
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon"] * 3,
                        "experiment_id": ["historical", "ssp585", "ssp585"],
                        "member_id": ["r1i1p1f1"] * 3,
                        "version": ["v20210316"] * 3,
                        "path": [
                            "tas_historical_2000-2014.nc",
                            "tas_ssp585_2014-2020.nc",
                            "tas_ssp585_2020-2030.nc",
                        ],
                    },
                    index=[0, 1, 1],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"] * 3,
                        "source_id": ["A"] * 3,
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon"] * 3,
                        "experiment_id": ["historical", "ssp585", "ssp585"],
                        "member_id": ["r1i1p1f1"] * 3,
                        "version": ["v20210316"] * 3,
                        "path": [
                            "tas_historical_2000-2014.nc",
                            "tas_ssp585_2014-2020.nc",
                            "tas_ssp585_2020-2030.nc",
                        ],
                    },
                    index=[0, 1, 2],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"] * 3,
                        "source_id": ["A"] * 3,
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon"] * 3,
                        "experiment_id": ["historical", "historical", "ssp585"],
                        "member_id": ["r1i1p1f1"] * 3,
                        "version": ["v20210316"] * 3,
                        "path": [
                            "tas_historical_2000-2010.nc",
                            "tas_historical_2010-2014.nc",
                            "tas_ssp585_2014-2020.nc",
                        ],
                    },
                    index=[0, 0, 1],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"] * 3,
                        "source_id": ["A"] * 3,
                        "grid_label": ["gn"] * 3,
                        "table_id": ["Amon"] * 3,
                        "experiment_id": ["historical", "historical", "ssp585"],
                        "member_id": ["r1i1p1f1"] * 3,
                        "version": ["v20210316"] * 3,
                        "path": [
                            "tas_historical_2000-2010.nc",
                            "tas_historical_2010-2014.nc",
                            "tas_ssp585_2014-2020.nc",
                        ],
                    },
                    index=[0, 1, 2],
                ),
                [0, 1],
                [0, 1, 2],
            ),
        ],
    )
    def test_with_indices(self, data_catalog, group_index, expected_rows):
        """Test that duplicated and unique indices are handled correctly."""
        constraint = AddSupplementaryDataset(
            supplementary_facets={"experiment_id": "ssp585"},
            matching_facets=("source_id", "member_id", "variable_id", "grid_label"),
            optional_matching_facets=(),
        )
        group = data_catalog.loc[group_index]
        result = constraint.apply(group=group, data_catalog=data_catalog)
        expected = data_catalog.iloc[expected_rows]
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        "data_catalog, group_index, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"] * 5,
                        "source_id": ["A"] * 5,
                        "experiment_id": ["historical"] + ["ssp585"] * 4,
                        "member_id": ["r1i1p1f1", "r2i1p1f1", "r2i1p1f1", "r3i1p1f1", "r3i1p1f1"],
                        "version": ["v20210316"] * 5,
                        "path": [
                            "tas_historical_ri1ip1f1_2000-2014.nc",
                            "tas_ssp585_r2i1p1f1_2014-2020.nc",
                            "tas_ssp585_r2i1p1f1_2020-2030.nc",
                            "tas_ssp585_r3i1p1f1_2014-2020.nc",
                            "tas_ssp585_r3i1p1f1_2020-2030.nc",
                        ],
                    },
                    index=[0, 1, 2, 3, 4],
                ),
                [0],
                [0, 1, 2],
            ),
        ],
    )
    def test_multiple_matches(self, data_catalog, group_index, expected_rows):
        """Test that only one dataset is added when there are multiple equally good matches."""
        constraint = AddSupplementaryDataset(
            supplementary_facets={"experiment_id": "ssp585"},
            matching_facets=(
                "source_id",
                "variable_id",
            ),
            optional_matching_facets=("member_id",),
        )
        group = data_catalog.loc[group_index]
        result = constraint.apply(group=group, data_catalog=data_catalog)
        expected = data_catalog.iloc[expected_rows]
        assert_frame_equal(result, expected)

    def test_duplicate_supplementary_index(self):
        """Test that duplicate index labels on supplementary rows don't cause errors.

        Reproduces a bug where the data catalog has multiple file entries for
        the same supplementary dataset (e.g. areacella with two time-range rows),
        resulting in duplicate index values. The ``|=`` operation in ``apply()``
        would fail with ``ValueError: cannot reindex on an axis with duplicate labels``
        when ``select`` (indexed over all supplementary candidates) and ``match``
        (a subset) have mismatched label sets with duplicates.
        """
        data_catalog = pd.DataFrame(
            {
                "variable_id": ["tas", "tas", "areacella", "areacella", "areacella"],
                "source_id": ["A"] * 5,
                "grid_label": ["gn"] * 5,
                "table_id": ["Amon", "Amon", "fx", "fx", "fx"],
                "experiment_id": [
                    "1pctCO2",
                    "piControl",
                    # The duplicate-index areacella rows match the first tas
                    # dataset on experiment_id, making them the best match.
                    # The third areacella matches the second tas dataset.
                    "1pctCO2",
                    "1pctCO2",
                    "piControl",
                ],
                "member_id": ["r1i1p1f1"] * 5,
                "version": ["v1"] * 5,
            },
            # Duplicate index 300 for the 1pctCO2 areacella rows, plus a
            # distinct index 400 for the piControl areacella. The select
            # Series gets index [300, 300, 400] while match for the first
            # dataset has index [300, 300] — the label mismatch with
            # duplicates triggers the reindex failure on |=.
            index=[100, 200, 300, 300, 400],
        )
        group = data_catalog[data_catalog["variable_id"] == "tas"]
        result = self.constraint.apply(group=group, data_catalog=data_catalog)

        # Both tas rows plus all three areacella rows
        expected = pd.concat(
            [
                data_catalog.iloc[[0, 1]],
                data_catalog.iloc[[2, 3, 4]],
            ]
        )
        assert_frame_equal(result, expected)


class TestPartialDateTime:
    @pytest.mark.parametrize(
        "pdt, dt, expected",
        [
            (PartialDateTime(year=2000), datetime(2000, 1, 1), True),
            (PartialDateTime(year=2000), datetime(1999, 12, 31), False),
            (PartialDateTime(year=2000, month=6), datetime(2000, 6, 15), True),
            (PartialDateTime(year=2000, month=6), datetime(2000, 5, 31), False),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 15), True),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 14), False),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 12), True),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 11), False),
        ],
    )
    def test_eq(self, pdt: PartialDateTime, dt: datetime, expected: bool) -> None:
        assert (pdt == dt) == expected

    @pytest.mark.parametrize(
        "pdt, dt, expected",
        [
            (PartialDateTime(year=2000), datetime(1999, 1, 1), False),
            (PartialDateTime(year=2000), datetime(2000, 12, 1), False),
            (PartialDateTime(year=2000), datetime(2001, 12, 31), True),
            (PartialDateTime(year=2000, month=6), datetime(2000, 6, 15), False),
            (PartialDateTime(year=2000, month=6), datetime(1999, 7, 15), False),
            (PartialDateTime(year=2000, month=6), datetime(2000, 7, 31), True),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 14), False),
            (PartialDateTime(year=2000, month=6, day=15), datetime(2000, 6, 16), True),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 12), False),
            (PartialDateTime(year=2000, month=6, day=15, hour=12), datetime(2000, 6, 15, 13), True),
        ],
    )
    def test_lt(self, pdt: PartialDateTime, dt: datetime, expected: bool) -> None:
        assert (pdt < dt) == expected

    def test_gt(self):
        assert (PartialDateTime(year=2000, month=2) > datetime(2000, 1, 1)) == True  # noqa: E712

    @pytest.mark.parametrize("op", [operator.eq, operator.lt, operator.gt])
    def test_not_implemented(self, op: Callable) -> None:
        with pytest.raises(TypeError):
            assert op(PartialDateTime(year=2000), object())

    def test_eq_cftime(self) -> None:
        """PartialDateTime compares correctly with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2000, 6, 15, calendar="360_day")
        assert PartialDateTime(year=2000, month=6) == dt
        assert not (PartialDateTime(year=2001) == dt)

    def test_lt_cftime(self) -> None:
        """PartialDateTime less-than works with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2001, 3, 1, calendar="noleap")
        assert PartialDateTime(year=2000) < dt
        assert not (PartialDateTime(year=2002) < dt)

    def test_gt_cftime(self) -> None:
        """PartialDateTime greater-than works with cftime.datetime objects."""
        cftime = pytest.importorskip("cftime")
        dt = cftime.datetime(2000, 1, 1, calendar="standard")
        assert PartialDateTime(year=2000, month=2) > dt


class TestRequireTimerange:
    @pytest.mark.parametrize(
        "data, start, end, expected",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": [],
                        "start_time": [],
                        "end_time": [],
                        "path": [],
                    }
                ),
                PartialDateTime(year=2000),
                PartialDateTime(year=2001),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                PartialDateTime(year=2000, month=12),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                None,
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                        ],
                    }
                ),
                None,
                PartialDateTime(year=2000, month=5),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "start_time": [
                            datetime(2000, 2, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                None,
                False,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                        ],
                    }
                ),
                None,
                PartialDateTime(year=2001, month=1),
                False,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            datetime(2003, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                            datetime(2003, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200112.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200301-200312.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                PartialDateTime(year=2003, month=12),
                False,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "areacella"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            None,
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                            None,
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                            "areacella_fx_ACCESS-ESM1-5_historical_r1i1p1f1_gn.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                PartialDateTime(year=2001, month=12),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["pr", "tas", "tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2001, 12, 16, 12),
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                        ],
                        "path": [
                            "pr_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200112.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                        ],
                    }
                ),
                PartialDateTime(year=2000, month=1),
                PartialDateTime(year=2001, month=12),
                True,
            ),
        ],
    )
    def test_apply(
        self,
        data: pd.DataFrame,
        start: PartialDateTime,
        end: PartialDateTime,
        expected: bool,
    ) -> None:
        constraint = RequireTimerange(group_by=["variable_id"], start=start, end=end)
        empty = data.loc[[]]
        expected_data = data if expected else empty
        assert_frame_equal(constraint.apply(data, empty), expected_data)

    def test_apply_partial(self) -> None:
        data = pd.DataFrame(
            {
                "variable_id": ["pr", "tas"],
                "start_time": [
                    datetime(2000, 1, 16, 12),
                    datetime(2000, 1, 16, 12),
                ],
                "end_time": [
                    datetime(2000, 12, 16, 12),
                    datetime(2002, 12, 16, 12),
                ],
                "path": [
                    "pr_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                    "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200212.nc",
                ],
            }
        )
        start = PartialDateTime(year=2000, month=1)
        end = PartialDateTime(year=2001, month=12)
        expected_rows = [1]
        expected_data = data.loc[expected_rows]

        constraint = RequireTimerange(group_by=["variable_id"], start=start, end=end)
        assert_frame_equal(constraint.apply(data, data), expected_data)

    def test_cftime_within_required_range(self) -> None:
        """RequireTimerange works with cftime dates and PartialDateTime bounds."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas"],
                "start_time": [
                    cftime.datetime(2000, 1, 16, 12, calendar="360_day"),
                    cftime.datetime(2001, 1, 16, 12, calendar="360_day"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 16, 12, calendar="360_day"),
                    cftime.datetime(2001, 12, 16, 12, calendar="360_day"),
                ],
                "calendar": ["360_day", "360_day"],
                "path": ["tas_2000.nc", "tas_2001.nc"],
            }
        )
        constraint = RequireTimerange(
            group_by=["variable_id"],
            start=PartialDateTime(year=2000, month=1),
            end=PartialDateTime(year=2001, month=12),
        )
        result = constraint.apply(data, data)
        assert_frame_equal(result, data)

    def test_cftime_outside_required_range(self) -> None:
        """RequireTimerange rejects cftime dates outside the required range."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas"],
                "start_time": [cftime.datetime(2002, 1, 1, calendar="noleap")],
                "end_time": [cftime.datetime(2002, 12, 31, calendar="noleap")],
                "calendar": ["noleap"],
                "path": ["tas_2002.nc"],
            }
        )
        constraint = RequireTimerange(
            group_by=["variable_id"],
            start=PartialDateTime(year=2000, month=1),
            end=None,
        )
        result = constraint.apply(data, data)
        assert result.empty


class TestContiguousTimerange:
    constraint = RequireContiguousTimerange(group_by=["variable_id"])

    @pytest.mark.parametrize(
        "data, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": [],
                        "start_time": [],
                        "end_time": [],
                        "path": [],
                    }
                ),
                [],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                        ],
                    }
                ),
                [0, 1],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            datetime(2003, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                            datetime(2003, 12, 16, 12),
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200112.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200301-200312.nc",
                        ],
                    }
                ),
                [],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "areacella"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            None,
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                            None,
                        ],
                        "path": [
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200101-200112.nc",
                            "areacella_fx_ACCESS-ESM1-5_historical_r1i1p1f1_gn.nc",
                        ],
                    }
                ),
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["pr", "tas", "tas"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2000, 1, 16, 12),
                            datetime(2002, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2000, 12, 16, 12),
                            datetime(2002, 12, 16, 12),
                        ],
                        "path": [
                            "pr_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200001-200012.nc",
                            "tas_Amon_ACCESS-ESM1-5_historical_r1i1p1f1_gn_200201-200212.nc",
                        ],
                    }
                ),
                [0],
            ),
        ],
    )
    def test_apply(self, data: pd.DataFrame, expected_rows: list[int]) -> None:
        expected_data = data.loc[expected_rows]
        assert_frame_equal(self.constraint.apply(data, data.loc[[]]), expected_data)

    def test_multi_file_monthly_wobbling_centers(self) -> None:
        """Monthly data split across files with cell-centers on day 15 or 16 is accepted.

        The 32-day gaps between consecutive file boundaries are contiguous
        monthly data, not a real gap.
        """
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas", "tas", "tas", "tas"],
                "start_time": [
                    datetime(500, 1, 16),
                    datetime(600, 1, 16),
                    datetime(700, 1, 16),
                    datetime(800, 1, 16),
                    datetime(900, 1, 16),
                ],
                "end_time": [
                    datetime(599, 12, 15),
                    datetime(699, 12, 16),
                    datetime(799, 12, 15),
                    datetime(899, 12, 15),
                    datetime(999, 12, 16),
                ],
                "path": [
                    "tas_Amon_NESM3_piControl_r1i1p1f1_gn_050001-059912.nc",
                    "tas_Amon_NESM3_piControl_r1i1p1f1_gn_060001-069912.nc",
                    "tas_Amon_NESM3_piControl_r1i1p1f1_gn_070001-079912.nc",
                    "tas_Amon_NESM3_piControl_r1i1p1f1_gn_080001-089912.nc",
                    "tas_Amon_NESM3_piControl_r1i1p1f1_gn_090001-099912.nc",
                ],
            }
        )
        assert_frame_equal(self.constraint.apply(data, data.loc[[]]), data)

    def test_cftime_same_calendar_contiguous(self) -> None:
        """Contiguous cftime dates with the same calendar are accepted."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas"],
                "calendar": ["360_day", "360_day"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="360_day"),
                    cftime.datetime(2001, 1, 1, calendar="360_day"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 30, calendar="360_day"),
                    cftime.datetime(2001, 12, 30, calendar="360_day"),
                ],
                "path": ["tas_2000.nc", "tas_2001.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert_frame_equal(result, data)

    def test_cftime_same_calendar_with_gap(self) -> None:
        """Non-contiguous cftime dates with the same calendar are rejected."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas"],
                "calendar": ["noleap", "noleap"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="noleap"),
                    cftime.datetime(2003, 1, 1, calendar="noleap"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 31, calendar="noleap"),
                    cftime.datetime(2003, 12, 31, calendar="noleap"),
                ],
                "path": ["tas_2000.nc", "tas_2003.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert result.empty

    def test_cftime_mixed_calendars_same_subgroup_rejected(self) -> None:
        """Mixed calendars within a single subgroup are rejected."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas"],
                "calendar": ["360_day", "noleap"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="360_day"),
                    cftime.datetime(2001, 1, 1, calendar="noleap"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 30, calendar="360_day"),
                    cftime.datetime(2001, 12, 31, calendar="noleap"),
                ],
                "path": ["tas_360.nc", "tas_noleap.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert result.empty

    def test_cftime_different_calendars_different_subgroups(self) -> None:
        """Different calendars in separate subgroups are checked independently."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas", "pr", "pr"],
                "calendar": ["360_day", "360_day", "noleap", "noleap"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="360_day"),
                    cftime.datetime(2001, 1, 1, calendar="360_day"),
                    cftime.datetime(2000, 1, 1, calendar="noleap"),
                    cftime.datetime(2001, 1, 1, calendar="noleap"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 30, calendar="360_day"),
                    cftime.datetime(2001, 12, 30, calendar="360_day"),
                    cftime.datetime(2000, 12, 31, calendar="noleap"),
                    cftime.datetime(2001, 12, 31, calendar="noleap"),
                ],
                "path": ["tas_2000.nc", "tas_2001.nc", "pr_2000.nc", "pr_2001.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert_frame_equal(result, data)

    def test_cftime_no_calendar_column_falls_back(self) -> None:
        """Without a calendar column, cftime dates from the same calendar still work."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "tas"],
                "start_time": [
                    cftime.datetime(2000, 1, 16, 12, calendar="standard"),
                    cftime.datetime(2001, 1, 16, 12, calendar="standard"),
                ],
                "end_time": [
                    cftime.datetime(2000, 12, 16, 12, calendar="standard"),
                    cftime.datetime(2001, 12, 16, 12, calendar="standard"),
                ],
                "path": ["tas_2000.nc", "tas_2001.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert_frame_equal(result, data)


class TestOverlappingTimerange:
    constraint = RequireOverlappingTimerange(group_by=["variable_id"])

    @pytest.mark.parametrize(
        "data, expected",
        [
            (
                pd.DataFrame(
                    {
                        "variable_id": [],
                        "start_time": [],
                        "end_time": [],
                        "path": [],
                    }
                ),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "pr"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2001, 12, 16, 12),
                            datetime(2002, 12, 16, 12),
                            datetime(2014, 12, 16, 12),
                        ],
                        "path": [
                            "tas_2000-2001.nc",
                            "tas_2001-2002.nc",
                            "pr_2001-2014.nc",
                        ],
                    }
                ),
                True,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "pr"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2002, 1, 16, 12),
                        ],
                        "end_time": [
                            datetime(2001, 12, 16, 12),
                            datetime(2002, 12, 16, 12),
                        ],
                        "path": [
                            "tas_2000-2001.nc",
                            "pr_2002-2002.nc",
                        ],
                    }
                ),
                False,
            ),
            (
                pd.DataFrame(
                    {
                        "variable_id": ["tas", "tas", "areacella"],
                        "start_time": [
                            datetime(2000, 1, 16, 12),
                            datetime(2001, 1, 16, 12),
                            None,
                        ],
                        "end_time": [
                            datetime(2000, 12, 16, 12),
                            datetime(2001, 12, 16, 12),
                            None,
                        ],
                        "path": [
                            "tas_2000-2000.nc",
                            "tas_2001-2001.nc",
                            "areacella.nc",
                        ],
                    }
                ),
                True,
            ),
        ],
    )
    def test_apply(self, data, expected):
        empty = data.loc[[]]
        expected_data = data if expected else empty
        assert_frame_equal(self.constraint.apply(data, empty), expected_data)

    def test_cftime_same_calendar_overlapping(self) -> None:
        """Overlapping cftime dates with the same calendar are accepted."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "pr"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="360_day"),
                    cftime.datetime(2000, 6, 1, calendar="360_day"),
                ],
                "end_time": [
                    cftime.datetime(2001, 12, 30, calendar="360_day"),
                    cftime.datetime(2002, 12, 30, calendar="360_day"),
                ],
                "path": ["tas_2000-2001.nc", "pr_2000-2002.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert_frame_equal(result, data)

    def test_cftime_same_calendar_no_overlap(self) -> None:
        """Non-overlapping cftime dates with the same calendar are rejected."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "pr"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="noleap"),
                    cftime.datetime(2003, 1, 1, calendar="noleap"),
                ],
                "end_time": [
                    cftime.datetime(2001, 12, 31, calendar="noleap"),
                    cftime.datetime(2004, 12, 31, calendar="noleap"),
                ],
                "path": ["tas_2000-2001.nc", "pr_2003-2004.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert result.empty

    def test_cftime_different_calendars_across_groups_overlapping(self) -> None:
        """Different calendars across variable groups with overlapping ranges are accepted."""
        data = pd.DataFrame(
            {
                "variable_id": ["tas", "pr"],
                "start_time": [
                    cftime.datetime(2000, 1, 1, calendar="360_day"),
                    cftime.datetime(2000, 1, 1, calendar="noleap"),
                ],
                "end_time": [
                    cftime.datetime(2002, 12, 30, calendar="360_day"),
                    cftime.datetime(2002, 12, 31, calendar="noleap"),
                ],
                "path": ["tas_2000-2002.nc", "pr_2000-2002.nc"],
            }
        )
        result = self.constraint.apply(data, data.loc[[]])
        assert_frame_equal(result, data)


class TestAddParent:
    constraint = AddParentDataset.from_defaults(SourceDatasetType.CMIP6)

    @pytest.mark.parametrize(
        "data, group_rows, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p2f1", "r1i1p1f1"],
                        "version": ["v20210101", "v20220101"],
                    },
                    index=[0, 1],
                ),
                [0],
                [0, 1],
            ),
            # Test that the latest version of the parent is selected
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p2f1", "r1i1p1f1", "r1i1p1f1"],
                        "version": ["v20210101", "v20210101", "v20220101"],
                    },
                    index=[0, 1, 2],
                ),
                [0],
                [0, 2],
            ),
            # Test that datasets with missing parent facets are excluded
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2", "esm-1pct-brch-1000PgC"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl", pd.NA],
                        "parent_source_id": ["A", "A", pd.NA],
                        "parent_variant_label": ["r1i1p1f1", "r1i1p1f1", pd.NA],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p2f1", "r1i1p1f1", "r1i1p1f1"],
                        "version": ["v20210101", "v20220101", "v20210101"],
                    },
                    index=[0, 1, 2],
                ),
                [0, 2],
                [0, 1],
            ),
            # Test that the dataset is removed from the group if no parent is found
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p2f1"],
                        "version": ["v20210101"],
                    },
                    index=[0],
                ),
                [0],
                [],
            ),
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2", "esm-1pct-brch-1000PgC"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl", "1pctCO2"],
                        "parent_source_id": ["A", "A", "B"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A", "A", "B"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p2f1", "r1i1p1f1", "r1i1p1f1"],
                        "version": ["v20210101", "v20220101", "v20210202"],
                    },
                    index=[0, 1, 2],
                ),
                [0],
                [0, 1],
            ),
        ],
    )
    def test_apply(self, data, group_rows, expected_rows):
        group = data.loc[group_rows]
        expected_data = data.loc[expected_rows]
        assert_frame_equal(self.constraint.apply(group, data), expected_data)

    @pytest.mark.parametrize(
        "data_catalog, group_index, expected_rows",
        [
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p1f1"],
                        "version": ["v20210101"],
                        "path": [
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_1pctCO2_2000-2010.nc",
                            "tas_1pctCO2_2010-2020.nc",
                        ],
                    },
                    index=[0, 1, 1],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "1pctCO2", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "piControl", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p1f1"],
                        "version": ["v20210101"],
                        "path": [
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_1pctCO2_2000-2010.nc",
                            "tas_1pctCO2_2010-2020.nc",
                        ],
                    },
                    index=[0, 1, 2],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "esm-1pct-brch-1000PgC", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "1pctCO2", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p1f1"],
                        "version": ["v20210101"],
                        "path": [
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_1pctCO2_2010-2020.nc",
                        ],
                    },
                    index=[0, 0, 1],
                ),
                [0],
                [0, 1, 2],
            ),
            (
                pd.DataFrame(
                    {
                        "experiment_id": ["esm-1pct-brch-1000PgC", "esm-1pct-brch-1000PgC", "1pctCO2"],
                        "grid_label": ["gn"],
                        "parent_experiment_id": ["1pctCO2", "1pctCO2", "piControl"],
                        "parent_source_id": ["A"],
                        "parent_variant_label": ["r1i1p1f1"],
                        "source_id": ["A"],
                        "table_id": ["Amon"],
                        "variable_id": ["tas"],
                        "variant_label": ["r1i1p1f1"],
                        "version": ["v20210101"],
                        "path": [
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_esm-1pct-brch-1000PgC_2000-2001.nc",
                            "tas_1pctCO2_2010-2020.nc",
                        ],
                    },
                    index=[0, 1, 2],
                ),
                [0, 1],
                [0, 1, 2],
            ),
        ],
    )
    def test_with_indices(self, data_catalog, group_index, expected_rows):
        """Test that duplicated and unique indices are handled correctly."""
        group = data_catalog.loc[group_index]
        result = self.constraint.apply(group=group, data_catalog=data_catalog)
        expected = data_catalog.iloc[expected_rows]
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        "facet, other_value",
        [
            ("branding_suffix", "tmaxavg-h2m-hxy-u"),
            ("frequency", "day"),
            ("region", "nh"),
        ],
    )
    def test_cmip7_newer_sibling_of_parent(self, facet, other_value):
        """A newer dataset that differs from the child in one facet must not replace the parent."""
        data_catalog = pd.DataFrame(
            {
                "experiment_id": ["abrupt-4xCO2", "piControl", "piControl"],
                "parent_experiment_id": ["piControl", "piControl-spinup", "piControl-spinup"],
                "source_id": "CanESM6-0-MR",
                "parent_source_id": "CanESM6-0-MR",
                "variant_label": "r1i1p1f1",
                "parent_variant_label": "r1i1p1f1",
                "variable_id": "tas",
                "branding_suffix": "tavg-h2m-hxy-u",
                "frequency": "mon",
                "region": "glb",
                "grid_label": "g150",
                "version": ["v20260629", "v20260629", "v20260827"],
            }
        )
        data_catalog.loc[2, facet] = other_value

        constraint = AddParentDataset.from_defaults(SourceDatasetType.CMIP7)
        result = constraint.apply(data_catalog.loc[[0]], data_catalog)

        assert_frame_equal(result, data_catalog.loc[[0, 1]])


@pytest.fixture
def data_catalog():
    return pd.DataFrame(
        {
            "variable": ["tas", "pr", "rsut", "tas", "tas"],
            "source_id": ["CESM2", "CESM2", "CESM2", "ACCESS", "CAS"],
            "path": ["tas_CESM2.nc", "pr_CESM2.nc", "rsut_CESM2.nc", "tas_ACCESS.nc", "tas_CAS.nc"],
        }
    )


def test_apply_constraint_operation(data_catalog):
    #  operation that appends the "rsut" variable to the group
    class ExampleOperation(GroupConstraint):
        def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
            return pd.concat([group, data_catalog[data_catalog["variable"] == "rsut"]])

    result = apply_constraint(
        data_catalog[data_catalog["variable"] == "tas"],
        ExampleOperation(),
        data_catalog,
    )

    assert_frame_equal(
        result,
        pd.DataFrame(
            {
                "variable": ["tas", "tas", "tas", "rsut"],
                "source_id": ["CESM2", "ACCESS", "CAS", "CESM2"],
                "path": ["tas_CESM2.nc", "tas_ACCESS.nc", "tas_CAS.nc", "rsut_CESM2.nc"],
            },
            index=[0, 3, 4, 2],
        ),
    )


class _Apply:
    def __init__(self, function):
        self.apply = function


def _edit_in_place(group, catalog):
    group["variable"] = "new"
    return group


def _edit_catalog_in_place(group, catalog):
    catalog.loc[:, "variable"] = "new"
    return catalog.iloc[:1]


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (_edit_in_place, r"changed \['variable'\] for tas_CESM2.nc"),
        (_edit_catalog_in_place, r"changed \['variable'\] for tas_CESM2.nc"),
        (lambda group, catalog: group.assign(source_id="other"), r"changed \['source_id'\]"),
        (lambda group, catalog: group.drop(columns="source_id"), r"changed \['source_id'\]"),
        (lambda group, catalog: group.assign(extra=1), r"added columns .*\['extra'\]"),
        (lambda group, catalog: group.assign(path="made_up.nc"), "not in the data catalog: made_up.nc"),
        (lambda group, catalog: group.iloc[::-1].reset_index(drop=True), "changed the row label of"),
        (lambda group, catalog: catalog.iloc[2:].reset_index(drop=True), "changed the row label of"),
        (lambda group, catalog: None, "must return a DataFrame, not NoneType"),
    ],
    ids=[
        "edit group",
        "edit catalog",
        "change",
        "drop column",
        "add column",
        "made up",
        "relabel group",
        "relabel catalog",
        "no frame",
    ],
)
def test_constraint_that_breaks_a_rule_is_rejected(data_catalog, function, message):
    original = data_catalog.copy()
    group = data_catalog.iloc[:2]
    with pytest.raises(ConstraintRuleError, match=f"_Apply .*{message}"):
        apply_constraint(group, _Apply(function), data_catalog)
    assert_frame_equal(data_catalog, original)
    assert_frame_equal(group, original.iloc[:2])


def test_constraint_cannot_drop_every_column(data_catalog):
    drop_all = _Apply(lambda group, catalog: group[[]])
    with pytest.raises(ConstraintRuleError, match="_Apply removed every column"):
        apply_constraint(data_catalog, drop_all, data_catalog)


@pytest.mark.parametrize("identity", [["instance_id", "path"], ["path"]], ids=["dataset and path", "path"])
def test_supplementary_dataset_that_is_already_selected_is_not_repeated(identity):
    catalog = pd.DataFrame(
        {
            "instance_id": ["tas.v1", "areacella.v1"],
            "path": ["tas.nc", "areacella.nc"],
            "source_id": "CESM2",
            "variable_id": ["tas", "areacella"],
        }
    )[[*identity, "source_id", "variable_id"]]
    constraint = AddSupplementaryDataset({"variable_id": "areacella"}, ("source_id",), ())
    assert_frame_equal(apply_constraint(catalog, constraint, catalog), catalog)
    assert_frame_equal(apply_constraint(catalog.iloc[:1], constraint, catalog), catalog)


@pytest.mark.parametrize("has_instance_id", [True, False], ids=["dataset and path", "path"])
def test_constraint_cannot_repeat_a_file(data_catalog, has_instance_id):
    if has_instance_id:
        data_catalog = data_catalog.assign(instance_id=data_catalog["path"] + ".v1")
    repeat = _Apply(lambda group, catalog: pd.concat([group, catalog]))
    with pytest.raises(ConstraintRuleError, match=r"same file more than once: tas_CESM2.nc"):
        apply_constraint(data_catalog.iloc[:1], repeat, data_catalog)


@pytest.mark.parametrize(
    "function",
    [
        lambda group, catalog: group,
        lambda group, catalog: group.iloc[::-1],
        lambda group, catalog: catalog.iloc[2:],
        lambda group, catalog: pd.concat([group.dropna(axis="columns", how="all"), catalog.iloc[2:]]),
    ],
    ids=["keep", "reorder", "replace from catalog", "drop empty columns and add"],
)
def test_constraint_may_select_and_add_catalog_rows(data_catalog, function):
    data_catalog = data_catalog.assign(calendar=[None, None, "noleap", "noleap", "noleap"], empty=np.nan)
    assert apply_constraint(data_catalog.iloc[:2], _Apply(function), data_catalog) is not None


def test_constraint_may_return_catalog_metadata_older_than_the_group():
    catalog = pd.DataFrame({"path": ["a.nc", "b.nc"], "calendar": [None, None]})
    group = catalog.iloc[:1].assign(calendar="noleap")
    result = apply_constraint(group, _Apply(lambda group, catalog: catalog), catalog)
    assert_frame_equal(result, catalog)


def test_apply_constraint_empty():
    assert (
        apply_constraint(
            pd.DataFrame({"variable_id": [], "path": []}),
            RequireFacets(dimension="variable_id", required_facets=["tas", "pr"]),
            pd.DataFrame({"variable_id": [], "path": []}),
        )
        is None
    )


def test_apply_constraint_validate(data_catalog):
    result = apply_constraint(
        data_catalog,
        RequireFacets(dimension="variable", required_facets=["tas", "pr"]),
        pd.DataFrame(),
    )
    assert_frame_equal(result, data_catalog)


def test_apply_constraint_validate_invalid(data_catalog):
    assert (
        apply_constraint(
            data_catalog,
            RequireFacets(dimension="variable", required_facets=["missing", "pr"]),
            pd.DataFrame(),
        )
        is None
    )


class TestSelectFirstMember:
    def test_reduces_to_one_member_per_model(self):
        # Two models, several members each, both siconc and tas present per member.
        rows = []
        for source_id, members in (
            ("ACCESS-CM2", ["r1i1p1f1", "r2i1p1f1", "r10i1p1f1"]),
            ("CanESM5", ["r5i1p2f1", "r1i1p2f1"]),
        ):
            for member in members:
                for var in ("siconc", "tas"):
                    rows.append(
                        {
                            "source_id": source_id,
                            "member_id": member,
                            "grid_label": "gn",
                            "variable_id": var,
                            "path": f"{source_id}_{member}_{var}.nc",
                        }
                    )
        data = pd.DataFrame(rows)

        result = SelectFirstMember(member_facet="member_id", group_by=("source_id",)).apply(data, data)

        # One member kept per model: the lowest CMIP index (r1i1p1f1; r1i1p2f1 for CanESM5),
        # not the lexicographic first (r10.../r5...). Both variables of that member survive.
        kept = {sid: sorted(sub["member_id"].unique()) for sid, sub in result.groupby("source_id")}
        assert kept == {"ACCESS-CM2": ["r1i1p1f1"], "CanESM5": ["r1i1p2f1"]}
        assert sorted(result[result["source_id"] == "ACCESS-CM2"]["variable_id"]) == ["siconc", "tas"]
        assert len(result) == 4  # 2 models * 1 member * 2 variables

    def test_variant_label_facet_for_cmip7(self):
        data = pd.DataFrame(
            {
                "source_id": ["MODEL", "MODEL"],
                "variant_label": ["r2i1p1f1", "r1i1p1f1"],
                "path": ["a.nc", "b.nc"],
            }
        )
        result = SelectFirstMember(member_facet="variant_label", group_by=("source_id",)).apply(data, data)
        assert list(result["variant_label"]) == ["r1i1p1f1"]

    def test_single_member_unchanged(self):
        data = pd.DataFrame({"source_id": ["A"], "member_id": ["r1i1p1f1"], "path": ["a.nc"]})
        assert_frame_equal(
            SelectFirstMember().apply(data, data),
            data,
        )

    def test_missing_member_facet_returns_group_unchanged(self):
        data = pd.DataFrame({"source_id": ["A", "A"], "path": ["a.nc", "b.nc"]})
        assert_frame_equal(SelectFirstMember().apply(data, data), data)

    def test_empty_group(self):
        data = pd.DataFrame(columns=["source_id", "member_id", "path"])
        assert SelectFirstMember().apply(data, data).empty

    def test_non_cmip_members_sort_deterministically(self):
        # Members that do not match r<r>i<i>p<p>f<f> fall back to raw-string ordering,
        # so the alphabetically-first non-CMIP label is kept deterministically.
        data = pd.DataFrame(
            {
                "source_id": ["MODEL", "MODEL"],
                "member_id": ["obs-b", "obs-a"],
                "path": ["a.nc", "b.nc"],
            }
        )
        result = SelectFirstMember().apply(data, data)
        assert list(result["member_id"]) == ["obs-a"]

    def test_all_missing_members_keeps_subgroup(self):
        # An all-NaN member column yields no members to select on; the subgroup is kept intact.
        data = pd.DataFrame(
            {
                "source_id": ["A", "A"],
                "member_id": [None, None],
                "path": ["a.nc", "b.nc"],
            }
        )
        assert_frame_equal(SelectFirstMember().apply(data, data), data)

    def test_is_group_constraint(self):
        assert isinstance(SelectFirstMember(), GroupConstraint)


def _branded_rows(*rows: tuple[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_id": source_id,
                "branded_variable": branded_variable,
                "path": f"{source_id}_{branded_variable}.nc",
            }
            for source_id, branded_variable in rows
        ]
    )


class TestSelectPreferredFacet:
    constraint = SelectPreferredFacet(
        dimension="branded_variable",
        preference=("mrsol_tavg-d10cm-hxy-lnd", "mrsol_tavg-sl-hxy-lnd"),
    )

    def test_keeps_the_most_preferred_value(self):
        data = _branded_rows(
            ("MODEL", "mrsol_tavg-sl-hxy-lnd"),
            ("MODEL", "mrsol_tavg-d10cm-hxy-lnd"),
            ("MODEL", "mrsol_tavg-d10cm-hxy-lnd"),
            ("MODEL", "areacella_ti-u-hxy-u"),
        )

        result = self.constraint.apply(data, data)

        assert list(result["branded_variable"]) == [
            "mrsol_tavg-d10cm-hxy-lnd",
            "mrsol_tavg-d10cm-hxy-lnd",
            "areacella_ti-u-hxy-u",
        ]

    def test_falls_back_to_a_less_preferred_value(self):
        data = _branded_rows(("MODEL", "mrsol_tavg-sl-hxy-lnd"), ("MODEL", "areacella_ti-u-hxy-u"))
        assert_frame_equal(self.constraint.apply(data, data), data)

    def test_without_any_preferred_value(self):
        data = _branded_rows(("MODEL", "areacella_ti-u-hxy-u"))
        assert_frame_equal(self.constraint.apply(data, data), data)

    def test_chooses_per_subgroup(self):
        constraint = SelectPreferredFacet(
            dimension="branded_variable", preference=self.constraint.preference, group_by="source_id"
        )
        data = _branded_rows(
            ("A", "mrsol_tavg-sl-hxy-lnd"),
            ("A", "mrsol_tavg-d10cm-hxy-lnd"),
            ("B", "mrsol_tavg-sl-hxy-lnd"),
        )

        result = constraint.apply(data, data)

        assert list(zip(result["source_id"], result["branded_variable"])) == [
            ("A", "mrsol_tavg-d10cm-hxy-lnd"),
            ("B", "mrsol_tavg-sl-hxy-lnd"),
        ]

    def test_missing_dimension_returns_group_unchanged(self):
        data = pd.DataFrame({"source_id": ["A"], "path": ["a.nc"]})
        assert_frame_equal(self.constraint.apply(data, data), data)

    def test_empty_group(self):
        data = pd.DataFrame(columns=["source_id", "branded_variable", "path"])
        assert self.constraint.apply(data, data).empty

    def test_is_group_constraint(self):
        assert isinstance(self.constraint, GroupConstraint)


def _grid_rows(*rows: tuple[str, str, str, str | None]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_id": source_id,
                "variant_label": "r1i1p1f1",
                "variable_id": variable_id,
                "grid_label": grid_label,
                "nominal_resolution": resolution,
                "path": f"{source_id}_{variable_id}_{grid_label}.nc",
            }
            for source_id, variable_id, grid_label, resolution in rows
        ]
    )


class TestSelectSingleGrid:
    constraint = SelectSingleGrid(group_by=("source_id", "variant_label", "variable_id"))

    def test_keeps_each_realm_on_its_own_grid(self):
        data = _grid_rows(("UKESM1-3-LL", "pr", "g110", "250 km"), ("UKESM1-3-LL", "tos", "g126", "100 km"))
        assert_frame_equal(self.constraint.apply(data, data), data)

    def test_keeps_the_finest_grid(self):
        data = _grid_rows(("CanESM6-0-MR", "ts", "g150", "100 km"), ("CanESM6-0-MR", "ts", "g147", "50 km"))
        result = self.constraint.apply(data, data)
        assert list(result["grid_label"]) == ["g147"]

    def test_prefers_the_native_grid(self):
        data = _grid_rows(("CNRM-CM6-1", "tos", "gr1", "100 km"), ("CNRM-CM6-1", "tos", "gn", "250 km"))
        result = self.constraint.apply(data, data)
        assert list(result["grid_label"]) == ["gn"]

    def test_unknown_resolution_falls_back_to_grid_label(self):
        data = _grid_rows(("MODEL", "ts", "g2", None), ("MODEL", "ts", "g1", None))
        result = self.constraint.apply(data, data)
        assert list(result["grid_label"]) == ["g1"]

    def test_keeps_every_file_of_the_selected_grid(self):
        data = _grid_rows(
            ("MODEL", "ts", "g1", "50 km"), ("MODEL", "ts", "g1", "50 km"), ("MODEL", "ts", "g2", None)
        )
        assert list(self.constraint.apply(data, data)["grid_label"]) == ["g1", "g1"]

    def test_without_nominal_resolution(self):
        data = _grid_rows(("MODEL", "ts", "g2", None), ("MODEL", "ts", "g1", None)).drop(
            columns="nominal_resolution"
        )
        assert list(self.constraint.apply(data, data)["grid_label"]) == ["g1"]

    def test_empty_group(self):
        data = pd.DataFrame(columns=["source_id", "variant_label", "variable_id", "grid_label", "path"])
        assert self.constraint.apply(data, data).empty

    def test_default_preference(self):
        assert self.constraint.preference == PreferNativeGrid()

    def test_custom_preference(self):
        class PreferCoarsest:
            def choose(self, grids, data_catalog):
                assert list(grids["grid_label"]) == ["g150", "g147"]
                return "g150"

        constraint = SelectSingleGrid(group_by=("source_id", "variable_id"), preference=PreferCoarsest())
        data = _grid_rows(("CanESM6-0-MR", "ts", "g150", "100 km"), ("CanESM6-0-MR", "ts", "g147", "50 km"))
        assert list(constraint.apply(data, data)["grid_label"]) == ["g150"]


@pytest.mark.parametrize("constraint_type", [RequireTimerange, RequireContiguousTimerange])
def test_gap_reasons_are_chronological_and_preserve_unrelated_rows(constraint_type):
    rows = pd.DataFrame(
        {
            "member": ["1", "1", "1", "2", "1"],
            "variable": ["tas"] * 5,
            "start_time": pd.to_datetime(["2003-01-01", "2000-01-01", "2001-01-01", "2000-01-01", None]),
            "end_time": pd.to_datetime(["2003-02-01", "2000-02-01", "2001-02-01", "2003-02-01", None]),
        },
        index=[7, 7, 7, 7, 7],
    )
    constraint = constraint_type(group_by=("variable", "member"))
    result = constraint.apply_with_reasons(rows, rows)
    assert_frame_equal(result.remaining, rows.iloc[3:])
    assert_frame_equal(constraint.apply(rows, rows), result.remaining)
    first, second = result.reasons
    assert first.code == second.code == "time_gap"
    assert first.selector == second.selector == (("variable", "tas"), ("member", "1"))
    assert first.details == {
        "previous_end": "2000-02-01 00:00:00",
        "next_start": "2001-01-01 00:00:00",
        "max_gap_days": 45,
    }
    assert second.details["previous_end"] == "2001-02-01 00:00:00"
    assert second.details["next_start"] == "2003-01-01 00:00:00"


@pytest.mark.parametrize("days", [45, 46])
def test_continuity_tolerance_uses_native_calendar(days):
    end = cftime.Datetime360Day(2000, 2, 30)
    start = end + pd.Timedelta(days=days)
    rows = pd.DataFrame({"variable": ["pr", "pr"], "start_time": [end, start], "end_time": [end, start]})
    result = RequireContiguousTimerange(("variable",)).apply_with_reasons(rows, rows)
    if days == 45:
        assert not result.reasons
        assert_frame_equal(result.remaining, rows)
    else:
        assert result.remaining.empty
        assert result.reasons[0].details["previous_end"] == "2000-02-30 00:00:00"


def test_mixed_calendars_rejected_before_comparing_incompatible_dates():
    dates = [cftime.DatetimeNoLeap(2000, 1, 1), cftime.Datetime360Day(2001, 1, 1)]
    rows = pd.DataFrame(
        {"variable": "tas", "start_time": dates, "end_time": dates, "calendar": ["noleap", "360_day"]}
    )
    constraint = RequireTimerange(("variable",), start=PartialDateTime(year=2000))
    result = constraint.apply_with_reasons(rows, rows)
    assert result.remaining.empty
    (reason,) = result.reasons
    assert reason.code == "mixed_calendars"
    assert reason.details["calendars"] == ("360_day", "noleap")


def test_touching_time_ranges_have_no_positive_overlap():
    rows = pd.DataFrame(
        {
            "variable": ["pr", "tas"],
            "start_time": pd.to_datetime(["2000-01-01", "2001-01-01"]),
            "end_time": pd.to_datetime(["2001-01-01", "2002-01-01"]),
        }
    )
    result = RequireOverlappingTimerange(("variable",)).apply_with_reasons(rows, rows)
    assert result.remaining.empty
    (reason,) = result.reasons
    assert reason.code == "no_overlap"
    assert reason.selector == ()
    assert reason.details == {"latest_start": "2001-01-01 00:00:00", "earliest_end": "2001-01-01 00:00:00"}


def test_gap_with_different_date_types_uses_the_original_boundaries():
    rows = pd.DataFrame(
        {
            "variable": ["tas", "tas"],
            "start_time": pd.to_datetime(["2000-01-01", "2002-01-01"]),
            "end_time": [cftime.DatetimeNoLeap(2000, 12, 31), cftime.DatetimeNoLeap(2002, 12, 31)],
        }
    )
    result = RequireContiguousTimerange(("variable",)).apply_with_reasons(rows, rows)
    (reason,) = result.reasons
    assert reason.code == "time_gap"
    assert reason.details["previous_end"] == "2000-12-31 00:00:00"
    assert reason.details["next_start"] == "2002-01-01 00:00:00"


def _spanning_series(end_calendars, last_start):
    def dates(values, calendars):
        if calendars is None:
            return [pd.Timestamp(*value) for value in values]
        return [cftime.datetime(*value, calendar=name) for value, name in zip(values, calendars)]

    return pd.DataFrame(
        {
            "source_id": "A",
            "start_time": dates([(2000, 1, 1), (2005, 1, 1), last_start], end_calendars and ["noleap"] * 3),
            "end_time": dates([(2020, 12, 31), (2006, 12, 31), (2030, 12, 30)], end_calendars),
        }
    )


@pytest.mark.parametrize(
    "end_calendars",
    [None, ["noleap"] * 3, ["noleap", "standard", "standard"]],
    ids=["datetime", "cftime", "undeclared mixed end calendars"],
)
def test_file_inside_a_longer_file_is_not_a_gap(end_calendars):
    constraint = RequireContiguousTimerange(group_by=("source_id",))

    contiguous = _spanning_series(end_calendars, (2021, 1, 1))
    result = constraint.apply_with_reasons(contiguous, contiguous)
    assert len(result.remaining) == 3
    assert result.reasons == ()

    broken = _spanning_series(end_calendars, (2022, 1, 1))
    result = constraint.apply_with_reasons(broken, broken)
    assert result.remaining.empty
    (reason,) = result.reasons
    assert reason.code == "time_gap"
    assert reason.details["previous_end"].startswith("2020-12-31")
    assert reason.details["next_start"].startswith("2022-01-01")


def test_overlap_without_grouping_values_does_not_report_dates():
    rows = _spanning_series(None, (2021, 1, 1)).assign(source_id=None)

    result = RequireOverlappingTimerange(group_by=("source_id",)).apply_with_reasons(rows, rows)

    assert result.remaining.empty
    (reason,) = result.reasons
    assert reason.code == "missing_group_keys"
    assert reason.details == {"group_by": ("source_id",)}


def test_every_public_constraint_explains_its_rejections():
    public = [getattr(constraints, name) for name in constraints.__all__]
    built_in = [
        item
        for item in public
        if hasattr(item, "apply") and item not in (GroupConstraint, ExplainingConstraint)
    ]
    assert built_in
    for constraint_type in built_in:
        assert issubclass(constraint_type, ExplainingConstraint)
        assert constraint_type.apply is ExplainingConstraint.apply


def test_ignored_facets_are_reported_once_per_combination():
    rows = pd.DataFrame({"source_id": ["A", "A", "B", "C"], "variable_id": ["tas", "tas", "tas", "pr"]})
    constraint = IgnoreFacets({"source_id": ("A", "B", "C"), "variable_id": "tas"})

    result = constraint.apply_with_reasons(rows, rows)

    assert_frame_equal(result.remaining, rows.iloc[[3]])
    assert result.reasons == (
        ConstraintFailure("ignored_facets", (("source_id", "A"), ("variable_id", "tas"))),
        ConstraintFailure("ignored_facets", (("source_id", "B"), ("variable_id", "tas"))),
    )


@pytest.mark.parametrize(
    "constraint, dimension, values, kept, dropped",
    [
        (
            SelectFirstMember(),
            "member_id",
            ["r10i1p1f1", "r1i1p1f1", "r2i1p1f1", "r2i1p1f1"],
            "r1i1p1f1",
            ("r2i1p1f1", "r10i1p1f1"),
        ),
        (
            SelectPreferredFacet("variable_id", ("tos", "thetao", "ts"), group_by="source_id"),
            "variable_id",
            ["ts", "tos", "thetao", "thetao"],
            "tos",
            ("thetao", "ts"),
        ),
        (SelectSingleGrid("source_id"), "grid_label", ["gr1", "gn", "gr", "gr"], "gn", ("gr", "gr1")),
    ],
    ids=["member", "preferred facet", "grid"],
)
def test_choices_between_values_are_reported(constraint, dimension, values, kept, dropped):
    # Rows can share a label after a constraint adds files.
    rows = pd.DataFrame({"source_id": ["A"] * 4 + ["B"], dimension: [*values, values[0]]}, index=[7] * 5)

    result = constraint.apply_with_reasons(rows, rows)

    assert_frame_equal(result.remaining, rows.iloc[[1, 4]])
    assert result.reasons == (
        ConstraintFailure(
            "not_preferred",
            (("source_id", "A"),),
            {"dimension": dimension, "selected": kept, "dropped": dropped},
        ),
    )


def test_first_member_reports_rows_without_a_model():
    rows = pd.DataFrame({"source_id": ["A", None], "member_id": ["r1i1p1f1", "r1i1p1f1"]})

    result = SelectFirstMember().apply_with_reasons(rows, rows)

    assert_frame_equal(result.remaining, rows.iloc[[0]])
    assert result.reasons == (ConstraintFailure("missing_group_keys", details={"group_by": ("source_id",)}),)


def test_missing_parents_are_reported():
    catalog = pd.DataFrame(
        {
            "source_id": ["A", "B", "C", "A"],
            "experiment_id": ["abrupt-4xCO2"] * 3 + ["piControl"],
            "parent_source_id": ["A", "B", None, None],
            "parent_experiment_id": ["piControl", "piControl", None, None],
            "version": "v1",
        }
    )
    constraint = AddParentDataset({"source_id": "parent_source_id", "experiment_id": "parent_experiment_id"})

    result = constraint.apply_with_reasons(catalog.iloc[:3], catalog)

    assert_frame_equal(result.remaining, catalog.iloc[[0, 3]])
    assert result.reasons == (
        ConstraintFailure(
            "missing_parent_facets",
            (("source_id", "C"), ("experiment_id", "abrupt-4xCO2")),
            {"missing": ("parent_experiment_id", "parent_source_id")},
        ),
        ConstraintFailure(
            "missing_parent",
            (("source_id", "B"), ("experiment_id", "abrupt-4xCO2")),
            {"parent": {"source_id": "B", "experiment_id": "piControl"}},
        ),
    )


@pytest.mark.parametrize(
    "constraint, dimension, values",
    [
        (SelectFirstMember(), "member_id", ["r1i1p1f1", "r2i1p1f1", None]),
        (SelectSingleGrid("source_id"), "grid_label", ["gn", "gr", None]),
    ],
    ids=["member", "grid"],
)
@pytest.mark.parametrize("dtype", ["object", "string"])
def test_rows_without_a_value_are_dropped_once_one_is_chosen(constraint, dimension, values, dtype):
    rows = pd.DataFrame({"source_id": "A", dimension: pd.array(values, dtype=dtype)})

    result = constraint.apply_with_reasons(rows, rows)

    assert result.remaining.index.tolist() == [0]


def test_catalog_row_without_a_facet_is_not_a_parent():
    catalog = pd.DataFrame(
        {
            "source_id": ["A", "A"],
            "experiment_id": ["abrupt-4xCO2", None],
            "parent_source_id": ["A", None],
            "parent_experiment_id": ["piControl", None],
            "version": "v1",
        },
        dtype="string",
    )
    constraint = AddParentDataset({"source_id": "parent_source_id", "experiment_id": "parent_experiment_id"})

    result = constraint.apply_with_reasons(catalog.iloc[:1], catalog)

    assert result.remaining.empty
    assert [reason.code for reason in result.reasons] == ["missing_parent"]


def test_parents_are_found_when_unrelated_rows_share_a_label():
    catalog = pd.DataFrame(
        [
            ("A", "abrupt-4xCO2", "A", "piControl", "a_abrupt.nc"),
            ("B", "abrupt-4xCO2", "B", "piControl", "b_abrupt.nc"),
            ("C", "historical", None, None, "c_historical.nc"),
            ("A", "piControl", None, None, "a_control.nc"),
            ("D", "historical", None, None, "d_historical.nc"),
        ],
        columns=["source_id", "experiment_id", "parent_source_id", "parent_experiment_id", "path"],
        index=[0, 0, 0, 1, 1],
    ).assign(version="v1")
    constraint = AddParentDataset({"source_id": "parent_source_id", "experiment_id": "parent_experiment_id"})

    result = constraint.apply_with_reasons(catalog.iloc[:2], catalog)

    assert result.remaining["path"].tolist() == ["a_abrupt.nc", "a_control.nc"]
    assert [reason.code for reason in result.reasons] == ["missing_parent"]

import itertools

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from climate_ref_core.constraints import AddParentDataset, AddSupplementaryDataset
from climate_ref_core.datasets import SourceDatasetType


class TestAddSupplementaryDataset:
    constraint = AddSupplementaryDataset.from_defaults("areacella", SourceDatasetType.CMIP6)
    columns = "variable_id source_id grid_label table_id experiment_id member_id version"

    @pytest.mark.parametrize(
        "source_type, optional",
        [
            (SourceDatasetType.CMIP6, ("table_id", "experiment_id", "member_id", "version")),
            (SourceDatasetType.CMIP7, ("experiment_id", "variant_label")),
        ],
    )
    def test_from_defaults(self, source_type, optional):
        assert AddSupplementaryDataset.from_defaults("areacella", source_type) == AddSupplementaryDataset(
            {"variable_id": "areacella"},
            matching_facets=("source_id", "grid_label"),
            optional_matching_facets=optional,
        )

    @pytest.mark.parametrize(
        "rows, group, kept",
        [
            pytest.param(["tas A gn Amon historical r1i1p1f1 v1"], [0], [0], id="none available"),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v1",
                    "areacella A gn fx historical r2i1p1f1 v2",
                    "tas B gn Amon historical r2i1p1f1 v2",
                ],
                [0, 3],
                [0, 3, 1],
                id="closest member, and nothing for the other model",
            ),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella A gn fx piControl r2i1p1f1 v1",
                    "areacella A gr fx historical r1i1p1f1 v1",
                ],
                [0],
                [0, 1],
                id="grid has to match",
            ),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella B gn fx historical r1i1p1f1 v1",
                    "areacella A gn fx historical r2i1p1f1 v1",
                ],
                [0],
                [0, 2],
                id="model has to match",
            ),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v9",
                    "areacella A gn fx historical r1i1p1f1 v10",
                ],
                [0],
                [0, 2],
                id="latest version",
            ),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v3",
                    "tas A gn Amon ssp585 r2i1p1f1 v1",
                    "areacella A gn fx ssp585 r1i1p1f1 v1",
                ],
                [0, 2],
                [0, 2, 1, 3],
                id="best match for each dataset",
            ),
            pytest.param(
                [
                    "tas A gn Amon historical r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v1",
                ],
                [0],
                [0, 1, 2],
                id="every file of the dataset",
            ),
            pytest.param(
                ["tas A gn Amon historical r1i1p1f1 v1", "areacella A gn fx historical r1i1p1f1 v1"],
                [0, 1],
                [0, 1],
                id="already selected",
            ),
            pytest.param(
                ["tas A gn Amon historical r1i1p1f1 v1", "areacella A gn fx historical - v1"],
                [0],
                [0, 1],
                id="optional facet has no value",
            ),
            pytest.param(
                [
                    "tas A gn Amon ssp585 r1i1p1f1 v1",
                    "areacella A gn fx - r1i1p1f1 v1",
                    "areacella A gn fx historical r1i1p1f1 v1",
                ],
                [0],
                [0, 2],
                id="tied with a dataset that has no experiment",
            ),
        ],
    )
    def test_apply(self, check, rows, group, kept):
        check(self.constraint, self.columns, rows, kept, group=group)

    def test_other_experiment_as_supplementary(self, check):
        check(
            AddSupplementaryDataset({"experiment_id": "ssp585"}, ("source_id",), ("member_id",)),
            "source_id experiment_id member_id version",
            [
                "A historical r1i1p1f1 v1",
                "A ssp585 r2i1p1f1 v1",
                "A ssp585 r2i1p1f1 v1",
                "A ssp585 r3i1p1f1 v1",
            ],
            [0, 1, 2],
            group=[0],
        )

    def test_catalog_without_versions(self, check):
        constraint = AddSupplementaryDataset({"variable_id": "areacella"}, ("source_id",), ())
        check(constraint, "source_id variable_id", ["A tas", "A areacella"], [0, 1], group=[0])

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


class TestAddParentDataset:
    constraint = AddParentDataset(
        {
            "source_id": "parent_source_id",
            "experiment_id": "parent_experiment_id",
            "variant_label": "parent_variant_label",
        }
    )
    columns = (
        "source_id experiment_id variant_label"
        " parent_source_id parent_experiment_id parent_variant_label version"
    )

    @staticmethod
    def child(source_id, member="r1"):
        return {"source_id": source_id, "experiment_id": "abrupt", "variant_label": member}

    @staticmethod
    def parent(source_id, member="r1"):
        return {"parent": {"source_id": source_id, "experiment_id": "control", "variant_label": member}}

    @pytest.mark.parametrize("source_type", [SourceDatasetType.CMIP6, SourceDatasetType.CMIP7])
    def test_from_defaults(self, source_type):
        facets = AddParentDataset.from_defaults(source_type).parent_facet_map
        parents = ("source_id", "experiment_id", "variant_label")
        assert {facet: facets[facet] for facet in parents} == {facet: f"parent_{facet}" for facet in parents}
        assert all(facets[facet] == facet for facet in facets if facet not in parents)

    @pytest.mark.parametrize(
        "rows, group, kept",
        [
            pytest.param([], [], [], id="nothing"),
            pytest.param(
                ["A abrupt r1 A control r2 v1", "A control r2 - - - v2"], [0], [0, 1], id="one parent"
            ),
            pytest.param(
                ["A control r2 - - - v2", "A abrupt r1 A control r2 v1"], [1], [0, 1], id="catalog order"
            ),
            pytest.param(
                ["A abrupt r1 A control r1 v1", "A control r1 A spinup r1 v1", "A spinup r1 - - - v1"],
                [0],
                [0, 1],
                id="not the parent of the parent",
            ),
            pytest.param(
                ["A abrupt r1 A control r1 v1", "A control r1 - - - v9", "A control r1 - - - v10"],
                [0],
                [0, 2],
                id="latest version of the parent",
            ),
            pytest.param(
                [
                    "A abrupt r1 A control r1 v1",
                    "A abrupt r1 A control r1 v1",
                    "A control r1 - - - v1",
                    "A control r1 - - - v1",
                ],
                [0, 1],
                [0, 1, 2, 3],
                id="every file of the child and parent",
            ),
            pytest.param(
                ["A abrupt r1 A control r1 v1", "A abrupt r2 A control r1 v1", "A control r1 - - - v1"],
                [0, 1],
                [0, 1, 2],
                id="shared parent",
            ),
            pytest.param(
                ["A abrupt r1 B control r1 v1", "B control r1 - - - v1", "A control r1 - - - v1"],
                [0],
                [0, 1],
                id="parent from another model",
            ),
            pytest.param(
                ["A abrupt r1 A control r1 v1", "A control r1 - - - v1", "B abrupt r1 B control r1 v1"],
                [0],
                [0, 1],
                id="datasets outside the group are not added",
            ),
        ],
    )
    def test_adds_parents(self, check, rows, group, kept):
        check(self.constraint, self.columns, rows, kept, group=group)

    def test_reports_children_without_a_parent(self, check):
        no_parent = ("parent_experiment_id", "parent_source_id", "parent_variant_label")
        check(
            self.constraint,
            self.columns,
            [
                "A abrupt r1 A control r1 v1",
                "A control r1 - - - v1",
                "B abrupt r1 B control r1 v1",
                "C abrupt r1 - - - v1",
                "D abrupt r1 D control - v1",
                "E abrupt - E control r1 v1",
            ],
            [0, 1],
            [
                ("missing_parent_facets", self.child("C"), {"missing": no_parent}),
                ("missing_parent_facets", self.child("D"), {"missing": ("parent_variant_label",)}),
                (
                    "missing_parent_facets",
                    {"source_id": "E", "experiment_id": "abrupt"},
                    {"missing": ("variant_label",)},
                ),
                ("missing_parent", self.child("B"), self.parent("B")),
            ],
            group=[0, 2, 3, 4, 5],
        )

    @pytest.mark.parametrize(
        "other",
        ["B control r1", "A spinup r1", "A control r2", "- control r1", "A - r1", "A control -"],
    )
    def test_every_facet_of_the_parent_has_to_match(self, check, other):
        check(
            self.constraint,
            self.columns,
            ["A abrupt r1 A control r1 v1", f"{other} - - - v1"],
            [],
            [("missing_parent", self.child("A"), self.parent("A"))],
            group=[0],
        )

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

    def test_unrelated_rows_that_share_a_label(self):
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
        constraint = AddParentDataset(
            {"source_id": "parent_source_id", "experiment_id": "parent_experiment_id"}
        )

        result = constraint.apply_with_reasons(catalog.iloc[:2], catalog)

        assert result.remaining["path"].tolist() == ["a_abrupt.nc", "a_control.nc"]
        assert [reason.code for reason in result.reasons] == ["missing_parent"]

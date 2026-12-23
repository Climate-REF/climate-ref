import pandas as pd
import pytest

from climate_ref_core.constraints import PreferNativeGrid, SelectSingleGrid

COLUMNS = "source_id variable_id grid_label nominal_resolution"


def not_preferred(selected, *dropped, source_id="A", variable_id="tas"):
    return (
        "not_preferred",
        {"source_id": source_id, "variable_id": variable_id},
        {"dimension": "grid_label", "selected": selected, "dropped": dropped},
    )


class TestSelectSingleGrid:
    constraint = SelectSingleGrid(group_by=("source_id", "variable_id"))

    @pytest.mark.parametrize(
        "rows, kept, reasons",
        [
            pytest.param([], [], [], id="nothing"),
            pytest.param(["A pr g110 250km", "A tos g126 100km"], [0, 1], [], id="one grid per variable"),
            pytest.param(
                ["A tas g150 100km", "A tas g147 50km", "A tas g147 50km"],
                [1, 2],
                [not_preferred("g147", "g150")],
                id="every file of the finest grid",
            ),
            pytest.param(
                ["A tas gn 250km", "A tas gr 100km", "B tas gr 100km"],
                [0, 2],
                [not_preferred("gn", "gr")],
                id="one choice per model",
            ),
            pytest.param(["A tas g1 50km", "A tas - 50km"], [0, 1], [], id="missing label with one grid"),
            pytest.param(
                ["A - g1 50km", "A - g2 100km"],
                [0],
                [not_preferred("g1", "g2", variable_id="missing")],
                id="missing variable is its own group",
            ),
        ],
    )
    def test_apply(self, check, rows, kept, reasons):
        check(self.constraint, COLUMNS, rows, kept, reasons)

    def test_missing_label_does_not_survive_a_choice(self, make_catalog):
        rows = make_catalog(COLUMNS, ["A tas gn 50km", "A tas gr 50km", "A tas - 50km"])
        assert self.constraint.apply(rows, rows)["path"].tolist() == ["0.nc"]

    def test_catalog_without_grids_keeps_everything(self, check):
        check(self.constraint, "source_id variable_id", ["A tas", "A tas"], [0, 1])

    @pytest.mark.parametrize(
        "choice, kept, dropped",
        [("g150", [0], ["g147"]), ("other", [], ["g147", "g150"])],
        ids=["coarsest", "a grid that is not available"],
    )
    def test_custom_preference(self, check, choice, kept, dropped):
        class Prefer:
            def choose(self, grids, data_catalog):
                assert list(grids["grid_label"]) == ["g150", "g147"]
                return choice

        constraint = SelectSingleGrid(group_by=("source_id", "variable_id"), preference=Prefer())
        rows = ["A tas g150 100km", "A tas g147 50km"]
        check(constraint, COLUMNS, rows, kept, [not_preferred(choice, *dropped)])


class TestPreferNativeGrid:
    def test_is_the_default(self):
        assert SelectSingleGrid("source_id").preference == PreferNativeGrid()

    @pytest.mark.parametrize(
        "grids, chosen",
        [
            pytest.param({"gr": "50 km", "gn": "250 km"}, "gn", id="native"),
            pytest.param({"g2": "100 km", "g1": "50 km"}, "g1", id="finest"),
            pytest.param({"g1": "100 km", "g2": "25.5 km"}, "g2", id="compared as numbers"),
            pytest.param({"g1": "50 km", "g2": " 25km "}, "g2", id="spacing"),
            pytest.param({"g2": "50 km", "g1": "50 km"}, "g1", id="tie"),
            pytest.param({"g1": None, "g2": "500 km"}, "g2", id="missing resolution is last"),
            pytest.param({"g1": "1x1 degree", "g2": "500 km"}, "g2", id="other units are last"),
            pytest.param({"g2": None, "g1": None}, "g1", id="no resolutions"),
        ],
    )
    def test_choose(self, grids, chosen):
        frame = pd.DataFrame({"grid_label": list(grids), "nominal_resolution": list(grids.values())})
        assert PreferNativeGrid().choose(frame, frame) == chosen

    def test_without_a_resolution_column(self):
        frame = pd.DataFrame({"grid_label": ["g2", "g1"]})
        assert PreferNativeGrid().choose(frame, frame) == "g1"

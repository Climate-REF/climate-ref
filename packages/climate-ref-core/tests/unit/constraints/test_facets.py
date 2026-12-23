import pandas as pd
import pytest

from climate_ref_core.constraints import IgnoreFacets, RequireFacets, SelectPreferredFacet


def missing(*values, operator="all", **selector):
    return ("missing_facets", selector, {"dimension": "variable_id", "operator": operator, "missing": values})


def ignored(**selector):
    return ("ignored_facets", selector, {})


def not_preferred(selected, *dropped, **selector):
    return (
        "not_preferred",
        selector,
        {"dimension": "variable_id", "selected": selected, "dropped": dropped},
    )


class TestRequireFacets:
    @pytest.mark.parametrize(
        "operator, rows, kept, reasons",
        [
            pytest.param("all", [], [], [missing("tas", "pr")], id="all of nothing"),
            pytest.param("all", ["tas", "pr"], [0, 1], [], id="all present"),
            pytest.param("all", ["tas", "pr", "tos"], [0, 1, 2], [], id="all present with another"),
            pytest.param("all", ["tas", "-"], [], [missing("pr")], id="one of all missing"),
            pytest.param("any", [], [], [missing("tas", "pr", operator="any")], id="any of nothing"),
            pytest.param("any", ["tas", "tos"], [0, 1], [], id="any present"),
            pytest.param("any", ["tos"], [], [missing("tas", "pr", operator="any")], id="none of any"),
        ],
    )
    def test_whole_group(self, check, operator, rows, kept, reasons):
        constraint = RequireFacets("variable_id", ("tas", "pr"), operator=operator)
        check(constraint, "variable_id", rows, kept, reasons)

    @pytest.mark.parametrize(
        "group_by, rows, kept, reasons",
        [
            pytest.param("source_id", [], [], [], id="nothing"),
            pytest.param("source_id", ["A r1 tas", "A r2 pr"], [0, 1], [], id="complete across members"),
            pytest.param(
                "source_id",
                ["A r1 tas", "B r1 pr", "B r1 tas"],
                [1, 2],
                [missing("pr", source_id="A")],
                id="one model incomplete",
            ),
            pytest.param(
                "source_id",
                ["B r1 pr", "A r1 tas"],
                [],
                [missing("pr", source_id="A"), missing("tas", source_id="B")],
                id="every model incomplete",
            ),
            pytest.param(
                ("source_id", "member_id"),
                ["A r1 tas", "A r2 pr", "A r2 tas"],
                [1, 2],
                [missing("pr", source_id="A", member_id="r1")],
                id="two facets",
            ),
            pytest.param(
                "member_id",
                ["A r1 tas", "A r1 pr", "A - tas"],
                [0, 1],
                [missing("pr", member_id="missing")],
                id="only rows without a member fail",
            ),
            pytest.param(
                "member_id",
                ["A r1 tas", "A - tas", "A - pr"],
                [1, 2],
                [missing("pr", member_id="r1")],
                id="only rows without a member pass",
            ),
        ],
    )
    def test_subgroups(self, check, group_by, rows, kept, reasons):
        constraint = RequireFacets("variable_id", ("tas", "pr"), group_by=group_by)
        check(constraint, "source_id member_id variable_id", rows, kept, reasons)

    def test_single_value(self, check):
        check(RequireFacets("variable_id", "tas"), "variable_id", ["pr"], [], [missing("tas")])

    def test_unknown_dimension(self):
        data = pd.DataFrame({"path": ["tas.nc"]})
        with pytest.raises(KeyError):
            RequireFacets("variable_id", "tas").apply(data, data)


class TestIgnoreFacets:
    @pytest.mark.parametrize(
        "facets, rows, kept, reasons",
        [
            pytest.param({"variable_id": "tas"}, [], [], [], id="nothing"),
            pytest.param({"variable_id": "tas"}, ["A pr", "B rsut"], [0, 1], [], id="no match"),
            pytest.param(
                {"variable_id": "tas"},
                ["A tas", "A pr", "B tas"],
                [1],
                [ignored(variable_id="tas")],
                id="one value",
            ),
            pytest.param(
                {"variable_id": ("tas", "pr")},
                ["A tas", "A pr", "B rsut"],
                [2],
                [ignored(variable_id="tas"), ignored(variable_id="pr")],
                id="several values",
            ),
            pytest.param(
                {"variable_id": ("tas", "pr"), "source_id": "C"},
                ["A tas", "B pr", "C tas", "C rsut"],
                [0, 1, 3],
                [ignored(variable_id="tas", source_id="C")],
                id="every facet has to match",
            ),
            pytest.param(
                {"source_id": "A"}, ["A tas", "A pr"], [], [ignored(source_id="A")], id="everything ignored"
            ),
            pytest.param({"source_id": "A"}, ["- tas"], [0], [], id="missing value"),
        ],
    )
    def test_apply(self, check, facets, rows, kept, reasons):
        check(IgnoreFacets(facets), "source_id variable_id", rows, kept, reasons)


class TestSelectPreferredFacet:
    @pytest.mark.parametrize(
        "group_by, rows, kept, reasons",
        [
            pytest.param(None, [], [], [], id="nothing"),
            pytest.param(None, ["A tos"], [0], [], id="only the best value"),
            pytest.param(None, ["A thetao", "A areacello"], [0, 1], [], id="fall back to a lower value"),
            pytest.param(None, ["A areacello", "A -"], [0, 1], [], id="no listed value"),
            pytest.param(
                None,
                ["A ts", "A tos", "A thetao", "A tos", "A areacello", "A -"],
                [1, 3, 4, 5],
                [not_preferred("tos", "thetao", "ts")],
                id="unlisted and missing values are kept",
            ),
            pytest.param(
                None,
                ["A tos", "B thetao"],
                [0],
                [not_preferred("tos", "thetao")],
                id="one choice for every model",
            ),
            pytest.param(
                "source_id",
                ["A thetao", "A tos", "B thetao", "B ts"],
                [1, 2],
                [not_preferred("tos", "thetao", source_id="A"), not_preferred("thetao", "ts", source_id="B")],
                id="one choice per model",
            ),
            pytest.param("source_id", ["- thetao", "- tos"], [0, 1], [], id="rows without a model are kept"),
        ],
    )
    def test_apply(self, check, group_by, rows, kept, reasons):
        constraint = SelectPreferredFacet("variable_id", ("tos", "thetao", "ts"), group_by=group_by)
        check(constraint, "source_id variable_id", rows, kept, reasons)

    def test_unknown_dimension_keeps_everything(self, check):
        check(SelectPreferredFacet("variable_id", ("tos", "ts")), "source_id", ["A", "B"], [0, 1])

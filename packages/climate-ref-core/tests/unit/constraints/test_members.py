import pytest

from climate_ref_core.constraints import SelectFirstMember
from climate_ref_core.constraints._helpers import member_sort_key


def not_preferred(selected, *dropped, dimension="member_id", **selector):
    return ("not_preferred", selector, {"dimension": dimension, "selected": selected, "dropped": dropped})


UNGROUPED = ("missing_group_keys", {}, {"group_by": ("source_id",)})


@pytest.mark.parametrize(
    "rows, kept, reasons",
    [
        pytest.param([], [], [], id="nothing"),
        pytest.param(["A r5i1p1f1 tas", "A r5i1p1f1 pr"], [0, 1], [], id="one member"),
        pytest.param(
            ["A r10i1p1f1 tas", "A r2i1p1f1 tas", "A r1i1p1f1 tas", "A r1i1p1f1 pr"],
            [2, 3],
            [not_preferred("r1i1p1f1", "r2i1p1f1", "r10i1p1f1", source_id="A")],
            id="numeric order and every file of the member",
        ),
        pytest.param(
            ["A r1i1p1f1 tas", "B r5i1p2f1 tas", "B r1i1p2f1 tas"],
            [0, 2],
            [not_preferred("r1i1p2f1", "r5i1p2f1", source_id="B")],
            id="one member per model",
        ),
        pytest.param(
            ["A obs-b tas", "A obs-a tas"],
            [1],
            [not_preferred("obs-a", "obs-b", source_id="A")],
            id="other names sort as text",
        ),
        pytest.param(
            ["A a-member tas", "A r9i1p1f1 tas"],
            [1],
            [not_preferred("r9i1p1f1", "a-member", source_id="A")],
            id="CMIP names come before other names",
        ),
        pytest.param(["A - tas", "A - pr"], [0, 1], [], id="no members to choose from"),
        pytest.param(
            ["- r1i1p1f1 tas", "A r1i1p1f1 tas"], [1], [UNGROUPED], id="rows without a model are dropped"
        ),
        pytest.param(["- r1i1p1f1 tas"], [], [UNGROUPED], id="only rows without a model"),
    ],
)
def test_apply(check, rows, kept, reasons):
    check(SelectFirstMember(), "source_id member_id variable_id", rows, kept, reasons)


def test_member_facet_and_group_by(check):
    check(
        SelectFirstMember("variant_label", group_by=("source_id", "variable_id")),
        "source_id variable_id variant_label",
        ["A tas r2i1p1f1", "A tas r1i1p1f1", "A pr r2i1p1f1"],
        [1, 2],
        [not_preferred("r1i1p1f1", "r2i1p1f1", dimension="variant_label", source_id="A", variable_id="tas")],
    )


def test_missing_member_does_not_survive_a_choice(make_catalog):
    rows = make_catalog("source_id member_id", ["A r1i1p1f1", "A -"])
    result = SelectFirstMember().apply_with_reasons(rows, rows)
    assert result.remaining["path"].tolist() == ["0.nc"]
    assert [reason.code for reason in result.reasons] == ["not_preferred"]


def test_unknown_member_facet_keeps_everything(check):
    check(SelectFirstMember(), "source_id", ["A", "A"], [0, 1])


def test_member_sort_key():
    ordered = ["r1i1p1f1", "r1i1p1f2", "r1i1p2f1", "r1i2p1f1", "r2i1p1f1", "r10i1p1f1", "obs", "r1"]
    assert sorted(reversed(ordered), key=member_sort_key) == ordered

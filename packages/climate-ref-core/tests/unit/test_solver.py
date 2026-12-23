"""Discovery needs only a diagnostic's requirements and a catalog."""

from itertools import product
from types import SimpleNamespace

import pandas as pd
import pytest

from climate_ref_core.catalog import Catalog, DatasetCollection
from climate_ref_core.constraints import PartialDateTime, RequireFacets, RequireTimerange
from climate_ref_core.datasets import FacetFilter, SourceDatasetType
from climate_ref_core.diagnostics import DataRequirement
from climate_ref_core.exceptions import ConstraintRuleError
from climate_ref_core.solver import Match, NoGroups, Rejection, collect, discover

CMIP6 = SourceDatasetType.CMIP6
CMIP7 = SourceDatasetType.CMIP7
OBS = SourceDatasetType.obs4MIPs


def diagnostic(*requirements):
    return SimpleNamespace(slug="example", data_requirements=requirements)


def requirement(source=CMIP6, *constraints, filters=(), group_by=("source_id",)):
    return DataRequirement(source_type=source, filters=filters, group_by=group_by, constraints=constraints)


def frame(*names):
    return pd.DataFrame({"instance_id": [f"{name}.v1" for name in names], "source_id": list(names)})


class Legacy:
    def __init__(self, reject=None):
        self.calls = []
        self.reject = reject

    def apply(self, group, data_catalog):
        name = group.source_id.iloc[0]
        self.calls.append(name)
        return group.iloc[:0] if name == self.reject else group


def test_mixed_constraints_report_partial_and_blocking_failures_once():
    rows = frame("A", "A", "A", "B", "C", "C").assign(
        variable_id=["tas", "pr", "pr", "tas", "pr", "tas"],
        member=["1", "1", "2", "1", "1", "1"],
    )
    first, last = Legacy(), Legacy(reject="C")
    facets = RequireFacets("variable_id", ("tas", "pr"), group_by=("member",))
    diag = diagnostic(requirement(CMIP6, first, facets, last))
    partial, match, failed, legacy = collect(Catalog.from_frames({CMIP6: rows}), diag)

    assert first.calls == ["A", "B", "C"]
    assert last.calls == ["A", "C"]
    assert isinstance(partial, Rejection)
    assert partial.selector == (("source_id", "A"),)
    assert partial.reason.selector == (("member", "2"),)
    assert partial.reason.code == "missing_facets"
    assert partial.reason.details["missing"] == ("tas",)
    assert partial.remaining == 2
    assert isinstance(match, Match)
    assert match.datasets[CMIP6].datasets.member.tolist() == ["1", "1"]
    assert failed.constraint == "RequireFacets"
    assert failed.reason.details["missing"] == ("pr",)
    assert failed.remaining == 0
    assert legacy.constraint == "Legacy"
    assert legacy.reason.code == "constraint_not_satisfied"
    assert legacy.remaining == 0


@pytest.mark.parametrize(
    ("frames", "code"),
    [
        ({}, "missing_source"),
        ({CMIP6: frame()}, "empty_catalog"),
        ({CMIP6: frame("A").assign(variable_id="pr")}, "filtered_out"),
        ({CMIP6: frame(None).assign(variable_id="tas")}, "missing_group_keys"),
    ],
)
def test_no_groups_belongs_to_the_alternative_that_failed(frames, code):
    first = requirement(filters=(FacetFilter({"variable_id": "tas"}),))
    diag = diagnostic((first,), (requirement(CMIP7, group_by=None),))
    catalog = Catalog.from_frames({**frames, CMIP7: frame("X")})
    empty, match = collect(catalog, diag)
    assert empty == NoGroups(0, CMIP6, code)
    assert match.alternative == 1
    assert match.datasets[CMIP7].selector == ()


def test_finalisation_can_filter_out_an_ungrouped_selection():
    source = SimpleNamespace(
        columns_requiring_finalisation=frozenset(),
        to_frame=lambda: frame("A"),
        finalise=lambda subset: subset.iloc[:0],
    )
    (event,) = collect(Catalog({CMIP6: source}), diagnostic(requirement(group_by=None)))
    assert event == NoGroups(0, CMIP6, "filtered_out")


def test_related_files_outside_the_finalised_scope_explain_the_rejection():
    rows = frame("A", "B")

    class Related:
        def apply(self, group, data_catalog):
            return data_catalog.iloc[1:]

    source = SimpleNamespace(
        columns_requiring_finalisation=frozenset(),
        to_frame=lambda: rows,
        finalise=lambda subset: subset.loc[subset.source_id == "A"],
    )
    req = requirement(CMIP6, Related(), filters=(FacetFilter({"source_id": "A"}),))
    (event,) = collect(Catalog({CMIP6: source}), diagnostic(req))
    assert isinstance(event, Rejection)
    assert event.reason.code == "filtered_out"
    assert event.remaining == 0
    assert event.selector == (("source_id", "A"),)


def test_product_streams_first_match_replays_inner_groups_and_reports_failures_once():
    outer, inner, last = Legacy(), Legacy(reject="Y"), Legacy()
    diag = diagnostic(
        (requirement(CMIP6, outer), requirement(OBS, inner), requirement(CMIP7, last)),
        (requirement(CMIP6),),
    )
    catalog = Catalog.from_frames({CMIP6: frame("B", "A"), OBS: frame("Z", "Y", "X"), CMIP7: frame("1", "2")})
    stream = discover(catalog, diag)
    head = next(stream)
    assert isinstance(head, Match)
    assert (outer.calls, inner.calls, last.calls) == (["A"], ["X"], ["1"])
    events = [head, *stream]
    assert (outer.calls, inner.calls, last.calls) == (["A", "B"], ["X", "Y", "Z"], ["1", "2"])
    assert [event.source for event in events if isinstance(event, Rejection)] == [OBS]
    assert [
        tuple(part.selector_dict()["source_id"] for part in event.datasets.values())
        for event in events
        if isinstance(event, Match) and event.alternative == 0
    ] == list(product("AB", "XZ", "12"))
    assert [event.alternative for event in events[-2:]] == [1, 1]


def test_custom_slug_column_survives_discovery():
    source = DatasetCollection(frame("A").rename(columns={"instance_id": "custom"}), "custom")
    catalog = Catalog({CMIP6: source})
    (match,) = collect(catalog, diagnostic(requirement()))
    assert match.datasets.hash == catalog.hash


def test_fallback_rows_do_not_use_the_custom_slug_column_of_the_primary():
    primary = frame("A").assign(instance_id="obs4MIPs.obs4MIPs.INST.A.mon.ts.gn.v1", custom="a")
    newer = frame("A").assign(instance_id="obs4REF.obs4REF.INST.A.mon.ts.gn.v2")
    fallback = SourceDatasetType.obs4REF
    catalog = Catalog(
        {OBS: DatasetCollection(primary, "custom"), fallback: DatasetCollection(newer, "instance_id")}
    )
    req = DataRequirement(
        source_type=OBS, filters=(), group_by=("source_id",), fallback_source_types=(fallback,)
    )
    (match,) = collect(catalog, diagnostic(req))
    assert match.datasets[OBS].slug_column == "instance_id"
    assert match.datasets[OBS].datasets.instance_id.tolist() == newer.instance_id.tolist()


def test_subclass_that_only_overrides_apply_is_honoured():
    class RejectAll(RequireFacets):
        def apply(self, group, data_catalog):
            return group.iloc[:0]

    (outcome,) = collect({CMIP6: frame("A")}, diagnostic(requirement(CMIP6, RejectAll("source_id", ("A",)))))

    assert isinstance(outcome, Rejection)
    assert outcome.reason.code == "constraint_not_satisfied"


def test_duplicate_sources_cannot_silently_overwrite_a_group():
    with pytest.raises(ValueError, match="Duplicate source"):
        collect(Catalog.from_frames({CMIP6: frame("A")}), diagnostic(requirement(), requirement()))


def test_constraint_errors_are_not_reported_as_missing_data():
    class Broken:
        def apply(self, group, data_catalog):
            raise RuntimeError("broken constraint")

    with pytest.raises(RuntimeError, match="broken constraint"):
        collect(Catalog.from_frames({CMIP6: frame("A")}), diagnostic(requirement(CMIP6, Broken())))


def test_discovery_stops_when_a_constraint_edits_its_rows():
    class Rename:
        def apply(self, group, data_catalog):
            return group.assign(source_id="renamed")

    with pytest.raises(ConstraintRuleError, match=r"Rename changed \['source_id'\] for A.v1"):
        collect(Catalog.from_frames({CMIP6: frame("A")}), diagnostic(requirement(CMIP6, Rename())))


def test_expanded_group_is_finalised_before_the_next_constraint():
    rows = frame("A", "A").assign(variable_id=["tas", "area"], finalised=False)

    class LazySource:
        columns_requiring_finalisation = frozenset({"calendar"})

        def to_frame(self):
            return rows

        def finalise(self, subset):
            rows.loc[subset.index, "finalised"] = True
            return subset.assign(finalised=True, calendar="standard")

    class AddArea:
        def apply(self, group, data_catalog):
            assert group.variable_id.tolist() == ["tas"]
            assert data_catalog.finalised.tolist() == [True, False]
            return pd.concat([group, data_catalog.iloc[1:]])

    catalog = Catalog({CMIP6: LazySource()})
    diag = diagnostic(
        requirement(
            CMIP6,
            AddArea(),
            RequireFacets("calendar", ("standard",), group_by=("variable_id",)),
            filters=(FacetFilter({"variable_id": "tas"}),),
        )
    )
    (match,) = collect(catalog, diag)
    assert match.datasets[CMIP6].datasets.calendar.tolist() == ["standard", "standard"]


def test_lazy_alternatives_are_not_touched_after_early_stop():
    class Unused:
        def to_frame(self):
            pytest.fail("second alternative should not be read")

    catalog = Catalog({CMIP6: DatasetCollection(frame("A"), "instance_id"), CMIP7: Unused()})
    diag = diagnostic((requirement(),), (requirement(CMIP7),))
    assert isinstance(next(discover(catalog, diag)), Match)


def test_no_match_when_a_reference_group_fails():
    catalog = Catalog.from_frames({CMIP6: frame("A", "B"), OBS: frame("X")})
    diag = diagnostic(requirement(), requirement(OBS, Legacy(reject="X")))
    (failure,) = collect(catalog, diag)
    assert isinstance(failure, Rejection)
    assert failure.source == OBS


def test_any_reports_all_options_when_none_present():
    rows = frame("A").assign(variable_id="pr")
    facets = RequireFacets("variable_id", ("tas", "ts"), operator="any")
    (failure,) = collect(Catalog.from_frames({CMIP6: rows}), diagnostic(requirement(CMIP6, facets)))
    assert failure.reason.details == {"dimension": "variable_id", "operator": "any", "missing": ("tas", "ts")}


def test_empty_alternative_cannot_yield_an_empty_match():
    with pytest.raises(ValueError, match="alternative"):
        collect(Catalog({}), diagnostic(()))


def test_facet_evidence_with_duplicate_labels_preserves_the_valid_member():
    rows = frame("A", "A").assign(variable_id=["tas", "pr"], member=["1", "2"])
    rows.index = [7, 7]
    facets = RequireFacets("variable_id", ("tas",), group_by=("member",))
    result = facets.apply_with_reasons(rows, rows)
    pd.testing.assert_frame_equal(result.remaining, rows.iloc[:1])
    assert result.reasons[0].selector == (("member", "2"),)


@pytest.mark.parametrize(
    ("filters", "group_by", "error"),
    [
        ((FacetFilter({"calendar": "standard"}),), None, "filters on columns"),
        ((), ("calendar",), "groups by columns"),
    ],
)
def test_pending_columns_cannot_define_groups(filters, group_by, error):
    class Pending:
        columns_requiring_finalisation = frozenset({"calendar"})

        def to_frame(self):
            pytest.fail("invalid requirements must fail before loading metadata")

    diag = diagnostic(requirement(filters=filters, group_by=group_by))
    with pytest.raises(ValueError, match=error):
        collect(Catalog({CMIP6: Pending()}), diag)


def test_standalone_fallback_retains_provenance_and_uses_primary_selector():
    rows = frame("A").assign(activity_id="obs4REF", instance_id="obs4REF.obs4REF.INST.A.mon.ts.gn.v1")
    catalog = Catalog.from_frames({SourceDatasetType.obs4REF: rows})
    req = DataRequirement(
        source_type=OBS,
        filters=(),
        group_by=("activity_id",),
        fallback_source_types=(SourceDatasetType.obs4REF,),
    )
    (match,) = collect(catalog, diagnostic(req))
    assert match.datasets[OBS].selector_dict() == {"activity_id": "obs4MIPs"}
    assert match.datasets[OBS].datasets.instance_id.tolist() == rows.instance_id.tolist()
    assert catalog[SourceDatasetType.obs4REF].datasets.activity_id.tolist() == ["obs4REF"]


@pytest.mark.parametrize(
    ("requirements", "error"),
    [
        ((), ValueError),
        ((None,), TypeError),
        ((requirement(), (requirement(),)), TypeError),
        (((requirement(),), requirement()), TypeError),
    ],
)
def test_malformed_diagnostic_is_not_a_missing_group(requirements, error):
    with pytest.raises(error):
        collect(Catalog.from_frames({CMIP6: frame("A")}), diagnostic(*requirements))


def test_later_requirement_is_validated_even_when_the_first_has_no_matches():
    pending = SimpleNamespace(columns_requiring_finalisation=frozenset({"calendar"}))
    catalog = Catalog({CMIP6: DatasetCollection(frame("A"), "instance_id"), CMIP7: pending})
    first = requirement(filters=(FacetFilter({"source_id": "B"}),))
    later = requirement(CMIP7, filters=(FacetFilter({"calendar": "standard"}),))
    with pytest.raises(ValueError, match="filters on columns"):
        collect(catalog, diagnostic(first, later))


def test_time_bounds_explain_rejected_variable_while_other_data_matches():
    rows = frame("A", "A", "A").assign(
        variable_id=["tas", "pr", "areacella"],
        start_time=pd.to_datetime(["2000-01-01", "2001-01-01", None]),
        end_time=pd.to_datetime(["2003-12-31", "2002-12-31", None]),
    )
    bounds = RequireTimerange(
        group_by=("variable_id",), start=PartialDateTime(year=2000, month=1), end=PartialDateTime(year=2003)
    )
    late, early, match = collect(Catalog.from_frames({CMIP6: rows}), diagnostic(requirement(CMIP6, bounds)))
    for event in (late, early):
        assert isinstance(event, Rejection)
        assert event.constraint == "RequireTimerange"
        assert event.selector == (("source_id", "A"),)
        assert event.reason.selector == (("variable_id", "pr"),)
        assert event.remaining == 2
    assert late.reason.code == "late_start"
    assert late.reason.details == {"required": {"year": 2000, "month": 1}, "actual": "2001-01-01 00:00:00"}
    assert early.reason.code == "early_end"
    assert early.reason.details == {"required": {"year": 2003}, "actual": "2002-12-31 00:00:00"}
    assert match.datasets[CMIP6].datasets.variable_id.tolist() == ["tas", "areacella"]


class Failing:
    def apply(self, group, data_catalog):
        raise RuntimeError("bad constraint")


@pytest.mark.parametrize("obs", [frame("B"), None], ids=["source present", "source missing"])
def test_every_requirement_before_a_missing_source_is_reported(obs):
    frames = {CMIP6: frame("A", "B"), CMIP7: frame("C")} | ({} if obs is None else {OBS: obs})
    diag = diagnostic(
        requirement(CMIP6, Legacy(reject="A"), filters=(FacetFilter({"source_id": "A"}),)),
        requirement(CMIP7, Legacy(reject="C")),
        requirement(OBS),
    )

    outcomes = collect(frames, diag)

    assert [(type(outcome), outcome.source) for outcome in outcomes] == [
        (Rejection, CMIP6),
        (Rejection, CMIP7),
        *([(NoGroups, OBS)] if obs is None else []),
    ]


def test_later_constraint_error_is_raised_when_an_earlier_requirement_is_empty():
    diag = diagnostic(requirement(CMIP6, Legacy(reject="A")), requirement(CMIP7, Failing()))
    with pytest.raises(RuntimeError, match="bad constraint"):
        collect({CMIP6: frame("A"), CMIP7: frame("B")}, diag)


def test_evaluate_first_runs_every_constraint_before_yielding():
    first, second = Legacy(), Legacy()
    diag = diagnostic((requirement(CMIP6, first), requirement(CMIP7, second)), (requirement(CMIP7, second),))
    frames = {CMIP6: frame("A", "B"), CMIP7: frame("C", "D")}

    outcomes = discover(frames, diag, evaluate_first=True)
    next(outcomes)

    assert first.calls == ["A", "B"]
    assert second.calls == ["C", "D", "C", "D"]
    assert sum(1 for _ in outcomes) == 5


def test_evaluate_first_builds_combinations_on_demand(monkeypatch):
    built = []
    monkeypatch.setattr("climate_ref_core.solver.Match", lambda *args: built.append(args) or args)
    names = [f"M{number}" for number in range(20)]
    diag = diagnostic(requirement(CMIP6), requirement(CMIP7))

    next(discover({CMIP6: frame(*names), CMIP7: frame(*names)}, diag, evaluate_first=True))

    assert len(built) == 1

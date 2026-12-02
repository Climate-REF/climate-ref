"""Unit tests for the execution-group / execution read layer."""

import datetime
import functools

import pytest
from climate_ref_esmvaltool import provider as esmvaltool_provider
from climate_ref_pmp import provider as pmp_provider

from climate_ref.models import Execution, ExecutionGroup
from climate_ref.models.diagnostic import Diagnostic
from climate_ref.models.execution import (
    ExecutionFailureReason,
    ExecutionOutput,
    ResultOutputType,
)
from climate_ref.provider_registry import _register_provider
from climate_ref.query import DatasetFilter, select_diagnostics, select_execution_outputs
from climate_ref.results import (
    DiagnosticFilter,
    ExecutionGroupFilter,
    MetricValueFilter,
    OutlierPolicy,
    Reader,
)


def test_import_smoke() -> None:
    """Public surface imports cleanly (guards the `values`<->`artifacts`<->`executions` wiring)."""
    assert ExecutionGroupFilter is not None
    assert MetricValueFilter is not None
    assert OutlierPolicy is not None
    assert Reader is not None


@pytest.fixture
def db_with_groups(db_seeded):
    """A seeded DB with execution groups spanning two providers, dirty/successful/facet variety."""
    with db_seeded.session.begin():
        _register_provider(db_seeded, pmp_provider)
        _register_provider(db_seeded, esmvaltool_provider)

        # Diagnostic 1, Provider 1 (pmp), Facets: source_id=GFDL-ESM4, variable_id=tas
        diag_1 = db_seeded.session.query(Diagnostic).filter_by(slug="enso_tel").first()
        eg1 = ExecutionGroup(
            key="key1",
            diagnostic_id=diag_1.id,
            selectors={"cmip6": [["source_id", "GFDL-ESM4"], ["variable_id", "tas"]]},
        )
        db_seeded.session.add(eg1)

        # Diagnostic 2, Provider 1 (pmp), Facets: source_id=ACCESS-ESM1-5, variable_id=pr
        diag_2 = (
            db_seeded.session.query(Diagnostic)
            .filter_by(slug="extratropical-modes-of-variability-nao")
            .first()
        )
        eg2 = ExecutionGroup(
            key="key2",
            diagnostic_id=diag_2.id,
            selectors={"cmip6": [["source_id", "ACCESS-ESM1-5"], ["variable_id", "pr"]]},
        )
        db_seeded.session.add(eg2)

        # Diagnostic 3, Provider 2 (esmvaltool), Facets: source_id=CNRM-CM6-1, variable_id=tas
        diag_3 = db_seeded.session.query(Diagnostic).filter_by(slug="enso-characteristics").first()
        eg3 = ExecutionGroup(
            key="key3",
            diagnostic_id=diag_3.id,
            selectors={"cmip6": [["source_id", "CNRM-CM6-1"], ["variable_id", "tas"]]},
        )
        db_seeded.session.add(eg3)

        # Diagnostic 4, Provider 2 (esmvaltool)
        diag_4 = db_seeded.session.query(Diagnostic).filter_by(slug="sea-ice-area-basic").first()
        eg4 = ExecutionGroup(
            key="key4", diagnostic_id=diag_4.id, selectors={"cmip6": [["experiment_id", "historical"]]}
        )
        db_seeded.session.add(eg4)

        db_seeded.session.flush()
        db_seeded.session.add(
            Execution(
                execution_group_id=eg1.id, successful=True, output_fragment="out1", dataset_hash="hash1"
            )
        )
        db_seeded.session.add(
            Execution(
                execution_group_id=eg2.id, successful=True, output_fragment="out2", dataset_hash="hash2"
            )
        )
        db_seeded.session.add(
            Execution(
                execution_group_id=eg3.id, successful=False, output_fragment="out3", dataset_hash="hash3"
            )
        )
        db_seeded.session.add(
            Execution(
                execution_group_id=eg4.id, successful=True, output_fragment="out4", dataset_hash="hash4"
            )
        )

        # A dirty execution group (successful=True latest, but flagged dirty)
        eg5 = ExecutionGroup(
            key="key5",
            diagnostic_id=diag_4.id,
            selectors={"cmip6": [["experiment_id", "historical"]]},
            dirty=True,
        )
        db_seeded.session.add(eg5)
        db_seeded.session.flush()
        db_seeded.session.add(
            Execution(
                execution_group_id=eg5.id, successful=True, output_fragment="out5", dataset_hash="hash5"
            )
        )

        # An execution group with no executions at all (not-started)
        eg6 = ExecutionGroup(
            key="key6", diagnostic_id=diag_4.id, selectors={"cmip6": [["experiment_id", "ssp126"]]}
        )
        db_seeded.session.add(eg6)

        # A running execution group (successful=None)
        eg7 = ExecutionGroup(
            key="key7", diagnostic_id=diag_4.id, selectors={"cmip6": [["experiment_id", "ssp245"]]}
        )
        db_seeded.session.add(eg7)
        db_seeded.session.flush()
        db_seeded.session.add(
            Execution(
                execution_group_id=eg7.id, successful=None, output_fragment="out7", dataset_hash="hash7"
            )
        )
    db_seeded.session.commit()

    ids = {
        "key1": eg1.id,
        "key2": eg2.id,
        "key3": eg3.id,
        "key4": eg4.id,
        "key5": eg5.id,
        "key6": eg6.id,
        "key7": eg7.id,
    }
    db_seeded.group_ids = ids
    return db_seeded


class TestGroupsFilter:
    def test_diagnostic_contains(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_contains=["enso"]))
        keys = {g.key for g in coll}
        assert "key1" in keys  # enso_tel
        assert "key3" in keys  # enso-characteristics
        assert "key2" not in keys
        assert "key4" not in keys

    def test_provider_contains(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(provider_contains=["pmp"]))
        keys = {g.key for g in coll}
        assert "key1" in keys
        assert "key2" in keys
        assert "key3" not in keys

    def test_exact_diagnostic_slug(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_slug="enso_tel"))
        assert {g.diagnostic_slug for g in coll} == {"enso_tel"}
        assert reader.executions.groups(ExecutionGroupFilter(diagnostic_slug="enso")).total_count == 0

    def test_exact_provider_slug(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(provider_slug="pmp"))
        assert {g.provider_slug for g in coll} == {"pmp"}
        assert reader.executions.groups(ExecutionGroupFilter(provider_slug="pm")).total_count == 0

    def test_exact_and_contains_combine(self, db_with_groups):
        reader = Reader(db_with_groups)
        filters = ExecutionGroupFilter(provider_slug="pmp", diagnostic_contains=["enso"])
        assert {g.key for g in reader.executions.groups(filters)} == {"key1"}

    def test_dirty(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(dirty=True))
        keys = {g.key for g in coll}
        assert keys == {"key5"}

        coll = reader.executions.groups(ExecutionGroupFilter(dirty=False))
        keys = {g.key for g in coll}
        assert "key5" not in keys

    def test_successful_true_only_true(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(successful=True))
        keys = {g.key for g in coll}
        # key1, key2, key4, key5 have successful=True latest executions
        assert keys == {"key1", "key2", "key4", "key5"}

    def test_successful_false_includes_failed_running_and_no_exec(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(successful=False))
        keys = {g.key for g in coll}
        # key3 (failed), key6 (no exec), key7 (running) must all be included.
        assert {"key3", "key6", "key7"} <= keys
        # while truly successful groups must be excluded.
        assert not ({"key1", "key2", "key4", "key5"} & keys)

    def test_facet_bare_key(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(selectors={"source_id": ["GFDL-ESM4"]}))
        keys = {g.key for g in coll}
        assert keys == {"key1"}

    def test_facet_dataset_type_scoped_key(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(selectors={"cmip6.source_id": ["GFDL-ESM4"]}))
        keys = {g.key for g in coll}
        assert keys == {"key1"}


class TestGroupsPromotedVersion:
    def test_promoted_version_default_excludes_superseded(self, db_with_groups):
        # Bump the diagnostic's promoted_version so eg1's diagnostic_version=1 becomes superseded.
        session = db_with_groups.session
        diag = session.query(ExecutionGroup).filter_by(key="key1").first().diagnostic
        with session.begin_nested() if session.in_transaction() else session.begin():
            diag.promoted_version = 2

        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_contains=["enso_tel"]))
        assert coll.total_count == 0

    def test_include_superseded_true_sees_it(self, db_with_groups):
        session = db_with_groups.session
        diag = session.query(ExecutionGroup).filter_by(key="key1").first().diagnostic
        with session.begin_nested() if session.in_transaction() else session.begin():
            diag.promoted_version = 2

        reader = Reader(db_with_groups)
        coll = reader.executions.groups(
            ExecutionGroupFilter(diagnostic_contains=["enso_tel"], include_superseded=True)
        )
        assert coll.total_count == 1


class TestGroupsPagination:
    def test_total_count_vs_page_with_offset_limit(self, db_with_groups):
        reader = Reader(db_with_groups)
        full = reader.executions.groups()
        assert full.total_count == 7

        page = reader.executions.groups(offset=2, limit=2)
        assert page.total_count == 7
        assert len(page) == 2
        assert page.offset == 2
        assert page.limit == 2

    def test_pagination_deterministic_across_tied_created_at(self, db_with_groups):
        # Force every group onto one shared created_at so ordering must fall back to the group id.
        session = db_with_groups.session
        tied_at = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
        with session.begin_nested() if session.in_transaction() else session.begin():
            for eg in session.query(ExecutionGroup).all():
                eg.created_at = tied_at

        reader = Reader(db_with_groups)
        full_ids = [g.id for g in reader.executions.groups()]
        assert full_ids == sorted(full_ids)  # ordered by group id, the deterministic tiebreak

        page_1 = [g.id for g in reader.executions.groups(offset=0, limit=3)]
        page_2 = [g.id for g in reader.executions.groups(offset=3, limit=3)]
        page_3 = [g.id for g in reader.executions.groups(offset=6, limit=3)]
        assert set(page_1).isdisjoint(page_2)
        assert set(page_2).isdisjoint(page_3)
        assert page_1 + page_2 + page_3 == full_ids  # no overlap, no gap


GROUP_FILTERS = {
    "unfiltered": (ExecutionGroupFilter(), 7),
    "diagnostic_contains": (ExecutionGroupFilter(diagnostic_contains=["ENSO"]), 2),
    "provider_contains": (ExecutionGroupFilter(provider_contains=["esmvaltool"]), 5),
    "diagnostic_and_provider": (
        ExecutionGroupFilter(diagnostic_contains=["enso"], provider_contains=["pmp"]),
        1,
    ),
    "dirty": (ExecutionGroupFilter(dirty=True), 1),
    "not_dirty": (ExecutionGroupFilter(dirty=False), 6),
    "successful": (ExecutionGroupFilter(successful=True), 4),
    "not_successful": (ExecutionGroupFilter(successful=False), 3),
    "latest_successful": (ExecutionGroupFilter(latest_successful=True), 4),
    "latest_successful_and_successful": (ExecutionGroupFilter(latest_successful=True, successful=True), 4),
    "failure_reasons": (ExecutionGroupFilter(failure_reasons=[ExecutionFailureReason.DiagnosticError]), 1),
    "other_failure_reasons": (ExecutionGroupFilter(failure_reasons=[ExecutionFailureReason.SystemError]), 0),
    "provider_successful_not_dirty": (
        ExecutionGroupFilter(provider_contains=["esmvaltool"], successful=True, dirty=False),
        1,
    ),
    "include_superseded": (ExecutionGroupFilter(include_superseded=True), 7),
}


@pytest.fixture
def db_with_failure(db_with_groups):
    """``db_with_groups`` with key3's failed execution given a failure reason."""
    session = db_with_groups.session
    with session.begin_nested() if session.in_transaction() else session.begin():
        execution = (
            session.query(Execution).filter_by(execution_group_id=db_with_groups.group_ids["key3"]).one()
        )
        execution.failure_reason = ExecutionFailureReason.DiagnosticError.value
    return db_with_groups


@pytest.mark.parametrize(("filters", "expected"), GROUP_FILTERS.values(), ids=list(GROUP_FILTERS))
class TestGroupsSqlPaging:
    """Without ``selectors``, ``groups()`` counts and pages in SQL, separately from ``group_rows()``."""

    def test_count_matches_rows(self, db_with_failure, filters, expected):
        reader = Reader(db_with_failure).executions
        rows = reader.group_rows(filters)
        coll = reader.groups(filters)

        assert coll.total_count == len(coll) == len(rows) == expected
        assert [g.id for g in coll] == [eg.id for eg, _ in rows]
        assert [g.latest.id if g.latest else None for g in coll] == [
            latest.id if latest else None for _, latest in rows
        ]

    def test_pages_are_slices_of_the_full_list(self, db_with_failure, filters, expected):
        reader = Reader(db_with_failure).executions
        full = reader.groups(filters)

        for offset in range(len(full) + 1):
            page = reader.groups(filters, offset=offset, limit=2)
            assert page.total_count == expected
            assert page.items == full.items[offset : offset + 2]
        assert reader.groups(filters, offset=2).items == full.items[2:]


class TestGroupsWithCount:
    def test_without_count(self, db_with_groups):
        reader = Reader(db_with_groups)
        full = reader.executions.groups(limit=3)
        page = reader.executions.groups(limit=3, with_count=False)

        assert page.total_count is None
        assert page.items == full.items


class TestGroupsLatestSuccessful:
    def test_latest_successful_surfaces_earlier_success(self, db_with_groups):
        # key3's only execution failed. Add an earlier successful run: successful=True (post-rank)
        # still drops it, but latest_successful=True must surface the earlier success.
        session = db_with_groups.session
        group_id = db_with_groups.group_ids["key3"]
        with session.begin_nested() if session.in_transaction() else session.begin():
            session.add(
                Execution(
                    execution_group_id=group_id,
                    successful=True,
                    output_fragment="key3-ok",
                    dataset_hash="key3-ok-hash",
                    created_at=datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
                )
            )

        reader = Reader(db_with_groups)

        post = reader.executions.groups(ExecutionGroupFilter(successful=True))
        assert group_id not in {g.id for g in post}  # latest run still the failure

        pre = reader.executions.groups(ExecutionGroupFilter(latest_successful=True))
        view = next(g for g in pre if g.id == group_id)
        assert view.latest is not None
        assert view.latest.successful is True
        assert view.latest.output_fragment == "key3-ok"


class TestGroupRows:
    def test_matches_groups(self, db_with_groups):
        reader = Reader(db_with_groups)
        filters = ExecutionGroupFilter(provider_contains=["pmp"])
        rows = reader.executions.group_rows(filters)
        views = reader.executions.groups(filters)
        assert [eg.id for eg, _ in rows] == [g.id for g in views]
        assert [latest.id if latest else None for _, latest in rows] == [
            g.latest.id if g.latest else None for g in views
        ]

    def test_returns_live_orm_rows(self, db_with_groups):
        rows = Reader(db_with_groups).executions.group_rows()
        assert rows
        for eg, latest in rows:
            assert isinstance(eg, ExecutionGroup)
            assert latest is None or isinstance(latest, Execution)
            assert eg in db_with_groups.session

    def test_ordered_by_group_id(self, db_with_groups):
        ids = [eg.id for eg, _ in Reader(db_with_groups).executions.group_rows()]
        assert ids == sorted(ids)


class TestGroupAndExecutionById:
    def test_group_hit_resolves_latest(self, db_with_groups):
        reader = Reader(db_with_groups)
        group_id = db_with_groups.group_ids["key1"]
        view = reader.executions.group(group_id)
        assert view is not None
        assert view.id == group_id
        assert view.key == "key1"
        assert view.latest is not None
        assert view.latest.successful is True

    def test_group_hit_with_no_executions(self, db_with_groups):
        reader = Reader(db_with_groups)
        view = reader.executions.group(db_with_groups.group_ids["key6"])
        assert view is not None
        assert view.latest is None

    def test_group_miss_returns_none(self, db_with_groups):
        reader = Reader(db_with_groups)
        assert reader.executions.group(999_999) is None

    def test_execution_hit(self, db_with_groups):
        session = db_with_groups.session
        group_id = db_with_groups.group_ids["key1"]
        execution_id = session.query(Execution).filter_by(execution_group_id=group_id).one().id
        reader = Reader(db_with_groups)
        view = reader.executions.execution(execution_id)
        assert view is not None
        assert view.id == execution_id
        assert view.execution_group_id == group_id

    def test_execution_miss_returns_none(self, db_with_groups):
        reader = Reader(db_with_groups)
        assert reader.executions.execution(999_999) is None


class TestGroupsToPandas:
    def test_to_pandas_columns(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups()
        df = coll.to_pandas()
        expected_cols = [
            "id",
            "key",
            "provider",
            "diagnostic",
            "dirty",
            "successful",
            "failure_reason",
            "created_at",
            "updated_at",
            "selectors",
        ]
        assert list(df.columns) == expected_cols
        assert len(df) == 7

    def test_to_pandas_columns_when_empty(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_contains=["nonexistent"]))
        df = coll.to_pandas()
        expected_cols = [
            "id",
            "key",
            "provider",
            "diagnostic",
            "dirty",
            "successful",
            "failure_reason",
            "created_at",
            "updated_at",
            "selectors",
        ]
        assert list(df.columns) == expected_cols
        assert len(df) == 0

    def test_detached_survival(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups()
        db_with_groups.session.expunge_all()
        df = coll.to_pandas()
        assert len(df) == 7
        selectors = [item.selectors for item in coll]
        assert all(isinstance(s, dict) for s in selectors)
        # Ensure it's a plain dict, not the ORM-attached mapping.
        assert type(next(s for s in selectors if s)) is dict


class TestGroupLatestMapping:
    def test_latest_none_when_no_executions(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(selectors={"experiment_id": ["ssp126"]}))
        assert len(coll) == 1
        assert coll.items[0].latest is None
        assert coll.items[0].successful is None

    def test_latest_successful(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_contains=["enso_tel"]))
        assert len(coll) == 1
        view = coll.items[0]
        assert view.latest is not None
        assert view.latest.successful is True
        assert view.successful is True

    def test_latest_failed(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(diagnostic_contains=["enso-characteristics"]))
        assert len(coll) == 1
        view = coll.items[0]
        assert view.latest is not None
        assert view.latest.successful is False

    def test_latest_running(self, db_with_groups):
        reader = Reader(db_with_groups)
        coll = reader.executions.groups(ExecutionGroupFilter(selectors={"experiment_id": ["ssp245"]}))
        assert len(coll) == 1
        view = coll.items[0]
        assert view.latest is not None
        assert view.latest.successful is None
        assert view.successful is None


class TestSelectDiagnosticCounts:
    def test_raw_rows(self, db_with_groups):
        stmt = select_diagnostics()
        rows = db_with_groups.session.execute(stmt).all()
        by_diag = {row.diagnostic_slug: row for row in rows}
        assert "enso_tel" in by_diag
        row = by_diag["enso_tel"]
        assert row.group_count == 1
        assert row.successful == 1
        assert row.failed == 0
        assert row.running == 0
        assert row.not_started == 0

    def test_tied_created_at_does_not_double_count(self, db_with_groups):
        """Two executions in the same group tied on ``created_at`` must not double-count that
        group's status in the aggregate (regression test for the outerjoin picking up both rows)."""
        diag = db_with_groups.session.query(Diagnostic).filter_by(slug="enso_tel").first()
        assert diag is not None
        eg = db_with_groups.session.query(ExecutionGroup).filter_by(diagnostic_id=diag.id).first()
        assert eg is not None

        tied_at = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
        session = db_with_groups.session
        with session.begin_nested() if session.in_transaction() else session.begin():
            db_with_groups.session.add(
                Execution(
                    execution_group_id=eg.id,
                    successful=True,
                    output_fragment="tie-a",
                    dataset_hash="tie-a-hash",
                    created_at=tied_at,
                )
            )
            db_with_groups.session.add(
                Execution(
                    execution_group_id=eg.id,
                    successful=True,
                    output_fragment="tie-b",
                    dataset_hash="tie-b-hash",
                    created_at=tied_at,
                )
            )

        stmt = select_diagnostics(DiagnosticFilter(diagnostic_contains=["enso_tel"]))
        rows = db_with_groups.session.execute(stmt).all()
        by_diag = {row.diagnostic_slug: row for row in rows}
        row = by_diag["enso_tel"]
        # Still one execution group, still one status count, not doubled by the tie.
        assert row.group_count == 1
        assert row.successful == 1


class TestStatusCounts:
    def test_status_counts(self, db_with_groups):
        reader = Reader(db_with_groups)
        by_diag = {d.diagnostic_slug: d.groups for d in reader.diagnostics.list()}

        # sea-ice-area-basic has key4 (successful), key5 (successful, dirty),
        # key6 (not started), key7 (running).
        sea_ice = by_diag["sea-ice-area-basic"]
        assert sea_ice.total == 4
        assert sea_ice.successful == 2
        assert sea_ice.not_started == 1
        assert sea_ice.running == 1
        assert sea_ice.dirty == 1
        assert sea_ice.failed == 0


class TestLatestExecution:
    def test_returns_latest_by_created_at(self, db_with_groups):
        session = db_with_groups.session
        reader = Reader(db_with_groups)
        group_id = db_with_groups.group_ids["key1"]

        older_id = session.query(Execution).filter_by(execution_group_id=group_id).one().id

        with session.begin_nested() if session.in_transaction() else session.begin():
            newer = Execution(
                execution_group_id=group_id,
                output_fragment="frag-newer",
                dataset_hash="hash-newer",
                successful=True,
                created_at=datetime.datetime.now(tz=datetime.UTC) + datetime.timedelta(hours=1),
            )
            session.add(newer)
            session.flush()
            newer_id = newer.id

        latest = reader.executions.latest_execution(group_id)
        assert latest is not None
        assert latest.id == newer_id
        assert latest.id != older_id

    def test_none_for_empty_group(self, db_with_groups):
        reader = Reader(db_with_groups)
        group_id = db_with_groups.group_ids["key6"]
        assert reader.executions.latest_execution(group_id) is None


@pytest.fixture
def execution_with_outputs(db_with_groups):
    """The `key1` execution, with a mix of `ExecutionOutput` rows attached."""
    session = db_with_groups.session
    group_id = db_with_groups.group_ids["key1"]
    execution = session.query(Execution).filter_by(execution_group_id=group_id).one()

    with session.begin_nested() if session.in_transaction() else session.begin():
        session.add(
            ExecutionOutput(
                execution_id=execution.id,
                output_type=ResultOutputType.Data,
                filename="data.csv",
                short_name="data-short",
                long_name="Data long name",
                description="A data output",
            )
        )
        session.add(
            ExecutionOutput(
                execution_id=execution.id,
                output_type=ResultOutputType.Plot,
                filename="plot.png",
                short_name="plot-short",
                long_name="Plot long name",
            )
        )
        # A metadata-only output with no filename (e.g. an HTML summary row without a file).
        session.add(
            ExecutionOutput(
                execution_id=execution.id,
                output_type=ResultOutputType.HTML,
                filename=None,
                short_name="html-short",
            )
        )

    return db_with_groups, execution.id


class TestOutputs:
    def test_dto_fields_and_order(self, execution_with_outputs):
        db, execution_id = execution_with_outputs
        reader = Reader(db)

        outs = reader.executions.outputs(execution_id)

        assert len(outs) == 3
        # Ordered by (output_type, id): HTML < Data < Plot alphabetically by enum value.
        assert [o.output_type for o in outs] == ["data", "html", "plot"]

        data_out = next(o for o in outs if o.output_type == "data")
        row = db.session.query(ExecutionOutput).filter_by(execution_id=execution_id, short_name="data-short")
        assert data_out.id == row.one().id
        assert len({o.id for o in outs}) == 3
        assert data_out.execution_id == execution_id
        assert data_out.filename == "data.csv"
        assert data_out.short_name == "data-short"
        assert data_out.long_name == "Data long name"
        assert data_out.description == "A data output"
        assert isinstance(data_out.dimensions, dict)

        html_out = next(o for o in outs if o.output_type == "html")
        assert html_out.filename is None
        assert html_out.long_name is None

    def test_empty_for_execution_with_no_outputs(self, db_with_groups):
        reader = Reader(db_with_groups)
        group_id = db_with_groups.group_ids["key2"]
        execution = db_with_groups.session.query(Execution).filter_by(execution_group_id=group_id).one()

        assert reader.executions.outputs(execution.id) == ()

    def test_detached_survival(self, execution_with_outputs):
        db, execution_id = execution_with_outputs
        reader = Reader(db)

        outs = reader.executions.outputs(execution_id)
        db.session.expunge_all()

        assert len(outs) == 3
        for out in outs:
            assert type(out.dimensions) is dict


class TestSelectExecutionOutputs:
    def test_raw_rows_count_and_ordering(self, execution_with_outputs):
        db, execution_id = execution_with_outputs
        stmt = select_execution_outputs(execution_id)
        rows = db.session.execute(stmt).scalars().all()

        assert len(rows) == 3
        output_types = [row.output_type.value for row in rows]
        assert output_types == sorted(output_types)

    def test_raw_rows_scoped_to_execution(self, db_with_groups):
        group_id = db_with_groups.group_ids["key2"]
        execution = db_with_groups.session.query(Execution).filter_by(execution_group_id=group_id).one()

        stmt = select_execution_outputs(execution.id)
        rows = db_with_groups.session.execute(stmt).scalars().all()
        assert rows == []


class TestReaderArtifactsGating:
    def test_raises_without_paths(self, db_with_groups):
        reader = Reader(db_with_groups)
        with pytest.raises(ValueError):
            reader.artifacts

    def test_works_with_paths(self, db_with_groups, tmp_path):
        reader = Reader(db_with_groups, results=tmp_path)
        assert reader.artifacts is not None


class TestSharedExecutionScope:
    """Groups and diagnostics keep the same groups for the same shared fields."""

    @staticmethod
    def _retract_latest(db, key):
        session = db.session
        with session.begin_nested() if session.in_transaction() else session.begin():
            group = session.query(ExecutionGroup).filter_by(key=key).one()
            session.add(
                Execution(
                    execution_group_id=group.id,
                    successful=True,
                    output_fragment=f"{key}-retracted",
                    dataset_hash=f"{key}-retracted",
                    retracted=True,
                )
            )

    @staticmethod
    def _counts(reader, **fields):
        groups = reader.executions.groups(ExecutionGroupFilter(**fields)).total_count
        listed = sum(d.groups.total for d in reader.diagnostics.list(DiagnosticFilter(**fields)))
        return groups, listed

    def test_retracted_latest_drops_the_group_everywhere(self, db_with_groups):
        self._retract_latest(db_with_groups, "key1")
        reader = Reader(db_with_groups)

        kept = self._counts(reader, include_retracted=True)
        assert self._counts(reader) == tuple(n - 1 for n in kept)
        keys = {g.key for g in reader.executions.groups()}
        assert "key1" not in keys

    def test_window_drops_groups_without_a_run_in_it(self, db_with_groups):
        reader = Reader(db_with_groups)
        future = datetime.datetime(2999, 1, 1)
        assert self._counts(reader, created_after=future) == (0, 0)

        everything = self._counts(reader)
        ran = self._counts(reader, created_before=future)
        assert ran == tuple(n - 1 for n in everything)  # key6 has never run


class TestGroupRules:
    def test_group_ids_keep_a_group_that_never_ran(self, db_with_groups):
        group_id = db_with_groups.group_ids["key6"]
        coll = Reader(db_with_groups).executions.groups(ExecutionGroupFilter(execution_group_ids=group_id))
        assert [g.id for g in coll] == [group_id]
        assert coll.items[0].latest is None

    def test_latest_successful_skips_a_retracted_success(self, db_with_groups):
        session = db_with_groups.session
        group_id = db_with_groups.group_ids["key1"]
        session.query(Execution).filter_by(execution_group_id=group_id).one().retracted = True
        session.add(
            Execution(
                execution_group_id=group_id,
                successful=True,
                output_fragment="key1-older",
                dataset_hash="h",
                created_at=datetime.datetime(2020, 1, 1),
            )
        )
        session.commit()
        coll = Reader(db_with_groups).executions.groups(
            ExecutionGroupFilter(latest_successful=True, execution_group_ids=group_id)
        )
        assert coll.items[0].latest.output_fragment == "key1-older"

    @pytest.mark.parametrize("field", ["diagnostic_contains", "provider_contains", "failure_reasons"])
    def test_an_empty_list_matches_nothing(self, db_with_groups, field):
        coll = Reader(db_with_groups).executions.groups(ExecutionGroupFilter(**{field: []}))
        assert len(coll) == 0

    @pytest.mark.parametrize("paging", [{"offset": -1}, {"limit": -1}])
    @pytest.mark.parametrize(
        "read",
        [
            lambda reader: reader.executions.groups,
            lambda reader: reader.diagnostics.list,
            lambda reader: functools.partial(reader.datasets.list, DatasetFilter(source_type="cmip6")),
            lambda reader: reader.resources.measurements,
            lambda reader: reader.values.scalar_values,
            lambda reader: reader.values.series_values,
        ],
        ids=["groups", "diagnostics", "datasets", "measurements", "scalar_values", "series_values"],
    )
    def test_negative_paging_raises_before_querying(self, db_with_groups, count_queries, paging, read):
        with count_queries(db_with_groups) as statements, pytest.raises(ValueError, match="must be >= 0"):
            read(Reader(db_with_groups))(**paging)
        assert statements == []

"""
Integration tests for reingest functionality
"""

import pandas as pd
import pytest
from sqlalchemy import select

from climate_ref.executor.reingest import (
    reconstruct_execution_definition,
    reingest_execution,
)
from climate_ref.models import ScalarMetricValue, SeriesMetricValue
from climate_ref.models.dataset import CMIP6Dataset, DatasetFile
from climate_ref.models.diagnostic import Diagnostic as DiagnosticModel
from climate_ref.models.execution import Execution, ExecutionGroup, ExecutionOutput, execution_datasets
from climate_ref.models.metric_value import MetricValue
from climate_ref.provider_registry import ProviderRegistry
from climate_ref.solver import solve_required_executions
from climate_ref_core.catalog import Catalog, DatasetCollection
from climate_ref_core.datasets import SourceDatasetType


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"instance_id": "versioned"}, "requires columns"),
        ({"instance_id": None, "path": "/file.nc"}, "Invalid dataset slug"),
        ({"instance_id": "versioned", "path": pd.NA}, "Invalid dataset slug"),
    ],
)
def test_registration_requires_local_files(db, row, message):
    with pytest.raises(ValueError, match=message):
        Execution().register_datasets(db, Catalog.from_frames({"cmip6": pd.DataFrame([row])}))


def test_definition_round_trip(config, db_seeded, provider):
    with db_seeded.session.begin():
        first, second, unselected = db_seeded.session.query(CMIP6Dataset).limit(3).all()
        datasets = [first, second]
        # Exercise more than one lookup batch. A path alone must not select a third dataset.
        first.files.extend(DatasetFile(path=f"/another/{i}.nc") for i in range(501))
        unselected.files.append(DatasetFile(path="/another/0.nc"))
        selector = (("source_id", datasets[0].source_id),)

        diag = db_seeded.session.query(DiagnosticModel).first()
        eg = ExecutionGroup(
            key="round-trip-test",
            diagnostic_id=diag.id,
            selectors={SourceDatasetType.CMIP6.value: [list(pair) for pair in selector]},
        )
        db_seeded.session.add(eg)
        db_seeded.session.flush()

        ex = Execution(
            execution_group_id=eg.id,
            successful=True,
            output_fragment="test/round-trip/abc",
            dataset_hash="h1",
        )
        db_seeded.session.add(ex)
        db_seeded.session.flush()

        rows = pd.DataFrame(
            [
                {"instance_id": dataset.slug, "path": file.path}
                for dataset in datasets
                for file in dataset.files
            ]
        )
        original_hash = Catalog.from_frames({"cmip6": rows}).hash
        rows = rows.iloc[::-1].reset_index(drop=True)
        rows.index = [42] * len(rows)
        catalog = Catalog({"cmip6": DatasetCollection(rows, "instance_id", selector)})
        assert catalog.hash == original_hash
        links = select(execution_datasets.c.dataset_id).where(execution_datasets.c.execution_id == ex.id)
        wrong = rows.copy()
        wrong.loc[wrong["instance_id"] == second.slug, "path"] = "/another/0.nc"
        with pytest.raises(ValueError, match="not registered"):
            ex.register_datasets(db_seeded, Catalog.from_frames({"cmip6": wrong}))
        assert not db_seeded.session.scalars(links).all()
        ex.register_datasets(db_seeded, catalog)
        assert sorted(db_seeded.session.scalars(links)) == sorted(d.id for d in datasets)

    diagnostic = provider.get("mock")
    definition = reconstruct_execution_definition(config, ex, diagnostic)

    assert definition.key == "round-trip-test"
    assert definition.diagnostic is diagnostic
    assert SourceDatasetType.CMIP6 in definition.datasets

    collection = definition.datasets[SourceDatasetType.CMIP6]

    assert sorted(collection.datasets[collection.slug_column].unique()) == sorted(d.slug for d in datasets)
    assert collection.datasets.index.equals(pd.RangeIndex(len(collection.datasets)))

    # File paths should be present for all linked datasets
    expected_paths = sorted(f.path for d in datasets for f in d.files)
    actual_paths = sorted(collection.datasets["path"].tolist())
    assert expected_paths == actual_paths, "File paths not preserved through round-trip"

    # Key facets should survive the round-trip
    for facet in ("variable_id", "source_id", "experiment_id"):
        assert facet in collection.datasets.columns, f"Missing facet column: {facet}"

    # Selector should match what was stored on the execution group
    assert collection.selector == selector


def _snapshot_scalars(db, execution):
    """Snapshot scalar metrics as a set of (value, dimensions) for comparison."""
    values = db.session.query(ScalarMetricValue).filter_by(execution_id=execution.id).all()
    return {(v.value, tuple(sorted(v.dimensions.items()))) for v in values}


def _snapshot_series(db, execution):
    """Snapshot series metrics as a set of (values_tuple, dimensions) for comparison."""
    values = db.session.query(SeriesMetricValue).filter_by(execution_id=execution.id).all()
    return {(tuple(v.values), tuple(sorted(v.dimensions.items()))) for v in values}


def _snapshot_outputs(db, execution):
    """Snapshot outputs as a set of (short_name, output_type, filename) for comparison."""
    outputs = db.session.query(ExecutionOutput).filter_by(execution_id=execution.id).all()
    return {(o.short_name, o.output_type, o.filename) for o in outputs}


@pytest.fixture
def _solved_example(config, db_seeded):
    """Run the example provider's diagnostics via solve, producing real executions."""
    solve_required_executions(db=db_seeded, config=config, one_per_diagnostic=True)

    # Verify at least one successful execution was produced
    successful = db_seeded.session.query(Execution).filter_by(successful=True).all()
    assert len(successful) >= 1, "solve_required_executions should produce at least one successful execution"

    # Close any lingering transaction so test methods start clean
    if db_seeded.session.in_transaction():
        db_seeded.session.commit()


@pytest.fixture
def provider_registry(config, db_seeded):
    """Build a ProviderRegistry from the seeded database."""
    return ProviderRegistry.build_from_config(config, db_seeded)


@pytest.mark.usefixtures("_solved_example")
class TestReingestAfterSolve:
    """End-to-end: solve with example provider, then reingest."""

    def _get_successful_execution(self, db_seeded):
        """Get the first successful execution with metric values."""
        executions = db_seeded.session.query(Execution).filter_by(successful=True).all()
        for ex in executions:
            if db_seeded.session.query(MetricValue).filter_by(execution_id=ex.id).count() > 0:
                return ex
        pytest.skip("No successful execution with metric values found")

    def test_reingest_creates_equivalent_execution(self, config, db_seeded, provider_registry):
        """Reingest should create a new execution with equivalent metrics and outputs."""
        execution = self._get_successful_execution(db_seeded)

        original_scalars = _snapshot_scalars(db_seeded, execution)
        original_series = _snapshot_series(db_seeded, execution)
        original_outputs = _snapshot_outputs(db_seeded, execution)

        execution_count_before = db_seeded.session.query(Execution).count()

        if db_seeded.session.in_transaction():
            db_seeded.session.commit()

        with db_seeded.session.begin():
            ok = reingest_execution(
                config=config,
                database=db_seeded,
                execution=execution,
                provider_registry=provider_registry,
            )
        assert ok is True

        # A new execution should exist
        execution_count_after = db_seeded.session.query(Execution).count()
        assert execution_count_after == execution_count_before + 1

        # Find the new execution
        eg = execution.execution_group
        new_execution = (
            db_seeded.session.query(Execution)
            .filter(
                Execution.execution_group_id == eg.id,
                Execution.id != execution.id,
                Execution.successful.is_(True),
            )
            .order_by(Execution.id.desc())
            .first()
        )
        assert new_execution is not None

        new_scalars = _snapshot_scalars(db_seeded, new_execution)
        new_series = _snapshot_series(db_seeded, new_execution)
        new_outputs = _snapshot_outputs(db_seeded, new_execution)

        assert original_scalars == new_scalars, "Reingested scalars should match original"
        assert original_series == new_series, "Reingested series should match original"
        assert original_outputs == new_outputs, "Reingested outputs should match original"

        # Original execution should be untouched
        assert _snapshot_scalars(db_seeded, execution) == original_scalars

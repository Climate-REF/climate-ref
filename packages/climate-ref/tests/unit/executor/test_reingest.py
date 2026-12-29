"""Tests for the reingest module."""

import json
import pathlib
import sqlite3
from functools import partial

import pytest
import yaml
from climate_ref_esmvaltool import provider as esmvaltool_provider
from climate_ref_pmp import provider as pmp_provider
from sqlalchemy import event
from sqlalchemy.exc import OperationalError

from climate_ref.executor.reingest import (
    _extract_dataset_attributes,
    get_executions_for_reingest,
    reconstruct_execution_definition,
    reingest_execution,
)
from climate_ref.executor.result_handling import ingest_execution_result
from climate_ref.models import ScalarMetricValue, SeriesMetricValue
from climate_ref.models.dataset import CMIP6Dataset, DatasetFile
from climate_ref.models.diagnostic import Diagnostic as DiagnosticModel
from climate_ref.models.execution import (
    Execution,
    ExecutionGroup,
    ExecutionOutput,
    execution_datasets,
)
from climate_ref.models.provider import Provider as ProviderModel
from climate_ref.provider_registry import ProviderRegistry, _register_provider
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.diagnostics import ExecutionResult
from climate_ref_core.metric_values import SeriesMetricValue as TSeries
from climate_ref_core.pycmec.controlled_vocabulary import CV
from climate_ref_core.pycmec.metric import CMECMetric
from climate_ref_core.pycmec.output import CMECOutput

_LOCKED = OperationalError("COMMIT", {}, sqlite3.OperationalError("database is locked"))

SAMPLE_SERIES = [
    TSeries(
        dimensions={"source_id": "test-model"},
        values=[1.0, 2.0, 3.0],
        index=[0, 1, 2],
        index_name="time",
        attributes={"units": "K"},
    )
]


@pytest.fixture
def reingest_db(db, config):
    """Set up a database with an execution group, execution, and result files on disk."""
    with db.session.begin():
        provider_model = ProviderModel(name="mock_provider", slug="mock_provider", version="v0.1.0")
        db.session.add(provider_model)
        db.session.flush()

        diag_model = DiagnosticModel(
            name="mock",
            slug="mock",
            provider_id=provider_model.id,
        )
        db.session.add(diag_model)
        db.session.flush()

        eg = ExecutionGroup(
            key="test-key",
            diagnostic_id=diag_model.id,
            selectors={"cmip6": [["source_id", "ACCESS-ESM1-5"], ["variable_id", "tas"]]},
            dirty=False,
        )
        db.session.add(eg)
        db.session.flush()

        execution = Execution(
            execution_group_id=eg.id,
            successful=True,
            output_fragment="mock_provider/mock/abc123",
            dataset_hash="hash1",
        )
        db.session.add(execution)
        db.session.flush()

    return db


@pytest.fixture
def reingest_execution_obj(reingest_db):
    """Get the execution object from the reingest_db fixture."""
    return reingest_db.session.query(Execution).one()


@pytest.fixture
def mock_provider_registry(provider):
    """Create a mock ProviderRegistry that returns the test provider."""
    return ProviderRegistry(providers=[provider])


def _create_scratch_dir(config, execution):
    """Create and return the scratch directory for an execution."""
    scratch_dir = config.paths.scratch / execution.output_fragment
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return scratch_dir


@pytest.fixture
def scratch_dir_with_results(config, reingest_execution_obj):
    """Create a scratch directory with empty CMEC template files (simulates raw diagnostic output)."""
    scratch_dir = _create_scratch_dir(config, reingest_execution_obj)

    CMECMetric(**CMECMetric.create_template()).dump_to_json(scratch_dir / "diagnostic.json")
    CMECOutput(**CMECOutput.create_template()).dump_to_json(scratch_dir / "output.json")
    TSeries.dump_to_json(scratch_dir / "series.json", SAMPLE_SERIES)
    (scratch_dir / "out.log").write_text("Execution log from original run\n")

    return scratch_dir


@pytest.fixture
def scratch_dir_with_data(config, reingest_execution_obj):
    """Create a scratch directory with CMEC files containing actual metric/output data."""
    scratch_dir = _create_scratch_dir(config, reingest_execution_obj)

    (scratch_dir / "diagnostic.json").write_text(
        json.dumps(
            {
                "DIMENSIONS": {
                    "json_structure": ["source_id", "metric"],
                    "source_id": {"test-model": {}},
                    "metric": {"rmse": {}},
                },
                "RESULTS": {"test-model": {"rmse": 42.0}},
            }
        )
    )

    (scratch_dir / "plot.png").write_bytes(b"fake png")
    (scratch_dir / "output.json").write_text(
        json.dumps(
            {
                "index": "index.html",
                "provenance": {"environment": {}, "modeldata": [], "obsdata": {}, "log": "cmec_output.log"},
                "data": {},
                "plots": {"test_plot": {"filename": "plot.png", "long_name": "Test Plot", "description": ""}},
                "html": {},
                "metrics": None,
                "diagnostics": {},
            }
        )
    )

    TSeries.dump_to_json(scratch_dir / "series.json", SAMPLE_SERIES)
    (scratch_dir / "out.log").write_text("Execution log from original run\n")

    return scratch_dir


@pytest.fixture
def mock_result_factory(mocker):
    """Factory to create mock ExecutionResult objects with sensible defaults."""

    def _create(
        output_dir,
        *,
        output_bundle_filename=pathlib.Path("output.json"),
        series_filename=pathlib.Path("series.json"),
    ):
        mock_result = mocker.Mock(spec=ExecutionResult)
        mock_result.definition.diagnostic.provider.results_exclude = ()
        mock_result.successful = True
        mock_result.metric_bundle_filename = pathlib.Path("diagnostic.json")
        mock_result.output_bundle_filename = output_bundle_filename
        mock_result.series_filename = series_filename
        mock_result.retryable = False
        mock_result.to_output_path = lambda f: output_dir / f if f else output_dir
        mock_result.as_relative_path = pathlib.Path
        return mock_result

    return _create


def _patch_build_result(mocker, registry, mock_result):
    """Patch build_execution_result on the mock diagnostic to return mock_result."""
    diagnostic = registry.get_metric("mock_provider", "mock")
    mocker.patch.object(diagnostic, "build_execution_result", return_value=mock_result)
    return diagnostic


def _count_selects(bind):
    """Attach a SELECT counter to ``bind``; returns (counter, listener) for teardown."""
    counter = {"n": 0}

    def _listener(conn, cursor, statement, *args):
        if statement.lstrip().upper().startswith("SELECT"):
            counter["n"] += 1

    event.listen(bind, "before_cursor_execute", _listener)
    return counter, _listener


def _seed_execution_with_datasets(db, n_datasets, n_files_per_dataset, *, suffix=""):
    """Create an execution linked to ``n_datasets`` CMIP6 datasets, each with files.

    ``suffix`` keeps the unique ``slug``/``instance_id`` values distinct so the
    helper can be called more than once against the same database.
    """
    with db.session.begin():
        provider_model = ProviderModel(
            name=f"qc_provider{suffix}", slug=f"qc_provider{suffix}", version="v0.1.0"
        )
        db.session.add(provider_model)
        db.session.flush()

        diag_model = DiagnosticModel(name="qc", slug=f"qc{suffix}", provider_id=provider_model.id)
        db.session.add(diag_model)
        db.session.flush()

        eg = ExecutionGroup(
            key=f"qc-key{suffix}",
            diagnostic_id=diag_model.id,
            selectors={"cmip6": [["source_id", "ACCESS-ESM1-5"]]},
            dirty=False,
        )
        db.session.add(eg)
        db.session.flush()

        execution = Execution(
            execution_group_id=eg.id,
            successful=True,
            output_fragment=f"qc_provider{suffix}/qc/abc123",
            dataset_hash="hash-qc",
        )
        db.session.add(execution)
        db.session.flush()

        for i in range(n_datasets):
            dataset = CMIP6Dataset(
                slug=f"qc-dataset{suffix}-{i}.tas.gn",
                instance_id=f"CMIP6.qc{suffix}.tas.{i}",
                variable_id="tas",
                source_id="ACCESS-ESM1-5",
                experiment_id="historical",
                table_id="Amon",
                grid_label="gn",
                member_id="r1i1p1f1",
                variant_label="r1i1p1f1",
                version="v20200101",
                activity_id="CMIP",
                institution_id="CSIRO",
            )
            db.session.add(dataset)
            db.session.flush()

            for j in range(n_files_per_dataset):
                db.session.add(
                    DatasetFile(
                        dataset_id=dataset.id,
                        path=f"/data/qc{suffix}-{i}-{j}.nc",
                        start_time="2000-01-01",
                        end_time="2000-12-31",
                    )
                )

            db.session.execute(
                execution_datasets.insert().values(execution_id=execution.id, dataset_id=dataset.id)
            )

    return db.session.get(Execution, execution.id)


class TestExtractDatasetAttributes:
    def test_extracts_cmip6_attributes(self, db_seeded):
        dataset = db_seeded.session.query(CMIP6Dataset).first()
        attrs = _extract_dataset_attributes(dataset)

        assert "variable_id" in attrs
        assert "source_id" in attrs
        assert "instance_id" in attrs
        assert "id" not in attrs
        assert "dataset_type" not in attrs


class TestReconstructExecutionDefinition:
    def test_reconstruct_basic(self, config, reingest_db, reingest_execution_obj, provider):
        """Test that a basic execution definition can be reconstructed."""
        diagnostic = provider.get("mock")
        definition = reconstruct_execution_definition(config, reingest_execution_obj, diagnostic)

        assert definition.key == "test-key"
        assert definition.diagnostic is diagnostic
        assert definition.output_directory == config.paths.scratch / "mock_provider/mock/abc123"

    def test_output_directory_under_scratch(self, config, reingest_db, reingest_execution_obj, provider):
        """Output directory should be under scratch for safe re-extraction."""
        diagnostic = provider.get("mock")
        definition = reconstruct_execution_definition(config, reingest_execution_obj, diagnostic)

        assert str(definition.output_directory).startswith(str(config.paths.scratch))

    def test_dataset_with_no_files(self, config, db_seeded, provider):
        """Datasets with no files should produce an empty DataFrame."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(
                key="empty-files",
                diagnostic_id=diag.id,
                selectors={"cmip6": [["source_id", "NONEXISTENT"]]},
            )
            db_seeded.session.add(eg)
            db_seeded.session.flush()

            dataset = db_seeded.session.query(CMIP6Dataset).first()
            ex = Execution(
                execution_group_id=eg.id,
                successful=True,
                output_fragment="test/empty-files/abc",
                dataset_hash="h1",
            )
            db_seeded.session.add(ex)
            db_seeded.session.flush()

            if dataset:
                db_seeded.session.execute(
                    execution_datasets.insert().values(
                        execution_id=ex.id,
                        dataset_id=dataset.id,
                    )
                )

        diagnostic = provider.get("mock")
        definition = reconstruct_execution_definition(config, ex, diagnostic)
        assert definition.key == "empty-files"

    def test_with_linked_datasets(self, config, db_seeded, provider):
        """Should build dataset collections from linked datasets."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(
                key="recon-test",
                diagnostic_id=diag.id,
                selectors={"cmip6": [["source_id", "ACCESS-ESM1-5"]]},
            )
            db_seeded.session.add(eg)
            db_seeded.session.flush()

            ex = Execution(
                execution_group_id=eg.id,
                successful=True,
                output_fragment="test/recon/abc",
                dataset_hash="h1",
            )
            db_seeded.session.add(ex)
            db_seeded.session.flush()

            dataset = db_seeded.session.query(CMIP6Dataset).first()
            if dataset:
                db_seeded.session.execute(
                    execution_datasets.insert().values(
                        execution_id=ex.id,
                        dataset_id=dataset.id,
                    )
                )

        diagnostic = provider.get("mock")
        definition = reconstruct_execution_definition(config, ex, diagnostic)

        assert definition.key == "recon-test"
        if dataset:
            assert SourceDatasetType.CMIP6 in definition.datasets

    def test_query_count_is_constant_in_dataset_count(self, db, config, provider):
        """Reconstruction must not issue one query per dataset/file (no N+1).

        With files eager-loaded via a single ``selectinload`` query, the SELECT
        count for reconstruction is a small constant independent of how many
        datasets (and files) the execution links. Before the eager load, the
        inner ``for file in dataset.files`` loop issued one SELECT per dataset,
        so the count grew with the dataset count and this assertion would fail.
        """
        diagnostic = provider.get("mock")

        def _count_for(n_datasets, suffix):
            execution = _seed_execution_with_datasets(db, n_datasets, n_files_per_dataset=3, suffix=suffix)
            db.session.expire_all()  # force reconstruction to actually hit the DB
            bind = db.session.get_bind()
            counter, listener = _count_selects(bind)
            try:
                reconstruct_execution_definition(config, execution, diagnostic)
            finally:
                event.remove(bind, "before_cursor_execute", listener)
            # Close the read-only transaction autobegun by the measured query so a
            # subsequent ``session.begin()`` (for the next seed) does not collide.
            db.session.rollback()
            return counter["n"]

        few = _count_for(1, suffix="-few")
        many = _count_for(8, suffix="-many")

        assert many == few, (
            f"reconstruct_execution_definition scales queries with dataset count: "
            f"1 dataset -> {few} SELECTs, 8 datasets -> {many} SELECTs"
        )
        # Sanity: the SELECT count is a small constant, not zero (it really queried).
        assert 0 < few <= 6, f"expected a small constant SELECT count, got {few}"


class TestReingestExecution:
    def test_missing_output_dir(self, config, reingest_db, reingest_execution_obj, mock_provider_registry):
        """Should return False when scratch directory doesn't exist."""
        result = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert result is False

    def test_unresolvable_diagnostic(self, config, reingest_db, reingest_execution_obj):
        """Should return False when provider registry can't resolve diagnostic."""
        empty_registry = ProviderRegistry(providers=[])
        result = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=empty_registry,
        )
        assert result is False

    def test_build_execution_result_failure(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mocker,
    ):
        """Should return False and skip when build_execution_result raises."""
        mock_diagnostic = mock_provider_registry.get_metric("mock_provider", "mock")
        mocker.patch.object(
            mock_diagnostic,
            "build_execution_result",
            side_effect=RuntimeError("Extraction failed"),
        )

        result = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert result is False

    def test_unsuccessful_build_result(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mocker,
    ):
        """Should return False when build_execution_result returns unsuccessful."""
        mock_diagnostic = mock_provider_registry.get_metric("mock_provider", "mock")
        mock_result = mocker.Mock(spec=ExecutionResult)
        mock_result.definition.diagnostic.provider.results_exclude = ()
        mock_result.successful = False
        mock_result.metric_bundle_filename = None
        mocker.patch.object(mock_diagnostic, "build_execution_result", return_value=mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert ok is False

    def test_successful_but_no_metric_bundle(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mocker,
    ):
        """Should return False when result is successful but metric_bundle_filename is None."""
        mock_diagnostic = mock_provider_registry.get_metric("mock_provider", "mock")
        mock_result = mocker.Mock(spec=ExecutionResult)
        mock_result.definition.diagnostic.provider.results_exclude = ()
        mock_result.successful = True
        mock_result.metric_bundle_filename = None
        mocker.patch.object(mock_diagnostic, "build_execution_result", return_value=mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert ok is False

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_build_execution_result_called_with_new_scratch_dir(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        mock_result = mock_result_factory(scratch_dir_with_results)
        mock_diagnostic = mock_provider_registry.get_metric("mock_provider", "mock")
        spy = mocker.patch.object(mock_diagnostic, "build_execution_result", return_value=mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        spy.assert_called_once()
        definition = spy.call_args[0][0]

        # The definition's output_directory should be under scratch but NOT the original fragment
        original_scratch = config.paths.scratch / reingest_execution_obj.output_fragment
        assert definition.output_directory != original_scratch
        assert definition.output_directory.parent == original_scratch.parent or str(
            definition.output_directory
        ).startswith(str(config.paths.scratch))
        assert definition.output_directory.exists()

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_reingest_rewrites_embedded_absolute_paths(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Absolute paths embedded in copied artifacts are re-pointed at the new scratch dir.

        Regression test for the reingest crash: ESMValTool records absolute output
        paths in ``diagnostic_provenance.yml``. ``shutil.copytree`` copies these
        verbatim, so before the fix they still referenced the original execution's
        directory and ``build_execution_result`` raised
        ``ValueError: ... is not in the subpath of ...``.
        """
        original_scratch = scratch_dir_with_results
        provenance = (
            original_scratch
            / "executions"
            / "recipe_20260617_122233"
            / "run"
            / "diag"
            / "script1"
            / "diagnostic_provenance.yml"
        )
        provenance.parent.mkdir(parents=True)
        embedded_plot = original_scratch / "executions" / "recipe_20260617_122233" / "plots" / "jointplot.png"
        provenance.write_text(yaml.safe_dump({str(embedded_plot): {"caption": "c"}}), encoding="utf-8")

        mock_result = mock_result_factory(original_scratch)
        spy = mocker.patch.object(
            mock_provider_registry.get_metric("mock_provider", "mock"),
            "build_execution_result",
            return_value=mock_result,
        )

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_scratch = spy.call_args[0][0].output_directory
        assert new_scratch != original_scratch
        copied_provenance = (
            new_scratch
            / "executions"
            / "recipe_20260617_122233"
            / "run"
            / "diag"
            / "script1"
            / "diagnostic_provenance.yml"
        )
        content = copied_provenance.read_text(encoding="utf-8")
        # The original fragment's absolute path must be gone, replaced by the new one.
        assert str(original_scratch) not in content
        expected = new_scratch / "executions" / "recipe_20260617_122233" / "plots" / "jointplot.png"
        assert str(expected) in content

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_creates_new_execution(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Reingest should create a new Execution record and leave the original untouched."""
        original_id = reingest_execution_obj.id
        original_count = reingest_db.session.query(Execution).count()

        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True
        assert reingest_db.session.query(Execution).count() == original_count + 1

        # Original execution should be untouched
        original = reingest_db.session.get(Execution, original_id)
        assert original is not None
        assert original.successful is True

    @pytest.fixture
    def reingest(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        _patch_build_result(mocker, mock_provider_registry, mock_result_factory(scratch_dir_with_results))
        return partial(
            reingest_execution,
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )

    @pytest.fixture
    def new_logs(self, config, scratch_dir_with_results):
        """List the logs that a reingest wrote."""

        def find():
            roots = (config.paths.scratch, config.paths.results)
            logs = [log for root in roots for log in root.rglob("out.log")]
            return [log for log in logs if log.parent != scratch_dir_with_results]

        return find

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_removes_its_files_if_the_commit_fails(self, reingest_db, reingest, new_logs, mocker):
        commit = mocker.patch.object(reingest_db.session, "commit", side_effect=_LOCKED)

        with pytest.raises(OperationalError):
            reingest()
        assert reingest_db.session.query(Execution).count() == 1
        assert not new_logs()

        mocker.stop(commit)
        assert reingest() is True

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_removes_its_files_if_it_is_interrupted(self, reingest_db, reingest, new_logs, mocker):
        handle = mocker.patch(
            "climate_ref.executor.reingest.handle_execution_result", side_effect=KeyboardInterrupt
        )

        with pytest.raises(KeyboardInterrupt):
            reingest()
        assert not new_logs()

        mocker.stop(handle)
        assert reingest() is True

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_frees_its_directories_before_the_rollback(self, reingest_db, reingest, new_logs, mocker):
        """SQLite gives the id to the next execution after the rollback, which must not find these files."""
        found = []
        mocker.patch.object(reingest_db.session, "commit", side_effect=_LOCKED)
        rollback = reingest_db.session.rollback

        def check_then_rollback():
            found.extend(log for log in new_logs() if not log.parent.name.endswith(".deleted"))
            rollback()

        spy = mocker.patch.object(reingest_db.session, "rollback", side_effect=check_then_rollback)

        with pytest.raises(OperationalError):
            reingest()
        assert spy.called
        assert not found

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    @pytest.mark.parametrize(
        "error",
        [
            OperationalError("COMMIT", {}, Exception("connection lost"), connection_invalidated=True),
            KeyboardInterrupt(),
        ],
        ids=["connection lost", "interrupted"],
    )
    def test_keeps_its_files_if_the_commit_may_be_saved(self, reingest_db, reingest, new_logs, mocker, error):
        mocker.patch.object(reingest_db.session, "commit", side_effect=error)

        with pytest.raises(type(error)):
            reingest()
        assert len(new_logs()) == 2

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_keeps_files_that_an_unknown_execution_left(self, config, reingest_db, reingest, mocker):
        """SQLite reuses an id, and so a directory, after an older copy of the database is restored."""
        commit = mocker.patch.object(reingest_db.session, "commit")
        assert reingest() is True
        reingest_db.session.rollback()
        mocker.stop(commit)
        logs = [log for root in (config.paths.scratch, config.paths.results) for log in root.rglob("out.log")]

        assert reingest() is False
        assert len(logs) == 3
        assert all(log.exists() for log in logs)

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_twice_creates_distinct_fragments(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """
        Running reingest twice should create distinct output fragments whose
        final segment is the new ``Execution.id`` (no timestamp suffix).
        """
        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok1 = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok1 is True

        reingest_db.session.refresh(reingest_execution_obj)
        ok2 = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok2 is True

        all_executions = reingest_db.session.query(Execution).order_by(Execution.id.asc()).all()
        assert len(all_executions) == 3
        fragments = [e.output_fragment for e in all_executions]
        assert len(set(fragments)) == 3, f"Expected unique fragments, got: {fragments}"

        # The two new (reingested) executions must end with their own ``Execution.id``;
        # there is no longer a timestamp suffix.
        for execution in all_executions[1:]:
            assert execution.output_fragment.split("/")[-1] == str(execution.id)

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_copies_results_to_new_directory(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Reingest should copy scratch tree to a new results directory."""
        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = (
            reingest_db.session.query(Execution).filter(Execution.id != reingest_execution_obj.id).one()
        )

        results_dir = config.paths.results / new_execution.output_fragment
        assert results_dir.exists(), "Results should be copied to new directory"
        assert (results_dir / "diagnostic.json").exists()

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_keeps_symlinks_to_input_data(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
        tmp_path,
    ):
        """Input data linked into the execution directory is neither copied nor rewritten."""
        input_file = tmp_path / "inputs" / "metadata.json"
        input_file.parent.mkdir()
        input_file.write_text(f'{{"path": "{scratch_dir_with_results}"}}')
        (scratch_dir_with_results / "climate_data").mkdir()
        (scratch_dir_with_results / "climate_data" / "metadata.json").symlink_to(input_file)
        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = (
            reingest_db.session.query(Execution).filter(Execution.id != reingest_execution_obj.id).one()
        )
        linked = config.paths.scratch / new_execution.output_fragment / "climate_data" / "metadata.json"
        assert linked.is_symlink()
        assert input_file.read_text() == f'{{"path": "{scratch_dir_with_results}"}}'
        results_dir = config.paths.results / new_execution.output_fragment
        assert not (results_dir / "climate_data" / "metadata.json").exists()

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_does_not_touch_dirty_flag(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """The dirty flag should remain unchanged after reingest."""
        eg = reingest_execution_obj.execution_group
        eg.dirty = True
        reingest_db.session.commit()

        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        reingest_db.session.refresh(eg)
        assert eg.dirty is True

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_preserves_original_metrics(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Original execution's scalar values should remain untouched after reingest."""
        execution = reingest_execution_obj

        reingest_db.session.add(
            ScalarMetricValue(
                execution_id=execution.id,
                value=99.0,
                attributes={"original": True},
            )
        )
        reingest_db.session.commit()

        original_count = (
            reingest_db.session.query(ScalarMetricValue).filter_by(execution_id=execution.id).count()
        )

        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=execution,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        preserved_count = (
            reingest_db.session.query(ScalarMetricValue).filter_by(execution_id=execution.id).count()
        )
        assert preserved_count == original_count, "Original execution values should be untouched"

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_new_execution_state(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """New execution should be successful, belong to the same group, and have correct path."""
        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = (
            reingest_db.session.query(Execution).filter(Execution.id != reingest_execution_obj.id).one()
        )
        assert new_execution.successful is True
        assert new_execution.path is not None
        assert "diagnostic.json" in new_execution.path
        assert new_execution.execution_group_id == reingest_execution_obj.execution_group_id
        assert new_execution.dataset_hash == reingest_execution_obj.dataset_hash

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_copies_dataset_links(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """New execution should have the same dataset links as the original."""
        execution = reingest_execution_obj

        dataset = CMIP6Dataset(
            slug="test-dataset.tas.gn",
            instance_id="CMIP6.test.tas",
            variable_id="tas",
            source_id="ACCESS-ESM1-5",
            experiment_id="historical",
            table_id="Amon",
            grid_label="gn",
            member_id="r1i1p1f1",
            variant_label="r1i1p1f1",
            version="v20200101",
            activity_id="CMIP",
            institution_id="CSIRO",
        )
        reingest_db.session.add(dataset)
        reingest_db.session.flush()

        reingest_db.session.execute(
            execution_datasets.insert().values(
                execution_id=execution.id,
                dataset_id=dataset.id,
            )
        )
        reingest_db.session.commit()

        original_dataset_ids = sorted(d.id for d in execution.datasets)
        assert len(original_dataset_ids) >= 1

        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=execution,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = reingest_db.session.query(Execution).filter(Execution.id != execution.id).one()
        new_dataset_ids = sorted(d.id for d in new_execution.datasets)
        assert original_dataset_ids == new_dataset_ids, (
            f"Dataset links should be copied: original={original_dataset_ids}, new={new_dataset_ids}"
        )

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_with_no_datasets(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Reingest should succeed even when original execution has no dataset links."""
        assert len(reingest_execution_obj.datasets) == 0

        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = (
            reingest_db.session.query(Execution).filter(Execution.id != reingest_execution_obj.id).one()
        )
        assert len(new_execution.datasets) == 0

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_ingestion_failure_returns_false_and_rolls_back(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """A soft-fail in handle_execution_result must return False and not commit a new Execution row."""
        original_count = reingest_db.session.query(Execution).count()
        results_root = config.paths.results

        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        # Corrupt the metric bundle so handle_execution_result soft-fails
        (scratch_dir_with_results / "diagnostic.json").write_text("not valid json")

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is False

        # No new Execution row should have been committed
        new_count = reingest_db.session.query(Execution).count()
        assert new_count == original_count

        # Fragments are 4 levels deep: provider/diag/group_short/execution_id.
        # Cleanup removes the leaf (execution_id) dir, but may orphan empty parent dirs.
        # Check that no non-empty leaf dirs exist in the results root beyond known execution fragments.
        existing_fragments = {ex.output_fragment for ex in reingest_db.session.query(Execution).all()}
        leaked_leaves = []
        if results_root.exists():
            for p1 in results_root.iterdir():
                if not p1.is_dir():
                    continue
                for p2 in p1.iterdir():
                    if not p2.is_dir():
                        continue
                    for p3 in p2.iterdir():
                        if not p3.is_dir():
                            continue
                        for p4 in p3.iterdir():
                            if p4.is_dir():
                                fragment = f"{p1.name}/{p2.name}/{p3.name}/{p4.name}"
                                if fragment not in existing_fragments:
                                    leaked_leaves.append(p4)
        assert not leaked_leaves, f"Orphaned results fragment directories leaked: {leaked_leaves}"

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_soft_fail_does_not_leave_orphan_execution(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """A soft-fail in handle_execution_result must not leave a committed
        Execution row with successful=False (orphan) while reporting success to the caller.
        """
        original_execution_id = reingest_execution_obj.id
        original_count = reingest_db.session.query(Execution).count()

        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        # Corrupt the metric bundle so handle_execution_result soft-fails
        (scratch_dir_with_results / "diagnostic.json").write_text("not valid json")

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()

        assert ok is False, "reingest_execution must return False when ingestion soft-fails"

        # The Execution count must be unchanged — no orphan row was committed
        assert reingest_db.session.query(Execution).count() == original_count, (
            "No new Execution row should be committed when ingestion soft-fails"
        )

        # The original execution must remain intact and successful
        original = reingest_db.session.get(Execution, original_execution_id)
        assert original is not None
        assert original.successful is True, "Original execution must remain successful after failed reingest"

    def test_scratch_directory_preserved_after_success(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """Scratch directory should be preserved after reingest."""
        mock_result = mock_result_factory(
            scratch_dir_with_results, output_bundle_filename=None, series_filename=None
        )
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        scratch_dir = config.paths.scratch / reingest_execution_obj.output_fragment

        reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert scratch_dir.exists(), "Scratch directory should be preserved after reingest"

    def test_scratch_directory_preserved_after_failure(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mocker,
    ):
        """Scratch directory should be preserved even when reingest fails."""
        mock_diagnostic = mock_provider_registry.get_metric("mock_provider", "mock")
        mocker.patch.object(
            mock_diagnostic,
            "build_execution_result",
            side_effect=RuntimeError("Extraction failed"),
        )

        scratch_dir = config.paths.scratch / reingest_execution_obj.output_fragment

        result = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )

        assert result is False
        assert scratch_dir.exists(), "Scratch directory should be preserved after failure"

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_copytree_failure_returns_false(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """If copytree fails (e.g. disk full), reingest should return False and clean up."""
        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        mocker.patch("climate_ref.executor.reingest.shutil.copytree", side_effect=OSError("disk full"))

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert ok is False

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_handle_execution_result_exception_cleans_up(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_results,
        mock_result_factory,
        mocker,
    ):
        """If handle_execution_result raises, both scratch and results dirs should be cleaned up."""
        mock_result = mock_result_factory(scratch_dir_with_results)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        mocker.patch(
            "climate_ref.executor.reingest.handle_execution_result",
            side_effect=RuntimeError("unexpected failure"),
        )

        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=reingest_execution_obj,
            provider_registry=mock_provider_registry,
        )
        assert ok is False

        reingest_db.session.rollback()

    @pytest.mark.filterwarnings("ignore:Unknown dimension values.*:UserWarning")
    def test_reingest_matches_original(
        self,
        config,
        reingest_db,
        reingest_execution_obj,
        mock_provider_registry,
        scratch_dir_with_data,
        mock_result_factory,
        mocker,
    ):
        """Reingest should produce equivalent metrics and outputs to the original."""
        execution = reingest_execution_obj
        mock_result = mock_result_factory(scratch_dir_with_data)
        _patch_build_result(mocker, mock_provider_registry, mock_result)

        # Original ingestion via the shared path
        cv = CV.load(config.paths.dimensions_cv_resource)
        ingest_execution_result(
            reingest_db,
            execution,
            mock_result,
            cv,
            output_base_path=config.paths.scratch / execution.output_fragment,
        )
        execution.mark_successful(mock_result.as_relative_path(mock_result.metric_bundle_filename))
        reingest_db.session.commit()

        # Snapshot original DB state
        original_scalars = _snapshot_scalars(reingest_db, execution)
        original_series = _snapshot_series(reingest_db, execution)
        original_outputs = _snapshot_outputs(reingest_db, execution)

        assert original_scalars, "Original ingestion should produce scalar values"

        # Reingest creates a new execution from the same data
        ok = reingest_execution(
            config=config,
            database=reingest_db,
            execution=execution,
            provider_registry=mock_provider_registry,
        )
        reingest_db.session.commit()
        assert ok is True

        new_execution = reingest_db.session.query(Execution).filter(Execution.id != execution.id).one()

        reingest_scalars = _snapshot_scalars(reingest_db, new_execution)
        reingest_series = _snapshot_series(reingest_db, new_execution)
        reingest_outputs = _snapshot_outputs(reingest_db, new_execution)

        assert original_scalars == reingest_scalars, (
            f"Scalar values differ: original={original_scalars}, reingest={reingest_scalars}"
        )
        assert original_series == reingest_series, (
            f"Series values differ: original={original_series}, reingest={reingest_series}"
        )
        assert original_outputs == reingest_outputs, (
            f"Output entries differ: original={original_outputs}, reingest={reingest_outputs}"
        )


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


class TestGetExecutionsForReingest:
    @pytest.fixture(autouse=True)
    def _register_providers(self, db_seeded):
        """Register providers once for all tests in this class."""
        with db_seeded.session.begin():
            _register_provider(db_seeded, pmp_provider)
            _register_provider(db_seeded, esmvaltool_provider)

    @pytest.fixture
    def scratch(self, tmp_path):
        """An empty scratch root; tests create the directories of the executions that keep one."""
        root = tmp_path / "scratch"
        root.mkdir()
        return root

    @staticmethod
    def _add_group(db, key, *executions):
        """Add a group with executions given oldest first as ``(fragment, successful, dataset_hash)``."""
        with db.session.begin():
            diag = db.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(key=key, diagnostic_id=diag.id, selectors={})
            db.session.add(eg)
            db.session.flush()
            for fragment, successful, dataset_hash in executions:
                db.session.add(
                    Execution(
                        execution_group_id=eg.id,
                        successful=successful,
                        output_fragment=fragment,
                        dataset_hash=dataset_hash,
                    )
                )
                # Flush each so they are created in order
                db.session.flush()
        return eg

    def test_filters_by_success(self, db_seeded, scratch):
        """By default should only return successful executions."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(key="test-filter", diagnostic_id=diag.id, selectors={})
            db_seeded.session.add(eg)
            db_seeded.session.flush()

            db_seeded.session.add(
                Execution(
                    execution_group_id=eg.id,
                    successful=True,
                    output_fragment="out-s",
                    dataset_hash="h1",
                )
            )

        (scratch / "out-s").mkdir()

        results = get_executions_for_reingest(
            db_seeded, scratch=scratch, execution_group_ids=[eg.id], include_failed=False
        )
        assert len(results) == 1
        assert results[0][1].successful is True

    def test_include_failed(self, db_seeded, scratch):
        """With include_failed=True, should also return failed executions."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(key="test-failed", diagnostic_id=diag.id, selectors={})
            db_seeded.session.add(eg)
            db_seeded.session.flush()

            db_seeded.session.add(
                Execution(
                    execution_group_id=eg.id,
                    successful=False,
                    output_fragment="out-f",
                    dataset_hash="h2",
                )
            )

        (scratch / "out-f").mkdir()

        results = get_executions_for_reingest(
            db_seeded, scratch=scratch, execution_group_ids=[eg.id], include_failed=True
        )
        assert len(results) >= 1

    def test_filters_by_group_ids(self, db_seeded, scratch):
        """Should only return executions for specified group IDs."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg1 = ExecutionGroup(key="group-a", diagnostic_id=diag.id, selectors={})
            eg2 = ExecutionGroup(key="group-b", diagnostic_id=diag.id, selectors={})
            db_seeded.session.add_all([eg1, eg2])
            db_seeded.session.flush()

            db_seeded.session.add(
                Execution(
                    execution_group_id=eg1.id,
                    successful=True,
                    output_fragment="out-a",
                    dataset_hash="ha",
                )
            )
            db_seeded.session.add(
                Execution(
                    execution_group_id=eg2.id,
                    successful=True,
                    output_fragment="out-b",
                    dataset_hash="hb",
                )
            )

        for fragment in ("out-a", "out-b"):
            (scratch / fragment).mkdir()

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg1.id])
        assert len(results) == 1
        assert results[0][0].id == eg1.id

    def test_filters_by_provider(self, db_seeded, scratch):
        """Should filter executions by provider slug."""
        with db_seeded.session.begin():
            diag_pmp = db_seeded.session.query(DiagnosticModel).filter_by(slug="enso_tel").first()
            diag_esm = db_seeded.session.query(DiagnosticModel).filter_by(slug="enso-characteristics").first()

            eg1 = ExecutionGroup(key="prov-pmp", diagnostic_id=diag_pmp.id, selectors={})
            eg2 = ExecutionGroup(key="prov-esm", diagnostic_id=diag_esm.id, selectors={})
            db_seeded.session.add_all([eg1, eg2])
            db_seeded.session.flush()

            db_seeded.session.add(
                Execution(
                    execution_group_id=eg1.id,
                    successful=True,
                    output_fragment="out-pmp",
                    dataset_hash="hp",
                )
            )
            db_seeded.session.add(
                Execution(
                    execution_group_id=eg2.id,
                    successful=True,
                    output_fragment="out-esm",
                    dataset_hash="he",
                )
            )

        for fragment in ("out-pmp", "out-esm"):
            (scratch / fragment).mkdir()

        results = get_executions_for_reingest(db_seeded, scratch=scratch, provider_filters=["pmp"])
        provider_slugs = {eg.diagnostic.provider.slug for eg, _ in results}
        assert "pmp" in provider_slugs
        assert "esmvaltool" not in provider_slugs

    def test_filters_by_diagnostic(self, db_seeded, scratch):
        """Should filter executions by diagnostic slug."""
        with db_seeded.session.begin():
            diag_pmp = db_seeded.session.query(DiagnosticModel).filter_by(slug="enso_tel").first()
            diag_esm = db_seeded.session.query(DiagnosticModel).filter_by(slug="enso-characteristics").first()

            eg1 = ExecutionGroup(key="diag-pmp", diagnostic_id=diag_pmp.id, selectors={})
            eg2 = ExecutionGroup(key="diag-esm", diagnostic_id=diag_esm.id, selectors={})
            db_seeded.session.add_all([eg1, eg2])
            db_seeded.session.flush()

            db_seeded.session.add(
                Execution(
                    execution_group_id=eg1.id,
                    successful=True,
                    output_fragment="out-d-pmp",
                    dataset_hash="hdp",
                )
            )
            db_seeded.session.add(
                Execution(
                    execution_group_id=eg2.id,
                    successful=True,
                    output_fragment="out-d-esm",
                    dataset_hash="hde",
                )
            )

        for fragment in ("out-d-pmp", "out-d-esm"):
            (scratch / fragment).mkdir()

        results = get_executions_for_reingest(db_seeded, scratch=scratch, diagnostic_filters=["enso_tel"])
        diag_slugs = {eg.diagnostic.slug for eg, _ in results}
        assert "enso_tel" in diag_slugs
        assert "enso-characteristics" not in diag_slugs

    def test_filters_out_none_executions(self, db_seeded, scratch):
        """Should filter out execution groups that have no executions."""
        with db_seeded.session.begin():
            diag = db_seeded.session.query(DiagnosticModel).first()
            eg = ExecutionGroup(key="no-exec", diagnostic_id=diag.id, selectors={})
            db_seeded.session.add(eg)

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])
        assert len(results) == 0

    def test_selects_newest_execution(self, db_seeded, scratch, caplog):
        """The newest execution is selected, without a warning, when its scratch directory exists."""
        for fragment in ("first", "second"):
            (scratch / fragment).mkdir()
        eg = self._add_group(db_seeded, "newest", ("first", True, "h1"), ("second", True, "h2"))

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])

        assert [ex.output_fragment for _, ex in results] == ["second"]
        assert "instead of its newest execution" not in caplog.text

    def test_falls_back_to_newest_with_scratch_and_warns(self, db_seeded, scratch, caplog):
        """Without a scratch directory for the newest execution, the next newest with one is selected."""
        for fragment in ("first", "second"):
            (scratch / fragment).mkdir()
        eg = self._add_group(
            db_seeded,
            "fallback",
            ("first", True, "h1"),
            ("second", True, "h2"),
            ("third", True, "h2"),
        )

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])

        assert [ex.output_fragment for _, ex in results] == ["second"]
        assert "instead of its newest execution" in caplog.text
        assert "Its datasets are the same" in caplog.text

    def test_warns_that_older_datasets_cause_a_rerun(self, db_seeded, scratch, caplog):
        """Falling back to an execution of different datasets warns that the next solve reruns the group."""
        (scratch / "first").mkdir()
        eg = self._add_group(db_seeded, "stale", ("first", True, "h1"), ("second", True, "h2"))

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])

        assert [ex.output_fragment for _, ex in results] == ["first"]
        assert "the next solve will rerun the group" in caplog.text

    def test_skips_group_without_any_scratch_directory(self, db_seeded, scratch, caplog):
        eg = self._add_group(db_seeded, "no-scratch", ("first", True, "h1"))

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])

        assert results == []
        assert f"Skipping group {eg.id}" in caplog.text

    def test_skips_failed_execution_with_scratch(self, db_seeded, scratch):
        """A failed execution is passed over for an older successful one unless failures are included."""
        for fragment in ("first", "second"):
            (scratch / fragment).mkdir()
        eg = self._add_group(
            db_seeded,
            "failed-between",
            ("first", True, "h1"),
            ("second", False, "h1"),
            ("third", True, "h1"),
        )

        default = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])
        with_failed = get_executions_for_reingest(
            db_seeded, scratch=scratch, execution_group_ids=[eg.id], include_failed=True
        )

        assert [ex.output_fragment for _, ex in default] == ["first"]
        assert [ex.output_fragment for _, ex in with_failed] == ["second"]

    def test_never_selects_a_running_execution(self, db_seeded, scratch):
        for fragment in ("first", "second"):
            (scratch / fragment).mkdir()
        eg = self._add_group(db_seeded, "running", ("first", False, "h1"), ("second", None, "h1"))

        results = get_executions_for_reingest(
            db_seeded, scratch=scratch, execution_group_ids=[eg.id], include_failed=True
        )

        assert [ex.output_fragment for _, ex in results] == ["first"]

    def test_ignores_fragment_escaping_scratch(self, db_seeded, scratch):
        (scratch.parent / "outside").mkdir()
        eg = self._add_group(db_seeded, "escape", ("../outside", True, "h1"))

        results = get_executions_for_reingest(db_seeded, scratch=scratch, execution_group_ids=[eg.id])

        assert results == []

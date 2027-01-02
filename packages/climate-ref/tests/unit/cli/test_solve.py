import sqlite3
from contextlib import closing

import pytest

from climate_ref.solver import SolveOutcome


def test_solve_help(invoke_cli):
    result = invoke_cli(["solve", "--help"])

    assert "Solve for executions that require recalculation" in result.stdout


@pytest.fixture
def mock_solve(mocker):
    return mocker.patch("climate_ref.solver.solve_required_executions", return_value=SolveOutcome())


class TestSolve:
    def test_solve_exits_non_zero_for_unhealthy_providers(self, sample_data_dir, db, invoke_cli, mock_solve):
        mock_solve.return_value = SolveOutcome(unhealthy_providers=["example"])

        invoke_cli(["solve"], expected_exit_code=1)

        assert mock_solve.call_args.kwargs["check_health"] is True

    def test_solve_no_check_health(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--no-check-health"])

        assert mock_solve.call_args.kwargs["check_health"] is False

    def test_solve(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve"])

        assert mock_solve.call_count == 1
        _args, kwargs = mock_solve.call_args

        assert kwargs["timeout"] == 6 * 60 * 60
        assert kwargs["wait"] is True
        assert not kwargs["dry_run"]
        assert kwargs["execute"]
        assert kwargs["filters"].diagnostic is None
        assert kwargs["filters"].provider is None

    @pytest.mark.parametrize(("args", "expected"), [([], 1), (["--dry-run"], 0)])
    def test_solve_refreshes_statistics(
        self, sample_data_dir, db, invoke_cli, mock_solve, mocker, args, expected
    ):
        optimize = mocker.patch("climate_ref.database.Database.optimize")

        invoke_cli(["solve", *args])

        assert optimize.call_count == expected

    def test_solve_with_timeout(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--timeout", "10"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["timeout"] == 10

    def test_solve_with_zero_timeout_still_waits(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--timeout", "0"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["timeout"] == 0
        assert kwargs["wait"] is True

    def test_solve_with_dryrun(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--dry-run"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["dry_run"]

    def test_solve_with_filters(self, sample_data_dir, db, invoke_cli, mock_solve, config):
        from climate_ref.config import DiagnosticProviderConfig

        # The provider filter is validated against configured providers,
        # so the filtered providers must be configured for this parsing test.
        config.diagnostic_providers = [
            DiagnosticProviderConfig(provider="climate_ref_esmvaltool"),
            DiagnosticProviderConfig(provider="climate_ref_ilamb"),
        ]
        config.save()

        invoke_cli(
            [
                "solve",
                "--diagnostic",
                "global-mean-timeseries",
                "--provider",
                "esmvaltool",
                "--provider",
                "ilamb",
            ]
        )

        _args, kwargs = mock_solve.call_args
        assert kwargs["filters"].diagnostic == ["global-mean-timeseries"]
        assert kwargs["filters"].provider == ["esmvaltool", "ilamb"]

    def test_solve_with_exclude_diagnostic(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(
            [
                "solve",
                "--exclude-diagnostic",
                "ilamb/thetao-woa2023-surface",
                "--exclude-diagnostic",
                "annual-cycle",
            ]
        )

        _args, kwargs = mock_solve.call_args
        assert kwargs["filters"].exclude_diagnostic == ["ilamb/thetao-woa2023-surface", "annual-cycle"]

    def test_solve_with_mixed_case_provider_filter(self, sample_data_dir, db, invoke_cli, mock_solve, config):
        from climate_ref.config import DiagnosticProviderConfig

        # Provider matching is a case-insensitive substring match against the slug,
        # so a mixed-case partial filter must validate and be passed through verbatim.
        config.diagnostic_providers = [
            DiagnosticProviderConfig(provider="climate_ref_esmvaltool"),
        ]
        config.save()

        invoke_cli(["solve", "--provider", "ESMval"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["filters"].provider == ["ESMval"]

    def test_solve_provider_filter_no_match_fails(self, sample_data_dir, db, invoke_cli, mock_solve):
        # A --provider filter that matches no configured provider must fail loudly
        # rather than exiting 0 having done nothing.
        result = invoke_cli(["solve", "--provider", "does-not-exist"], expected_exit_code=1)

        assert "No configured providers match" in result.stderr
        mock_solve.assert_not_called()

    def test_solve_no_providers_configured_fails(self, sample_data_dir, db, invoke_cli, mock_solve, config):
        config.diagnostic_providers = []
        config.save()

        result = invoke_cli(["solve"], expected_exit_code=1)

        assert "No diagnostic providers are configured" in result.stderr
        mock_solve.assert_not_called()

    def test_solve_with_dataset_filter(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(
            [
                "solve",
                "--dataset-filter",
                "source_id=ACCESS-CM2",
                "--dataset-filter",
                "variable_id=tas",
            ]
        )

        _args, kwargs = mock_solve.call_args
        assert kwargs["filters"].dataset == {
            "source_id": ["ACCESS-CM2"],
            "variable_id": ["tas"],
        }

    def test_solve_with_dataset_filter_multiple_values_same_key(
        self, sample_data_dir, db, invoke_cli, mock_solve
    ):
        invoke_cli(
            [
                "solve",
                "--dataset-filter",
                "source_id=ACCESS-CM2",
                "--dataset-filter",
                "source_id=CESM2",
            ]
        )

        _args, kwargs = mock_solve.call_args
        assert kwargs["filters"].dataset == {
            "source_id": ["ACCESS-CM2", "CESM2"],
        }

    def test_solve_with_invalid_dataset_filter(self, sample_data_dir, db, invoke_cli, mocker):
        result = invoke_cli(
            ["solve", "--dataset-filter", "missing_equals"],
            expected_exit_code=2,
        )

        assert "Invalid filter format" in result.stderr
        assert "Expected format: 'key=value'" in result.stderr

    def test_solve_with_limit(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--limit", "5"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["limit"] == 5

    def test_solve_without_limit(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["limit"] is None

    @pytest.mark.parametrize("limit", ["0", "-1"])
    def test_solve_rejects_nonpositive_limit(self, invoke_cli, mock_solve, limit):
        result = invoke_cli(["solve", "--limit", limit], expected_exit_code=2)
        assert "--limit" in result.stderr
        mock_solve.assert_not_called()

    def test_local_executor_requires_wait(self, invoke_cli, config):
        config.executor.executor = "climate_ref.executor.LocalExecutor"
        config.save()
        result = invoke_cli(["solve", "--no-wait"], expected_exit_code=1)
        assert "without --no-wait" in result.stderr

    def test_solve_with_rerun_failed(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--rerun-failed"])

        _args, kwargs = mock_solve.call_args
        assert kwargs["rerun_failed"] is True

    def test_solve_with_no_wait(self, sample_data_dir, db, invoke_cli, mock_solve):
        invoke_cli(["solve", "--no-wait", "--timeout", "30"])

        # --no-wait is now passed through explicitly rather than being collapsed
        # onto timeout=0, so --timeout keeps its literal value.
        _args, kwargs = mock_solve.call_args
        assert kwargs["wait"] is False
        assert kwargs["timeout"] == 30


class TestSolveLockFile:
    def test_takes_lock_and_records_pid(self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path):
        lock_path = tmp_path / "locks" / "solve.lock"

        invoke_cli(["solve", "--lock-file", str(lock_path)])

        assert mock_solve.call_count == 1
        assert lock_path.read_text().strip().isdigit()

    def test_exits_when_lock_held(
        self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, mocker, hold_lock
    ):
        open_database = mocker.patch("climate_ref.database.Database.from_config")
        lock_path = tmp_path / "solve.lock"
        lock_path.write_text("12345\n")

        with hold_lock(lock_path):
            result = invoke_cli(["solve", "--lock-file", str(lock_path)], expected_exit_code=75)

        mock_solve.assert_not_called()
        open_database.assert_not_called()
        assert "PID 12345" in result.stderr
        assert lock_path.read_text() == "12345\n"

    def test_closes_the_database_before_releasing_the_lock(
        self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, lock_events
    ):
        invoke_cli(["solve", "--lock-file", str(tmp_path / "solve.lock")])

        assert lock_events == ["lock", "open", "close", "unlock"]

    def test_lock_uses_default_location(
        self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("REF_CONFIGURATION", str(tmp_path / "ref-config"))

        invoke_cli(["solve", "--lock"])

        assert (tmp_path / "ref-config" / "ref.lock").exists()

    def test_lock_uses_the_given_configuration_directory(
        self, sample_data_dir, db, config, invoke_cli, mock_solve, tmp_path, monkeypatch
    ):
        config.save(tmp_path / "shared" / "ref.toml")
        monkeypatch.setenv("REF_CONFIGURATION", str(tmp_path / "ref-config"))

        invoke_cli(["--configuration-directory", str(tmp_path / "shared"), "solve", "--lock"])

        assert (tmp_path / "shared" / "ref.lock").exists()
        assert not (tmp_path / "ref-config" / "ref.lock").exists()

    @pytest.mark.parametrize("name", ["ref.db", "ref.db-journal"])
    def test_refuses_to_lock_a_database(self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, name):
        with closing(sqlite3.connect(tmp_path / "ref.db", isolation_level=None)) as connection:
            connection.execute("CREATE TABLE kept (id INTEGER)")
            connection.execute("BEGIN IMMEDIATE")
            # A small cache spills the open transaction to disk, which fills in the journal's header
            connection.execute("PRAGMA cache_size = 1")
            connection.executemany("INSERT INTO kept VALUES (?)", ((i,) for i in range(20000)))
            before = (tmp_path / name).read_bytes()

            result = invoke_cli(["solve", "--lock-file", str(tmp_path / name)], expected_exit_code=1)

            assert before
            assert (tmp_path / name).read_bytes() == before
        mock_solve.assert_not_called()
        assert "is not a lock file" in result.stderr

    @pytest.mark.parametrize(
        ("url", "name"),
        [
            ("sqlite:///{}/new.db", "new.db"),
            ("sqlite:///{}/new.db", "new.db-journal"),
            ("sqlite:///{}/new.db-journal", "new.db-journal"),
            ("sqlite:///file:{}/new.db?mode=rwc&uri=true", "new.db"),
            ("sqlite:///file:{}/new.db?mode=rwc&uri=true", "new.db-journal"),
        ],
    )
    def test_refuses_to_lock_a_database_that_does_not_exist_yet(
        self, config, invoke_cli, mock_solve, tmp_path, url, name
    ):
        config.db.database_url = url.format(tmp_path)
        config.save()

        result = invoke_cli(["solve", "--lock-file", str(tmp_path / name)], expected_exit_code=1)

        mock_solve.assert_not_called()
        assert "is not a lock file" in result.stderr
        assert not (tmp_path / name).exists()

    def test_lock_from_env(self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, monkeypatch):
        monkeypatch.setenv("REF_CONFIGURATION", str(tmp_path / "ref-config"))
        monkeypatch.setenv("REF_LOCK", "true")

        invoke_cli(["solve"])

        assert (tmp_path / "ref-config" / "ref.lock").exists()

    def test_no_lock_by_default(self, sample_data_dir, db, invoke_cli, mock_solve, mocker):
        lock = mocker.patch("climate_ref.cli._utils.fcntl.lockf")

        invoke_cli(["solve"])

        lock.assert_not_called()

    def test_lock_file_from_env(self, sample_data_dir, db, invoke_cli, mock_solve, tmp_path, monkeypatch):
        lock_path = tmp_path / "solve.lock"
        monkeypatch.setenv("REF_LOCK_FILE", str(lock_path))

        invoke_cli(["solve"])

        assert lock_path.exists()


@pytest.mark.parametrize(
    ("outcome", "expected_exit_code"),
    [
        (SolveOutcome(), 0),
        (SolveOutcome(failed_executions=2), 1),
        (SolveOutcome(failed_submissions=1), 1),
        (SolveOutcome(failed_diagnostics=["example/mock"]), 1),
    ],
)
def test_solve_exit_code(sample_data_dir, db, invoke_cli, mock_solve, outcome, expected_exit_code):
    mock_solve.return_value = outcome

    invoke_cli(["solve"], expected_exit_code=expected_exit_code)

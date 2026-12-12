"""Shared unit tests parameterised over CMIP6 and CMIP7 adapter classes.

Tests the FinaliseableDatasetAdapterMixin behaviour and common adapter
patterns that are identical regardless of which concrete adapter
(CMIP6 / CMIP7) is used.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from climate_ref.doctor.context import DoctorContext
from climate_ref_core.source_types import SourceDatasetType


def _make_unfinalised_df(cfg, paths: list) -> pd.DataFrame:
    """Build a minimal unfinalised DataFrame matching adapter column expectations."""
    adapter = cfg.adapter_cls()
    n = len(paths)
    data = {col: [pd.NA] * n for col in adapter.dataset_specific_metadata}
    data.update({col: [pd.NA] * n for col in adapter.file_specific_metadata})
    data["path"] = paths
    data["finalised"] = [False] * n
    data["instance_id"] = [cfg.default_instance_id] * n
    data["source_id"] = [cfg.default_source_id] * n
    data["experiment_id"] = [cfg.default_experiment_id] * n
    return pd.DataFrame(data)


class TestAdapterBasics:
    """Basic adapter behaviour, parameterised over adapter types."""

    def test_catalog_empty(self, db, adapter_config):
        """Empty database returns an empty catalog."""
        adapter = adapter_config.adapter_cls()
        df = adapter.load_catalog(db)
        assert df.empty

    def test_adapter_default_config(self, adapter_config):
        """Adapter uses default config and n_jobs=1 when not specified."""
        adapter = adapter_config.adapter_cls()
        assert adapter.n_jobs == 1
        assert adapter.config is not None

    def test_adapter_custom_n_jobs(self, config, adapter_config):
        """Adapter stores the provided n_jobs value."""
        adapter = adapter_config.adapter_cls(n_jobs=4, config=config)
        assert adapter.n_jobs == 4


class TestParserDispatch:
    """Parser dispatch tests, parameterised over adapter types."""

    def test_returns_complete_parser(self, config, adapter_config):
        """get_parsing_function() returns the complete parser."""
        setattr(config, adapter_config.parser_config_attr, "complete")
        adapter = adapter_config.adapter_cls(config=config)
        assert adapter.get_parsing_function() is adapter_config.complete_parser

    def test_returns_drs_parser(self, config, adapter_config):
        """get_parsing_function() returns the DRS parser."""
        setattr(config, adapter_config.parser_config_attr, "drs")
        adapter = adapter_config.adapter_cls(config=config)
        assert adapter.get_parsing_function() is adapter_config.drs_parser

    def test_parse_exception_complete(self, adapter_config):
        """Complete parser returns INVALID_ASSET for a missing file."""
        result = adapter_config.complete_parser("missing_file")
        assert result["INVALID_ASSET"] == "missing_file"
        assert "TRACEBACK" in result

    def test_parse_exception_drs(self, adapter_config):
        """DRS parser returns INVALID_ASSET for a missing file."""
        result = adapter_config.drs_parser("missing_file")
        assert result["INVALID_ASSET"] == "missing_file"
        assert "TRACEBACK" in result


class TestFinalisationEdgeCases:
    """Finalisation edge cases for FinaliseableDatasetAdapterMixin, parameterised over adapter types."""

    def test_skips_rows_with_na_path(self, config, adapter_config, db):
        """Rows with NA path are skipped and remain unfinalised."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, [pd.NA])
        result = adapter.finalise_datasets(db, df)
        assert not result["finalised"].any()

    def test_skips_invalid_asset_response(self, config, adapter_config, db):
        """Rows returning INVALID_ASSET from the parser remain unfinalised."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/fake/path.nc"])

        with patch(
            adapter_config.complete_parser_patch_path,
            return_value={"INVALID_ASSET": "/fake/path.nc", "TRACEBACK": "parse error"},
        ):
            result = adapter.finalise_datasets(db, df)
        assert not result["finalised"].any()

    def test_noop_when_all_already_finalised(self, config, adapter_config, db):
        """No parsing occurs when all rows are already finalised."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/some/path.nc"])
        df["finalised"] = True

        with patch(adapter_config.complete_parser_patch_path) as mock_parse:
            result = adapter.finalise_datasets(db, df)
        mock_parse.assert_not_called()
        assert result["finalised"].all()

    def test_doctor_finalises_in_memory(self, config, adapter_config, db, mocker):
        adapter = adapter_config.adapter_cls(config=config)
        frame = _make_unfinalised_df(adapter_config, ["/first.nc", "/second.nc"])
        frame.index = [1, 1]
        mocker.patch("climate_ref.doctor.context.get_dataset_adapter", return_value=adapter)
        mocker.patch.object(adapter, "load_catalog", return_value=frame)
        persist = mocker.patch.object(adapter, "_persist_finalised_metadata")
        source = SourceDatasetType(adapter_config.parser_config_attr.removesuffix("_parser"))
        catalog = DoctorContext(config=config, database=db).data_catalog(source)
        with patch(
            adapter_config.complete_parser_patch_path, return_value=adapter_config.successful_parsed_result
        ) as parse:
            catalog.finalise(catalog.to_frame().iloc[:1])
            assert catalog.to_frame()["finalised"].tolist() == [True, False]
            catalog.finalise(catalog.to_frame().iloc[:1])
            parse.assert_called_once()
        persist.assert_not_called()
        assert not frame["finalised"].any()

    def test_successful_parse_updates_metadata(self, config, adapter_config, db):
        """Successful parsing updates metadata columns and marks finalised."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/fake/path.nc"])

        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ):
            result = adapter.finalise_datasets(db, df)

        assert result["finalised"].iloc[0]
        for field, expected in adapter_config.metadata_checks.items():
            assert result[field].iloc[0] == expected, (
                f"Expected {field}={expected!r}, got {result[field].iloc[0]!r}"
            )

    def test_string_branch_time_fills_a_float_column(self, config, adapter_config, db):
        """A catalog loaded from the database holds unparsed branch times as float NaN."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/fake/path.nc"])
        df["branch_time_in_parent"] = np.nan
        df["branch_time_in_child"] = np.nan
        parsed = {
            **adapter_config.successful_parsed_result,
            "branch_time_in_parent": "488370",
            "branch_time_in_child": "0D",
        }

        with patch(adapter_config.complete_parser_patch_path, return_value=parsed):
            result = adapter.finalise_datasets(db, df)

        assert result["finalised"].iloc[0]
        assert result["branch_time_in_parent"].iloc[0] == 488370.0
        assert result["branch_time_in_child"].iloc[0] == 0.0

    def test_partial_failure_finalises_only_successful_rows(self, config, adapter_config, db):
        """When one row fails and another succeeds, only the successful one is finalised."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/bad/path.nc", "/good/path.nc"])

        def side_effect(path, **_):
            if "bad" in path:
                return {"INVALID_ASSET": path, "TRACEBACK": "corrupt file"}
            return adapter_config.successful_parsed_result

        with patch(
            adapter_config.complete_parser_patch_path,
            side_effect=side_effect,
        ):
            result = adapter.finalise_datasets(db, df)

        assert not result["finalised"].iloc[0]
        assert result["finalised"].iloc[1]
        field, expected = next(iter(adapter_config.metadata_checks.items()))
        assert result[field].iloc[1] == expected

    def test_parsed_none_values_are_not_written(self, config, adapter_config, db):
        """Parsed values that are None do not overwrite existing column values."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/fake/path.nc"])
        df["source_id"] = "original-model"

        check_field = next(iter(adapter_config.metadata_checks))
        check_value = adapter_config.metadata_checks[check_field]
        parsed = {
            "source_id": None,
            check_field: check_value,
        }
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=parsed,
        ):
            result = adapter.finalise_datasets(db, df)

        # source_id should retain original value since parsed value was None
        assert result["source_id"].iloc[0] == "original-model"
        assert result[check_field].iloc[0] == check_value


class TestChunkedFinalisation:
    """Finalisation happens in chunks of whole datasets, committed as it goes."""

    def test_each_chunk_is_persisted_separately(self, config, adapter_config, db, mocker):
        """A chunk is committed before the next one is parsed."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a.nc", "/b.nc", "/c.nc"])
        df["instance_id"] = ["ds1", "ds2", "ds3"]

        persist = mocker.patch.object(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ):
            result = adapter.finalise_datasets(db, df, chunk_size=1)

        assert persist.call_count == 3
        assert result["finalised"].all()

    def test_datasets_are_not_split_across_chunks(self, config, adapter_config, db, mocker):
        """All files of a dataset are parsed and committed together."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a1.nc", "/a2.nc", "/b1.nc", "/b2.nc"])
        df["instance_id"] = ["ds1", "ds1", "ds2", "ds2"]

        persist = mocker.patch.object(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ):
            adapter.finalise_datasets(db, df, chunk_size=1)

        assert persist.call_count == 2
        assert [len(call.args[1]) for call in persist.call_args_list] == [2, 2]

    def test_row_order_and_index_are_preserved(self, config, adapter_config, db, mocker):
        """The returned catalog keeps the index and row order it was given."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a.nc", "/b.nc", "/c.nc"])
        df["instance_id"] = ["ds2", "ds1", "ds2"]
        df.index = pd.Index([11, 12, 13])

        mocker.patch.object(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ):
            result = adapter.finalise_datasets(db, df, chunk_size=1)

        assert list(result.index) == [11, 12, 13]
        assert list(result["path"]) == ["/a.nc", "/b.nc", "/c.nc"]

    def test_already_finalised_rows_are_kept(self, config, adapter_config, db, mocker):
        """Rows that were already finalised survive the chunked rebuild."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a.nc", "/b.nc"])
        df["instance_id"] = ["ds1", "ds2"]
        df.loc[0, "finalised"] = True

        mocker.patch.object(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ) as mock_parse:
            result = adapter.finalise_datasets(db, df, chunk_size=10)

        mock_parse.assert_called_once_with("/b.nc")
        assert result["finalised"].all()

    def test_chunk_holds_every_file_of_a_partly_finalised_dataset(self, config, adapter_config, db, mocker):
        """Per-dataset fixes need the whole dataset, not just its unfinalised files."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a1.nc", "/a2.nc"])
        df.loc[0, "finalised"] = True

        persist = mocker.patch.object(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value=adapter_config.successful_parsed_result,
        ) as mock_parse:
            result = adapter.finalise_datasets(db, df, chunk_size=10)

        # Only the unfinalised file is opened, but the commit sees both rows.
        mock_parse.assert_called_once_with("/a2.nc")
        assert len(persist.call_args_list[0].args[1]) == 2
        assert result["finalised"].all()

    def test_failed_parse_does_not_finalise_via_an_already_finalised_sibling(
        self, config, adapter_config, db, mocker
    ):
        """A dataset must not be committed as finalised on the strength of rows it did not parse."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a1.nc", "/a2.nc"])
        df.loc[0, "finalised"] = True

        persist = mocker.spy(adapter, "_persist_finalised_metadata")
        with patch(
            adapter_config.complete_parser_patch_path,
            return_value={"INVALID_ASSET": "/a2.nc", "TRACEBACK": "corrupt file"},
        ):
            result = adapter.finalise_datasets(db, df, chunk_size=10)

        # Only the row this chunk actually parsed counts towards the commit,
        # so the already-finalised sibling cannot stand in for it.
        committed = persist.call_args_list[0].args[1]
        pending_index = persist.call_args_list[0].args[2]
        assert list(pending_index) == [1]
        assert not committed.loc[pending_index, "finalised"].any()
        assert not result["finalised"].iloc[1]

    def test_file_metadata_is_not_broadcast_across_duplicate_labels(self, config, adapter_config, db):
        """A catalog loaded from the database repeats its dataset id once per file."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/a1.nc", "/a2.nc"])
        df.index = pd.Index([7, 7])

        def side_effect(path, **_):
            parsed = dict(adapter_config.successful_parsed_result)
            parsed["start_time"] = "2000-01-01" if path.endswith("a1.nc") else "2001-01-01"
            return parsed

        with patch(adapter_config.complete_parser_patch_path, side_effect=side_effect):
            result = adapter.finalise_datasets(db, df)

        assert list(result.index) == [7, 7]
        assert result["start_time"].iloc[0] != result["start_time"].iloc[1]


class TestPersistFinalisedMetadata:
    """_persist_finalised_metadata edge cases, parameterised over adapter types."""

    def test_skips_when_no_matching_db_record(self, config, adapter_config, db):
        """Silently skips slugs that have no matching database record."""
        adapter = adapter_config.adapter_cls(config=config)
        data = {col: ["value"] for col in adapter.dataset_specific_metadata}
        data.update({col: [pd.NA] for col in adapter.file_specific_metadata})
        data["instance_id"] = [adapter_config.default_instance_id + ".nonexistent"]
        data["finalised"] = [True]
        data["path"] = ["/fake/path.nc"]
        df = pd.DataFrame(data)

        # Should not raise
        adapter._persist_finalised_metadata(db, df, df.index)

    def test_skips_duplicate_slugs(self, config, adapter_config, db):
        """Each slug is persisted only once even when multiple rows share it."""
        adapter = adapter_config.adapter_cls(config=config)
        slug = adapter_config.default_instance_id
        data = {col: ["val", "val"] for col in adapter.dataset_specific_metadata}
        data.update({col: [pd.NA, pd.NA] for col in adapter.file_specific_metadata})
        data["instance_id"] = [slug, slug]
        data["finalised"] = [True, True]
        data["path"] = ["/fake/path1.nc", "/fake/path2.nc"]
        df = pd.DataFrame(data)

        # Make the query return None so we exercise the "no record" path
        db.session.query = lambda *a, **kw: type(
            "Q",
            (),
            {"filter": lambda *a, **kw: type("Q2", (), {"one_or_none": lambda: None})()},
        )()

        # Should not raise and should only attempt once for the slug
        adapter._persist_finalised_metadata(db, df, df.index)

    def test_rolls_back_finalised_flag_when_db_write_fails(self, config, adapter_config):
        """A failed write leaves the rows unfinalised, so they are finalised again later."""
        adapter = adapter_config.adapter_cls(config=config)
        df = _make_unfinalised_df(adapter_config, ["/fake/path.nc"])
        df["finalised"] = True

        failing_db = MagicMock()
        failing_db.session.begin.side_effect = RuntimeError("simulated DB failure")

        adapter._persist_finalised_metadata(failing_db, df, df.index)

        assert not df["finalised"].any()

    def test_na_values_do_not_overwrite_db_records(self, config, adapter_config):
        """pd.NA and np.nan values must not overwrite existing database fields.

        The DRS DataFrame uses pd.NA for columns that haven't been finalised.
        When _persist_finalised_metadata reads these cells, it must skip them
        rather than writing NA sentinels into the database — matching the
        filtering that register_dataset applies via _is_na.
        """
        adapter = adapter_config.adapter_cls(config=config)

        # Create a mock dataset record with known values
        mock_record = MagicMock()
        mock_record.source_id = "original-source"
        mock_record.experiment_id = "original-experiment"
        mock_record.files = []

        # Wire up a mock database whose query returns our mock record
        mock_db = MagicMock()
        mock_db.session.query.return_value.filter.return_value.one_or_none.return_value = mock_record

        # Build a DataFrame with pd.NA and np.nan for columns we want to verify
        data = {col: [pd.NA] for col in adapter.dataset_specific_metadata}
        data.update({col: [pd.NA] for col in adapter.file_specific_metadata})
        data["instance_id"] = [adapter_config.default_instance_id]
        data["finalised"] = [True]
        data["path"] = ["/fake/path.nc"]
        # Mix pd.NA and np.nan to test both NA variants
        data["source_id"] = [pd.NA]
        data["experiment_id"] = [np.nan]
        df = pd.DataFrame(data)

        adapter._persist_finalised_metadata(mock_db, df, df.index)

        # Verify the mock record was NOT updated with NA values:
        # source_id and experiment_id should still be the originals
        assert mock_record.source_id == "original-source", (
            f"source_id overwritten by pd.NA: got {mock_record.source_id!r}"
        )
        assert mock_record.experiment_id == "original-experiment", (
            f"experiment_id overwritten by np.nan: got {mock_record.experiment_id!r}"
        )
        # finalised should still have been set
        assert mock_record.finalised is True

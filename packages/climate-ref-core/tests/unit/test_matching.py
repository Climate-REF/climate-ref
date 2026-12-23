"""Selection across primary and fallback reference collections."""

import pandas as pd
import pytest

from climate_ref_core.constraints import PartialDateTime, RequireTimerange
from climate_ref_core.matching import union_with_fallbacks
from climate_ref_core.source_types import SourceDatasetType


class TestObs4REFFallback:
    """obs4MIPs requirements are filled from obs4REF, taking the newest version of each dataset."""

    @staticmethod
    def _frame(prefix, source_ids, version="v1", start=0):
        return pd.DataFrame(
            {
                "instance_id": [f"{prefix}.{prefix}.INST.{s}.mon.ts.gn.{version}" for s in source_ids],
                "source_id": list(source_ids),
                "variable_id": "ts",
            },
            index=range(start, start + len(source_ids)),
        )

    def test_missing_datasets_are_added(self):
        obs4mips = self._frame("obs4MIPs", ["A"])
        obs4ref = self._frame("obs4REF", ["A", "B"], start=10)

        merged = union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs)

        # A is taken from obs4MIPs only, B comes from obs4REF and keeps its instance_id.
        assert merged["source_id"].tolist() == ["A", "B"]
        assert merged.index.is_unique
        assert merged["instance_id"].iloc[1].startswith("obs4REF.")

    def test_rejecting_fallback_preserves_primary_with_same_row_label(self):
        primary = self._frame("obs4MIPs", ["A"]).assign(
            path="/primary.nc", start_time=pd.Timestamp("1999-01-01"), end_time=pd.Timestamp("2010-01-01")
        )
        fallback = self._frame("obs4REF", ["B"]).assign(
            path="/fallback.nc", start_time=pd.Timestamp("2001-01-01"), end_time=pd.Timestamp("2010-01-01")
        )
        merged = union_with_fallbacks(primary, [fallback], SourceDatasetType.obs4MIPs)
        constraint = RequireTimerange(group_by=("source_id",), start=PartialDateTime(year=2000))

        assert constraint.apply(merged, merged)["path"].tolist() == ["/primary.nc"]

    def test_added_rows_group_as_obs4mips(self):
        # pmp/enso groups its reference data by activity_id, so a second value splits it in two.
        obs4mips = self._frame("obs4MIPs", ["A"]).assign(activity_id="obs4MIPs")
        obs4ref = self._frame("obs4REF", ["B"], start=10).assign(activity_id="obs4REF")

        merged = union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs)

        assert merged["activity_id"].tolist() == ["obs4MIPs", "obs4MIPs"]
        assert merged["instance_id"].iloc[1].startswith("obs4REF.")

    def test_obs4mips_wins_a_version_tie(self):
        obs4mips = self._frame("obs4MIPs", ["A"], version="v1")
        obs4ref = self._frame("obs4REF", ["A"], version="v1", start=10)

        assert union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs) is obs4mips

    def test_a_newer_obs4ref_version_replaces_the_obs4mips_copy(self):
        # A stale published copy must not force every diagnostic to rerun on the wrong data.
        obs4mips = self._frame("obs4MIPs", ["A", "B"], version="v20240101")
        obs4ref = self._frame("obs4REF", ["A"], version="v20250101", start=10)

        merged = union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs)

        assert merged["source_id"].tolist() == ["B", "A"]
        assert merged["instance_id"].tolist() == [
            "obs4MIPs.obs4MIPs.INST.B.mon.ts.gn.v20240101",
            "obs4REF.obs4REF.INST.A.mon.ts.gn.v20250101",
        ]

    def test_an_older_obs4ref_version_is_ignored(self):
        obs4mips = self._frame("obs4MIPs", ["A"], version="v10")
        obs4ref = self._frame("obs4REF", ["A"], version="v9", start=10)

        assert union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs) is obs4mips

    def test_a_primary_without_instance_id_is_left_alone(self):
        obs4mips = pd.DataFrame({"source_id": ["A"], "variable_id": "ts"})
        obs4ref = self._frame("obs4REF", ["B"])

        assert union_with_fallbacks(obs4mips, [obs4ref], SourceDatasetType.obs4MIPs) is obs4mips

    def test_untouched_when_nothing_to_add(self):
        obs4mips = self._frame("obs4MIPs", ["A"])

        assert union_with_fallbacks(obs4mips, [pd.DataFrame()], SourceDatasetType.obs4MIPs) is obs4mips

    def test_obs4ref_alone_still_groups_as_obs4mips(self):
        # A deployment that fetched only the registry is the ordinary case, not an edge case.
        obs4ref = self._frame("obs4REF", ["A"], start=10).assign(activity_id="obs4REF")

        merged = union_with_fallbacks(pd.DataFrame(), [obs4ref], SourceDatasetType.obs4MIPs)

        assert merged["activity_id"].tolist() == ["obs4MIPs"]
        assert merged["instance_id"].tolist() == obs4ref["instance_id"].tolist()

    @pytest.mark.parametrize("held", [None, "v1"], ids=["not held", "held at an older version"])
    def test_only_the_newest_fallback_version_is_taken(self, held):
        primary = pd.DataFrame() if held is None else self._frame("obs4MIPs", ["A"], version=held)
        # The v10 dataset has two files, and row labels repeat across versions.
        fallback = pd.concat(
            [
                self._frame("obs4REF", ["A", "B"], version="v2"),
                self._frame("obs4REF", ["A"], version="v10"),
                self._frame("obs4REF", ["A"], version="v10"),
            ]
        )

        merged = union_with_fallbacks(primary, [fallback], SourceDatasetType.obs4MIPs)

        suffixes = [instance_id.split(".INST.")[1] for instance_id in merged["instance_id"]]
        assert sorted(suffixes) == ["A.mon.ts.gn.v10", "A.mon.ts.gn.v10", "B.mon.ts.gn.v2"]

    def test_fallback_rows_without_a_dataset_key_are_kept(self):
        fallback = pd.DataFrame({"instance_id": ["x.v1", "y.v2"], "source_id": ["X", "Y"]})

        merged = union_with_fallbacks(pd.DataFrame(), [fallback], SourceDatasetType.obs4MIPs)

        assert merged["source_id"].tolist() == ["X", "Y"]

    def test_primary_rows_without_a_dataset_key_are_kept(self):
        primary = pd.DataFrame({"instance_id": ["x.v1"], "source_id": ["X"]})
        fallback = pd.DataFrame({"instance_id": ["y.v2"], "source_id": ["Y"]})

        merged = union_with_fallbacks(primary, [fallback], SourceDatasetType.obs4MIPs)

        assert merged["source_id"].tolist() == ["X", "Y"]

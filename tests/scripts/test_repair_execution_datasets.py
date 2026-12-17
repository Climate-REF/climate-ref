"""Repair old execution links without reintroducing duplicate links for multi-file datasets."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from climate_ref_core.catalog import Catalog


def test_repair_plans_distinct_dataset_links():
    script = Path(__file__).parents[2] / "scripts" / "repair-execution-datasets.py"
    planner = runpy.run_path(str(script))["Planner"](show=0)
    catalog = Catalog.from_frames({"cmip6": pd.DataFrame({"instance_id": ["a", "a", "b"]})})
    execution = SimpleNamespace(
        provider=SimpleNamespace(slug="provider"),
        diagnostic=SimpleNamespace(slug="diagnostic", version=1),
        dataset_key="key",
        datasets=catalog,
    )
    planner.diagnostic_ids[("provider", "diagnostic")] = 1
    planner.group_ids[("key", 1, 1)] = 2
    planner.executions[(2, catalog.hash)] = [10, 11, 12]
    planner.dataset_ids = {"a": 3, "b": 4}
    planner.links = {10: [4, 3], 11: [3, 3, 4], 12: [3, 5]}

    planner.consider([execution], only={10, 11, 12})

    assert planner.rewrites == {12: [3, 4]}
    assert planner.counts["already correct"] == 2

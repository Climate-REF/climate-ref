"""Test that the recipes are updated correctly."""

from pathlib import Path

import pandas as pd
import pytest
from climate_ref_esmvaltool import provider
from climate_ref_esmvaltool.diagnostics.base import ESMValToolDiagnostic
from pytest_regressions.file_regression import FileRegressionFixture

from climate_ref.solver import solve_executions
from climate_ref_core.datasets import SourceDatasetType

SKIP = {
    "ozone-zonal",
}

diagnostics = [
    pytest.param(
        diagnostic,
        id=diagnostic.slug,
        marks=pytest.mark.skipif(
            diagnostic.slug in SKIP,
            reason="Missing datasets",
        ),
    )
    for diagnostic in provider.diagnostics()
]


@pytest.fixture(scope="module")
def recipe_catalog(esgf_data_catalog_trimmed):
    # Use the best-populated ensemble member without mutating the shared catalog.
    cmip6 = esgf_data_catalog_trimmed[SourceDatasetType.CMIP6]
    return {**esgf_data_catalog_trimmed, SourceDatasetType.CMIP6: cmip6[cmip6["variant_label"] == "r1i1p1f1"]}


@pytest.mark.parametrize("diagnostic", diagnostics)
def test_write_recipe(
    tmp_path: Path,
    file_regression: FileRegressionFixture,
    recipe_catalog: dict[SourceDatasetType, pd.DataFrame],
    diagnostic: ESMValToolDiagnostic,
) -> None:
    """Test that the recipes are updated correctly."""

    def get_source_types(execution):
        return tuple(sorted(k.value for k in execution.datasets.keys()))

    seen = set()
    for execution in solve_executions(
        data_catalog=recipe_catalog,
        diagnostic=diagnostic,
        provider=diagnostic.provider,
    ):
        if (source_types := get_source_types(execution)) not in seen:
            seen.add(source_types)
            definition = execution.build_execution_definition(output_root=tmp_path)
            definition.output_directory.mkdir(parents=True, exist_ok=True)
            tmp_recipe = diagnostic.write_recipe(definition=definition)
            reference_recipe = (
                Path(__file__).parent
                / "recipes"
                / f"recipe-{diagnostic.slug}-{'-'.join(source_types)}.yml".replace("-", "_")
            )
            encoding = "utf-8"
            file_regression.check(
                tmp_recipe.read_text(encoding),
                encoding=encoding,
                fullpath=reference_recipe,
            )

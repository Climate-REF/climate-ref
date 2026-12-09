import ilamb3
import pandas as pd
from climate_ref_ilamb import provider
from climate_ref_ilamb.standard import ILAMBStandard, _set_ilamb3_options

from climate_ref.solver import solve_executions
from climate_ref_core.dataset_registry import dataset_registry_manager
from climate_ref_core.datasets import DatasetCollection, SourceDatasetType


def test_standard_site(cmip6_data_catalog, definition_factory):
    diagnostic = ILAMBStandard(
        realm="land",
        metric_name="test-site-tas",
        sources={"tas": "ilamb/test/Site/tas.nc"},
        ilamb_registry="ilamb-test",
    )
    diagnostic.provider = provider
    _, ds = next(
        iter(
            cmip6_data_catalog[
                (cmip6_data_catalog["experiment_id"] == "historical")
                & (cmip6_data_catalog["variable_id"] == "tas")
            ].groupby("instance_id")
        )
    )
    definition = definition_factory(
        diagnostic=diagnostic,
        cmip6=DatasetCollection(
            ds,
            "instance_id",
            selector=(
                ("experiment_id", "historical"),
                ("variable_id", "tas"),
                ("source_id", "CanESM5"),
                ("member_id", "r1i1p1f1"),
                ("grid_label", "gn"),
            ),
        ),
    )
    definition.output_directory.mkdir(parents=True, exist_ok=True)

    result = diagnostic.run(definition)

    assert str(result.output_bundle_filename) == "output.json"

    output_bundle_path = definition.output_directory / result.output_bundle_filename

    assert result.successful
    assert output_bundle_path.exists()
    assert output_bundle_path.is_file()

    assert str(result.metric_bundle_filename) == "diagnostic.json"

    metric_bundle_path = definition.output_directory / result.metric_bundle_filename

    assert result.successful
    assert metric_bundle_path.exists()
    assert metric_bundle_path.is_file()


def test_standard_grid(cmip6_data_catalog, definition_factory):
    diagnostic = ILAMBStandard(
        realm="land",
        metric_name="test-grid-gpp",
        sources={"gpp": "ilamb/test/Grid/gpp.nc"},
        relationships={"pr": "ilamb/test/Grid/pr.nc"},
        ilamb_registry="ilamb-test",
    )
    diagnostic.provider = provider
    _, ds = next(
        iter(
            cmip6_data_catalog[
                (cmip6_data_catalog["experiment_id"] == "historical")
                & ((cmip6_data_catalog["variable_id"] == "gpp") | (cmip6_data_catalog["variable_id"] == "pr"))
            ].groupby(["source_id", "member_id", "grid_label"])
        )
    )

    definition = definition_factory(
        diagnostic=diagnostic,
        cmip6=DatasetCollection(
            ds,
            "instance_id",
            selector=(
                ("experiment_id", "historical"),
                ("variable_id", "tas"),
                ("source_id", "CanESM5"),
                ("member_id", "r1i1p1f1"),
                ("grid_label", "gn"),
            ),
        ),
    )
    definition.output_directory.mkdir(parents=True, exist_ok=True)

    result = diagnostic.run(definition)

    assert str(result.output_bundle_filename) == "output.json"

    output_bundle_path = definition.output_directory / result.output_bundle_filename

    assert result.successful
    assert output_bundle_path.exists()
    assert output_bundle_path.is_file()

    assert str(result.metric_bundle_filename) == "diagnostic.json"

    metric_bundle_path = definition.output_directory / result.metric_bundle_filename

    assert result.successful
    assert metric_bundle_path.exists()
    assert metric_bundle_path.is_file()


def test_options():
    _set_ilamb3_options(dataset_registry_manager["ilamb-regions"])
    assert set(["global", "tropical"]).issubset(ilamb3.conf["regions"])


def test_options_without_masks_registry():
    _set_ilamb3_options(None)
    assert ilamb3.conf["regions"] == [None]


def test_expected_executions():
    diagnostic = ILAMBStandard(
        realm="land",
        metric_name="lai-AVH15C1",
        sources={"lai": "ilamb/lai/AVH15C1/lai.nc"},
        region_masks="ilamb-regions",
    )
    diagnostic.provider = provider

    # Only CMIP6 model data: the reference data comes from the ILAMB registry
    data_catalog = {
        SourceDatasetType.CMIP6: pd.DataFrame(
            [
                ["lai", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "gn", "Lmon", "v20191115"],
                ["lai", "ACCESS-ESM1-5", "ssp119", "r1i1p1f1", "mon", "gn", "Lmon", "v20191115"],
                ["lai", "ACCESS-ESM1-5", "historical", "r2i1p1f1", "mon", "gn", "Lmon", "v20191115"],
                ["ts", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "gn", "Amon", "v20191115"],
                ["areacella", "ACCESS-ESM1-5", "fx", "r1i1p1f1", "mon", "gn", "Amon", "v20191115"],
            ],
            columns=(
                "variable_id",
                "source_id",
                "experiment_id",
                "member_id",
                "frequency",
                "grid_label",
                "table_id",
                "version",
            ),
        ),
    }
    executions = list(solve_executions(data_catalog, diagnostic, provider=provider))

    # One execution per historical member, each with its cell areas
    assert len(executions) == 2
    assert all(execution.provider is provider for execution in executions)
    assert [execution.execution_slug() for execution in executions] == [
        "ilamb/lai-avh15c1/cmip6_historical_gn_r1i1p1f1_ACCESS-ESM1-5",
        "ilamb/lai-avh15c1/cmip6_historical_gn_r2i1p1f1_ACCESS-ESM1-5",
    ]
    assert executions[0].datasets[SourceDatasetType.CMIP6].selector == (
        ("experiment_id", "historical"),
        ("grid_label", "gn"),
        ("member_id", "r1i1p1f1"),
        ("source_id", "ACCESS-ESM1-5"),
    )
    assert executions[0].datasets[SourceDatasetType.CMIP6].datasets["variable_id"].tolist() == [
        "lai",
        "areacella",
    ]
    assert executions[0].datasets[SourceDatasetType.CMIP6].datasets["member_id"].tolist() == [
        "r1i1p1f1",
        "r1i1p1f1",
    ]
    # member_id is an optional facet to match, so the r2i1p1f1 member gets the cell areas of r1i1p1f1
    second = executions[1].datasets[SourceDatasetType.CMIP6].datasets
    assert second[["variable_id", "member_id"]].values.tolist() == [
        ["lai", "r2i1p1f1"],
        ["areacella", "r1i1p1f1"],
    ]

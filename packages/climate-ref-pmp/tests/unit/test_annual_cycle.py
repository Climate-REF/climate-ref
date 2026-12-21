import json
from pathlib import Path

import pandas as pd
import pytest
from climate_ref_pmp import AnnualCycle
from climate_ref_pmp import provider as pmp_provider
from climate_ref_pmp.diagnostics.annual_cycle import _transform_results
from climate_ref_pmp.pmp_driver import _get_resource

from climate_ref.solver import solve_executions
from climate_ref_core.catalog import DatasetCollection
from climate_ref_core.datasets import SourceDatasetType
from climate_ref_core.diagnostics import ExecutionDefinition
from climate_ref_core.pycmec.output import CMECOutput


def test_expected_executions():
    diagnostic = AnnualCycle()
    data_catalog = {
        SourceDatasetType.CMIP6: pd.DataFrame(
            [
                ["ts", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "Amon", "gn"],
                ["ts", "ACCESS-ESM1-5", "ssp119", "r1i1p1f1", "mon", "Amon", "gn"],
                ["ts", "ACCESS-ESM1-5", "historical", "r2i1p1f1", "mon", "Amon", "gn"],
                ["pr", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "Amon", "gn"],
                ["ts", "ACCESS-ESM1-5", "historical", "r1i1p1f1", "mon", "Emon", "gn"],
            ],
            columns=(
                "variable_id",
                "source_id",
                "experiment_id",
                "member_id",
                "frequency",
                "table_id",
                "grid_label",
            ),
        ),
        SourceDatasetType.PMPClimatology: pd.DataFrame(
            [["ERA-5", "ts"], ["ERA-5", "pr"], ["GPCP-3-3", "pr"]],
            columns=["source_id", "variable_id"],
        ),
    }
    executions = list(solve_executions(data_catalog, diagnostic, provider=pmp_provider))
    assert len(executions) == 3

    # ts, with the Emon row filtered out
    ts_datasets = executions[0].datasets[SourceDatasetType.CMIP6].datasets
    assert ts_datasets["table_id"].tolist() == ["Amon"]
    assert executions[0].datasets[SourceDatasetType.CMIP6].selector == (
        ("experiment_id", "historical"),
        ("grid_label", "gn"),
        ("member_id", "r1i1p1f1"),
        ("source_id", "ACCESS-ESM1-5"),
        ("variable_id", "ts"),
    )
    assert executions[0].datasets[SourceDatasetType.PMPClimatology].selector == (
        ("source_id", "ERA-5"),
        ("variable_id", "ts"),
    )

    # ts with different member_id
    assert executions[1].datasets[SourceDatasetType.CMIP6].selector == (
        ("experiment_id", "historical"),
        ("grid_label", "gn"),
        ("member_id", "r2i1p1f1"),
        ("source_id", "ACCESS-ESM1-5"),
        ("variable_id", "ts"),
    )
    assert executions[0].datasets[SourceDatasetType.PMPClimatology].selector == (
        ("source_id", "ERA-5"),
        ("variable_id", "ts"),
    )

    # pr
    assert executions[2].datasets[SourceDatasetType.CMIP6].selector == (
        ("experiment_id", "historical"),
        ("grid_label", "gn"),
        ("member_id", "r1i1p1f1"),
        ("source_id", "ACCESS-ESM1-5"),
        ("variable_id", "pr"),
    )
    assert executions[2].datasets[SourceDatasetType.PMPClimatology].selector == (
        ("source_id", "GPCP-3-3"),
        ("variable_id", "pr"),
    )


@pytest.mark.parametrize(
    "variable_id,source_id,member_id",
    [
        ("pr", "ACCESS-ESM1-5", "r1i1p1f1"),
        ("ts", "MPI-ESM1-2-LR", "r2i2p1f1"),
    ],
)
def test_annual_cycle_diagnostic(
    variable_id,
    source_id,
    member_id,
    cmip6_data_catalog,
    obs4mips_data_catalog,
    definition_factory,
    provider,
):
    diagnostic = AnnualCycle()
    diagnostic.provider = provider

    expected_input_filename = cmip6_data_catalog["path"].iloc[0]
    expected_reference_filename = obs4mips_data_catalog["path"].iloc[0]

    definition = definition_factory(
        diagnostic=diagnostic,
        cmip6=DatasetCollection(
            pd.Series(
                {
                    "instance_id": "HadISST",
                    "source_id": source_id,
                    "variable_id": variable_id,
                    "experiment_id": "historical",
                    "member_id": member_id,
                    "path": expected_input_filename,
                }
            )
            .to_frame()
            .T,
            "instance_id",
        ),
        pmp_climatology=DatasetCollection(
            pd.Series(
                {
                    "instance_id": "HadISST",
                    "source_id": "HadISST-1-1",
                    "variable_id": variable_id,
                    "path": expected_reference_filename,
                }
            )
            .to_frame()
            .T,
            "instance_id",
        ),
    )
    # The output directory must exist
    output_dir = definition.output_directory
    parameter_file = _get_resource(
        "climate_ref_pmp.params", "pmp_param_annualcycle_1-clims.py", use_resources=True
    )
    # Pinned to the diagnostic version so reruns produce identical commands
    clim_version = f"v{diagnostic.version}"

    definition.output_directory.mkdir(parents=True)

    result = diagnostic.build_cmds(definition)

    assert len(result) == 2

    # Check the first command
    cmd = result[0]
    assert cmd == [
        "pcmdi_compute_climatologies.py",
        "-p",
        parameter_file,
        "--vars",
        variable_id,
        "--infile",
        str(expected_input_filename),
        "--outfile",
        f"{output_dir}/{variable_id}_{source_id}_historical_{member_id}_clims.nc",
        "--version",
        clim_version,
    ]

    # Check the second command
    parameter_file = _get_resource(
        "climate_ref_pmp.params", "pmp_param_annualcycle_2-metrics.py", use_resources=True
    )
    cmd = result[1]
    assert cmd == [
        "mean_climate_driver.py",
        "-p",
        parameter_file,
        "--vars",
        variable_id,
        "--custom_observations",
        f"{output_dir}/obs_dict.json",
        "--test_data_path",
        str(output_dir),
        "--test_data_set",
        source_id,
        "--realization",
        member_id,
        "--filename_template",
        f"%(variable)_{source_id}_historical_{member_id}_clims.198101-200512.AC.{clim_version}.nc",
        "--metrics_output_path",
        str(output_dir),
        "--cmec",
    ]


def test_diagnostic_execute(mocker, provider):
    diagnostic = AnnualCycle()
    diagnostic.provider = provider

    # Mock the 'run' method of the 'provider' object
    mocked_provider_run = mocker.patch.object(
        provider,
        "run",
        autospec=True,
        spec_set=True,
    )

    diagnostic.build_cmds = mocker.MagicMock(return_value=[["mocked_command1"], ["mocked_command2"]])
    diagnostic.build_execution_result = mocker.MagicMock()

    # Create a mock ExecutionDefinition
    mock_definition = mocker.MagicMock(spec=ExecutionDefinition)
    diagnostic.execute(mock_definition)

    diagnostic.build_cmds.assert_called_once_with(mock_definition)
    assert mocked_provider_run.call_count == 2
    mocked_provider_run.assert_any_call(["mocked_command1"])
    mocked_provider_run.assert_any_call(["mocked_command2"])


def test_build_cmds(solved_definition_factory):
    diagnostic = AnnualCycle()
    diagnostic.provider = pmp_provider

    definition = solved_definition_factory(diagnostic)
    definition.output_directory.mkdir(parents=True, exist_ok=True)

    cmds = diagnostic.build_cmds(definition)

    assert len(cmds) == 2

    assert (definition.output_directory / "obs_dict.json").exists()


def test_transform_results_removes_expected_keys():
    input_data = {
        "DIMENSIONS": {
            "json_structure": ["model", "reference", "rip", "region", "statistic", "season"],
            "model": {"ACCESS-ESM1-5": {}},
            "reference": {"default": {}},
            "rip": {"r1i1p1f1": {}},
            "region": {"global": {}, "NHEX": {}, "SHEX": {}, "TROPICS": {}},
            "statistic": {
                "bias_xy": {},
                "cor_xy": {},
                "mae_xy": {},
                "mean-obs_xy": {},
                "mean_xy": {},
                "rms_devzm": {},
                "rms_xy": {},
                "rms_xyt": {},
                "rms_y": {},
                "rmsc_xy": {},
                "std-obs_xy": {},
                "std-obs_xy_devzm": {},
                "std-obs_xyt": {},
                "std_xy": {},
                "std_xy_devzm": {},
                "std_xyt": {},
            },
            "season": {"ann": {}, "djf": {}, "mam": {}, "jja": {}, "son": {}, "CalendarMonths": {}},
        },
        "json_version": 3.0,
        "RESULTS": {
            "ACCESS-ESM1-5": {
                "default": {
                    "r1i1p1f1": {
                        "global": {
                            "bias_xy": {
                                "ann": 1.55238,
                                "djf": 1.66939,
                                "mam": 1.47425,
                                "jja": 1.47011,
                                "son": 1.59322,
                                "CalendarMonths": [
                                    "1.66806e+00",
                                    "1.62649e+00",
                                    "1.54286e+00",
                                    "1.40157e+00",
                                    "1.48475e+00",
                                    "1.55714e+00",
                                    "1.48418e+00",
                                    "1.36947e+00",
                                    "1.39818e+00",
                                    "1.57127e+00",
                                    "1.80950e+00",
                                    "1.71510e+00",
                                ],
                            },
                        },
                    },
                    "attributes": {"source": "ERA-5"},
                },
                "attributes": {"units": ""},
            }
        },
    }
    expected_output = {
        "DIMENSIONS": {
            "json_structure": ["region", "statistic", "season"],
            "region": {"NHEX": {}, "SHEX": {}, "TROPICS": {}, "global": {}},
            "season": {"ann": {}, "djf": {}, "jja": {}, "mam": {}, "son": {}},
            "statistic": {
                "bias_xy": {},
                "cor_xy": {},
                "mae_xy": {},
                "mean-obs_xy": {},
                "mean_xy": {},
                "rms_devzm": {},
                "rms_xy": {},
                "rms_xyt": {},
                "rms_y": {},
                "rmsc_xy": {},
                "std-obs_xy": {},
                "std-obs_xy_devzm": {},
                "std-obs_xyt": {},
                "std_xy": {},
                "std_xy_devzm": {},
                "std_xyt": {},
            },
        },
        "RESULTS": {
            "global": {
                "bias_xy": {"ann": 1.55238, "djf": 1.66939, "jja": 1.47011, "mam": 1.47425, "son": 1.59322}
            },
        },
        "json_version": 3.0,
    }
    transformed_data, series = _transform_results(input_data)
    assert transformed_data == expected_output

    assert len(series) == 1
    assert series[0].dimensions == {"region": "global", "statistic": "bias_xy"}
    assert series[0].index_name == "month_number"
    assert series[0].index == list(range(1, 13))
    assert series[0].values[0] == pytest.approx(1.66806)
    assert series[0].values[-1] == pytest.approx(1.71510)


def test_transform_results_empty_results_and_dimensions():
    input_data = {
        "RESULTS": {},
        "DIMENSIONS": {"json_structure": []},
    }
    with pytest.raises(ValueError, match="'model' is not in list"):
        _transform_results(input_data)


def test_build_execution_result_registers_climatologies(mocker, solved_definition_factory):
    diagnostic = AnnualCycle()
    diagnostic.provider = pmp_provider
    definition = solved_definition_factory(diagnostic)
    output_dir = definition.output_directory
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = definition.datasets[SourceDatasetType.CMIP6].datasets
    variable_id = datasets["variable_id"].unique()[0]
    source_id = datasets["source_id"].unique()[0]
    stem = f"{variable_id}_{source_id}_historical_r1i1p1f1_clims.198101-200512"

    cmec_file = output_dir / "results_cmec.json"
    cmec_file.write_text(
        json.dumps(
            {
                "DIMENSIONS": {
                    "json_structure": ["region", "statistic"],
                    "region": {"global": {}},
                    "statistic": {"rmse": {}},
                },
                "RESULTS": {"global": {"rmse": 1.0}},
                "provenance": {},
            }
        )
    )
    mocker.patch(
        "climate_ref_pmp.diagnostics.annual_cycle.transform_results_files", return_value=([cmec_file], [])
    )
    files = [
        f"{stem}.AC.v5.png",
        *(f"{stem}.{period}.v5.nc" for period in ("AC", "DJF", "JJA", "MAM", "SON")),
        f"{variable_id}/{variable_id}_{source_id}_r1i1p1f1_interpolated_regrid2_global_AC_basicTest.png",
    ]
    for name in files:
        (output_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (output_dir / name).touch()

    result = diagnostic.build_execution_result(definition)

    output = CMECOutput.load_from_json(result.to_output_path(result.output_bundle_filename))
    assert sorted(output.plots) == sorted(Path(name).name for name in files if name.endswith(".png"))
    assert sorted(output.data) == sorted(name for name in files if name.endswith(".nc"))

    climatology_plot = output.plots[f"{stem}.AC.v5.png"]
    assert climatology_plot.long_name == "Model climatology"
    assert climatology_plot.dimensions["source_id"] == source_id
    assert "reference_source_id" not in climatology_plot.dimensions
    assert "season" not in output.data[f"{stem}.AC.v5.nc"].dimensions
    assert output.data[f"{stem}.DJF.v5.nc"].dimensions["season"] == "djf"
    assert output.data[f"{stem}.DJF.v5.nc"].long_name == "Model DJF climatology"

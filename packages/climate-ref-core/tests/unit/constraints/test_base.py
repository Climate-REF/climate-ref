import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from climate_ref_core import constraints
from climate_ref_core.constraints import (
    AddSupplementaryDataset,
    ExplainingConstraint,
    GroupConstraint,
    RequireFacets,
    apply_constraint,
)
from climate_ref_core.exceptions import ConstraintRuleError


@pytest.fixture
def data_catalog():
    return pd.DataFrame(
        {
            "variable": ["tas", "pr", "rsut", "tas", "tas"],
            "source_id": ["CESM2", "CESM2", "CESM2", "ACCESS", "CAS"],
            "path": ["tas_CESM2.nc", "pr_CESM2.nc", "rsut_CESM2.nc", "tas_ACCESS.nc", "tas_CAS.nc"],
        }
    )


def test_apply_constraint_operation(data_catalog):
    #  operation that appends the "rsut" variable to the group
    class ExampleOperation(GroupConstraint):
        def apply(self, group: pd.DataFrame, data_catalog: pd.DataFrame) -> pd.DataFrame:
            return pd.concat([group, data_catalog[data_catalog["variable"] == "rsut"]])

    result = apply_constraint(
        data_catalog[data_catalog["variable"] == "tas"],
        ExampleOperation(),
        data_catalog,
    )

    assert_frame_equal(
        result,
        pd.DataFrame(
            {
                "variable": ["tas", "tas", "tas", "rsut"],
                "source_id": ["CESM2", "ACCESS", "CAS", "CESM2"],
                "path": ["tas_CESM2.nc", "tas_ACCESS.nc", "tas_CAS.nc", "rsut_CESM2.nc"],
            },
            index=[0, 3, 4, 2],
        ),
    )


class _Apply:
    def __init__(self, function):
        self.apply = function


def _edit_in_place(group, catalog):
    group["variable"] = "new"
    return group


def _edit_catalog_in_place(group, catalog):
    catalog.loc[:, "variable"] = "new"
    return catalog.iloc[:1]


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (_edit_in_place, r"changed \['variable'\] for tas_CESM2.nc"),
        (_edit_catalog_in_place, r"changed \['variable'\] for tas_CESM2.nc"),
        (lambda group, catalog: group.assign(source_id="other"), r"changed \['source_id'\]"),
        (lambda group, catalog: group.drop(columns="source_id"), r"changed \['source_id'\]"),
        (lambda group, catalog: group.assign(extra=1), r"added columns .*\['extra'\]"),
        (lambda group, catalog: group.assign(path="made_up.nc"), "not in the data catalog: made_up.nc"),
        (lambda group, catalog: group.iloc[::-1].reset_index(drop=True), "changed the row label of"),
        (lambda group, catalog: catalog.iloc[2:].reset_index(drop=True), "changed the row label of"),
        (lambda group, catalog: None, "must return a DataFrame, not NoneType"),
    ],
    ids=[
        "edit group",
        "edit catalog",
        "change",
        "drop column",
        "add column",
        "made up",
        "relabel group",
        "relabel catalog",
        "no frame",
    ],
)
def test_constraint_that_breaks_a_rule_is_rejected(data_catalog, function, message):
    original = data_catalog.copy()
    group = data_catalog.iloc[:2]
    with pytest.raises(ConstraintRuleError, match=f"_Apply .*{message}"):
        apply_constraint(group, _Apply(function), data_catalog)
    assert_frame_equal(data_catalog, original)
    assert_frame_equal(group, original.iloc[:2])


def test_constraint_cannot_drop_every_column(data_catalog):
    drop_all = _Apply(lambda group, catalog: group[[]])
    with pytest.raises(ConstraintRuleError, match="_Apply removed every column"):
        apply_constraint(data_catalog, drop_all, data_catalog)


@pytest.mark.parametrize("has_instance_id", [True, False], ids=["dataset and path", "path"])
def test_constraint_cannot_repeat_a_file(data_catalog, has_instance_id):
    if has_instance_id:
        data_catalog = data_catalog.assign(instance_id=data_catalog["path"] + ".v1")
    repeat = _Apply(lambda group, catalog: pd.concat([group, catalog]))
    with pytest.raises(ConstraintRuleError, match=r"same file more than once: tas_CESM2.nc"):
        apply_constraint(data_catalog.iloc[:1], repeat, data_catalog)


@pytest.mark.parametrize(
    "function",
    [
        lambda group, catalog: group,
        lambda group, catalog: group.iloc[::-1],
        lambda group, catalog: catalog.iloc[2:],
        lambda group, catalog: pd.concat([group.dropna(axis="columns", how="all"), catalog.iloc[2:]]),
    ],
    ids=["keep", "reorder", "replace from catalog", "drop empty columns and add"],
)
def test_constraint_may_select_and_add_catalog_rows(data_catalog, function):
    data_catalog = data_catalog.assign(calendar=[None, None, "noleap", "noleap", "noleap"], empty=np.nan)
    assert apply_constraint(data_catalog.iloc[:2], _Apply(function), data_catalog) is not None


def test_constraint_may_return_catalog_metadata_older_than_the_group():
    catalog = pd.DataFrame({"path": ["a.nc", "b.nc"], "calendar": [None, None]})
    group = catalog.iloc[:1].assign(calendar="noleap")
    result = apply_constraint(group, _Apply(lambda group, catalog: catalog), catalog)
    assert_frame_equal(result, catalog)


def test_apply_constraint_empty():
    assert (
        apply_constraint(
            pd.DataFrame({"variable_id": [], "path": []}),
            RequireFacets(dimension="variable_id", required_facets=["tas", "pr"]),
            pd.DataFrame({"variable_id": [], "path": []}),
        )
        is None
    )


def test_apply_constraint_validate(data_catalog):
    result = apply_constraint(
        data_catalog,
        RequireFacets(dimension="variable", required_facets=["tas", "pr"]),
        pd.DataFrame(),
    )
    assert_frame_equal(result, data_catalog)


def test_apply_constraint_validate_invalid(data_catalog):
    assert (
        apply_constraint(
            data_catalog,
            RequireFacets(dimension="variable", required_facets=["missing", "pr"]),
            pd.DataFrame(),
        )
        is None
    )


def test_every_public_constraint_explains_its_rejections():
    public = [getattr(constraints, name) for name in constraints.__all__]
    built_in = [
        item
        for item in public
        if hasattr(item, "apply") and item not in (GroupConstraint, ExplainingConstraint)
    ]
    assert built_in
    for constraint_type in built_in:
        assert issubclass(constraint_type, ExplainingConstraint)
        assert constraint_type.apply is ExplainingConstraint.apply


@pytest.mark.parametrize("identity", [["instance_id", "path"], ["path"]], ids=["dataset and path", "path"])
def test_supplementary_dataset_that_is_already_selected_is_not_repeated(identity):
    catalog = pd.DataFrame(
        {
            "instance_id": ["tas.v1", "areacella.v1"],
            "path": ["tas.nc", "areacella.nc"],
            "source_id": "CESM2",
            "variable_id": ["tas", "areacella"],
        }
    )[[*identity, "source_id", "variable_id"]]
    constraint = AddSupplementaryDataset({"variable_id": "areacella"}, ("source_id",), ())
    assert_frame_equal(apply_constraint(catalog, constraint, catalog), catalog)
    assert_frame_equal(apply_constraint(catalog.iloc[:1], constraint, catalog), catalog)

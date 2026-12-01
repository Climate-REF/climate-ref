"""Tests for the migration that adds the citation tables and the citation keys of ingested datasets."""

import sqlalchemy as sa
from alembic import command

from climate_ref.citations.keys import dataset_citation_keys
from climate_ref.database import Database
from climate_ref_core.source_types import SourceDatasetType

_PREVIOUS_REVISION = "42598155c23b"
_THIS_REVISION = "bfb3d25a5078"
_TABLES = ("citation", "dataset_citation", "execution_citation")

_REFERENCE_COLUMNS = {
    "frequency": "mon",
    "grid": "native",
    "grid_label": "gn",
    "long_name": "Test",
    "nominal_resolution": "250 km",
    "realm": "atmos",
    "product": "observations",
    "source_type": "satellite",
    "units": "K",
    "variable_id": "tas",
    "variant_label": "v1",
    "vertical_levels": 1,
    "source_version_number": "1",
    "version": "v20250101",
}


def _insert(conn, metadata, dataset_type, slug, table_name, **columns):
    dataset = sa.Table("dataset", metadata, autoload_with=conn)
    base_id = conn.execute(
        dataset.insert().values(slug=slug, dataset_type=dataset_type.name, finalised=True)
    ).inserted_primary_key[0]
    table = sa.Table(table_name, metadata, autoload_with=conn)
    conn.execute(table.insert().values(id=base_id, instance_id=slug, **columns))
    return base_id


def _insert_fixture_rows(bind):
    """Datasets of every type, as they were ingested before citations existed."""
    metadata = sa.MetaData()
    ids = {}
    with bind.begin() as conn:
        ids["cmip7"] = _insert(
            conn,
            metadata,
            SourceDatasetType.CMIP7,
            "CMIP7.CMIP.UKNCSP.UKCM2-0-LL.piControl.r1i1p1f1.glb.mon.tas.tavg-h2m-hxy-u.gn.v20251101",
            "cmip7_dataset",
            activity_id="CMIP",
            institution_id="UKNCSP",
            source_id="UKCM2-0-LL",
            experiment_id="piControl",
            variant_label="r1i1p1f1",
            variable_id="tas",
            grid_label="gn",
            frequency="mon",
            region="glb",
            branding_suffix="tavg-h2m-hxy-u",
            version="v20251101",
            mip_era="CMIP7",
        )
        for name, activity in (("cmip6_multi", "C4MIP CDRMIP"), ("cmip6_single", "C4MIP")):
            ids[name] = _insert(
                conn,
                metadata,
                SourceDatasetType.CMIP6,
                f"CMIP6.C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2.r1i1p1f1.Amon.tas.gn.{name}",
                "cmip6_dataset",
                activity_id=activity,
                institution_id="MPI-M",
                source_id="MPI-ESM1-2-LR",
                experiment_id="esm-1pctCO2",
                member_id="r1i1p1f1",
                table_id="Amon",
                variable_id="tas",
                grid_label="gn",
                variant_label="r1i1p1f1",
                version=name,
            )
        for name, dataset_type, table_name, source_id in (
            ("obs4mips", SourceDatasetType.obs4MIPs, "obs4mips_dataset", "CERES-EBAF-4-2"),
            ("obs4ref", SourceDatasetType.obs4REF, "obs4ref_dataset", "HadISST-1-1"),
            ("pmp", SourceDatasetType.PMPClimatology, "pmp_climatology_dataset", "ERA-5"),
        ):
            ids[name] = _insert(
                conn,
                metadata,
                dataset_type,
                f"{name}.{source_id}",
                table_name,
                activity_id="obs4MIPs",
                institution_id="X",
                source_id=source_id,
                **_REFERENCE_COLUMNS,
            )
        ids["esmvaltool"] = _insert(
            conn,
            metadata,
            SourceDatasetType.ESMValToolReference,
            "esmvaltool-reference.native6.ERA5.mon.tas.v1",
            "esmvaltool_reference_dataset",
            project="native6",
            source_id="ERA5",
            variable_id="tas",
            frequency="mon",
            version="v1",
        )
    return ids


def _links(bind):
    metadata = sa.MetaData()
    citation = sa.Table("citation", metadata, autoload_with=bind)
    link = sa.Table("dataset_citation", metadata, autoload_with=bind)
    with bind.connect() as conn:
        rows = conn.execute(
            sa.select(link.c.dataset_id, citation.c.key, citation.c.kind, citation.c.resolved_at).join(
                citation, citation.c.id == link.c.citation_id
            )
        ).all()
    links: dict[int, list[tuple[str, str]]] = {}
    for dataset_id, key, kind, resolved_at in rows:
        assert resolved_at is None
        links.setdefault(dataset_id, []).append((key, kind))
    return {dataset_id: sorted(keys) for dataset_id, keys in links.items()}


def test_upgrade_backfills_and_downgrade_drops(db: Database, config) -> None:
    alembic_cfg = db.alembic_config(config)
    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)
    bind = db._engine
    assert not set(_TABLES) & set(sa.inspect(bind).get_table_names())
    ids = _insert_fixture_rows(bind)

    command.upgrade(alembic_cfg, _THIS_REVISION)

    links = _links(bind)
    assert links[ids["cmip7"]] == [("cmip7:CMIP.UKNCSP.UKCM2-0-LL.piControl", "model-data")]
    assert links[ids["cmip6_multi"]] == [
        ("cmip6:C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2", "model-data"),
        ("cmip6:CDRMIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2", "model-data"),
    ]
    # Datasets with the same key share one citation
    assert links[ids["cmip6_single"]] == [("cmip6:C4MIP.MPI-M.MPI-ESM1-2-LR.esm-1pctCO2", "model-data")]
    assert links[ids["obs4mips"]] == [("obs:CERES-EBAF-4-2", "reference-data")]
    assert links[ids["obs4ref"]] == [("obs:HadISST-1-1", "reference-data")]
    assert links[ids["pmp"]] == [("obs:ERA-5", "reference-data")]
    assert links[ids["esmvaltool"]] == [("esmvaltool-obs:native6.ERA5", "reference-data")]
    with bind.connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM citation")).scalar_one() == 7
    # The migration computes the same keys as the adapters do at ingest
    assert (
        dataset_citation_keys(
            SourceDatasetType.CMIP6,
            {
                "activity_id": "C4MIP CDRMIP",
                "institution_id": "MPI-M",
                "source_id": "MPI-ESM1-2-LR",
                "experiment_id": "esm-1pctCO2",
            },
        )
        == links[ids["cmip6_multi"]]
    )

    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)

    assert not set(_TABLES) & set(sa.inspect(bind).get_table_names())

    # Clean out the fixture rows, then restore head for the fixture teardown
    metadata = sa.MetaData()
    with bind.begin() as conn:
        for table_name in (
            "cmip7_dataset",
            "cmip6_dataset",
            "obs4mips_dataset",
            "obs4ref_dataset",
            "pmp_climatology_dataset",
            "esmvaltool_reference_dataset",
            "dataset",
        ):
            conn.execute(sa.Table(table_name, metadata, autoload_with=conn).delete())
    command.upgrade(alembic_cfg, "head")
    assert set(_TABLES) <= set(sa.inspect(bind).get_table_names())


def test_upgrade_of_an_empty_database(db: Database, config) -> None:
    alembic_cfg = db.alembic_config(config)
    command.downgrade(alembic_cfg, _PREVIOUS_REVISION)

    command.upgrade(alembic_cfg, "head")

    with db._engine.connect() as conn:
        assert conn.execute(sa.text("SELECT count(*) FROM citation")).scalar_one() == 0

"""
Natural Earth shapefiles for the maps that diagnostics draw with cartopy

Cartopy downloads a shapefile the first time a plot uses it, which fails on a compute node without internet.
Providers call `fetch_natural_earth` during setup instead,
and point cartopy at `natural_earth_data_dir` when they run.
"""

import io
import pathlib
import tempfile
import zipfile

import requests
from loguru import logger

from climate_ref_core.data import resolve_cache_dir

NATURAL_EARTH_URL = "https://naturalearth.s3.amazonaws.com/{resolution}_{category}/ne_{resolution}_{name}.zip"

_RESOLUTIONS = ("50m", "110m")
_SHAPEFILES = (
    ("physical", "coastline"),
    ("physical", "lakes"),
    ("physical", "land"),
    ("physical", "ocean"),
    ("physical", "rivers_lake_centerlines"),
    ("cultural", "admin_0_countries"),
    ("cultural", "admin_0_boundary_lines_land"),
    ("cultural", "admin_1_states_provinces"),
    ("cultural", "admin_1_states_provinces_lakes"),
)


def natural_earth_data_dir() -> pathlib.Path:
    """
    Get the directory that holds the shapefiles, in the layout cartopy expects

    Returns
    -------
    :
        A value for cartopy's ``CARTOPY_DATA_DIR`` environment variable
    """
    return resolve_cache_dir("cartopy")


def fetch_natural_earth() -> None:
    """
    Download the Natural Earth shapefiles that are not cached yet
    """
    for resolution in _RESOLUTIONS:
        for category, name in _SHAPEFILES:
            stem = f"ne_{resolution}_{name}"
            target = natural_earth_data_dir() / "shapefiles" / "natural_earth" / category
            if (target / f"{stem}.shp").exists():
                continue

            logger.info(f"Fetching Natural Earth shapefile {stem}")
            url = NATURAL_EARTH_URL.format(resolution=resolution, category=category, name=name)
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            target.mkdir(parents=True, exist_ok=True)
            with (
                zipfile.ZipFile(io.BytesIO(response.content)) as archive,
                tempfile.TemporaryDirectory(dir=target) as extracted,
            ):
                archive.extractall(extracted)
                # The .shp marks a complete shapefile, so it is moved last
                for file in sorted(
                    pathlib.Path(extracted).glob(f"{stem}.???"), key=lambda file: file.suffix == ".shp"
                ):
                    file.replace(target / file.name)

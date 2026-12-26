import io
import pathlib
import zipfile

import pytest
import requests

from climate_ref_core import natural_earth
from climate_ref_core.natural_earth import fetch_natural_earth, natural_earth_data_dir


@pytest.fixture
def requested_urls(mocker, monkeypatch, tmp_path):
    monkeypatch.setenv("REF_DATASET_CACHE_DIR", str(tmp_path))
    urls = []

    def get(url, timeout):
        urls.append(url)
        stem = url.rsplit("/", 1)[1].removesuffix(".zip")
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            for member in (f"{stem}.shp", f"{stem}.dbf", f"{stem}.README.html"):
                archive.writestr(member, member)
        return mocker.Mock(content=content.getvalue())

    mocker.patch.object(natural_earth.requests, "get", side_effect=get)
    return urls


def test_fetch_natural_earth(requested_urls, tmp_path):
    assert natural_earth_data_dir() == tmp_path / "cartopy"

    fetch_natural_earth()

    assert "https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_coastline.zip" in requested_urls
    physical = tmp_path / "cartopy" / "shapefiles" / "natural_earth" / "physical"
    assert (physical / "ne_50m_coastline.shp").exists()
    assert (physical / "ne_110m_land.dbf").exists()
    assert not list(physical.glob("*.html"))


def test_fetch_natural_earth_skips_cached(requested_urls):
    fetch_natural_earth()
    requested_urls.clear()

    fetch_natural_earth()

    assert requested_urls == []


def test_fetch_natural_earth_retries_after_a_failed_extraction(requested_urls, monkeypatch, tmp_path):
    def fail_part_way(self, path):
        (pathlib.Path(path) / "ne_50m_coastline.shp").write_text("partial")
        raise zipfile.BadZipFile("Bad CRC-32")

    with monkeypatch.context() as patch, pytest.raises(zipfile.BadZipFile):
        patch.setattr(zipfile.ZipFile, "extractall", fail_part_way)
        fetch_natural_earth()

    fetch_natural_earth()

    physical = tmp_path / "cartopy" / "shapefiles" / "natural_earth" / "physical"
    assert (physical / "ne_50m_coastline.shp").read_text() == "ne_50m_coastline.shp"
    assert not [path for path in physical.iterdir() if path.is_dir()]


def test_fetch_natural_earth_reports_a_failed_download(requested_urls, mocker):
    response = mocker.Mock()
    response.raise_for_status.side_effect = requests.HTTPError("503")
    mocker.patch.object(natural_earth.requests, "get", return_value=response)

    with pytest.raises(requests.HTTPError):
        fetch_natural_earth()

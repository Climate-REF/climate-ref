"""
Re-useable fixtures etc. for tests that are shared across the whole project

See https://docs.pytest.org/en/7.1.x/reference/fixtures.html#conftest-py-sharing-fixtures-across-multiple-files

All shared fixtures are defined in ``climate_ref.conftest_plugin`` and are
auto-discovered via the ``pytest11`` entry point (registered as ``climate_ref``).
"""

pytest_plugins = ("celery.contrib.pytest",)


def pytest_collection_modifyitems(config, items):
    """Start expensive catalog solves early in the file-scheduled test run."""
    if not hasattr(config, "workerinput") or config.getoption("loadscopereorder", default=True):
        return
    # A single fixture can cost more than hundreds of unit tests. Keep each
    # file in collection order so module-scoped fixtures still run just once.
    catalog_files = {item.path for item in items if "esgf_solve_catalog" in getattr(item, "fixturenames", ())}
    items.sort(key=lambda item: item.path not in catalog_files)

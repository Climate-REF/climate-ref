"""
Shared utilities for reading NetCDF metadata using netCDF4 directly.

These functions avoid the overhead of xarray for metadata-only reads,
providing significant speedup per file by skipping Store construction,
dask array creation, and full CF time decoding.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import cftime

from climate_ref_core.citations import normalise_doi

if TYPE_CHECKING:
    import netCDF4

VERTICAL_DIM_NAMES = ("lev", "plev", "olevel", "height", "depth", "level", "altitude")

CITATION_ATTRIBUTES = ("doi", "references", "reference")
"""
Global attributes that name a file's citation, in the order they are read by :func:`read_citation_doi`.

obs4MIPs and obs4REF files have ``doi`` (sometimes ``N/A``) and ``references``,
ESMValTool's reformatted observations ``reference``, such as ``doi:10.1175/JCLI-D-17-0208.1``.
"""

_DOI_PATTERN = re.compile(r"(?<![\w.])10\.\d{4,9}/[^\s\"']+")
"""
A DOI in free text: ``10.<registrant>/<suffix>``, up to the next space or quote.

This also finds the DOI in ``doi:10.…``, ``https://doi.org/10.…`` and ``http://dx.doi.org/10.…``.
The suffix may hold any printable character, as in ``10.1175/1520-0477(1997)078<2539:GPAYMA>2.0.CO;2``,
so punctuation that ends the sentence is removed afterwards (:func:`find_doi`).
"""

_TRAILING = ".,;:"
"""Punctuation that ends a DOI's sentence rather than the DOI."""

_BRACKETS = {")": "(", "]": "[", "}": "{", ">": "<"}
"""Closing brackets, which end a DOI only when the DOI does not open them."""


def read_global_attrs(ds: netCDF4.Dataset, keys: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """
    Read global attributes from a netCDF4 Dataset

    Parameters
    ----------
    ds
        Open netCDF4 Dataset
    keys
        Attribute names to read

    Returns
    -------
    :
        Dictionary mapping attribute names to values (None if missing)
    """
    return {key: getattr(ds, key, None) for key in keys}


def read_mandatory_attr(ds: netCDF4.Dataset, key: str) -> Any:
    """
    Read a mandatory global attribute from a netCDF4 Dataset, ensuring it is present and non-empty.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset
    key
        Attribute name to read

    Returns
    -------
    :
        Value of the attribute

    Raises
    ------
    ValueError
        If the attribute is missing or empty
    """
    if not hasattr(ds, key) or getattr(ds, key) in (None, ""):
        raise ValueError(f"Missing mandatory attribute: {key}")
    return getattr(ds, key)


def read_tracking_id(ds: netCDF4.Dataset) -> str | None:
    """
    Read a file's ``tracking_id`` global attribute, if it has one.

    CMIP6 and obs4MIPs require the attribute, but files prepared outside the ESGF publication
    workflow can lack it, so it is optional here.
    The value is stored as written, usually ``hdl:<prefix>/<uuid>``.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset

    Returns
    -------
    :
        The tracking id without surrounding whitespace, or None if it is missing, empty or not text
    """
    value = getattr(ds, "tracking_id", None)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def find_doi(text: object) -> str | None:
    """
    Find the first DOI in free text, such as a file's ``references`` attribute.

    Parameters
    ----------
    text
        The text, which may be missing or not text

    Returns
    -------
    :
        The DOI, normalised (lowercase, without a resolver),
        or None if the text holds none, such as ``N/A`` or a reference without a DOI

    Examples
    --------
    >>> find_doi("Huffman 1997, http://dx.doi.org/10.1175/1520-0477(1997)078<0005:TGPCPG>2.0.CO;2; Adler")
    '10.1175/1520-0477(1997)078<0005:tgpcpg>2.0.co;2'
    >>> find_doi("doi:https://doi.org/10.1029/2019JD032361")
    '10.1029/2019jd032361'
    >>> find_doi("Clim Dyn 38, 1521-1543 (2012). https://doi.org/10.1007/s00382-011-1115-0, Praveen")
    '10.1007/s00382-011-1115-0'
    >>> find_doi("(see https://doi.org/10.5194/bg-14-4101-2017).")
    '10.5194/bg-14-4101-2017'
    >>> find_doi("N/A") is None
    True
    """
    if not isinstance(text, str):
        return None
    match = _DOI_PATTERN.search(text)
    if match is None:
        return None
    doi = match.group(0)
    while doi:
        last = doi[-1]
        if last in _TRAILING or (last in _BRACKETS and doi.count(_BRACKETS[last]) < doi.count(last)):
            doi = doi[:-1]
        else:
            break
    return normalise_doi(unquote(doi))


def read_citation_doi(ds: netCDF4.Dataset) -> str | None:
    """
    Read the DOI a file gives for its citation, if it gives one.

    The ``doi`` attribute is read first, then ``references`` and ``reference``
    (:data:`CITATION_ATTRIBUTES`), and the first DOI found in them is returned (:func:`find_doi`),
    so a ``doi`` of ``N/A`` falls back to a DOI in ``references``.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset

    Returns
    -------
    :
        The DOI, normalised, or None if the file names none
    """
    for name in CITATION_ATTRIBUTES:
        doi = find_doi(getattr(ds, name, None))
        if doi is not None:
            return doi
    return None


def read_variable_attrs(
    ds: netCDF4.Dataset,
    variable_id: str,
    attr_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """
    Read attributes from a specific variable in a netCDF4 Dataset

    Parameters
    ----------
    ds
        Open netCDF4 Dataset
    variable_id
        Name of the variable to read attributes from
    attr_names
        Attribute names to read

    Returns
    -------
    :
        Dictionary mapping attribute names to values (None if missing or variable not found)
    """
    if variable_id and variable_id in ds.variables:
        var = ds.variables[variable_id]
        return {attr: getattr(var, attr, None) for attr in attr_names}
    return {attr: None for attr in attr_names}


def read_vertical_levels(ds: netCDF4.Dataset) -> int:
    """
    Count the number of vertical levels in a netCDF4 Dataset

    Checks known vertical dimension names and returns the size of the first match.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset

    Returns
    -------
    :
        Number of vertical levels (defaults to 1 if no vertical dimension found)
    """
    for dim_name in VERTICAL_DIM_NAMES:
        if dim_name in ds.dimensions:
            return len(ds.dimensions[dim_name])
    return 1


def read_time_bounds(ds: netCDF4.Dataset) -> tuple[str | None, str | None]:
    """
    Read the first and last time values from a netCDF4 Dataset

    Reads only two raw numeric values and decodes them with ``cftime.num2date``,
    matching xarray's CF time decoding output exactly.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset

    Returns
    -------
    :
        Tuple of (start_time, end_time) as strings, or (None, None) if no time variable
        or time dimension is empty
    """
    if "time" not in ds.variables:
        return None, None

    time_var = ds.variables["time"]
    n = len(time_var)
    if n == 0:
        return None, None

    units = getattr(time_var, "units", None)
    calendar = getattr(time_var, "calendar", "standard")

    if not units:
        return None, None

    times = cftime.num2date([time_var[0], time_var[-1]], units, calendar)
    return str(times[0]), str(times[1])


def read_time_metadata(ds: netCDF4.Dataset) -> tuple[str | None, str | None]:
    """
    Read time encoding metadata from a netCDF4 Dataset.

    Parameters
    ----------
    ds
        Open netCDF4 Dataset

    Returns
    -------
    :
        Tuple of (time_units, calendar). Returns (None, None) if no time variable.
    """
    if "time" not in ds.variables:
        return None, None

    time_var = ds.variables["time"]
    units = getattr(time_var, "units", None)
    calendar = getattr(time_var, "calendar", "standard")
    return units, calendar

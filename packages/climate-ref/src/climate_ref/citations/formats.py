"""
Writing citations as BibTeX and CSL-JSON.
"""

import re
from collections.abc import Mapping
from typing import Any

from climate_ref_core.citations import split_bibtex

__all__ = [
    "csl_to_bibtex",
    "with_entry_key",
]

_ENTRY_KEY = re.compile(r"^(@\s*[A-Za-z]+\s*\{)\s*[^\s,{}]*\s*,")


def csl_to_bibtex(key: str, csl: Mapping[str, Any], entry_type: str = "misc") -> str:
    """
    Write a CSL-JSON item as a BibTeX entry, for works that have no BibTeX of their own.

    Parameters
    ----------
    key
        Key of the entry
    csl
        The item
    entry_type
        Type of the entry
    """
    fields: list[tuple[str, str]] = []
    if csl.get("title"):
        fields.append(("title", str(csl["title"])))
    names = [
        f"{author['family']}, {author['given']}" if author.get("given") else str(author.get("family"))
        for author in csl.get("author", ())
        if author.get("family")
    ]
    if names:
        fields.append(("author", " and ".join(names)))
    if csl.get("publisher"):
        fields.append(("publisher", str(csl["publisher"])))
    date_parts = (csl.get("issued") or {}).get("date-parts") or [[]]
    if date_parts[0]:
        fields.append(("year", str(date_parts[0][0])))
    for field, name in (("version", "version"), ("DOI", "doi"), ("URL", "url")):
        if csl.get(field):
            fields.append((name, str(csl[field])))
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields)
    return f"@{entry_type}{{{key},\n{body}\n}}"


def with_entry_key(bibtex: str, key: str) -> str:
    r"""
    Return the first entry of BibTeX with its key replaced.

    BibTeX from different sources can use the same key for different works, such as ``Lee_2024``,
    so an export gives every entry the key the REF stores it under.

    Examples
    --------
    >>> with_entry_key("@article{Lee_2024,\n  year = {2024}\n}", "doi:10.5194/gmd-17-3919-2024")
    '@article{doi:10.5194/gmd-17-3919-2024,\n  year = {2024}\n}'
    """
    entries = split_bibtex(bibtex)
    if not entries:
        raise ValueError(f"Not a BibTeX entry: {bibtex[:60]!r}")
    return _ENTRY_KEY.sub(lambda match: f"{match.group(1)}{key},", entries[0], count=1)

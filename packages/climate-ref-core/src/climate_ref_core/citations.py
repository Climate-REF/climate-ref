"""
BibTeX citations of the work behind an execution's outputs.

Each successful execution writes :data:`CITATIONS_FILE` into its output directory,
next to its PROV document (see [climate_ref_core.provenance]).
The output bundle names it in its provenance block under ``citations``.
It holds:

- the software that produced the data, at the versions that ran,
  as ``@software`` entries keyed ``software:<name>==<version>``;
  when no logged step produced data, the wrapper package and climate-ref that built the result
  (see [ExecutionProvenance.cited][climate_ref_core.provenance.ExecutionProvenance.cited]).
  Each names the software's own DOI, if known, as its ``url`` (see :meth:`CitationEntry.for_software`)
- the entries the provider passes to
  [build_from_output_bundle][climate_ref_core.diagnostics.ExecutionResult.build_from_output_bundle]
  as ``citations=``, the only way a provider passes citations:
  the papers describing its tool and methods (``CitationEntry.from_doi(doi, METHOD)``),
  the references that a tool reports itself,
  and the DOIs of the software it runs, as entries without a version
  (``CitationEntry.for_software("<name>", doi=...)``),
  which are not cited themselves but give their DOI to the credited versions of that software.
  The REF's own software, climate-ref and its provider wrappers ``climate-ref-<provider>``,
  gets the REF's DOI from here.

Each entry says what kind of work it credits in the REF-specific field ``refkind``,
one of :data:`CITATION_KINDS`.
The input datasets are not cited here: the REF knows them from the database,
and cites them from there.

The worker writes the file without network access.
The REF looks up the details of DOIs and other identifiers later (``ref citations resolve``).

Entries are split with a regular expression on ``@type{key,`` and their fields are read with another,
so no BibTeX library is needed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from attrs import frozen

__all__ = [
    "CITATIONS_FILE",
    "CITATION_KINDS",
    "KIND_FIELD",
    "METHOD",
    "MODEL_DATA",
    "REFERENCE_DATA",
    "SOFTWARE",
    "CitationEntry",
    "bibtex_field",
    "doi_key",
    "merge_citations",
    "normalise_doi",
    "parse_citations",
    "read_citations",
    "set_bibtex_field",
    "software_key",
    "split_bibtex",
    "without_esgf_data",
]

CITATIONS_FILE = "citations.bib"
"""File in the output directory that holds the execution's citations as BibTeX."""

KIND_FIELD = "refkind"
"""BibTeX field that holds the kind of an entry."""

MODEL_DATA = "model-data"
"""Kind of a citation of model output, such as a CMIP6 or CMIP7 dataset."""

REFERENCE_DATA = "reference-data"
"""Kind of a citation of reference data, such as an observational dataset."""

SOFTWARE = "software"
"""Kind of a citation of software that produced data."""

METHOD = "method"
"""Kind of a citation of a paper that describes a method or a tool."""

CITATION_KINDS: tuple[str, ...] = (SOFTWARE, METHOD, MODEL_DATA, REFERENCE_DATA)
"""Every kind of citation, in the order they are listed."""

_REF_SOFTWARE = "climate-ref"
"""Name of the REF's own software; its provider wrappers are named ``climate-ref-<provider>``."""

_REF_SOFTWARE_DOI = "10.5281/zenodo.15103441"
"""
The REF's software DOI, the concept DOI of climate-ref on Zenodo.

It is cited for climate-ref and for every provider wrapper ``climate-ref-<provider>``,
which are released together from one repository, so a release of climate-ref has the wrappers' versions.
"""

_SOFTWARE_PREFIX = "software:"
"""Prefix of the keys of software entries, ``software:<name>==<version>``."""

_ESGF_DOI_PREFIX = "10.22033/esgf"
"""
Prefix of the DOIs of data published on ESGF, such as CMIP6 model output.

The REF cites its input datasets itself, so entries with these DOIs are left out of what tools report.
"""

_ENTRY_START = re.compile(r"@\s*([A-Za-z]+)\s*\{\s*([^\s,{}]+)\s*,")
"""Start of a BibTeX entry, ``@type{key,``, capturing the type and the key."""

_NOT_ENTRIES = frozenset({"comment", "string", "preamble"})
"""Entry types that hold no citation."""

_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def normalise_doi(value: str | None) -> str | None:
    """
    Return a DOI in the form used to compare DOIs, or None if ``value`` holds none.

    DOIs are case-insensitive, so the result is lowercase.
    Resolver prefixes such as ``https://doi.org/`` and ``doi:`` are removed.

    Parameters
    ----------
    value
        A DOI, a DOI URL, or None

    Returns
    -------
    :
        The DOI, such as ``10.5194/gmd-17-3919-2024``, or None

    Examples
    --------
    >>> normalise_doi(" https://doi.org/10.1002/JOC.3711 ")
    '10.1002/joc.3711'
    >>> normalise_doi("not a doi") is None
    True
    """
    if not value:
        return None
    doi = _DOI_PREFIX.sub("", value.strip()).strip().lower()
    return doi if doi.startswith("10.") and "/" in doi else None


def doi_key(doi: str) -> str:
    """
    Return the citation key of a DOI, ``doi:<lowercase doi>``.

    Every source of the same work gets this key, so that it is stored and cited once.

    Examples
    --------
    >>> doi_key("10.5281/ZENODO.15103441")
    'doi:10.5281/zenodo.15103441'
    """
    normalised = normalise_doi(doi)
    if normalised is None:
        raise ValueError(f"Not a DOI: {doi!r}")
    return f"doi:{normalised}"


def software_key(name_version: str) -> str:
    """
    Return the citation key of software, ``software:<name>==<version>``.

    Examples
    --------
    >>> software_key("climate-ref==0.20.5")
    'software:climate-ref==0.20.5'
    """
    return f"software:{name_version}"


def _closing_brace(text: str, start: int) -> int | None:
    """Return the index of the brace that closes the one at ``start``, or None if it is never closed."""
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def split_bibtex(text: str) -> list[str]:
    r"""
    Split BibTeX into its entries.

    An entry starts with ``@type{key,`` and ends at the brace that closes the first one.
    An entry whose braces never close ends where the next one starts.
    ``@comment``, ``@string`` and ``@preamble`` blocks and text between entries are left out.

    Parameters
    ----------
    text
        BibTeX, such as the contents of a ``.bib`` file

    Returns
    -------
    :
        The text of each entry, stripped

    Examples
    --------
    >>> split_bibtex("@article{a,\n title = {A}\n}\n\n@misc{b, year = 2019}")
    ['@article{a,\n title = {A}\n}', '@misc{b, year = 2019}']
    """
    starts = [match for match in _ENTRY_START.finditer(text) if match.group(1).lower() not in _NOT_ENTRIES]
    entries = []
    position = 0
    for number, match in enumerate(starts):
        if match.start() < position:
            # Inside the previous entry, e.g. an ``@`` in a field value
            continue
        brace = text.index("{", match.start())
        end = _closing_brace(text, brace)
        later_starts = (later.start() for later in starts[number + 1 :] if later.start() > brace)
        following = next(later_starts, len(text))
        stop = end + 1 if end is not None else following
        entries.append(text[match.start() : stop].strip())
        position = stop
    return entries


def _value_end(text: str, start: int) -> int | None:
    """
    Return the index just after the BibTeX value at ``start``, or None if it never ends.

    A value is braced, quoted or a bare word such as a number or a macro.
    """
    if start >= len(text):
        return None
    if text[start] == "{":
        end = _closing_brace(text, start)
        return end + 1 if end is not None else None
    if text[start] == '"':
        depth = 0
        for index in range(start + 1, len(text)):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            elif char == '"' and depth == 0 and text[index - 1] != "\\":
                return index + 1
        return None
    match = _BARE_VALUE.match(text, start)
    return match.end() if match and match.end() > start else None


_FIELD_NAME = re.compile(r"[\s,]*([A-Za-z][\w:.+-]*)\s*=\s*")
_BARE_VALUE = re.compile(r"[^\s,{}#]+")
_CONCATENATION = re.compile(r"\s*#\s*")


def _fields(entry: str) -> list[tuple[str, int, int]]:
    """
    Return the top-level fields of a BibTeX entry, as ``(lowercase name, value start, value end)``.

    Values joined with ``#`` count as one value. Reading stops at the first thing that is not a field.
    """
    header = _ENTRY_START.match(entry)
    if header is None:
        return []
    fields: list[tuple[str, int, int]] = []
    position = header.end()
    while True:
        name = _FIELD_NAME.match(entry, position)
        if name is None:
            return fields
        start = name.end()
        end = _value_end(entry, start)
        while end is not None:
            joined = _CONCATENATION.match(entry, end)
            if joined is None or joined.end() == end:
                break
            end = _value_end(entry, joined.end())
        if end is None:
            return fields
        fields.append((name.group(1).lower(), start, end))
        position = end


def _unquote(value: str) -> str:
    if len(value) > 1 and value[0] + value[-1] in ("{}", '""'):
        return value[1:-1]
    return value


def bibtex_field(entry: str, name: str) -> str | None:
    r"""
    Return the value of a field of a BibTeX entry, without its braces or quotes.

    Only the entry's own fields are read, so text that looks like a field inside a value is not.

    Parameters
    ----------
    entry
        One entry, as returned by :func:`split_bibtex`
    name
        Name of the field, matched without regard to case

    Returns
    -------
    :
        The value with surrounding whitespace removed, or None if the entry has no such field

    Examples
    --------
    >>> bibtex_field('@misc{k,\n  DOI = { 10.1/x },\n  year = 2019,\n  title = "A {B} c"}', "doi")
    '10.1/x'
    >>> bibtex_field("@misc{k, note = {doi = 10.1/wrong}, year = 2019}", "doi") is None
    True
    """
    for field, start, end in _fields(entry):
        if field == name.lower():
            return _unquote(entry[start:end]).strip()
    return None


def set_bibtex_field(entry: str, name: str, value: str) -> str:
    r"""
    Return a BibTeX entry with a field set to a braced value.

    A field of that name is replaced, otherwise the field is added after the key.

    Examples
    --------
    >>> print(set_bibtex_field("@software{k,\n  version = {1}\n}", "version", "2"))
    @software{k,
      version = {2}
    }
    """
    header = _ENTRY_START.match(entry)
    if header is None:
        raise ValueError(f"Not a BibTeX entry: {entry[:60]!r}")
    for field, start, end in _fields(entry):
        if field == name.lower():
            return f"{entry[:start]}{{{value}}}{entry[end:]}"
    return f"{entry[: header.end()]}\n  {name} = {{{value}}},{entry[header.end() :]}"


@frozen
class CitationEntry:
    """
    One BibTeX entry in an execution's citations, with the kind of work it credits.

    Examples
    --------
    >>> entry = CitationEntry.from_doi("10.5194/GMD-17-3919-2024", METHOD)
    >>> entry.key, entry.doi, entry.index_key
    ('doi:10.5194/gmd-17-3919-2024', '10.5194/gmd-17-3919-2024', 'doi:10.5194/gmd-17-3919-2024')
    """

    bibtex: str
    """The entry as BibTeX, with the kind in the ``refkind`` field."""

    kind: str
    """What the entry credits, one of :data:`CITATION_KINDS`."""

    @classmethod
    def from_bibtex(cls, bibtex: str, kind: str) -> CitationEntry:
        """
        Make an entry from BibTeX, setting its ``refkind`` field to ``kind``.

        Parameters
        ----------
        bibtex
            One entry, as returned by :func:`split_bibtex`
        kind
            What the entry credits, one of :data:`CITATION_KINDS`
        """
        if kind not in CITATION_KINDS:
            raise ValueError(f"Unknown citation kind {kind!r}, expected one of {CITATION_KINDS}")
        return cls(bibtex=set_bibtex_field(bibtex.strip(), KIND_FIELD, kind), kind=kind)

    @classmethod
    def from_doi(cls, doi: str, kind: str) -> CitationEntry:
        """
        Make an entry that names only a DOI, for the REF to look up later.

        Parameters
        ----------
        doi
            The DOI
        kind
            What the entry credits, one of :data:`CITATION_KINDS`
        """
        key = doi_key(doi)
        normalised = key.removeprefix("doi:")
        bibtex = f"@misc{{{key},\n  doi = {{{normalised}}},\n  url = {{https://doi.org/{normalised}}}\n}}"
        return cls.from_bibtex(bibtex, kind)

    @classmethod
    def for_software(cls, name_version: str, doi: str | None = None) -> CitationEntry:
        """
        Make an entry for software.

        With a version, the entry cites the software that produced data.
        Without one, passed to
        [build_from_output_bundle][climate_ref_core.diagnostics.ExecutionResult.build_from_output_bundle]
        as one of its ``citations``, it declares the DOI of software a provider runs:
        the DOI is given to every credited version of that software, and the entry itself is not cited.

        The DOI is written as the entry's ``url``, ``https://doi.org/<doi>``, and not as its ``doi``:
        it names the project rather than the version that ran,
        and an entry with a ``doi`` is stored under that DOI (:attr:`index_key`),
        which would make every version of the software one citation.
        ``ref citations resolve`` looks up the release of the version that ran from it.

        Parameters
        ----------
        name_version
            The software, as ``name==version``, or its name alone
        doi
            The software's own DOI, which the project asks to be cited by.
            For software released on Zenodo, the concept DOI, ``10.5281/zenodo.<concept record id>``,
            which stands for every version, so that the release of the version that ran can be found.

        Examples
        --------
        >>> entry = CitationEntry.for_software("esmvaltool==2.15.0", doi="10.5281/zenodo.3401363")
        >>> entry.key, entry.field("version"), entry.software_doi, entry.doi
        ('software:esmvaltool==2.15.0', '2.15.0', '10.5281/zenodo.3401363', None)
        """
        name, _, version = name_version.partition("==")
        fields = [f"  title = {{{name}}}"]
        if version:
            fields.append(f"  version = {{{version}}}")
        if doi is not None:
            normalised = normalise_doi(doi)
            if normalised is None:
                raise ValueError(f"Not a DOI: {doi!r}")
            fields.append(f"  url = {{https://doi.org/{normalised}}}")
        bibtex = "@software{" + software_key(name_version) + ",\n" + ",\n".join(fields) + "\n}"
        return cls.from_bibtex(bibtex, SOFTWARE)

    @property
    def key(self) -> str:
        """The key of the entry, from ``@type{key,``."""
        header = _ENTRY_START.match(self.bibtex)
        if header is None:  # pragma: no cover - entries are only made from valid BibTeX
            raise ValueError(f"Not a BibTeX entry: {self.bibtex[:60]!r}")
        return header.group(2)

    @property
    def entry_type(self) -> str:
        """The type of the entry, such as ``article``, in lowercase."""
        header = _ENTRY_START.match(self.bibtex)
        return header.group(1).lower() if header else "misc"

    @property
    def doi(self) -> str | None:
        """The DOI in the ``doi`` field, normalised with :func:`normalise_doi`, or None."""
        return normalise_doi(self.field("doi"))

    @property
    def software_doi(self) -> str | None:
        """
        The DOI of the software a software entry ``software:<name>[==<version>]`` names, or None.

        It is the DOI in the entry's ``url`` (see :meth:`for_software`).
        Other entries have none.
        """
        if self.kind != SOFTWARE or not self.key.startswith(_SOFTWARE_PREFIX):
            return None
        return normalise_doi(self.field("url"))

    @property
    def index_key(self) -> str:
        """The key the REF stores the entry under: ``doi:<doi>`` when it has a DOI, otherwise its own key."""
        doi = self.doi
        return f"doi:{doi}" if doi else self.key

    def field(self, name: str) -> str | None:
        """Return the value of a field of the entry (see :func:`bibtex_field`)."""
        return bibtex_field(self.bibtex, name)


def parse_citations(text: str, default_kind: str = METHOD) -> list[CitationEntry]:
    """
    Read the entries of BibTeX, with the kind in each entry's ``refkind`` field.

    Parameters
    ----------
    text
        BibTeX, such as the contents of :data:`CITATIONS_FILE`
    default_kind
        Kind of entries without a valid ``refkind`` field

    Returns
    -------
    :
        The entries, in the order they appear
    """
    entries = []
    for bibtex in split_bibtex(text):
        kind = bibtex_field(bibtex, KIND_FIELD)
        entries.append(CitationEntry.from_bibtex(bibtex, kind if kind in CITATION_KINDS else default_kind))
    return entries


def _is_esgf_data(entry: CitationEntry) -> bool:
    """Whether an entry cites data published on ESGF, whose DOI starts with :data:`_ESGF_DOI_PREFIX`."""
    doi = entry.doi
    return doi is not None and doi.startswith(_ESGF_DOI_PREFIX)


def without_esgf_data(entries: Iterable[CitationEntry]) -> list[CitationEntry]:
    """
    Leave out the entries that cite data published on ESGF.

    The REF cites its input datasets itself, from the datasets an execution used,
    so tools that cite them too would only add a second, possibly different, citation.
    """
    return [entry for entry in entries if not _is_esgf_data(entry)]


def merge_citations(entries: Iterable[CitationEntry]) -> list[CitationEntry]:
    """
    Remove repeated entries, keeping the first entry of each DOI or key.

    The result is sorted by kind (in the order of :data:`CITATION_KINDS`) and then by key,
    so that the same entries always give the same file.
    """
    unique: dict[str, CitationEntry] = {}
    for entry in entries:
        unique.setdefault(entry.index_key, entry)
    order = {kind: number for number, kind in enumerate(CITATION_KINDS)}
    return sorted(unique.values(), key=lambda entry: (order.get(entry.kind, len(order)), entry.index_key))


def _format_citations(entries: Iterable[CitationEntry]) -> str:
    """Return entries as the text of a BibTeX file."""
    return "".join(f"{entry.bibtex}\n\n" for entry in entries)


def _software_name(name: str) -> str:
    """Return a name of software in the form used to compare names (as PEP 503 normalises names)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_software(entry: CitationEntry) -> str | None:
    """
    Return the name of the software an entry declares the DOI of, or None if it declares none.

    That is a software entry without a version, ``software:<name>``, made by
    :meth:`CitationEntry.for_software` with a name alone.
    """
    if entry.kind != SOFTWARE or not entry.key.startswith(_SOFTWARE_PREFIX):
        return None
    name, separator, _ = entry.key.removeprefix(_SOFTWARE_PREFIX).partition("==")
    return None if separator else _software_name(name)


def _software_doi(name: str, declared: dict[str, str]) -> str | None:
    """Return the DOI of software: the REF's own for climate-ref and its wrappers, else the declared one."""
    normalised = _software_name(name)
    if normalised == _REF_SOFTWARE or normalised.startswith(f"{_REF_SOFTWARE}-"):
        return _REF_SOFTWARE_DOI
    return declared.get(normalised)


def _execution_citations(credited: Iterable[str], extra: Sequence[CitationEntry] = ()) -> list[CitationEntry]:
    """
    Collect the citations of an execution.

    Parameters
    ----------
    credited
        Software to cite, as ``name==version``,
        such as [ExecutionProvenance.cited][climate_ref_core.provenance.ExecutionProvenance.cited]
    extra
        Entries the provider adds.
        Software entries without a version declare the DOI of that software:
        it is given to the credited versions of the software, and the entries are left out.
        Of several entries with the same DOI, the first is kept,
        so a provider lists full entries before bare DOIs.

    Returns
    -------
    :
        The entries, without repeats, sorted as by :func:`merge_citations`
    """
    declared: dict[str, str] = {}
    others = []
    for entry in extra:
        name = _declared_software(entry)
        if name is None:
            others.append(entry)
        elif entry.software_doi is not None:
            declared.setdefault(name, entry.software_doi)
    software = [
        CitationEntry.for_software(name_version, doi=_software_doi(name_version.partition("==")[0], declared))
        for name_version in sorted(credited)
    ]
    return merge_citations([*software, *others])


def _write_citations(directory: Path, entries: Iterable[CitationEntry]) -> str:
    """
    Write entries to :data:`CITATIONS_FILE` in ``directory``.

    Returns
    -------
    :
        Path of the file relative to ``directory``
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CITATIONS_FILE).write_text(_format_citations(entries), encoding="utf-8")
    return CITATIONS_FILE


def read_citations(path: Path) -> list[CitationEntry]:
    """Read the entries of an execution's citations file (:data:`CITATIONS_FILE`)."""
    return parse_citations(path.read_text(encoding="utf-8"))

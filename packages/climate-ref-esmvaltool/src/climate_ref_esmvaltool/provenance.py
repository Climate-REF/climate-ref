"""
Provenance of ESMValTool executions.

ESMValTool writes a W3C PROV-XML document next to every output it produces,
which records the input files, the preprocessing and diagnostic tasks and the recipe behind each output.
These records are imported into the execution's PROV document
(see [climate_ref_core.provenance.ExecutionProvenance]),
with their identifiers scoped to the execution and their absolute paths removed,
so that an output of the execution derives from the REF's input datasets through ESMValTool's own tasks.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from prov.identifier import QualifiedName
from prov.model import ProvActivity, ProvDocument

from climate_ref_core.citations import (
    METHOD,
    CitationEntry,
    merge_citations,
    parse_citations,
    without_esgf_data,
)
from climate_ref_core.datasets import ExecutionDatasetCollection, SourceDatasetType
from climate_ref_core.provenance import ExecutionProvenance, ProvenanceStep, encode_local_name
from climate_ref_esmvaltool.recipe import climate_data_link, reference_data_link

ESMVALTOOL_URI = "https://www.esmvaltool.org/"
"""Base of the namespaces ESMValTool uses in its PROV documents, such as ``<base>file``."""

PROVENANCE_GLOBS = ("work/**/*_provenance.xml", "plots/**/*_provenance.xml")
"""Globs, relative to an ESMValTool session directory, matching the PROV documents ESMValTool writes."""

CITATION_GLOBS = ("work/**/*_citation.bibtex", "plots/**/*_citation.bibtex")
"""Globs, relative to an ESMValTool session directory, matching the BibTeX files ESMValTool writes."""

CLIMATE_DATA_DIR = "climate_data"
"""Directory, relative to the output directory, that model and obs4MIPs input files are linked into."""

REFERENCE_DATA_DIR = "reference_data"
"""Directory, relative to the output directory, that selected ESMValTool reference files are linked into."""

STAGE_INPUTS_STEP = "stage-inputs"
"""Name of the provenance step that links the input files into the directories ESMValTool reads."""

RUN_PROVIDER_STEP = "run-provider"
"""Name of the provenance step that runs ESMValTool, logged by the command line diagnostic."""

ESMVALTOOL_RUN = "esmvaltool/run"
"""Local name of the activity that stands for ESMValTool's run of the recipe."""

# A ``prov:id`` or ``prov:ref`` attribute, split into its prefix and its local part
_QUALIFIED_NAME_ATTRIBUTE = re.compile(r'(\sprov:(?:id|ref)=")([^":]*):([^"]*)"')


def staged_input_links(datasets: ExecutionDatasetCollection) -> dict[str, str]:
    """
    Return where each input file of an execution is linked for ESMValTool to read it.

    This is what :meth:`~climate_ref_esmvaltool.diagnostics.base.ESMValToolDiagnostic.build_cmd`
    creates (see [climate_ref_esmvaltool.recipe.prepare_climate_data] and
    [climate_ref_esmvaltool.recipe.prepare_reference_data]),
    computed from the datasets alone, without touching the file system.

    Parameters
    ----------
    datasets
        The input datasets of the execution

    Returns
    -------
    :
        Link paths, as POSIX paths relative to the output directory, mapped to the input file paths
    """
    links: dict[str, str] = {}
    for source_type, collection in datasets.items():
        for row in collection.datasets.itertuples():
            if source_type == SourceDatasetType.ESMValToolReference:
                link = Path(REFERENCE_DATA_DIR) / reference_data_link(str(row.path))
            else:
                link = Path(CLIMATE_DATA_DIR) / climate_data_link(row)
            links[link.as_posix()] = str(row.path)
    return links


def _encode_identifiers(xml: str) -> str:
    """
    Percent-encode the local parts of the identifiers in an ESMValTool PROV-XML document.

    ESMValTool names files by their absolute path, which may contain spaces,
    for example in the activity directory of a CMIP6 dataset with two activities.
    The prov library rejects such identifiers, so they are encoded the way
    [climate_ref_core.provenance.ExecutionProvenance] encodes its own before the document is read.
    :func:`rename_esmvaltool_identifiers` decodes them again.
    """

    def encode(match: re.Match[str]) -> str:
        attribute, prefix, local = match.groups()
        return f'{attribute}{prefix}:{encode_local_name(html.unescape(local))}"'

    return _QUALIFIED_NAME_ATTRIBUTE.sub(encode, xml)


def read_esmvaltool_provenance(session_dir: Path) -> ProvDocument | None:
    """
    Read and merge the PROV documents of an ESMValTool run.

    Each output's document repeats the records of the inputs and tasks it shares with other outputs,
    so records are merged by identifier and repeated relations are removed.

    Parameters
    ----------
    session_dir
        The ESMValTool session directory, which holds ``work`` and ``plots``

    Returns
    -------
    :
        The merged document, or None if the run wrote no PROV documents

    Raises
    ------
    Exception
        If a PROV document cannot be read
    """
    files = sorted({path for glob in PROVENANCE_GLOBS for path in session_dir.glob(glob) if path.is_file()})
    if not files:
        return None
    merged = ProvDocument()
    for file in files:
        content = _encode_identifiers(file.read_text(encoding="utf-8"))
        merged.update(ProvDocument.deserialize(content=content, format="xml"))
    unified = merged.unified()
    # unified() merges records by identifier only, so repeated relations need a set
    return ProvDocument(records=list(set(unified.get_records())), namespaces=unified.namespaces)


def read_esmvaltool_citations(session_dir: Path) -> list[CitationEntry]:
    """
    Read the references ESMValTool reports for the outputs of a run.

    ESMValTool writes a BibTeX file next to every output, with the ESMValTool paper,
    the references of the recipe and its diagnostics, and the input datasets.
    The entries of all of them are merged, and the entries of ESGF data are left out,
    because the REF cites its input datasets itself.
    Entries are cited as methods.

    Parameters
    ----------
    session_dir
        The ESMValTool session directory, which holds ``work`` and ``plots``

    Returns
    -------
    :
        The entries, without repeats
    """
    files = sorted({path for glob in CITATION_GLOBS for path in session_dir.glob(glob) if path.is_file()})
    entries = [entry for file in files for entry in parse_citations(file.read_text(encoding="utf-8"), METHOD)]
    return merge_citations(without_esgf_data(entries))


def rename_esmvaltool_identifiers(provenance: ExecutionProvenance) -> Callable[[Any], Any]:
    """
    Scope ESMValTool's identifiers to the execution, and drop absolute paths.

    - Files and the recipe become references to the files they name
      ([ExecutionProvenance.reference][climate_ref_core.provenance.ExecutionProvenance.reference]),
      so staged inputs match the outputs of the ``stage-inputs`` step,
      outputs match the files the bundles name, and the recipe matches the output of ``write-recipe``.
    - Tasks and preprocessors become ``esmvaltool/<kind>/<name>`` in the execution's namespace.
    - ESMValTool's run, which ESMValTool names after its version, becomes :data:`ESMVALTOOL_RUN`.
    - Other identifiers keep their namespace.
    - Strings have every known absolute directory replaced
      ([ExecutionProvenance.relative][climate_ref_core.provenance.ExecutionProvenance.relative]).

    Parameters
    ----------
    provenance
        The execution's provenance the records are imported into

    Returns
    -------
    :
        A function to pass to
        [ExecutionProvenance.import_native][climate_ref_core.provenance.ExecutionProvenance.import_native]
    """

    def rename(value: Any) -> Any:
        if isinstance(value, QualifiedName):
            # Local parts were percent-encoded when the document was read (see _encode_identifiers)
            local = unquote(value.localpart)
            kind = value.namespace.uri.removeprefix(ESMVALTOOL_URI)
            if kind in ("file", "recipe"):
                return provenance.reference(local)
            if kind in ("task", "preprocessor"):
                return provenance.id(f"esmvaltool/{kind}/{local}")
            if kind == "software":
                return provenance.id(ESMVALTOOL_RUN)
            return value.namespace[encode_local_name(local)]
        if isinstance(value, str):
            return provenance.relative(value)
        return value

    return rename


def esmvaltool_versions(native: ProvDocument) -> list[str]:
    """
    Return the versions of ESMValTool that ran, from the identifiers of its run activities.

    ESMValTool names its run ``software:esmvaltool==<version>``.

    Parameters
    ----------
    native
        A document read by :func:`read_esmvaltool_provenance`
    """
    versions = set()
    for identifier in _runs(native):
        name, separator, version = unquote(identifier.localpart).partition("==")
        if name == "esmvaltool" and separator:
            versions.add(version)
    return sorted(versions)


def _runs(native: ProvDocument) -> list[QualifiedName]:
    """Return the identifiers of ESMValTool's run activities, which are in its ``software`` namespace."""
    return [
        record.identifier
        for record in native.get_records(ProvActivity)
        if record.identifier is not None and record.identifier.namespace.uri == f"{ESMVALTOOL_URI}software"
    ]


def import_esmvaltool_provenance(provenance: ExecutionProvenance, native: ProvDocument) -> None:
    """
    Import ESMValTool's records, and link its run to the REF step that started it.

    ESMValTool's run is associated with ``esmvaltool==<version>``, which is credited,
    and was informed by the ``run-provider`` step when the step log holds one.

    Parameters
    ----------
    provenance
        The execution's provenance
    native
        A document read by :func:`read_esmvaltool_provenance`
    """
    versions = esmvaltool_versions(native)
    has_run = bool(_runs(native))
    provenance.import_native(native, rename_esmvaltool_identifiers(provenance))
    if not has_run:
        return
    run = provenance.id(ESMVALTOOL_RUN)
    for version in versions:
        provenance.document.wasAssociatedWith(run, provenance.software(f"esmvaltool=={version}", credit=True))
    if RUN_PROVIDER_STEP in provenance.steps:
        provenance.document.wasInformedBy(run, provenance.steps[RUN_PROVIDER_STEP])


def reconstructed_stage_inputs(provenance: ExecutionProvenance, agent: str) -> ProvenanceStep:
    """
    Reconstruct the ``stage-inputs`` step of an execution whose step log has none.

    Executions run before the step was logged still linked their inputs the same way,
    so the links are recomputed from the definition (:func:`staged_input_links`).
    The step has no times, and its parameters say it was reconstructed.

    Parameters
    ----------
    provenance
        The execution's provenance
    agent
        The wrapper package, as ``name==version``
    """
    links = staged_input_links(provenance.definition.datasets)
    return ProvenanceStep(
        name=STAGE_INPUTS_STEP,
        agent=agent,
        started="",
        ended="",
        derivations=list(links.items()),
        parameters={"method": "symlink", "reconstructed": "true"},
    )

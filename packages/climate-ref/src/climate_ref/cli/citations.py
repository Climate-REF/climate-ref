"""
Look up the citations of datasets and executions
"""

from typing import Annotated

import typer

from climate_ref.citations.handles import resolve_dataset_handles
from climate_ref.citations.resolve import resolve_citations

app = typer.Typer(help=__doc__)


@app.command()
def resolve(
    ctx: typer.Context,
    refresh: Annotated[
        bool,
        typer.Option(
            help="Also look up again the citations that were found without a DOI, "
            "such as CMIP7 records whose DOI may have been minted since, "
            "and the datasets that were found without a handle."
        ),
    ] = False,
    workers: Annotated[int, typer.Option(min=1, max=8, help="How many lookups run at once.")] = 4,
    timeout: Annotated[
        float, typer.Option(min=1.0, help="Seconds to wait for each response from a service.")
    ] = 30.0,
) -> None:
    """
    Look up every citation that has not been looked up yet.

    Citations are recorded without network access when datasets and execution results are ingested.
    This looks them up in the CMIP7 citation service, the CMIP6 citation service at DKRZ,
    Zenodo and doi.org, and stores their DOI, title, authors, CSL-JSON and BibTeX.
    Reference data without a packaged citation is cited by the DOI its files give, if any.

    It also looks up the handles of CMIP6 and CMIP7 datasets in the Handle service,
    from the handle in one of their files' tracking id.

    A lookup that fails, such as on a timeout, is reported and tried again on the next run.
    """
    db = ctx.obj.database
    console = ctx.obj.console

    timeouts = (min(10.0, timeout), timeout)
    summary = resolve_citations(db.session, refresh=refresh, workers=workers, timeout=timeouts)
    console.print(
        f"Looked up {summary.looked_up} citation(s): "
        f"{summary.with_doi} with a DOI ({summary.merged} stored under it), "
        f"{summary.without_doi} without a DOI, {summary.not_found} not found."
    )
    if summary.unknown:
        console.print(f"{summary.unknown} citation(s) have no service to look them up in yet.")
    if summary.failed:
        console.print(f"[yellow]{summary.failed} lookup(s) failed and will be tried again on the next run.")

    handles = resolve_dataset_handles(db.session, refresh=refresh, workers=workers, timeout=timeouts)
    console.print(
        f"Looked up the handles of {handles.looked_up} dataset(s): "
        f"{handles.found} found, {handles.not_found} without a matching handle."
    )
    if handles.failed:
        console.print(
            f"[yellow]{handles.failed} handle lookup(s) failed and will be tried again on the next run."
        )

from climate_ref.citations.resolve import ResolveSummary


def test_resolve_reports_counts(invoke_cli, mocker):
    resolve = mocker.patch(
        "climate_ref.cli.citations.resolve_citations",
        return_value=ResolveSummary(
            looked_up=5, with_doi=2, without_doi=1, not_found=2, merged=1, unknown=3, failed=1
        ),
    )

    result = invoke_cli(["citations", "resolve", "--refresh", "--workers", "2", "--timeout", "5"])

    assert (
        "Looked up 5 citation(s): 2 with a DOI (1 stored under it), 1 without a DOI, 2 not found."
        in result.stdout
    )
    assert "3 citation(s) have no service" in result.stdout
    assert "1 lookup(s) failed" in result.stdout
    kwargs = resolve.call_args.kwargs
    assert (kwargs["refresh"], kwargs["workers"], kwargs["timeout"]) == (True, 2, (5.0, 5.0))


def test_resolve_with_nothing_to_do(invoke_cli):
    """Without citations there is nothing to look up, and no network access."""
    result = invoke_cli(["citations", "resolve"])

    assert "Looked up 0 citation(s)" in result.stdout
    assert "failed" not in result.stdout

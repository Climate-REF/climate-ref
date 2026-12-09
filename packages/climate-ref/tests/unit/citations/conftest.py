"""Fixtures for the citation tests: recorded HTTP responses, served without network access."""

import json
from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit

import pytest
import requests
from requests.adapters import BaseAdapter
from requests.structures import CaseInsensitiveDict

from climate_ref.citations.resolve import _http_session


class RecordedAdapter(BaseAdapter):
    """
    A ``requests`` transport that answers from recorded responses.

    Routes match the full URL, query included, or else the URL without its query,
    and optionally the ``Accept`` header.
    Unmatched requests fail the test, so nothing reaches the network.
    Redirects are handled by ``requests`` itself, as for a real response.
    """

    def __init__(self) -> None:
        super().__init__()
        self.routes: dict[
            tuple[str, str | None], Callable[[requests.PreparedRequest], requests.Response]
        ] = {}
        self.requests: list[requests.PreparedRequest] = []

    def add(  # noqa: PLR0913
        self,
        url: str,
        body: str | bytes | dict | list = b"",
        *,
        status: int = 200,
        accept: str | None = None,
        headers: dict[str, str] | None = None,
        error: Exception | None = None,
    ) -> None:
        """Answer requests for ``url`` with ``body``, or raise ``error``."""

        def respond(request: requests.PreparedRequest) -> requests.Response:
            if error is not None:
                raise error
            response = requests.Response()
            response.status_code = status
            content = json.dumps(body) if isinstance(body, dict | list) else body
            response._content = content.encode() if isinstance(content, str) else content
            response._content_consumed = True
            response.headers = CaseInsensitiveDict(
                {"Content-Type": "application/json" if isinstance(body, dict | list) else "text/plain"}
                | (headers or {})
            )
            response.encoding = "utf-8"
            response.url = request.url or url
            response.request = request
            response.reason = "OK" if status < 400 else "Error"
            return response

        self.routes[(url, accept)] = respond

    def send(self, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        self.requests.append(request)
        url = request.url or ""
        accept = request.headers.get("Accept")
        without_query = urlunsplit(urlsplit(url)._replace(query=""))
        for candidate in ((url, accept), (url, None), (without_query, accept), (without_query, None)):
            if candidate in self.routes:
                return self.routes[candidate](request)
        raise AssertionError(f"Unexpected request: {url} (Accept: {accept})")

    def close(self) -> None:
        pass


@pytest.fixture
def recorded() -> RecordedAdapter:
    """The recorded responses, empty until a test adds them."""
    return RecordedAdapter()


@pytest.fixture
def http(recorded: RecordedAdapter) -> requests.Session:
    """An HTTP session, as the resolver makes it, that answers from :func:`recorded`."""
    session = _http_session()
    session.mount("https://", recorded)
    session.mount("http://", recorded)
    return session

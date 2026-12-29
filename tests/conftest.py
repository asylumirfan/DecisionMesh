import httpx
import pytest


@pytest.fixture(autouse=True)
def block_unmocked_http(monkeypatch):
    """Keep the normal test suite offline while allowing HTTPX mock transports."""

    def unexpected_request(*args, **kwargs):
        raise AssertionError("Unmocked HTTP requests are disabled during tests.")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", unexpected_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", unexpected_request)

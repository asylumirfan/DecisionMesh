from typing import Any

import httpx

from .errors import ModelProviderError, ProviderErrorKind


def _status_kind(status: int) -> ProviderErrorKind:
    if status == 401:
        return "authentication"
    if status == 403:
        return "permission"
    if status == 429:
        return "rate_limit"
    if status >= 500:
        return "server"
    return "request"


def post_json(
    client: httpx.Client,
    *,
    provider: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Send one request and normalize transport and response failures."""
    try:
        response = client.post(url, headers=headers, json=body, timeout=timeout_seconds)
        response.raise_for_status()
    except httpx.TimeoutException:
        raise ModelProviderError(provider, "timeout") from None
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ModelProviderError(provider, _status_kind(status), status) from None
    except httpx.RequestError:
        raise ModelProviderError(provider, "unavailable") from None
    except httpx.InvalidURL:
        raise ModelProviderError(provider, "request") from None

    try:
        payload = response.json()
    except ValueError:
        raise ModelProviderError(provider, "invalid_response") from None
    if not isinstance(payload, dict):
        raise ModelProviderError(provider, "invalid_response")
    return payload


def token_count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None

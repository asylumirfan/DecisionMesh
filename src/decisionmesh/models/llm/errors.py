from typing import Literal

from .response import ModelResponse

ProviderErrorKind = Literal[
    "authentication", "permission", "rate_limit", "timeout", "server", "request",
    "unavailable", "invalid_response", "incomplete",
]


class ModelProviderError(RuntimeError):
    """A normalized model request failure."""

    def __init__(
        self,
        provider: str,
        kind: ProviderErrorKind,
        status_code: int | None = None,
        *,
        partial_response: ModelResponse | None = None,
    ) -> None:
        self.provider = provider
        self.kind = kind
        self.status_code = status_code
        self.partial_response = partial_response
        super().__init__(f"{provider} model request failed ({kind}).")

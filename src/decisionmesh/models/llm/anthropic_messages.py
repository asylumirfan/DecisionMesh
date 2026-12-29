import os
from math import isfinite
from typing import Any

import httpx

from ._http import post_json, token_count
from .base import ModelRunner
from .errors import ModelProviderError
from .response import ModelResponse


class AnthropicMessagesModel(ModelRunner):
    """Synchronous text generation through Anthropic's Messages API."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        timeout_seconds: float = 60.0,
        max_tokens: int = 1024,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        if not key.strip():
            raise ValueError("ANTHROPIC_API_KEY or api_key is required.")
        if not model.strip():
            raise ValueError("model must not be empty.")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and greater than zero.")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        if (input_price_per_million is None) != (output_price_per_million is None):
            raise ValueError("Configure both token prices, or leave both unset.")
        if any(
            price is not None and (not isfinite(price) or price < 0)
            for price in (input_price_per_million, output_price_per_million)
        ):
            raise ValueError("Configured token prices must be finite and non-negative.")

        self._name = model.strip()
        self.api_key = key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout_seconds)

    @property
    def name(self) -> str:
        return self._name

    @property
    def provider(self) -> str:
        return "anthropic"

    def generate(self, prompt: str) -> str:
        return self.generate_with_usage(prompt).text

    def generate_with_usage(self, prompt: str) -> ModelResponse:
        payload = post_json(
            self._client,
            provider=self.provider,
            url=f"{self.base_url}/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            body={
                "model": self.name,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout_seconds=self.timeout_seconds,
        )
        stop_reason = payload.get("stop_reason")
        if stop_reason in (
            "max_tokens", "tool_use", "pause_turn", "model_context_window_exceeded",
            "schema_enforcement_failed", "server_timeout",
        ):
            raise ModelProviderError(
                self.provider, "incomplete", partial_response=self._normalize(payload)
            )
        if stop_reason not in ("end_turn", "stop_sequence", "refusal"):
            raise ModelProviderError(
                self.provider, "invalid_response", partial_response=self._normalize(payload)
            )

        content = payload.get("content")
        if not isinstance(content, list):
            raise ModelProviderError(
                self.provider, "invalid_response", partial_response=self._normalize(payload)
            )
        if any(
            not isinstance(block, dict)
            or not isinstance(block.get("type"), str)
            or (block.get("type") == "text" and not isinstance(block.get("text"), str))
            for block in content
        ):
            raise ModelProviderError(
                self.provider, "invalid_response", partial_response=self._normalize(payload)
            )
        text = "".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if not text.strip():
            raise ModelProviderError(
                self.provider, "invalid_response", partial_response=self._normalize(payload)
            )
        return self._normalize(payload, text)

    def _normalize(self, payload: dict[str, Any], text: str = "") -> ModelResponse:
        model = payload.get("model")
        model = model if isinstance(model, str) and model.strip() else self.name
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = token_count(usage.get("input_tokens"))
        output_tokens = token_count(usage.get("output_tokens"))
        cache_creation = usage.get("cache_creation_input_tokens")
        cache_read = usage.get("cache_read_input_tokens")
        cache_creation = 0 if cache_creation is None else token_count(cache_creation)
        cache_read = 0 if cache_read is None else token_count(cache_read)
        if input_tokens is not None and cache_creation is not None and cache_read is not None:
            input_tokens += cache_creation + cache_read
        else:
            input_tokens = None

        # Cache reads and writes have different prices from ordinary input.
        cost = None
        if (
            input_tokens is not None
            and output_tokens is not None
            and cache_creation == 0
            and cache_read == 0
            and self.input_price_per_million is not None
            and self.output_price_per_million is not None
        ):
            cost = (
                input_tokens * self.input_price_per_million
                + output_tokens * self.output_price_per_million
            ) / 1_000_000
        return ModelResponse(
            text=text,
            provider=self.provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_estimated_cost=cost,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

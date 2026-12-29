import httpx

from ._http import post_json, token_count
from .base import ModelRunner
from .errors import ModelProviderError
from .response import ModelResponse


class GroqChatModel(ModelRunner):
    """Synchronous adapter for Groq's Chat Completions API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key must not be empty.")
        if not model.strip():
            raise ValueError("model must not be empty.")

        self.api_key = api_key.strip()
        self._name = model.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_seconds)

    @property
    def name(self) -> str:
        return self._name

    @property
    def provider(self) -> str:
        return "groq"

    def generate(self, prompt: str) -> str:
        return self.generate_with_usage(prompt).text

    def generate_with_usage(self, prompt: str) -> ModelResponse:
        payload = post_json(
            self._client,
            provider=self.provider,
            url=f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            body={
                "model": self.name,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout_seconds=self.timeout_seconds,
        )

        try:
            choices = payload.get("choices")

            if not isinstance(choices, list) or not choices:
                raise ValueError("Groq returned no choices.")

            message = choices[0].get("message")

            if not isinstance(message, dict):
                raise TypeError("Groq returned an invalid message.")

            text = message.get("content")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Groq returned empty output.")

        except (ValueError, AttributeError, IndexError, TypeError):
            raise ModelProviderError(
                self.provider, "invalid_response"
            ) from None

        usage = payload.get("usage")

        if not isinstance(usage, dict):
            return ModelResponse(
                text=text,
                provider=self.provider,
                model=self.name,
            )

        return ModelResponse(
            text=text,
            provider=self.provider,
            model=self.name,
            input_tokens=token_count(usage.get("prompt_tokens")),
            output_tokens=token_count(usage.get("completion_tokens")),
        )

    def close(self) -> None:
        """Close the HTTP client if this adapter owns it."""
        if self._owns_client:
            self._client.close()


import os
from typing import Literal

from .anthropic_messages import AnthropicMessagesModel
from .base import ModelRunner
from .cheap import CheapModel
from .groq_chat import GroqChatModel
from .openai_responses import OpenAIResponsesModel
from .strong import StrongModel

Tier = Literal["cheap", "strong"]


def build_model(tier: Tier) -> ModelRunner:
    """Build one configured tier. The default is an offline mock."""
    if tier not in ("cheap", "strong"):
        raise ValueError("tier must be cheap or strong.")

    prefix = f"DECISIONMESH_{tier.upper()}"
    provider = (
        os.environ.get(f"{prefix}_PROVIDER", "").strip()
        or os.environ.get("DECISIONMESH_PROVIDER", "").strip()
        or "mock"
    ).lower()

    if provider == "mock":
        return CheapModel() if tier == "cheap" else StrongModel()

    if provider not in ("openai", "anthropic", "groq"):
        raise ValueError(
            f"{prefix}_PROVIDER must be mock, openai, anthropic, or groq."
        )

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI.")
    elif provider == "groq":
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise ValueError("GROQ_API_KEY is required for Groq.")

    model = os.environ.get(f"{prefix}_MODEL", "").strip()
    if not model:
        raise ValueError(f"{prefix}_MODEL is required for {provider}.")

    timeout = _number("DECISIONMESH_API_TIMEOUT_SECONDS", default=60.0)
    input_price = _optional_number(f"{prefix}_INPUT_PRICE_PER_MILLION")
    output_price = _optional_number(f"{prefix}_OUTPUT_PRICE_PER_MILLION")
    cached_price = _optional_number(f"{prefix}_CACHED_INPUT_PRICE_PER_MILLION")

    if (input_price is None) != (output_price is None):
        raise ValueError(
            f"Set both {prefix}_INPUT_PRICE_PER_MILLION and "
            f"{prefix}_OUTPUT_PRICE_PER_MILLION, or leave both unset."
        )

    if provider == "groq":
        if any(price is not None for price in (
            input_price, output_price, cached_price
        )):
            raise ValueError(
                "Custom pricing is not currently supported by GroqChatModel."
            )

        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise ValueError("GROQ_API_KEY is required for Groq.")

        return GroqChatModel(
            api_key=key,
            model=model,
            base_url=os.environ.get(
                "DECISIONMESH_GROQ_BASE_URL",
                "https://api.groq.com/openai/v1",
            ),
            timeout_seconds=timeout,
        )

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI.")

        return OpenAIResponsesModel(
            api_key=key,
            model=model,
            base_url=os.environ.get(
                "DECISIONMESH_OPENAI_BASE_URL",
                "https://api.openai.com/v1",
            ),
            timeout_seconds=timeout,
            input_price_per_million=input_price,
            output_price_per_million=output_price,
            cached_input_price_per_million=cached_price,
        )

    if cached_price is not None:
        raise ValueError(
            f"{prefix}_CACHED_INPUT_PRICE_PER_MILLION "
            "is only supported for OpenAI."
        )

    raw_max = os.environ.get("DECISIONMESH_ANTHROPIC_MAX_TOKENS", "").strip()
    try:
        max_tokens = int(raw_max) if raw_max else 1024
    except ValueError:
        raise ValueError(
            "DECISIONMESH_ANTHROPIC_MAX_TOKENS must be an integer."
        ) from None

    return AnthropicMessagesModel(
        model=model,
        base_url=os.environ.get(
            "DECISIONMESH_ANTHROPIC_BASE_URL",
            "https://api.anthropic.com/v1",
        ),
        timeout_seconds=timeout,
        max_tokens=max_tokens,
        input_price_per_million=input_price,
        output_price_per_million=output_price,
    )


def build_models() -> tuple[ModelRunner, ModelRunner]:
    """Build independently configured cheap and strong tiers."""
    cheap = build_model("cheap")
    try:
        return cheap, build_model("strong")
    except Exception:
        cheap.close()
        raise


def _optional_number(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number.") from None


def _number(name: str, *, default: float) -> float:
    value = _optional_number(name)
    return default if value is None else value

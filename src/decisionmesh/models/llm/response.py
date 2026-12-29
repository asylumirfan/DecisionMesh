from pydantic import BaseModel, Field


class ModelResponse(BaseModel):
    """Text returned by a model plus optional provider-reported usage."""

    text: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    # Calculated from provider-reported tokens and configured price rates.
    # It is not an invoice amount reported by the provider.
    usage_estimated_cost: float | None = Field(default=None, ge=0.0)

    # Set only when the provider reports an actual amount.
    actual_cost: float | None = Field(default=None, ge=0.0)

    # Optional identity returned by the provider, including resolved model IDs.
    provider: str | None = None
    model: str | None = None

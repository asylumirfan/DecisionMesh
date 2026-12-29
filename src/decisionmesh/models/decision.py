from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

# Illustrative cost units for local routing comparisons, not provider prices.
TOOL_ESTIMATED_COST = 0.0
CHEAP_MODEL_ESTIMATED_COST = 0.001
STRONG_MODEL_ESTIMATED_COST = 0.01


class Strategy(str, Enum):
    CHEAP_MODEL = "cheap_model"
    STRONG_MODEL = "strong_model"
    TOOL = "tool"
    ESCALATE = "escalate"


Probability = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class RoutingMetadata(BaseModel):
    """Observations from a decision provider, separate from execution results."""

    provider: str = Field(min_length=1)
    model: str | None = None
    status: Literal["success", "error"]
    latency_ms: float = Field(ge=0.0)
    confidence: Probability | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    usage_estimated_cost: float | None = Field(default=None, ge=0.0)
    probabilities: dict[Strategy, Probability] = Field(default_factory=dict)
    error_type: str | None = None


class Decision(BaseModel):
    strategy: Strategy
    model: str | None = None
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Heuristic confidence that the selected route is appropriate; "
            "this is not calibrated answer-quality confidence."
        ),
    )
    estimated_cost: float = Field(ge=0.0)
    reason: str = Field(min_length=1)
    routing_metadata: RoutingMetadata | None = None

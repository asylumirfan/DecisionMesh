from typing import Protocol

from pydantic import BaseModel, Field

from decisionmesh.features import TaskFeatures
from decisionmesh.models import RoutingMetadata, Strategy, Task


class ProviderDecision(BaseModel):
    """A provider's choice and its reported confidence and usage."""

    strategy: Strategy
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    metadata: RoutingMetadata


class DecisionProviderError(RuntimeError):
    """A decision request failed, possibly after reporting usage."""

    def __init__(self, metadata: RoutingMetadata) -> None:
        self.metadata = metadata
        super().__init__(f"{metadata.provider} decision failed: {metadata.error_type}")


class DecisionProvider(Protocol):
    """Select one eligible strategy without executing the task."""

    def choose(
        self,
        task: Task,
        features: TaskFeatures,
        eligible: tuple[Strategy, ...],
    ) -> ProviderDecision: ...

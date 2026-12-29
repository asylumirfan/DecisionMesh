
import os

from decisionmesh.features import TaskFeatures
from decisionmesh.models import (
    CHEAP_MODEL_ESTIMATED_COST,
    STRONG_MODEL_ESTIMATED_COST,
    TOOL_ESTIMATED_COST,
    Decision,
    Strategy,
    Task,
    TaskType,
)


class DeterministicRouter:
    """Route tasks using configurable complexity thresholds."""

    def __init__(
        self,
        cheap_threshold: float | None = None,
        classification_threshold: float | None = None,
    ) -> None:
        cheap_threshold = (
            cheap_threshold
            if cheap_threshold is not None
            else float(os.getenv("DECISIONMESH_CHEAP_THRESHOLD", "0.4"))
        )

        classification_threshold = (
            classification_threshold
            if classification_threshold is not None
            else float(os.getenv("DECISIONMESH_CLASSIFICATION_THRESHOLD", "0.7"))
        )

        if not 0.0 <= cheap_threshold <= 1.0:
            raise ValueError("cheap_threshold must be between 0 and 1.")

        if not 0.0 <= classification_threshold <= 1.0:
            raise ValueError(
                "classification_threshold must be between 0 and 1."
            )

        self.cheap_threshold = cheap_threshold
        self.classification_threshold = classification_threshold

    def route(self, task: Task, features: TaskFeatures) -> Decision:
        if features.is_calculable_expression:
            return Decision(
                strategy=Strategy.TOOL,
                model=None,
                confidence=0.99,
                estimated_cost=TOOL_ESTIMATED_COST,
                reason="Direct supported arithmetic request routed to calculator.",
            )

        if (
            task.task_type in (TaskType.MATH, TaskType.CODE)
            or features.has_math_expression
            or features.has_code_indicators
        ):
            return Decision(
                strategy=Strategy.STRONG_MODEL,
                model="strong-model",
                confidence=0.80,
                estimated_cost=STRONG_MODEL_ESTIMATED_COST,
                reason="Math or code reasoning requires the strong model.",
            )

        if task.task_type in (TaskType.CLASSIFICATION, TaskType.EXTRACTION):
            if features.estimated_complexity < self.classification_threshold:
                return Decision(
                    strategy=Strategy.CHEAP_MODEL,
                    model="cheap-model",
                    confidence=0.85,
                    estimated_cost=CHEAP_MODEL_ESTIMATED_COST,
                    reason="Short classification or extraction task routed to the cheap model.",
                )

            return Decision(
                strategy=Strategy.STRONG_MODEL,
                model="strong-model",
                confidence=0.80,
                estimated_cost=STRONG_MODEL_ESTIMATED_COST,
                reason="Long classification or extraction task routed to the strong model.",
            )

        if features.estimated_complexity < self.cheap_threshold:
            return Decision(
                strategy=Strategy.CHEAP_MODEL,
                model="cheap-model",
                confidence=0.85,
                estimated_cost=CHEAP_MODEL_ESTIMATED_COST,
                reason="Low extracted complexity routed to the cheap model.",
            )

        return Decision(
            strategy=Strategy.STRONG_MODEL,
            model="strong-model",
            confidence=0.80,
            estimated_cost=STRONG_MODEL_ESTIMATED_COST,
            reason="Higher extracted complexity routed to the strong model.",
        )

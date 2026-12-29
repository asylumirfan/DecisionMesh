from decisionmesh.decision.provider import DecisionProvider, DecisionProviderError
from decisionmesh.features import TaskFeatures
from decisionmesh.models import (
    CHEAP_MODEL_ESTIMATED_COST,
    STRONG_MODEL_ESTIMATED_COST,
    Decision,
    Strategy,
    Task,
    TaskType,
)
from decisionmesh.router.deterministic import DeterministicRouter

MODEL_STRATEGIES = (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL)


class JevRouter:
    """Use a decision provider for eligible model routes, with a local fallback."""

    def __init__(
        self,
        provider: DecisionProvider,
        fallback_router: DeterministicRouter | None = None,
    ) -> None:
        if fallback_router is not None and not isinstance(fallback_router, DeterministicRouter):
            raise TypeError("fallback_router must be a DeterministicRouter.")
        self.provider = provider
        self.fallback_router = (
            fallback_router if fallback_router is not None else DeterministicRouter()
        )

    def route(self, task: Task, features: TaskFeatures) -> Decision:
        baseline = self.fallback_router.route(task, features)
        if (
            baseline.strategy not in MODEL_STRATEGIES
            or features.is_calculable_expression
            or task.task_type in (TaskType.MATH, TaskType.CODE)
            or features.has_math_expression
            or features.has_code_indicators
        ):
            return baseline

        try:
            selection = self.provider.choose(task, features, MODEL_STRATEGIES)
        except DecisionProviderError as exc:
            return baseline.model_copy(
                update={
                    "routing_metadata": exc.metadata,
                    "reason": f"Jev routing failed ({exc.metadata.error_type}); {baseline.reason}",
                }
            )

        if selection.strategy not in MODEL_STRATEGIES or selection.metadata.status != "success":
            metadata = selection.metadata.model_copy(
                update={"status": "error", "error_type": "invalid_response"}
            )
            return baseline.model_copy(
                update={
                    "routing_metadata": metadata,
                    "reason": f"Jev routing returned an invalid choice; {baseline.reason}",
                }
            )

        cheap = selection.strategy == Strategy.CHEAP_MODEL
        return Decision(
            strategy=selection.strategy,
            model="cheap-model" if cheap else "strong-model",
            confidence=selection.confidence,
            estimated_cost=(
                CHEAP_MODEL_ESTIMATED_COST if cheap else STRONG_MODEL_ESTIMATED_COST
            ),
            reason="Jev selected an eligible model execution strategy.",
            routing_metadata=selection.metadata,
        )

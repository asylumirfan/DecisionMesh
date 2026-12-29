
import time

from decisionmesh.models import Decision, ExecutionResult, Strategy, Task
from decisionmesh.models.llm import ModelProviderError, ModelRunner
from decisionmesh.tools import Calculator


class Executor:
    """Execute decisions using injected models and tools."""

    def __init__(
        self,
        cheap_model: ModelRunner,
        strong_model: ModelRunner,
        calculator: Calculator,
    ) -> None:
        self.cheap_model = cheap_model
        self.strong_model = strong_model
        self.calculator = calculator

    def execute(self, task: Task, decision: Decision) -> ExecutionResult:
        """Execute a decision and return a normalized result."""

        start = time.perf_counter()
        input_tokens = None
        output_tokens = None
        usage_estimated_cost = None
        actual_cost = None
        cost_source = "unknown"
        execution_provider = None
        execution_model = None

        try:
            if decision.strategy in (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL):
                model = (
                    self.cheap_model
                    if decision.strategy == Strategy.CHEAP_MODEL
                    else self.strong_model
                )
                execution_provider = model.provider
                execution_model = model.name
                response = model.generate_with_usage(task.input)

            elif decision.strategy == Strategy.TOOL:
                execution_provider = "local"
                response = None
                output = str(self.calculator.calculate(task.input))

                actual_cost = 0.0
                cost_source = "tool"

            else:
                raise ValueError(
                    f"Unsupported execution strategy: {decision.strategy}"
                )

            if response is not None:
                output = response.text
                execution_provider = response.provider or execution_provider
                execution_model = response.model or execution_model
                input_tokens = response.input_tokens
                output_tokens = response.output_tokens
                usage_estimated_cost = response.usage_estimated_cost
                actual_cost = response.actual_cost
                cost_source = "provider_reported" if actual_cost is not None else "unknown"

            if (
                decision.strategy in (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL)
                and not output.strip()
            ):
                raise ValueError("Model returned an empty response.")

            latency_ms = (time.perf_counter() - start) * 1000

            return ExecutionResult(
                success=True,
                output=output,
                latency_ms=latency_ms,
                execution_provider=execution_provider,
                execution_model=execution_model,
                actual_cost=actual_cost,
                cost_source=cost_source,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_estimated_cost=usage_estimated_cost,
            )

        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start) * 1000

            if isinstance(exc, ModelProviderError):
                execution_provider = exc.provider or execution_provider
                if exc.partial_response is not None:
                    partial = exc.partial_response
                    execution_provider = partial.provider or execution_provider
                    execution_model = partial.model or execution_model
                    input_tokens = partial.input_tokens
                    output_tokens = partial.output_tokens
                    usage_estimated_cost = partial.usage_estimated_cost
                    actual_cost = partial.actual_cost
                    cost_source = "provider_reported" if actual_cost is not None else "unknown"

            # A failed execution may still incur provider charges.
            # Without provider usage information, its cost is unknown.
            return ExecutionResult(
                success=False,
                output=None,
                latency_ms=latency_ms,
                execution_provider=execution_provider,
                execution_model=execution_model,
                actual_cost=actual_cost,
                cost_source=cost_source,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_estimated_cost=usage_estimated_cost,
                error=str(exc),
                error_kind=exc.kind if isinstance(exc, ModelProviderError) else None,
                error_status_code=exc.status_code if isinstance(exc, ModelProviderError) else None,
            )

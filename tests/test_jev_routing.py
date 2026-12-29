import httpx
import pytest

from decisionmesh.decision import DecisionEngine, DecisionProviderError, JevDecisionProvider
from decisionmesh.decision.provider import ProviderDecision
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models import ExecutionResult, RoutingMetadata, Strategy, Task, TaskType
from decisionmesh.models.llm import ModelResponse, ModelRunner, OpenAIResponsesModel
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter, JevRouter
from decisionmesh.tools import Calculator


class StubProvider:
    def __init__(self, selection=None, error=None):
        self.selection = selection
        self.error = error
        self.calls = 0

    def choose(self, task, features, eligible):
        self.calls += 1
        assert eligible == (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL)
        if self.error:
            raise self.error
        return self.selection


def metadata(**kwargs):
    return RoutingMetadata(
        provider="jev", status="success", latency_ms=7.0, **kwargs
    )


def route(provider, task):
    return JevRouter(provider).route(task, FeatureExtractor().extract(task))


@pytest.mark.parametrize(
    "task",
    [
        Task(id="direct", input="What is 17 * 24?"),
        Task(id="math", input="Explain the area of a circle.", task_type=TaskType.MATH),
        Task(id="code", input="Write a sorting function.", task_type=TaskType.CODE),
        Task(id="code-syntax", input="Explain this: def add(a, b): return a + b"),
        Task(id="embedded", input="Explain why 2 + 2 equals 4."),
    ],
)
def test_deterministic_routes_bypass_jev(task):
    provider = StubProvider()
    features = FeatureExtractor().extract(task)
    expected = DeterministicRouter().route(task, features)
    actual = route(provider, task)
    assert actual == expected
    assert provider.calls == 0
    assert actual.routing_metadata is None


@pytest.mark.parametrize("strategy", [Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL])
def test_provider_selects_only_model_strategies(strategy):
    selection = ProviderDecision(strategy=strategy, confidence=0.9, metadata=metadata())
    provider = StubProvider(selection=selection)
    result = route(provider, Task(id="model", input="Summarize this note."))
    assert result.strategy == strategy
    assert result.confidence == 0.9
    assert result.routing_metadata == selection.metadata
    assert provider.calls == 1


@pytest.mark.parametrize("error_type", ["timeout", "http_error", "invalid_response"])
def test_provider_errors_use_deterministic_fallback(error_type):
    failure = RoutingMetadata(
        provider="jev", status="error", latency_ms=3, error_type=error_type
    )
    provider = StubProvider(error=DecisionProviderError(failure))
    task = Task(id="fallback", input="Hello")
    expected = DeterministicRouter().route(task, FeatureExtractor().extract(task))
    result = route(provider, task)
    assert result.strategy == expected.strategy
    assert result.confidence == expected.confidence
    assert result.routing_metadata == failure
    assert error_type in result.reason
    assert provider.calls == 1


@pytest.mark.parametrize("strategy", [Strategy.TOOL, Strategy.ESCALATE])
def test_provider_cannot_select_an_unsupported_strategy(strategy):
    provider = StubProvider(
        selection=ProviderDecision(strategy=strategy, confidence=1, metadata=metadata())
    )
    result = route(provider, Task(id="invalid", input="Hello"))
    assert result.strategy == Strategy.CHEAP_MODEL
    assert result.routing_metadata.status == "error"
    assert result.routing_metadata.error_type == "invalid_response"


def test_fallback_cannot_invoke_another_jev_router():
    provider = StubProvider()
    with pytest.raises(TypeError, match="DeterministicRouter"):
        JevRouter(provider, fallback_router=JevRouter(provider))
    assert provider.calls == 0


class UsageModel(ModelRunner):
    def __init__(
        self, text, input_tokens, output_tokens, cost, name="test-model", actual_cost=None
    ):
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost = cost
        self.actual_cost = actual_cost
        self._name = name
        self.calls = 0

    @property
    def name(self):
        return self._name

    @property
    def provider(self):
        return "test-provider"

    def generate(self, prompt):
        return self.text

    def generate_with_usage(self, prompt):
        self.calls += 1
        return ModelResponse(
            text=self.text,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            usage_estimated_cost=self.cost,
            actual_cost=self.actual_cost,
        )


def make_runner(provider, cheap, strong, threshold=0.75):
    return IntegrationRunner(
        feature_extractor=FeatureExtractor(),
        decision_engine=DecisionEngine(JevRouter(provider)),
        policy_engine=PolicyEngine(ConfidencePolicy(threshold), FallbackPolicy()),
        executor=Executor(cheap, strong, Calculator()),
    )


def test_jev_choice_passes_through_policy_and_costs_are_separate():
    def handler(_):
        return httpx.Response(
            200,
            json={
                "model": "jev-test",
                "answers": {
                    "model_tier": {
                        "type": "choice",
                        "choice": "cheap_model",
                        "confidence": 0.6,
                        "probabilities": {"cheap_model": 0.6, "strong_model": 0.4},
                    }
                },
                "usage": {"input_tokens": 100, "output_tokens": 10},
            },
        )

    cheap = UsageModel("cheap", 20, 2, 0.0001, "cheap-id")
    strong = UsageModel("deliberately incorrect answer", 30, 3, 0.0005, "strong-id")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(
            model="pinned",
            api_key="test-key",
            client=client,
            input_price_per_million=2,
            output_price_per_million=5,
        )
        result = make_runner(provider, cheap, strong).run(Task(id="pipeline", input="Hello"))

    assert result.initial_strategy == Strategy.CHEAP_MODEL
    assert result.final_strategy == Strategy.STRONG_MODEL
    assert result.confidence == 0.6
    assert result.routing_metadata.confidence == 0.6
    assert result.routing_metadata.status == "success"
    assert result.routing_metadata.usage_estimated_cost == pytest.approx(0.00025)
    assert result.usage_estimated_cost == pytest.approx(0.0005)
    assert result.total_usage_estimated_cost == pytest.approx(0.00075)
    assert result.execution_provider == "test-provider"
    assert result.execution_model == "strong-id"
    assert result.end_to_end_latency_ms >= result.latency_ms
    assert result.success is True
    assert result.output == "deliberately incorrect answer"
    assert result.fallback_reason is not None
    assert cheap.calls == 0
    assert strong.calls == 1


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_failure_falls_back_without_duplicate_calls(status):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status)

    cheap = UsageModel("answer", 20, 2, 0.0001)
    strong = UsageModel("strong", 30, 3, 0.0005)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(model="pinned", api_key="test-key", client=client)
        result = make_runner(provider, cheap, strong).run(Task(id="http-error", input="Hello"))

    assert len(requests) == 1
    assert cheap.calls == 1
    assert strong.calls == 0
    assert result.success is True
    assert result.routing_metadata.error_type == "http_error"
    assert result.total_usage_estimated_cost is None


def test_routing_failure_still_executes_deterministic_choice():
    def handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    cheap = UsageModel("answer", 20, 2, 0.0001)
    strong = UsageModel("strong", 30, 3, 0.0005)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(model="pinned", api_key="test-key", client=client)
        result = make_runner(provider, cheap, strong).run(Task(id="timeout", input="Hello"))
    assert result.success is True
    assert result.final_strategy == Strategy.CHEAP_MODEL
    assert result.routing_metadata.error_type == "timeout"
    assert result.total_usage_estimated_cost is None
    assert "timeout" in result.fallback_reason
    assert cheap.calls == 1
    assert strong.calls == 0


def test_execution_retry_preserves_routing_metadata():
    selection = ProviderDecision(
        strategy=Strategy.CHEAP_MODEL,
        confidence=0.9,
        metadata=metadata(confidence=0.9, usage_estimated_cost=0.0002),
    )
    cheap = UsageModel("", 20, 2, 0.0001, "cheap-id")
    strong = UsageModel("answer", 30, 3, 0.0005, "strong-id")
    result = make_runner(StubProvider(selection=selection), cheap, strong).run(
        Task(id="retry", input="Hello")
    )
    assert result.attempt_count == 2
    assert result.final_strategy == Strategy.STRONG_MODEL
    assert result.routing_metadata.confidence == 0.9
    assert result.total_usage_estimated_cost == pytest.approx(0.0008)
    assert result.execution_model == "strong-id"
    assert cheap.calls == strong.calls == 1


def test_failed_retry_remains_failed_and_is_bounded():
    selection = ProviderDecision(
        strategy=Strategy.CHEAP_MODEL, confidence=0.9, metadata=metadata(confidence=0.9)
    )
    provider = StubProvider(selection=selection)
    cheap = UsageModel("", 20, 2, 0.0001)
    strong = UsageModel("", 30, 3, 0.0005)
    result = make_runner(provider, cheap, strong).run(Task(id="failed", input="Hello"))
    assert result.success is False
    assert result.output is None
    assert result.error == "Model returned an empty response."
    assert result.attempt_count == 2
    assert provider.calls == cheap.calls == strong.calls == 1


def test_reported_costs_remain_separate_from_estimates_across_retry():
    selection = ProviderDecision(
        strategy=Strategy.CHEAP_MODEL,
        confidence=0.9,
        metadata=metadata(confidence=0.9, usage_estimated_cost=0.0002),
    )
    cheap = UsageModel("", 20, 2, 0.0001, actual_cost=0.00012)
    strong = UsageModel("answer", 30, 3, 0.0005, actual_cost=0.00055)
    result = make_runner(StubProvider(selection=selection), cheap, strong).run(
        Task(id="reported", input="Hello")
    )
    assert result.success is True
    assert result.actual_cost == pytest.approx(0.00067)
    assert result.cost_source == "provider_reported"
    assert result.usage_estimated_cost == pytest.approx(0.0006)
    assert result.total_usage_estimated_cost == pytest.approx(0.0008)


def test_calculator_has_no_jev_cost_or_request():
    provider = StubProvider()
    model = UsageModel("unused", 1, 1, 0.1)
    result = make_runner(provider, model, model, threshold=1.0).run(
        Task(id="calc", input="2 + 3")
    )
    assert result.output == "5.0"
    assert result.routing_metadata is None
    assert result.total_usage_estimated_cost == 0.0
    assert result.execution_provider == "local"
    assert result.execution_model is None
    assert provider.calls == 0
    assert model.calls == 0


def test_routing_execution_and_end_to_end_latency_are_separate(monkeypatch):
    selection = ProviderDecision(
        strategy=Strategy.CHEAP_MODEL,
        confidence=0.9,
        metadata=metadata(confidence=0.9, usage_estimated_cost=0.0002),
    )

    class FixedExecutor:
        def execute(self, task, decision):
            return ExecutionResult(
                success=True,
                output="answer",
                latency_ms=25,
                execution_provider="test-provider",
                execution_model="test-id",
                input_tokens=20,
                output_tokens=2,
                usage_estimated_cost=0.0005,
            )

    times = iter([10.0, 10.1])
    monkeypatch.setattr("decisionmesh.integration.runner.perf_counter", lambda: next(times))
    model = UsageModel("unused", 1, 1, 0.1)
    runner = make_runner(StubProvider(selection=selection), model, model)
    runner.executor = FixedExecutor()
    result = runner.run(Task(id="timing", input="Hello"))
    assert result.routing_metadata.latency_ms == 7
    assert result.latency_ms == 25
    assert result.end_to_end_latency_ms == pytest.approx(100)
    assert result.total_usage_estimated_cost == pytest.approx(0.0007)


def test_openai_execution_identity_is_reported():
    def handler(_):
        return httpx.Response(
            200, json={"output": [{"content": [{"type": "output_text", "text": "answer"}]}]}
        )

    selection = ProviderDecision(
        strategy=Strategy.CHEAP_MODEL, confidence=0.9, metadata=metadata(confidence=0.9)
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIResponsesModel(api_key="test-key", model="configured-model", client=client)
        result = make_runner(StubProvider(selection=selection), model, model).run(
            Task(id="identity", input="Hello")
        )
    assert result.success is True
    assert result.execution_provider == "openai"
    assert result.execution_model == "configured-model"
    assert result.usage_estimated_cost is None
    assert result.total_usage_estimated_cost is None

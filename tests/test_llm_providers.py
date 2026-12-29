import json

import httpx
import pytest

from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models import Decision, Strategy, Task
from decisionmesh.models.llm import (
    AnthropicMessagesModel,
    CheapModel,
    ModelProviderError,
    OpenAIResponsesModel,
    StrongModel,
)
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter
from decisionmesh.tools import Calculator


def make_model(provider, client, **kwargs):
    cls = OpenAIResponsesModel if provider == "openai" else AnthropicMessagesModel
    return cls(api_key="test-key", model="configured-id", client=client, **kwargs)


def success_body(provider):
    if provider == "openai":
        return {
            "model": "resolved-id",
            "status": "completed",
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "Hello"},
                {"type": "output_text", "text": " world"},
            ]}],
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    return {
        "model": "resolved-id",
        "stop_reason": "end_turn",
        "content": [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": " world"},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_normalized_response_and_request(provider):
    requests = []

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body["model"] == "configured-id"
        assert set(request.extensions["timeout"].values()) == {2.5}
        if provider == "openai":
            assert request.url.path == "/v1/responses"
            assert body["input"] == "Hello"
        else:
            assert request.url.path == "/v1/messages"
            assert body["messages"] == [{"role": "user", "content": "Hello"}]
            assert body["max_tokens"] == 128
        return httpx.Response(200, json=success_body(provider))

    options = {"max_tokens": 128} if provider == "anthropic" else {}
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = make_model(
            provider, client, timeout_seconds=2.5,
            input_price_per_million=2, output_price_per_million=5, **options,
        )
        result = model.generate_with_usage("Hello")
        model.close()
        assert not client.is_closed

    assert len(requests) == 1
    assert result.text == "Hello world"
    assert result.provider == provider
    assert result.model == "resolved-id"
    assert result.input_tokens == 100
    assert result.output_tokens == 20
    assert result.usage_estimated_cost == pytest.approx(0.0003)
    assert result.actual_cost is None


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_missing_usage_and_model_remain_unknown_or_use_configured_id(provider):
    body = success_body(provider)
    del body["usage"]
    del body["model"]
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        result = make_model(
            provider, client, input_price_per_million=2, output_price_per_million=5
        ).generate_with_usage("Hello")
    assert result.model == "configured-id"
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.usage_estimated_cost is None
    assert result.actual_cost is None


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("failure", "kind", "status"),
    [
        (401, "authentication", 401),
        (403, "permission", 403),
        (429, "rate_limit", 429),
        (500, "server", 500),
        (400, "request", 400),
        ("timeout", "timeout", None),
        ("connection", "unavailable", None),
    ],
)
def test_provider_failures_are_normalized(provider, failure, kind, status):
    requests = []

    def handler(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if failure == "connection":
            raise httpx.ConnectError("unavailable", request=request)
        return httpx.Response(failure, json={"error": {"message": "provider error"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = make_model(provider, client)
        with pytest.raises(ModelProviderError) as caught:
            model.generate_with_usage("Hello")
    assert len(requests) == 1
    assert caught.value.provider == provider
    assert caught.value.kind == kind
    assert caught.value.status_code == status


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("body", ["invalid_json", "array", "empty", "bad_content"])
def test_malformed_responses_are_normalized(provider, body):
    if body == "invalid_json":
        response = httpx.Response(200, text="invalid")
    elif body == "array":
        response = httpx.Response(200, json=[])
    elif body == "empty":
        response = httpx.Response(200, json={})
    else:
        response = httpx.Response(200, json={"output": None, "content": "invalid"})
    with httpx.Client(transport=httpx.MockTransport(lambda _: response)) as client:
        model = make_model(provider, client)
        with pytest.raises(ModelProviderError) as caught:
            model.generate("Hello")
    assert caught.value.kind == "invalid_response"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_incomplete_response_is_not_success(provider):
    body = success_body(provider)
    if provider == "openai":
        body["status"] = "incomplete"
    else:
        body["stop_reason"] = "max_tokens"
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        model = make_model(
            provider, client, input_price_per_million=2, output_price_per_million=5
        )
        executor = Executor(model, StrongModel(), Calculator())
        result = executor.execute(
            Task(id="incomplete", input="Hello"),
            Decision(
                strategy=Strategy.CHEAP_MODEL, confidence=0.9,
                estimated_cost=0.001, reason="test",
            ),
        )
    assert result.success is False
    assert result.error_kind == "incomplete"
    assert result.execution_provider == provider
    assert result.execution_model == "resolved-id"
    assert result.input_tokens == 100
    assert result.output_tokens == 20
    assert result.usage_estimated_cost == pytest.approx(0.0003)
    assert result.actual_cost is None


def test_anthropic_cached_tokens_are_counted_without_guessing_cost():
    body = success_body("anthropic")
    body["usage"].update(cache_creation_input_tokens=30, cache_read_input_tokens=40)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        model = make_model(
            "anthropic", client, input_price_per_million=2, output_price_per_million=5
        )
        result = model.generate_with_usage("Hello")
    assert result.input_tokens == 170
    assert result.output_tokens == 20
    assert result.usage_estimated_cost is None
    assert result.actual_cost is None


@pytest.mark.parametrize("cached_count", [None, 101])
def test_openai_unknown_or_inconsistent_cached_usage_leaves_cost_unknown(cached_count):
    body = success_body("openai")
    if cached_count is not None:
        body["usage"]["input_tokens_details"] = {"cached_tokens": cached_count}
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        model = make_model(
            "openai", client, input_price_per_million=2,
            output_price_per_million=5, cached_input_price_per_million=1,
        )
        result = model.generate_with_usage("Hello")
    assert result.input_tokens == 100
    assert result.usage_estimated_cost is None


def test_openai_cached_usage_without_a_rate_leaves_cost_unknown():
    body = success_body("openai")
    body["usage"]["input_tokens_details"] = {"cached_tokens": 40}
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        result = make_model(
            "openai", client, input_price_per_million=2, output_price_per_million=5
        ).generate_with_usage("Hello")
    assert result.input_tokens == 100
    assert result.usage_estimated_cost is None


@pytest.mark.parametrize(
    ("stop_reason", "kind"),
    [
        ("schema_enforcement_failed", "incomplete"),
        ("server_timeout", "incomplete"),
        ("unexpected", "invalid_response"),
        (None, "invalid_response"),
    ],
)
def test_anthropic_nonfinal_stop_reasons_preserve_usage(stop_reason, kind):
    body = success_body("anthropic")
    body["stop_reason"] = stop_reason
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        model = make_model("anthropic", client)
        with pytest.raises(ModelProviderError) as caught:
            model.generate("Hello")
    assert caught.value.kind == kind
    assert caught.value.partial_response.input_tokens == 100
    assert caught.value.partial_response.output_tokens == 20


def test_anthropic_rejects_malformed_content_even_with_text():
    body = success_body("anthropic")
    body["content"].append({"type": "text", "text": 123})
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client, pytest.raises(ModelProviderError) as caught:
        make_model("anthropic", client).generate("Hello")
    assert caught.value.kind == "invalid_response"


def test_anthropic_requires_a_final_stop_reason():
    body = success_body("anthropic")
    del body["stop_reason"]
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client, pytest.raises(ModelProviderError) as caught:
        make_model("anthropic", client).generate("Hello")
    assert caught.value.kind == "invalid_response"


@pytest.mark.parametrize("item", [
    {"type": "function_call", "content": [{"type": "output_text", "text": "unexpected"}]},
    {"type": "message", "role": "user", "content": [{"type": "output_text", "text": "input"}]},
    {"type": "message", "status": "incomplete", "content": [
        {"type": "output_text", "text": "partial"}
    ]},
])
def test_openai_only_accepts_completed_assistant_messages(item):
    body = success_body("openai")
    body["output"] = [item]
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client, pytest.raises(ModelProviderError) as caught:
        make_model("openai", client).generate("Hello")
    assert caught.value.kind == "invalid_response"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    ("failure", "kind"),
    [("timeout", "timeout"), ("connection", "unavailable"), ("server", "server")],
)
def test_uncertain_outcome_does_not_dispatch_a_second_model(provider, failure, kind):
    calls = []

    class CountingStrong(StrongModel):
        def generate(self, prompt):
            calls.append("strong")
            return super().generate(prompt)

    def handler(request):
        calls.append("cheap")
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if failure == "connection":
            raise httpx.ReadError("connection lost", request=request)
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        runner = IntegrationRunner(
            FeatureExtractor(),
            DecisionEngine(DeterministicRouter()),
            PolicyEngine(ConfidencePolicy(), FallbackPolicy()),
            Executor(make_model(provider, client), CountingStrong(), Calculator()),
        )
        result = runner.run(Task(id="uncertain", input="Hello"))
    assert result.success is False
    assert result.error_kind == kind
    assert result.final_strategy == Strategy.CHEAP_MODEL
    assert result.attempt_count == 1
    assert calls == ["cheap"]


def test_provider_failure_metadata_reaches_execution_result():
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(429))
    ) as client:
        model = make_model("anthropic", client)
        result = Executor(model, CheapModel(), Calculator()).execute(
            Task(id="limited", input="Hello"),
            Decision(
                strategy=Strategy.CHEAP_MODEL, confidence=0.9,
                estimated_cost=0.001, reason="test",
            ),
        )
    assert result.success is False
    assert result.error_kind == "rate_limit"
    assert result.error_status_code == 429
    assert result.execution_model == "configured-id"
    assert result.usage_estimated_cost is None
    assert result.actual_cost is None


def test_mixed_providers_use_one_bounded_retry():
    calls = {"openai": 0, "anthropic": 0}

    def openai_handler(_):
        calls["openai"] += 1
        return httpx.Response(429)

    def anthropic_handler(_):
        calls["anthropic"] += 1
        return httpx.Response(200, json=success_body("anthropic"))

    with (
        httpx.Client(transport=httpx.MockTransport(openai_handler)) as openai_client,
        httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as anthropic_client,
    ):
        runner = IntegrationRunner(
            FeatureExtractor(),
            DecisionEngine(DeterministicRouter()),
            PolicyEngine(ConfidencePolicy(), FallbackPolicy()),
            Executor(
                make_model("openai", openai_client),
                make_model("anthropic", anthropic_client),
                Calculator(),
            ),
        )
        result = runner.run(Task(id="mixed", input="Hello"))
    assert result.success is True
    assert result.attempt_count == 2
    assert result.execution_provider == "anthropic"
    assert result.execution_model == "resolved-id"
    assert result.input_tokens is None
    assert result.actual_cost is None
    assert calls == {"openai": 1, "anthropic": 1}

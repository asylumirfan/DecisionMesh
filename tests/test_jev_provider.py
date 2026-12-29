import json

import httpx
import pytest

from decisionmesh.decision import DecisionProviderError, JevDecisionProvider
from decisionmesh.features import FeatureExtractor
from decisionmesh.models import Strategy, Task

ELIGIBLE = (Strategy.CHEAP_MODEL, Strategy.STRONG_MODEL)


def response_body():
    return {
        "model": "resolved-jev",
        "answers": {
            "model_tier": {
                "type": "choice",
                "choice": "cheap_model",
                "confidence": 0.8,
                "probabilities": {"cheap_model": 0.8, "strong_model": 0.2},
            }
        },
        "usage": {"input_tokens": 120, "output_tokens": 12},
    }


def choose_with_handler(handler, **kwargs):
    task = Task(id="jev-test", input="Summarize this email.")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(
            model="pinned-jev",
            api_key="test-key",
            client=client,
            **kwargs,
        )
        return provider.choose(task, FeatureExtractor().extract(task), ELIGIBLE)


def test_jev_request_and_validated_response():
    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["authorization"] == "Bearer test-key"
        assert set(request.extensions["timeout"].values()) == {2.5}
        body = json.loads(request.content)
        assert body["model"] == "pinned-jev"
        assert body["state"]["task"] == "Summarize this email."
        assert body["state"]["task_type"] == "general"
        assert body["state"]["features"]["word_count"] == 3
        question = body["questions"]["model_tier"]
        assert question["type"] == "choice"
        assert set(question["criteria"]) == {"cheap_model", "strong_model"}
        return httpx.Response(200, json=response_body())

    result = choose_with_handler(
        handler, timeout_seconds=2.5, input_price_per_million=2.0, output_price_per_million=5.0
    )

    assert result.strategy == Strategy.CHEAP_MODEL
    assert result.confidence == 0.8
    assert result.metadata.model == "resolved-jev"
    assert result.metadata.status == "success"
    assert result.metadata.confidence == 0.8
    assert result.metadata.probabilities[Strategy.STRONG_MODEL] == 0.2
    assert result.metadata.latency_ms >= 0
    assert result.metadata.input_tokens == 120
    assert result.metadata.output_tokens == 12
    assert result.metadata.usage_estimated_cost == pytest.approx(0.0003)


def test_usage_and_cost_remain_unknown_when_unavailable():
    body = response_body()
    del body["usage"]
    result = choose_with_handler(
        lambda _: httpx.Response(200, json=body),
        input_price_per_million=2.0,
        output_price_per_million=5.0,
    )
    assert result.metadata.input_tokens is None
    assert result.metadata.output_tokens is None
    assert result.metadata.usage_estimated_cost is None


def test_usage_without_configured_prices_is_preserved():
    result = choose_with_handler(lambda _: httpx.Response(200, json=response_body()))
    assert result.metadata.input_tokens == 120
    assert result.metadata.usage_estimated_cost is None


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"type": "score", "choice": "cheap_model", "confidence": 0.8},
        {
            "type": "choice",
            "choice": "tool",
            "confidence": 0.8,
            "probabilities": {"cheap_model": 0.8, "strong_model": 0.2},
        },
        {
            "type": "choice",
            "choice": "cheap_model",
            "confidence": 1.1,
            "probabilities": {"cheap_model": 0.8, "strong_model": 0.2},
        },
        {
            "type": "choice",
            "choice": "cheap_model",
            "confidence": 0.8,
            "probabilities": {"cheap_model": 0.8},
        },
        {
            "type": "choice",
            "choice": "cheap_model",
            "confidence": 0.8,
            "probabilities": {"cheap_model": 0.8, "strong_model": 0.8},
        },
        {
            "type": "choice",
            "choice": "cheap_model",
            "confidence": 0.8,
            "probabilities": {"cheap_model": 0.2, "strong_model": 0.8},
        },
    ],
)
def test_invalid_answers_are_rejected(answer):
    body = response_body()
    body["answers"]["model_tier"] = answer
    with pytest.raises(DecisionProviderError) as caught:
        choose_with_handler(lambda _: httpx.Response(200, json=body))
    assert caught.value.metadata.error_type == "invalid_response"
    assert caught.value.metadata.input_tokens == 120


@pytest.mark.parametrize("response", [httpx.Response(200, text="not json"), httpx.Response(200, json=[])])
def test_invalid_json_shape_is_rejected(response):
    with pytest.raises(DecisionProviderError) as caught:
        choose_with_handler(lambda _: response)
    assert caught.value.metadata.error_type == "invalid_response"


@pytest.mark.parametrize("failure", ["timeout", "connection", 401, 429, 503])
def test_request_errors_are_normalized(failure):
    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if failure == "connection":
            raise httpx.ConnectError("unavailable", request=request)
        return httpx.Response(failure, json={"usage": {"input_tokens": 4, "output_tokens": 1}})

    with pytest.raises(DecisionProviderError) as caught:
        choose_with_handler(handler, input_price_per_million=2, output_price_per_million=5)
    metadata = caught.value.metadata
    assert metadata.status == "error"
    assert metadata.error_type == ("timeout" if failure == "timeout" else "http_error")
    assert metadata.latency_ms >= 0
    if isinstance(failure, int):
        assert metadata.usage_estimated_cost == pytest.approx(0.000013)
    else:
        assert metadata.usage_estimated_cost is None


def test_configuration_reads_key_from_environment(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "environment-key")
    task = Task(id="env", input="Hello")

    def handler(request):
        assert request.headers["authorization"] == "Bearer environment-key"
        return httpx.Response(200, json=response_body())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(model="pinned", client=client)
        provider.choose(task, FeatureExtractor().extract(task), ELIGIBLE)
        provider.close()
        assert not client.is_closed


def test_provider_closes_its_owned_client(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(500)))
    monkeypatch.setattr("decisionmesh.decision.jev_provider.httpx.Client", lambda: client)
    provider = JevDecisionProvider(model="pinned", api_key="test-key")
    provider.close()
    assert client.is_closed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": ""},
        {"model": " "},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"input_price_per_million": 1},
        {"input_price_per_million": -1, "output_price_per_million": 2},
    ],
)
def test_invalid_configuration_fails_before_requests(kwargs):
    config = {"model": "pinned", "api_key": "test-key", **kwargs}
    with pytest.raises(ValueError):
        JevDecisionProvider(**config)


def test_provider_rejects_non_model_strategies_without_request():
    def handler(_):
        pytest.fail("No request should be sent")

    task = Task(id="invalid", input="Hello")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = JevDecisionProvider(model="pinned", api_key="test-key", client=client)
        with pytest.raises(ValueError):
            provider.choose(task, FeatureExtractor().extract(task), (Strategy.TOOL, *ELIGIBLE))

import os

import pytest

from decisionmesh.decision import DecisionEngine
from decisionmesh.execution import Executor
from decisionmesh.features import FeatureExtractor
from decisionmesh.integration import IntegrationRunner
from decisionmesh.models import Strategy, Task
from decisionmesh.models.llm import (
    AnthropicMessagesModel,
    CheapModel,
    OpenAIResponsesModel,
    StrongModel,
    build_model,
    build_models,
)
from decisionmesh.policy import ConfidencePolicy, FallbackPolicy, PolicyEngine
from decisionmesh.router import DeterministicRouter
from decisionmesh.tools import Calculator


@pytest.fixture
def clean_config(monkeypatch):
    for name in list(os.environ):
        if name.startswith("DECISIONMESH_") or name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(name)
    return monkeypatch


@pytest.mark.parametrize(
    ("cheap_provider", "strong_provider", "cheap_type", "strong_type"),
    [
        ("openai", "anthropic", OpenAIResponsesModel, AnthropicMessagesModel),
        ("anthropic", "openai", AnthropicMessagesModel, OpenAIResponsesModel),
        ("openai", "openai", OpenAIResponsesModel, OpenAIResponsesModel),
        ("anthropic", "anthropic", AnthropicMessagesModel, AnthropicMessagesModel),
        ("mock", "anthropic", CheapModel, AnthropicMessagesModel),
        ("anthropic", "mock", AnthropicMessagesModel, StrongModel),
        ("mock", "openai", CheapModel, OpenAIResponsesModel),
        ("openai", "mock", OpenAIResponsesModel, StrongModel),
        ("mock", "mock", CheapModel, StrongModel),
    ],
)
def test_tiers_are_configured_independently(
    clean_config, cheap_provider, strong_provider, cheap_type, strong_type
):
    env = clean_config
    env.setenv("DECISIONMESH_CHEAP_PROVIDER", cheap_provider)
    env.setenv("DECISIONMESH_STRONG_PROVIDER", strong_provider)
    env.setenv("DECISIONMESH_CHEAP_MODEL", "cheap-id")
    env.setenv("DECISIONMESH_STRONG_MODEL", "strong-id")
    if "openai" in (cheap_provider, strong_provider):
        env.setenv("OPENAI_API_KEY", "test-openai")
    if "anthropic" in (cheap_provider, strong_provider):
        env.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    env.setenv("DECISIONMESH_ANTHROPIC_MAX_TOKENS", "256")
    cheap, strong = build_models()
    try:
        assert isinstance(cheap, cheap_type)
        assert isinstance(strong, strong_type)
        assert cheap.provider == cheap_provider
        assert strong.provider == strong_provider
        if cheap_provider != "mock":
            assert cheap.name == "cheap-id"
        assert strong.name == ("strong-model" if strong_provider == "mock" else "strong-id")
        for model in (cheap, strong):
            if isinstance(model, AnthropicMessagesModel):
                assert model.max_tokens == 256
    finally:
        cheap.close()
        strong.close()


def test_shared_provider_remains_a_default(clean_config):
    env = clean_config
    env.setenv("DECISIONMESH_PROVIDER", "openai")
    env.setenv("DECISIONMESH_CHEAP_MODEL", "cheap-id")
    env.setenv("DECISIONMESH_STRONG_MODEL", "strong-id")
    env.setenv("OPENAI_API_KEY", "test-key")
    env.setenv("DECISIONMESH_STRONG_PROVIDER", "mock")
    cheap, strong = build_models()
    try:
        assert isinstance(cheap, OpenAIResponsesModel)
        assert isinstance(strong, StrongModel)
    finally:
        cheap.close()
        strong.close()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"DECISIONMESH_CHEAP_PROVIDER": "unknown"}, "must be mock"),
        ({"DECISIONMESH_CHEAP_PROVIDER": "anthropic"}, "CHEAP_MODEL"),
        ({
            "DECISIONMESH_CHEAP_PROVIDER": "anthropic",
            "DECISIONMESH_CHEAP_MODEL": "id",
        }, "ANTHROPIC_API_KEY"),
        ({
            "DECISIONMESH_CHEAP_PROVIDER": "openai",
            "DECISIONMESH_CHEAP_MODEL": "id",
        }, "OPENAI_API_KEY"),
        ({
            "DECISIONMESH_CHEAP_PROVIDER": "anthropic",
            "DECISIONMESH_CHEAP_MODEL": "id",
            "ANTHROPIC_API_KEY": "test-key",
            "DECISIONMESH_CHEAP_INPUT_PRICE_PER_MILLION": "1",
        }, "Set both"),
        ({
            "DECISIONMESH_CHEAP_PROVIDER": "anthropic",
            "DECISIONMESH_CHEAP_MODEL": "id",
            "ANTHROPIC_API_KEY": "test-key",
            "DECISIONMESH_ANTHROPIC_MAX_TOKENS": "invalid",
        }, "must be an integer"),
    ],
)
def test_invalid_tier_configuration(clean_config, config, message):
    for name, value in config.items():
        clean_config.setenv(name, value)
    with pytest.raises(ValueError, match=message):
        build_model("cheap")


def test_calculator_runs_without_credentials(clean_config):
    cheap, strong = build_models()
    assert isinstance(cheap, CheapModel)
    assert isinstance(strong, StrongModel)
    runner = IntegrationRunner(
        feature_extractor=FeatureExtractor(),
        decision_engine=DecisionEngine(DeterministicRouter()),
        policy_engine=PolicyEngine(ConfidencePolicy(), FallbackPolicy()),
        executor=Executor(cheap, strong, Calculator()),
    )
    result = runner.run(Task(id="calculator", input="2 + 3"))
    assert result.success is True
    assert result.final_strategy == Strategy.TOOL
    assert result.output == "5.0"
    assert result.execution_provider == "local"

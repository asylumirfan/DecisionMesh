import os
from math import isclose, isfinite
from time import perf_counter
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from decisionmesh.decision.provider import DecisionProviderError, ProviderDecision
from decisionmesh.features import TaskFeatures
from decisionmesh.models import RoutingMetadata, Strategy, Task
from decisionmesh.models.decision import Probability

SYSTEM_ONE_URL = "https://api.typesafe.ai/v1/systemone"

_CRITERIA = {
    Strategy.CHEAP_MODEL: (
        "A lightweight model can likely complete the task with adequate quality. "
        "Prefer it for straightforward, low-risk requests."
    ),
    Strategy.STRONG_MODEL: (
        "A stronger model is likely needed for reliable quality because the task "
        "requires difficult reasoning, nuanced judgment, or detailed synthesis."
    ),
}


class _ResponseModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", allow_inf_nan=False)


class _Usage(_ResponseModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class _ChoiceAnswer(_ResponseModel):
    type: Literal["choice"]
    choice: str
    confidence: Probability
    probabilities: dict[str, Probability]


class _SystemOneResponse(_ResponseModel):
    model: str = Field(min_length=1)
    answers: dict[str, _ChoiceAnswer]
    usage: _Usage | None = None


class JevDecisionProvider:
    """Select a model tier using TypeSafe System One's choice primitive."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        input_price_per_million: float | None = None,
        output_price_per_million: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("TYPESAFE_API_KEY", "")
        if not key.strip():
            raise ValueError("Set TYPESAFE_API_KEY or supply api_key.")
        if not model.strip():
            raise ValueError("model must not be empty.")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and greater than zero.")
        if (input_price_per_million is None) != (output_price_per_million is None):
            raise ValueError("Configure both token prices, or leave both unset.")
        if any(
            price is not None and (not isfinite(price) or price < 0)
            for price in (input_price_per_million, output_price_per_million)
        ):
            raise ValueError("Configured token prices must be finite and non-negative.")

        self._api_key = key.strip()
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds
        self.input_price_per_million = input_price_per_million
        self.output_price_per_million = output_price_per_million
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client()

    def choose(
        self,
        task: Task,
        features: TaskFeatures,
        eligible: tuple[Strategy, ...],
    ) -> ProviderDecision:
        if len(eligible) < 2 or len(set(eligible)) != len(eligible):
            raise ValueError("Provide at least two distinct eligible model strategies.")
        if any(strategy not in _CRITERIA for strategy in eligible):
            raise ValueError("Jev can only choose between model strategies.")

        body = {
            "model": self.model,
            "state": {
                "task": task.input,
                "task_type": task.task_type.value,
                "features": features.model_dump(mode="json"),
            },
            "questions": {
                "model_tier": {
                    "type": "choice",
                    "instructions": (
                        "Choose the least costly model tier likely to complete "
                        "this task with adequate quality."
                    ),
                    "criteria": {strategy.value: _CRITERIA[strategy] for strategy in eligible},
                }
            },
        }
        started = perf_counter()
        try:
            response = self._client.post(
                SYSTEM_ONE_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=body,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            raise DecisionProviderError(self._metadata(started, "error", "timeout")) from None
        except httpx.HTTPError as exc:
            payload = self._read_json(exc.response) if isinstance(exc, httpx.HTTPStatusError) else None
            raise DecisionProviderError(
                self._metadata(started, "error", "http_error", payload)
            ) from None

        payload = self._read_json(response)
        try:
            parsed = _SystemOneResponse.model_validate(payload)
            answer = parsed.answers["model_tier"]
            allowed = {strategy.value for strategy in eligible}
            if (
                answer.choice not in allowed
                or set(answer.probabilities) != allowed
                or not isclose(sum(answer.probabilities.values()), 1.0, abs_tol=0.02)
                or answer.probabilities[answer.choice] < max(answer.probabilities.values())
            ):
                raise ValueError("Invalid choice distribution.")
        except (ValidationError, KeyError, ValueError):
            raise DecisionProviderError(
                self._metadata(started, "error", "invalid_response", payload)
            ) from None

        probabilities = {
            Strategy(key): value for key, value in answer.probabilities.items()
        }
        return ProviderDecision(
            strategy=Strategy(answer.choice),
            confidence=answer.confidence,
            metadata=self._metadata(
                started,
                "success",
                payload=payload,
                probabilities=probabilities,
                confidence=answer.confidence,
            ),
        )

    def close(self) -> None:
        """Close the HTTP client when this provider created it."""
        if self._owns_client:
            self._client.close()

    @staticmethod
    def _read_json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            return None

    def _metadata(
        self,
        started: float,
        status: Literal["success", "error"],
        error_type: str | None = None,
        payload: Any = None,
        probabilities: dict[Strategy, float] | None = None,
        confidence: float | None = None,
    ) -> RoutingMetadata:
        data = payload if isinstance(payload, dict) else {}
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            model = None
        try:
            usage = _Usage.model_validate(data.get("usage"))
        except ValidationError:
            usage = _Usage()
        cost = None
        if (
            usage.input_tokens is not None
            and usage.output_tokens is not None
            and self.input_price_per_million is not None
            and self.output_price_per_million is not None
        ):
            cost = (
                usage.input_tokens * self.input_price_per_million
                + usage.output_tokens * self.output_price_per_million
            ) / 1_000_000
        return RoutingMetadata(
            provider="jev",
            model=model,
            status=status,
            latency_ms=(perf_counter() - started) * 1000,
            confidence=confidence,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            usage_estimated_cost=cost,
            probabilities=probabilities or {},
            error_type=error_type,
        )

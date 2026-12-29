import json
import sys

import pytest

from decisionmesh.models.llm import ModelRunner
from scripts import smoke_provider


def test_smoke_requires_explicit_opt_in(monkeypatch):
    def unexpected_build(_):
        pytest.fail("No adapter should be built without opt-in.")

    monkeypatch.setattr(smoke_provider, "build_model", unexpected_build)
    monkeypatch.setattr(sys, "argv", ["smoke_provider", "--tier", "cheap"])
    with pytest.raises(SystemExit) as caught:
        smoke_provider.main()
    assert caught.value.code == 2


def test_smoke_reports_metadata_and_closes_adapter(monkeypatch, capsys):
    class FakeModel(ModelRunner):
        calls = 0
        closed = False

        @property
        def provider(self):
            return "anthropic"

        @property
        def name(self):
            return "test-id"

        def generate(self, prompt):
            self.calls += 1
            return "ready"

        def close(self):
            self.closed = True

    model = FakeModel()
    monkeypatch.setattr(smoke_provider, "build_model", lambda _: model)
    monkeypatch.setattr(sys, "argv", ["smoke_provider", "--tier", "strong", "--allow-live"])
    smoke_provider.main()
    output = json.loads(capsys.readouterr().out)
    assert output["success"] is True
    assert output["provider"] == "anthropic"
    assert output["model"] == "test-id"
    assert model.calls == 1
    assert model.closed

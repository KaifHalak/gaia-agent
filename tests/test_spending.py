"""Tests for the spending limit. No request is sent."""

import pytest
from smolagents import ChatMessage, LiteLLMModel, MessageRole, TokenUsage

from gaia_agent import config, models, spending


@pytest.fixture(autouse=True)
def use_fixed_prices(monkeypatch):
    """Real prices change, so the tests use their own."""
    monkeypatch.setattr(config, "MODEL_PRICES_USD", {"cheap": (1.0, 2.0), "dear": (4.0, 20.0)})


def ignore_event(event_type, **details):
    """Stands in for the run log."""


def test_cost_uses_the_price_of_the_model():
    cost = spending.estimate_cost("gemini/cheap", 1_000_000, 1_000_000)

    assert cost == pytest.approx(1.0 + 2.0)


def test_unknown_model_gets_the_highest_price():
    cost = spending.estimate_cost("unknown", 1_000_000, 0)

    assert cost == pytest.approx(4.0)


def test_spending_is_kept_between_runs():
    spending.add_spending("cheap", 1.0, "run-1")
    spending.add_spending("cheap", 1.0, "run-2")

    assert spending.read_total_spent(spending.GEMINI) == pytest.approx(2.0)
    assert spending.read_run_cost("run-1") == pytest.approx(1.0)
    assert spending.read_run_cost("run-3") == 0


def test_damaged_file_does_not_count_as_nothing_spent():
    config.SPENDING_FILE.write_text("{broken", encoding="utf-8")

    with pytest.raises(spending.SpendingRecordError):
        spending.is_limit_reached("cheap")


def test_model_sends_nothing_once_the_limit_is_reached(monkeypatch):
    sent_requests = []

    def fake_generate(self, messages, **settings):
        sent_requests.append(messages)
        usage = TokenUsage(input_tokens=1_000_000, output_tokens=0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="hi", token_usage=usage)

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    monkeypatch.setattr(config, "OPENROUTER_LIMIT_USD", 0.10)
    model = models.LoggedModel("company/cheap", ignore_event)

    model.generate([])  # costs more than the whole limit
    with pytest.raises(models.SpendingLimitReachedError) as caught:
        model.generate([])

    assert len(sent_requests) == 1
    assert models.is_out_of_credits(caught.value)  # so the run pauses and can be resumed
    assert model.is_out_of_credits


def test_the_two_accounts_are_counted_separately(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_LIMIT_USD", 1.0)
    monkeypatch.setattr(config, "OPENROUTER_LIMIT_USD", 1.0)

    spending.add_spending("gemini/cheap", 2.0)
    spending.add_spending("openrouter/company/cheap", 0.5)

    assert spending.is_limit_reached("cheap")
    assert not spending.is_limit_reached("company/cheap")
    assert spending.read_total_spent(spending.OPENROUTER) == pytest.approx(0.5)


def test_the_rebuild_has_its_own_record_and_limits():
    ringgit = config.RINGGIT_PER_USD

    assert config.OPENROUTER_LIMIT_USD * ringgit == pytest.approx(15)
    assert config.GEMINI_LIMIT_USD * ringgit == pytest.approx(3)
    assert config.MAX_RUN_COST_USD * ringgit == pytest.approx(6)

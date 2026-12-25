"""Tests for the logged model. LiteLLM itself is replaced, so no request is sent."""

import os
from types import SimpleNamespace

# Stops LiteLLM from downloading its price list when it is imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import pytest
from smolagents import ChatMessage, LiteLLMModel, MessageRole, TokenUsage

from gaia_agent import config, models


def make_model(events):
    def log_event(event_type, **details):
        events.append({"event_type": event_type, **details})

    return models.LoggedModel("some-model", log_event)


def test_logs_and_counts_every_call(monkeypatch):
    def fake_generate(self, messages, **arguments):
        return ChatMessage(role=MessageRole.ASSISTANT, content="hello",
                           token_usage=TokenUsage(input_tokens=5, output_tokens=2))

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    events = []
    model = make_model(events)

    reply = models.ask_model(model, "hi", "format")

    assert reply == "hello"
    assert (model.request_count, model.input_tokens, model.output_tokens) == (1, 5, 2)
    assert events[0]["purpose"] == "format"
    assert events[0]["input"] == "user: hi"
    assert model.purpose == "agent"


def test_daily_quota_becomes_its_own_error(monkeypatch):
    def fake_generate(self, messages, **arguments):
        raise RuntimeError('429 quotaId: "GenerateRequestsPerDayPerProjectPerModel"')

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    model = make_model([])

    with pytest.raises(models.DailyQuotaReachedError):
        models.ask_model(model, "hi", "format")

    assert model.daily_quota_reached


def test_only_temporary_errors_are_retried():
    per_minute_error = RuntimeError("429 quota GenerateRequestsPerMinute")
    per_day_error = RuntimeError("429 quota GenerateRequestsPerDay")

    assert models.is_temporary_error(per_minute_error)
    assert models.is_temporary_error(RuntimeError("503 UNAVAILABLE"))
    assert not models.is_temporary_error(per_day_error)
    assert not models.is_temporary_error(RuntimeError("invalid api key"))


def test_empty_credits_stop_the_run_like_the_daily_quota():
    assert models.is_daily_quota_text("Error code: 402 - prepaid credits are depleted")
    assert models.is_daily_quota_text("402 Payment Required")


def test_a_402_inside_other_text_does_not_stop_the_run():
    assert not models.is_daily_quota_text("the page has 402 rows")


def make_replies(monkeypatch, contents):
    """Let the fake model send these texts, one per request. Returns the list that is left."""
    contents_left = list(contents)
    choice = SimpleNamespace(
        finish_reason="stop", provider_specific_fields={"native_finish_reason": "OTHER"}
    )

    def fake_generate(self, messages, **arguments):
        return ChatMessage(role=MessageRole.ASSISTANT, content=contents_left.pop(0),
                           raw=SimpleNamespace(choices=[choice]),
                           token_usage=TokenUsage(input_tokens=5, output_tokens=0))

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)

    return contents_left


def test_empty_reply_is_asked_for_again(monkeypatch):
    make_replies(monkeypatch, [None, "hello"])
    events = []
    model = make_model(events)

    assert model.generate([]).content == "hello"
    assert model.request_count == 2  # the empty one is counted as well, it is not free
    assert events[0]["finish_reason"] == "OTHER"


def test_we_give_up_after_a_few_empty_replies(monkeypatch):
    contents_left = make_replies(monkeypatch, [None] * 10)
    model = make_model([])

    assert model.generate([]).content == ""
    assert len(contents_left) == 10 - models.EMPTY_REPLY_ATTEMPTS


def test_agent_reply_is_cut_and_the_log_keeps_all_of_it(monkeypatch):
    full_reply = "<code>\nprint(1)\nthought\nThe result was 1."
    make_replies(monkeypatch, [full_reply])
    events = []

    reply = make_model(events).generate([])

    assert reply.content == "<code>\nprint(1)"
    assert events[0]["output"] == full_reply
    assert events[1]["event_type"] == "reply_cut"


def test_only_agent_steps_are_limited(monkeypatch):
    limits = []

    def fake_generate(self, messages, **arguments):
        limits.append(arguments.get("max_tokens"))
        content = "hello" if len(limits) > 1 else None
        return ChatMessage(role=MessageRole.ASSISTANT, content=content,
                           token_usage=TokenUsage(input_tokens=5, output_tokens=2))

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    model = make_model([])

    model.generate([])  # empty at first, so the second try gets more room
    models.ask_model(model, "hi", "format")

    assert limits == [config.MAX_REPLY_TOKENS, config.MAX_REPLY_TOKENS * 2, None]


def test_broken_reply_is_asked_for_again(monkeypatch):
    replies = [RuntimeError("Gemini finished with MALFORMED_FUNCTION_CALL"), "hello"]

    def fake_generate(self, messages, **arguments):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatMessage(role=MessageRole.ASSISTANT, content=reply)

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    model = make_model([])
    message = ChatMessage(role=MessageRole.USER, content="a" * 400)

    assert model.generate([message]).content == "hello"
    assert model.input_tokens >= 100  # the broken reply is counted too


def test_only_broken_replies_give_an_empty_text_instead_of_a_crash(monkeypatch):
    def fake_generate(self, messages, **arguments):
        raise RuntimeError("Gemini finished with MALFORMED_FUNCTION_CALL")

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)

    assert make_model([]).generate([]).content == ""


def test_other_errors_are_still_raised(monkeypatch):
    def fake_generate(self, messages, **arguments):
        raise RuntimeError("invalid api key")

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)

    with pytest.raises(RuntimeError, match="invalid api key"):
        make_model([]).generate([])


def test_each_model_uses_its_own_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "gemini-key")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "openrouter-key")

    gemini = models.make_connection_settings("gemini-3.8-flash")
    deepseek = models.make_connection_settings("deepseek/deepseek-v4.1-flash-1214")

    assert (gemini["model_id"], gemini["api_key"]) == ("gemini/gemini-3.8-flash", "gemini-key")
    assert deepseek["model_id"] == "openrouter/deepseek/deepseek-v4.1-flash-1214"
    assert deepseek["api_key"] == "openrouter-key"
    assert deepseek["extra_body"]["provider"]["max_price"] == {"prompt": 0.15, "completion": 0.60}

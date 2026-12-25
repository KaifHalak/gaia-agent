"""Tests for the logged model. LiteLLM itself is replaced, so no request is sent."""

import json
from types import SimpleNamespace

import httpx
import pytest
from smolagents import ChatMessage, LiteLLMModel, MessageRole, TokenUsage

from gaia_agent import config, models, spending


def make_model(events):
    def log_event(event_type, **details):
        events.append({"event_type": event_type, **details})

    return models.LoggedModel("some/model", log_event, "run-1")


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


def test_no_credits_become_their_own_error(monkeypatch):
    def fake_generate(self, messages, **arguments):
        raise RuntimeError("Error code: 402 - insufficient credits")

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    model = make_model([])

    with pytest.raises(models.CreditsUsedUpError):
        models.ask_model(model, "hi", "format")

    assert model.is_out_of_credits


def test_only_temporary_errors_are_retried():
    assert models.is_temporary_error(RuntimeError("429 rate limit"))
    assert models.is_temporary_error(RuntimeError("503 UNAVAILABLE"))
    assert not models.is_temporary_error(RuntimeError("402 Payment Required"))
    assert not models.is_temporary_error(RuntimeError("invalid api key"))
    assert not models.is_out_of_credits(RuntimeError("the page has 402 rows"))


def make_replies(monkeypatch, contents):
    """Let the fake model send these texts, one per request. Returns the list that is left."""
    contents_left = list(contents)
    choice = SimpleNamespace(finish_reason="length")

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
    assert events[0]["finish_reason"] == "length"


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


def test_every_request_has_the_same_reply_limit(monkeypatch):
    limits = []

    def fake_generate(self, messages, **arguments):
        limits.append(arguments.get("max_tokens"))
        return ChatMessage(role=MessageRole.ASSISTANT, content="hello")

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)
    model = make_model([])

    model.generate([])
    models.ask_model(model, "hi", "final_request")

    assert limits == [config.MAX_REPLY_TOKENS] * 2


def test_other_errors_are_still_raised(monkeypatch):
    def fake_generate(self, messages, **arguments):
        raise RuntimeError("invalid api key")

    monkeypatch.setattr(LiteLLMModel, "generate", fake_generate)

    with pytest.raises(RuntimeError, match="invalid api key"):
        make_model([]).generate([])


@pytest.mark.parametrize("model_id, max_price, effort", [
    (config.FIRST_MODEL, (0.15, 0.60), None),
    (config.SECOND_MODEL, (0.13, 0.65), {"effort": "medium"}),
    (config.TIE_BREAK_MODEL, (2.60, 13.00), {"effort": "medium"}),
])
def test_settings_of_each_model(monkeypatch, model_id, max_price, effort):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "openrouter-key")

    settings = models.make_connection_settings(model_id)

    assert settings["model_id"] == f"openrouter/{model_id}"
    assert settings["api_key"] == "openrouter-key"
    provider = settings["extra_body"]["provider"]
    assert provider["max_price"] == {"prompt": max_price[0], "completion": max_price[1]}
    assert provider["require_parameters"]
    assert settings["extra_body"]["usage"] == {"include": True}
    assert settings["extra_body"].get("reasoning") == effort


@pytest.mark.parametrize("cost, expected_cost", [
    (0.000123, 0.000123),
    (None, (1000 * 0.10 + 100 * 0.50) / 1_000_000),  # estimated from the price list
])
def test_the_cost_of_openrouter_goes_through_litellm(monkeypatch, cost, expected_cost):
    """The real LiteLLM reads a made-up reply, so we know that the cost field survives it."""
    bodies_sent = []
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    if cost is not None:
        usage["cost"] = cost

    def fake_send(client, request, **arguments):
        bodies_sent.append(json.loads(request.content))
        choice = {"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": "hi"}}
        reply = {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
                 "choices": [choice], "usage": usage}
        return httpx.Response(200, json=reply, request=request)

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "fake-key")
    events = []

    def keep_event(event_type, **details):
        events.append(details)

    model = models.LoggedModel(config.SECOND_MODEL, keep_event, "run-1")

    model.generate([ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "q"}])],
                   stop_sequences=["</code>"])

    assert model.cost_usd == pytest.approx(expected_cost)
    assert spending.read_run_cost("run-1") == pytest.approx(expected_cost)
    assert events[-1]["cost_usd"] == pytest.approx(expected_cost)
    assert bodies_sent[0]["stop"] == ["</code>"]
    assert bodies_sent[0]["max_tokens"] == config.MAX_REPLY_TOKENS
    assert bodies_sent[0]["usage"] == {"include": True}
    assert bodies_sent[0]["provider"]["require_parameters"]


def test_credits_reserved_by_other_requests_are_only_a_reason_to_wait():
    error = RuntimeError("Error code: 402 - This request would exceed your available credits given "
                         "your current in-flight requests. Retry after in-flight requests settle.")

    assert not models.is_out_of_credits(error)
    assert models.is_temporary_error(error)
    assert models.is_out_of_credits(RuntimeError("Error code: 402 - Insufficient credits"))

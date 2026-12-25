"""Tests for the web search. Nothing is sent to Tavily or DuckDuckGo."""

import pytest

from gaia_agent import config, web_search
from gaia_agent.guard import LeakGuard


RESULTS = [
    {"title": "Green doors", "url": "https://example.org/door", "content": "It is\n\n[green]."},
    {"title": "Copy", "url": "https://example.org/copy", "content": "task_id: 1"},
]


class FakeResponse:
    def __init__(self, results, error=None):
        self.results = results
        self.error = error

    def raise_for_status(self):
        if self.error is not None:
            raise self.error

    def json(self):
        return {"results": self.results}


@pytest.fixture
def requests_sent(monkeypatch):
    """Returns the list of requests, and lets Tavily answer with RESULTS."""
    sent = []

    def fake_post(url, **settings):
        sent.append(settings)
        return FakeResponse(RESULTS)

    monkeypatch.setattr(config, "TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(web_search.requests, "post", fake_post)

    return sent


def make_tool(events):
    def log_event(event_type, **details):
        events.append({"event_type": event_type, **details})

    tool = web_search.WebSearchTool(log_event)
    tool.backup_tool = lambda query: f"backup for {query}"

    return tool


def test_tavily_is_asked_first(requests_sent):
    events = []

    output = make_tool(events)("door colour")

    assert "[Green doors](https://example.org/door)\nIt is [green]." in output
    assert requests_sent[0]["headers"]["Authorization"] == "Bearer test-key"
    assert "huggingface.co" in requests_sent[0]["json"]["exclude_domains"]
    assert "test-key" not in str(requests_sent[0]["json"])
    assert events == []


def test_guard_still_checks_every_result(requests_sent):
    guard = LeakGuard({"task_id": "abc", "question": "What colour is the door?"})

    clean_text, reasons = guard.filter_search_results(make_tool([])("door colour"))

    assert "Green doors" in clean_text
    assert "Copy" not in clean_text
    assert len(reasons) == 1


@pytest.mark.parametrize("response", [
    FakeResponse([]),
    FakeResponse([], RuntimeError("432 plan limit")),
])
def test_duckduckgo_takes_over(requests_sent, monkeypatch, response):
    monkeypatch.setattr(web_search.requests, "post", lambda url, **settings: response)
    events = []

    assert make_tool(events)("door colour") == "backup for door colour"
    assert events[0]["event_type"] == "search_backup"


def test_duckduckgo_is_used_without_a_key(requests_sent, monkeypatch):
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")

    assert make_tool([])("door colour") == "backup for door colour"
    assert requests_sent == []

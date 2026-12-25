"""Tests for the live view in the terminal."""

import io

import pytest
from rich.console import Console

from gaia_agent import config, live_view
from gaia_agent.run_log import RunLog


@pytest.fixture
def screen(monkeypatch):
    """Returns the text that would be on the screen."""
    text = io.StringIO()
    monkeypatch.setattr(live_view, "CONSOLE", Console(file=text, width=200))

    return text


def test_run_log_shows_events_without_keys(screen, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SECRET_VALUES", ["my-secret"])
    run_log = RunLog(tmp_path / "run", {})
    run_log.show_event = live_view.show_event

    run_log.write_event("tool_call", tool="web_search", inputs={"query": "cats my-secret"},
                        output="[proven] a result", duration_seconds=1.2)

    assert "web_search" in screen.getvalue()
    assert "[proven] a result" in screen.getvalue()
    assert "my-secret" not in screen.getvalue()


def test_long_text_is_cut(screen):
    live_view.show_event({"event_type": "format", "after": "a" * 5000})

    assert "more characters in the log" in screen.getvalue()


def test_broken_event_does_not_stop_the_run(screen):
    live_view.show_event({"event_type": "tool_call"})


def test_other_events_are_not_shown(screen):
    live_view.show_event({"event_type": "lessons", "lessons": "text"})

    assert screen.getvalue() == ""

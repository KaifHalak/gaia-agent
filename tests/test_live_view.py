"""Tests for the lines in the terminal."""

import io

import pytest
from rich.console import Console

from gaia_agent import config, live_view
from gaia_agent.runner import Job


@pytest.fixture
def screen(monkeypatch):
    """Returns the text that would be on the screen."""
    text = io.StringIO()
    monkeypatch.setattr(live_view, "CONSOLE", Console(file=text, width=200))

    return text


def test_one_line_per_start_end_and_tie_break(screen, monkeypatch):
    monkeypatch.setattr(config, "SECRET_VALUES", ["my-secret"])
    job = Job({"task_id": "abcdefgh-123"}, "tie_break", ["[1]\nmy-secret", "2"])

    live_view.show_start(job, "some-model")
    live_view.show_tie_break(job)
    live_view.show_end({"task_id": "abcdefgh-123", "attempt_name": "first", "status": "answered",
                        "final_answer": "a" * 500, "seconds": 3, "steps_used": 2})

    lines = screen.getvalue().strip().splitlines()
    assert len(lines) == 3
    assert all("abcdefgh" in line for line in lines)
    assert "[1]" in lines[1]
    assert "my-secret" not in screen.getvalue()
    assert lines[2].endswith("...")

"""Tests for submitting. The POST request is always faked, so nothing is ever sent."""

import json

import pytest

from gaia_agent import config, submit
from gaia_agent.run_log import RunLog


QUESTIONS = [{"task_id": f"task-{number}"} for number in range(20)]


class FakeResponse:
    """Stands in for a requests response."""

    def raise_for_status(self):
        pass

    def json(self):
        return {"score": 50}


@pytest.fixture
def sent_requests(tmp_path, monkeypatch):
    """Fake the questions and the POST request, and collect what would have been sent."""
    sent = []

    def fake_post(url, json, timeout):
        sent.append((url, json))
        return FakeResponse()

    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")
    monkeypatch.setattr(submit, "load_questions", lambda: QUESTIONS)
    monkeypatch.setattr(submit, "load_course_task_ids", lambda: set())
    monkeypatch.setattr(submit.requests, "post", fake_post)

    return sent


def make_run(number_of_answers=20):
    """Write a run that answers the first few questions."""
    log = RunLog.create("real", {})
    for number, question in enumerate(QUESTIONS[:number_of_answers]):
        log.write_result({"task_id": question["task_id"], "pass_number": 1,
                          "status": "answered", "final_answer": f" answer {number} ", "flags": []})

    return log.run_folder


@pytest.mark.parametrize("reply", ["", "no", "y", "YES", "yes please"])
def test_nothing_is_sent_without_yes(sent_requests, reply):
    result = submit.submit_run(make_run(), "user", "link", ask_user=lambda prompt: reply)

    assert result is None
    assert sent_requests == []


def test_yes_sends_all_answers_and_saves_the_response(sent_requests, capsys):
    run_folder = make_run()

    result = submit.submit_run(run_folder, "user", "link", ask_user=lambda prompt: "yes")

    url, payload = sent_requests[0]
    assert url.endswith("/submit")
    assert payload["username"] == "user"
    assert payload["agent_code"] == "link"
    assert len(payload["answers"]) == 20
    assert payload["answers"][0] == {"task_id": "task-0", "submitted_answer": "answer 0"}
    assert result == {"score": 50}
    saved_response = run_folder / "submission_response.json"
    assert json.loads(saved_response.read_text(encoding="utf-8")) == {"score": 50}
    assert "answer 19" in capsys.readouterr().out


def test_a_run_with_missing_answers_is_refused_before_asking(sent_requests):
    def fail_if_asked(prompt):
        raise AssertionError("The user should not be asked")

    with pytest.raises(ValueError, match="task-19"):
        submit.submit_run(make_run(19), "user", "link", ask_user=fail_if_asked)
    assert sent_requests == []

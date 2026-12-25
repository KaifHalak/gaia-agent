"""Tests for the run summary and the comparison of two runs."""

import json

import pytest

from gaia_agent import config, evaluate, report
from gaia_agent.run_log import RunLog


@pytest.fixture(autouse=True)
def use_temporary_folders(tmp_path, monkeypatch):
    """Use temporary folders, a fake practice answer and no course questions."""
    answers_file = tmp_path / "answers.json"
    answers_file.write_text(json.dumps({"a": "right"}), encoding="utf-8")

    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "PRACTICE_ANSWERS_FILE", answers_file)
    monkeypatch.setattr(evaluate, "load_course_task_ids", lambda: {"course-1"})


def make_run(label, task_id="a", final_answer="right"):
    """Write a small run with one question, two searches and one failed step."""
    log = RunLog.create(label, {})
    place = {"task_id": task_id, "pass_number": 1}

    log.write_event("tool_call", **place, step_number=1, tool="search",
                    inputs={"query": "bad words"}, output="", error=None, problem="empty result",
                    duration_seconds=1.5, cache_hit=False)
    log.write_event("result_check", **place, step_number=2, verdict="no", unhelpful_in_a_row=1)
    for _ in range(2):
        log.write_event("tool_call", **place, step_number=2, tool="search",
                        inputs={"query": "good words"}, output="page", error=None,
                        problem=None, duration_seconds=1.0, cache_hit=False)
    log.write_event("result_check", **place, step_number=3, verdict="yes", unhelpful_in_a_row=0)
    log.write_event("agent_step", **place, step_number=3, error="NameError")

    log.write_result({**place, "final_answer": final_answer, "raw_answer": final_answer,
                      "answer_before_check": "wrong", "flags": ["step_limit"], "requests": 4,
                      "input_tokens": 100, "output_tokens": 20, "seconds": 9.0, "error": None})

    return log.run_folder


def test_summary_covers_the_logs_and_is_saved():
    run_folder = make_run("first")

    summary = report.summarise_run(run_folder)

    assert (run_folder / "summary.md").read_text(encoding="utf-8") == summary
    assert "Score: 1 of 1" in summary
    assert "a: step_limit" in summary
    assert "| search | 3 | 0 | 1 | 1 | 0 | 3.5 |" in summary
    assert "the check FIXED the answer" in summary
    assert "bad words" in summary.split("-> worked:")[0]
    assert "good words" in summary.split("-> worked:")[1]
    assert "called 2 times" in summary
    assert "NameError" in summary


def test_course_run_has_no_score():
    summary = report.summarise_run(make_run("real", task_id="course-1"))

    assert "Score:" not in summary
    assert "Only known for practice runs." in summary


def test_comparison_shows_changed_answers_and_scores():
    comparison = report.compare_runs(
        make_run("first"), make_run("second", final_answer="other | answer")
    )

    assert "Score: 1 of 1 -> 0 of 1" in comparison
    assert "right -> wrong" in comparison
    assert "other \\| answer" in comparison
    assert "Requests: 4 -> 4" in comparison

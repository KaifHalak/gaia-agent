"""Tests for the run summary and the comparison of two runs."""

import json

import pytest

from gaia_agent import config, evaluate, report
from gaia_agent.run_log import RunLog


@pytest.fixture(autouse=True)
def use_temporary_folders(tmp_path, monkeypatch):
    """Use temporary folders, a fake practice answer and no course questions."""
    answers_file = tmp_path / "answers.json"
    answers_file.write_text(json.dumps({"a": "Secret Town"}), encoding="utf-8")

    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "PRACTICE_ANSWERS_FILE", answers_file)
    monkeypatch.setattr(evaluate, "load_course_task_ids", lambda: {"course-1"})


def make_run(label, task_id="a", first="Secret Town", second="secret town.", tie_break=None):
    """Write a small run with one question."""
    log = RunLog.create(label, {})
    log.write_event("tool_call", task_id=task_id, tool="web_search", error="down",
                    problem="error text")
    log.write_event("guard_block", task_id=task_id, rule="https://x.org: discusses the benchmark")
    log.write_event("model_call", task_id=task_id, cost_usd=0.25)

    attempts = {"first": first, "second": second}
    if tie_break is not None:
        attempts["tie_break"] = tie_break
    for attempt_name, answer in attempts.items():
        log.write_result({"task_id": task_id, "attempt_name": attempt_name,
                          "final_answer": answer, "seconds": 10.0, "cost_usd": 0.1,
                          "error": None})
    log.finish("finished", 90.0)

    return log.run_folder


def test_summary_shows_scores_costs_and_failures():
    run_folder = make_run("first", first="secret town")

    summary = report.summarise_run(run_folder)

    assert (run_folder / "summary.md").read_text(encoding="utf-8") == summary
    assert "Strict score (course): 0 of 1" in summary
    assert "GAIA score: 1 of 1" in summary
    assert "| a | yes | first | 20 | RM0.832 | right (GAIA only) |" in summary
    assert "Total cost: RM1.040" in summary
    assert "Wall-clock minutes: 1.5" in summary
    assert "| web_search | 1 | 1 |" in summary
    assert "- discusses the benchmark: 1" in summary
    assert "Secret Town" not in summary  # the correct answer is never shown


def test_wrong_answer_and_tie_break_are_reported():
    summary = report.summarise_run(make_run("first", first="x", second="y", tie_break="z"))

    assert "| a | no | tie_break | 30 |" in summary
    assert "wrong" in summary
    assert "Secret Town" not in summary


def test_course_run_has_no_score():
    summary = report.summarise_run(make_run("real", task_id="course-1"))

    assert "score" not in summary
    assert "| course-1 | yes | first |" in summary


def test_comparison_shows_changed_answers_and_scores():
    comparison = report.compare_runs(
        make_run("first"), make_run("second", first="other | answer", second="other | answer")
    )

    assert "Strict score (course): 1 of 1 -> 0 of 1" in comparison
    assert "right -> wrong" in comparison
    assert "other \\| answer" in comparison


def test_a_run_of_version_1_is_named_as_such(tmp_path):
    old_folder = tmp_path / "old_run"
    old_folder.mkdir()
    (old_folder / "run.json").write_text('{"settings": {}}', encoding="utf-8")

    assert "version 1" in report.summarise_run(old_folder)
    assert "version 1" in report.compare_runs(make_run("new"), old_folder)
    assert not (old_folder / "summary.md").exists()

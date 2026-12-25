"""Tests for the run log: secrets, long texts, resuming and choosing between attempts."""

import json
import threading

import pytest

from gaia_agent import config, run_log
from gaia_agent.run_log import RunLog, choose_final_results


FAKE_SECRET = "fake-secret-value-123"


@pytest.fixture(autouse=True)
def use_temporary_settings(tmp_path, monkeypatch):
    """Every test writes into its own temporary folder and uses a made-up secret."""
    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")
    monkeypatch.setattr(config, "SECRET_VALUES", [FAKE_SECRET])
    monkeypatch.setattr(config, "MAX_LOGGED_CHARACTERS", 100)


def test_secrets_are_removed_everywhere():
    log = RunLog.create("test", {"token": FAKE_SECRET})
    log.write_event(
        "tool_call",
        inputs={"nested": [{"key": f"Bearer {FAKE_SECRET}"}], FAKE_SECRET: 1},
        error=ValueError(FAKE_SECRET),
    )
    log.write_result({"task_id": "a", "raw_answer": FAKE_SECRET})
    log.finish("finished")

    for file_path in log.run_folder.iterdir():
        assert FAKE_SECRET not in file_path.read_text(encoding="utf-8")


def test_secret_at_the_cut_point_is_removed_before_cutting():
    log = RunLog.create("test", {})
    log.write_event("tool_call", output="x" * 90 + FAKE_SECRET)

    assert "fake-secr" not in log.events_file.read_text(encoding="utf-8")


def test_long_text_is_cut_and_the_length_is_noted():
    log = RunLog.create("test", {})
    log.write_event("tool_call", output={"page": "y" * 500})

    output = log.read_events()[0]["output"]["page"]
    assert output.startswith("y" * 100 + "...")
    assert "original length: 500" in output


def test_values_that_are_not_json_become_strings(tmp_path):
    log = RunLog.create("test", {})
    log.write_event("tool_call", output=tmp_path, score=float("nan"))

    event = log.read_events()[0]
    assert event["output"] == str(tmp_path)
    assert event["score"] == "nan"


def test_resume_keeps_earlier_lines_and_survives_a_half_written_line():
    first_log = RunLog.create("test", {"question_set": "practice"})
    first_log.write_result({"task_id": "a", "pass_number": 1})
    with first_log.results_file.open("a", encoding="utf-8") as results_file:
        results_file.write('{"task_id": "b", "pa')

    resumed_log = RunLog.open(first_log.run_folder)
    resumed_log.write_result({"task_id": "c", "pass_number": 1})

    assert [result["task_id"] for result in resumed_log.read_results()] == ["a", "c"]
    assert resumed_log.settings == {"question_set": "practice"}


def test_a_second_run_with_the_same_label_gets_its_own_folder():
    assert RunLog.create("same", {}).run_folder != RunLog.create("same", {}).run_folder


def test_finish_writes_totals_and_status():
    log = RunLog.create("test", {})
    log.write_event("model_call", input_tokens=10, output_tokens=5)
    log.write_event("model_call", input_tokens=None, output_tokens=None, error="boom")
    log.write_result({"task_id": "a", "seconds": 2.5})
    log.finish("stopped_quota")

    run_information = json.loads(log.run_file.read_text(encoding="utf-8"))
    assert run_information["status"] == "stopped_quota"
    assert run_information["totals"] == {
        "requests": 2, "input_tokens": 10, "output_tokens": 5, "seconds": 2.5,
    }


def test_finish_refuses_an_unknown_status():
    with pytest.raises(ValueError):
        RunLog.create("test", {}).finish("done")


def test_git_commit_is_none_without_a_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_FOLDER", tmp_path / "does_not_exist")

    assert run_log.find_git_commit() is None


def test_writing_from_many_threads_keeps_every_line():
    log = RunLog.create("test", {})
    threads = [threading.Thread(target=log.write_event, args=("x",)) for _ in range(30)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(log.read_events()) == 30


def make_result(pass_number, final_answer, flags=(), status="answered"):
    """Build a small attempt result for one question."""
    return {
        "task_id": "a",
        "pass_number": pass_number,
        "status": status,
        "final_answer": final_answer,
        "flags": list(flags),
    }


@pytest.mark.parametrize(
    "first, second, expected_answer",
    [
        (make_result(1, "one", ["step_limit"]), make_result(2, "two"), "two"),
        (make_result(1, "one", ["step_limit"]), make_result(2, "two", ["step_limit"]), "one"),
        (make_result(1, "one", ["step_limit"]), make_result(2, "two", status="error"), "one"),
        (make_result(1, "", ["no_answer"]), make_result(2, "two", ["step_limit"]), "two"),
        (make_result(1, "one", ["step_limit"]), make_result(2, "", status="answered"), "one"),
    ],
)
def test_choose_final_results(first, second, expected_answer):
    assert choose_final_results([first, second])["a"]["final_answer"] == expected_answer


def test_choose_final_results_uses_the_newest_line_of_an_attempt():
    results = [make_result(1, None, status="quota"), make_result(1, "retried")]

    assert choose_final_results(results)["a"]["final_answer"] == "retried"

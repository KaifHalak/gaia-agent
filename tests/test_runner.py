"""
Tests for the runner. The attempts run in real processes, with a fake solve function, so no
model is ever asked.

The plan of a question says what each attempt does, ie {"first": {"answer": "4"}}.
"""

import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from gaia_agent import config, runner, shared_lock, spending
from gaia_agent.run_log import RunLog, choose_final_results


# =====================================================================
# The fake solver
# =====================================================================

def fake_solve(question, attempt_name, model_id, run_log, earlier_answers):
    """Does what the plan of the question says. It runs inside a worker process."""
    plan = question["plan"].get(attempt_name, {})
    calls_file = Path(run_log.run_folder) / "calls.txt"
    with shared_lock.hold():
        with calls_file.open("a", encoding="utf-8") as calls:
            calls.write(f"{question['task_id']} {attempt_name}\n")

    # "once" files make something happen the first time only.
    once_file = Path(run_log.run_folder) / f"{question['task_id']}_{attempt_name}.once"
    is_first_time = not once_file.exists()
    once_file.touch()
    if plan.get("crash") == "always" or (plan.get("crash") == "once" and is_first_time):
        os._exit(1)
    if plan.get("hang") and is_first_time:
        time.sleep(60)

    spending.add_spending(model_id, plan.get("cost", 0.0), run_log.run_id)

    return {
        "task_id": question["task_id"],
        "attempt_name": attempt_name,
        "status": plan.get("status", "answered"),
        "final_answer": plan.get("answer", "same"),
        "hit_step_limit": plan.get("limit", False),
        "earlier_answers": list(earlier_answers),
        "seconds": 1.0,
        "steps_used": 1,
        "cost_usd": plan.get("cost", 0.0),
        "error": plan.get("error"),
    }


def make_question(task_id, **plan):
    return {"task_id": task_id, "question": "made up", "file_name": "", "plan": plan}


@pytest.fixture(autouse=True)
def use_temporary_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")


def read_calls(run_log):
    return sorted((run_log.run_folder / "calls.txt").read_text(encoding="utf-8").splitlines())


def read_status(run_log):
    return run_log.read_run_information()["status"]


def find_result(run_log, task_id, attempt_name):
    matches = [result for result in run_log.read_results()
               if (result["task_id"], result["attempt_name"]) == (task_id, attempt_name)]

    return matches[-1]


# =====================================================================
# Decisions
# =====================================================================

def make_result(answer, limit=False):
    return {"final_answer": answer, "hit_step_limit": limit}


@pytest.mark.parametrize("first, second, expected", [
    (make_result("Paris"), make_result("paris."), False),
    (make_result("Paris"), make_result("Rome"), True),
    (make_result("Paris"), make_result(""), True),
    (make_result(""), make_result(""), True),
    (make_result("Paris", limit=True), make_result("Paris"), False),
    (make_result("Paris"), make_result("Paris", limit=True), False),
])
def test_when_a_tie_break_is_needed(first, second, expected):
    assert runner.needs_tie_break(first, second) == expected


def test_each_attempt_has_its_model():
    assert runner.find_model("first").startswith("deepseek/")
    assert "haiku" in runner.find_model("second")
    assert "sonnet" in runner.find_model("tie_break")


# =====================================================================
# Whole runs, with several processes
# =====================================================================

def test_tie_breaks_only_where_the_first_two_do_not_agree():
    questions = [
        make_question("agree", first={"answer": "Paris"}, second={"answer": "paris"}),
        make_question("differ", first={"answer": "1"}, second={"answer": "2"},
                      tie_break={"answer": "3"}),
        make_question("missing", first={"answer": "", "status": "error"},
                      tie_break={"answer": "", "status": "error"}),
        make_question("limit", second={"limit": True}),
    ]
    run_log = RunLog.create("test", {})

    status = runner.run_questions(questions, run_log, solve=fake_solve, worker_count=3)

    assert status == read_status(run_log) == "finished"
    assert [call for call in read_calls(run_log) if "tie_break" in call] == [
        "differ tie_break", "missing tie_break",
    ]
    assert find_result(run_log, "differ", "tie_break")["earlier_answers"] == ["1", "2"]
    finals = choose_final_results(run_log.read_results())
    assert finals["agree"]["final_answer"] == "Paris"  # the text of the first
    assert finals["differ"]["final_answer"] == "3"
    assert finals["missing"]["final_answer"] == "same"  # the second is all there is


def test_resume_skips_finished_attempts_and_makes_missing_tie_breaks():
    question = make_question("a", first={"answer": "1"}, second={"answer": "2"},
                             tie_break={"answer": "3"})
    run_log = RunLog.create("test", {})
    run_log.write_result({"task_id": "a", "attempt_name": "first", "status": "answered",
                          "final_answer": "1", "error": None})
    run_log.write_result({"task_id": "a", "attempt_name": "second", "status": "answered",
                          "final_answer": "2", "error": None})

    runner.run_questions([question], run_log, solve=fake_solve, worker_count=2)

    assert read_calls(run_log) == ["a tie_break"]


def test_outside_problems_and_quota_are_tried_again():
    run_log = RunLog.create("test", {})
    base = {"attempt_name": "first", "status": "error"}
    run_log.write_result({**base, "task_id": "a", "error": "AttachmentDownloadError: no"})
    run_log.write_result({**base, "task_id": "b", "error": "AgentGenerationError: broken"})
    run_log.write_result({**base, "task_id": "c", "error": "WorkerCrashedError: died"})
    run_log.write_result({**base, "task_id": "d", "status": "quota", "error": None})
    run_log.write_result({**base, "task_id": "e", "error": "ValueError: something else"})

    assert list(runner.find_finished_attempts(run_log)) == [("e", "first")]


def test_the_quota_stops_new_attempts_and_the_run_can_be_resumed():
    questions = [make_question("a", first={"status": "quota", "answer": ""}),
                 make_question("b")]
    run_log = RunLog.create("test", {})

    status = runner.run_questions(questions, run_log, solve=fake_solve, worker_count=1)

    assert status == read_status(run_log) == "stopped_quota"
    assert read_calls(run_log) == ["a first"]


def test_the_run_cost_stops_new_attempts(monkeypatch):
    monkeypatch.setattr(config, "MAX_RUN_COST_USD", 1.0)
    questions = [make_question("a", first={"cost": 2.0}), make_question("b")]
    run_log = RunLog.create("test", {})

    status = runner.run_questions(questions, run_log, solve=fake_solve, worker_count=1)

    assert status == read_status(run_log) == "stopped_run_cost"
    assert read_calls(run_log) == ["a first"]

    # With a higher limit the rest is run.
    monkeypatch.setattr(config, "MAX_RUN_COST_USD", 5.0)
    assert runner.run_questions(questions, run_log, solve=fake_solve, worker_count=2) == "finished"
    assert len(read_calls(run_log)) == 4


def test_a_crashed_worker_does_not_lose_the_run():
    questions = [
        make_question("once", first={"crash": "once"}),
        make_question("always", first={"crash": "always"}, tie_break={"answer": "rescued"}),
        make_question("fine"),
    ]
    run_log = RunLog.create("test", {})

    status = runner.run_questions(questions, run_log, solve=fake_solve, worker_count=3)

    assert status == "finished"
    assert find_result(run_log, "once", "first")["status"] == "answered"
    assert find_result(run_log, "always", "first")["error"].startswith("WorkerCrashedError")
    assert read_calls(run_log).count("always first") == 2  # one retry
    assert read_calls(run_log).count("fine first") == 1  # the others are not touched
    assert choose_final_results(run_log.read_results())["always"]["final_answer"] == "rescued"


def test_ctrl_c_stops_the_workers_and_leaves_a_resumable_run(monkeypatch):
    question = make_question("a", first={"hang": True}, second={"hang": True})
    run_log = RunLog.create("test", {})

    def press_ctrl_c(*arguments, **named_arguments):
        calls_file = run_log.run_folder / "calls.txt"
        deadline = time.time() + 30
        while not calls_file.exists() or len(read_calls(run_log)) < 2:
            assert time.time() < deadline
            time.sleep(0.1)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(runner, "wait", press_ctrl_c)
        status = runner.run_questions([question], run_log, solve=fake_solve, worker_count=2)

    assert status == read_status(run_log) == "interrupted"
    assert run_log.read_results() == []
    assert not multiprocessing.active_children()

    assert runner.run_questions([question], run_log, solve=fake_solve, worker_count=2) == "finished"
    assert len(run_log.read_results()) == 2


# =====================================================================
# The shared lock
# =====================================================================

def write_many(lock, spending_file, run_folder, count):
    """Write many times from one process. Used by the test below."""
    shared_lock.use_lock(lock)
    config.SPENDING_FILE = spending_file
    run_log = RunLog.open(run_folder)
    for _ in range(count):
        spending.add_spending("deepseek/some-model", 1.0, run_log.run_id)
        run_log.write_event("tool_call", output="x" * 20_000)


def test_processes_writing_at_once_lose_nothing():
    run_log = RunLog.create("test", {})
    context = multiprocessing.get_context("spawn")
    lock = context.RLock()
    arguments = (lock, config.SPENDING_FILE, str(run_log.run_folder), 25)
    processes = [context.Process(target=write_many, args=arguments) for _ in range(4)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()

    assert spending.read_total_spent(spending.OPENROUTER) == 100.0
    assert spending.read_run_cost(run_log.run_id) == 100.0
    lines = run_log.events_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100
    assert all(json.loads(line)["event_type"] == "tool_call" for line in lines)

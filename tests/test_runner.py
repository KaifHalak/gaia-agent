"""Tests for the runner, with a fake solve function and a fake log."""

from gaia_agent.runner import run_questions


class FakeRunLog:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.status = None

    def read_results(self):
        return list(self.results)

    def write_event(self, event_type, **details):
        """The events do not matter here."""

    def write_result(self, result):
        self.results.append(result)

    def finish(self, status):
        self.status = status


def make_result(task_id, pass_number, status="answered", flags=()):
    return {"task_id": task_id, "pass_number": pass_number, "status": status,
            "flags": list(flags), "lessons": f"notes of {task_id}"}


QUESTIONS = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]


def test_second_pass_only_retries_flagged_questions():
    calls = []

    def solve(question, pass_number, model_id, lessons, run_log):
        calls.append((question["task_id"], pass_number, lessons))
        if question["task_id"] == "a":
            raise RuntimeError("crash")
        flags = ["step_limit"] if question["task_id"] == "b" else []
        return make_result(question["task_id"], pass_number, flags=flags)

    run_log = FakeRunLog()
    run_questions(QUESTIONS, run_log, solve=solve)

    assert [call[:2] for call in calls] == [("a", 1), ("b", 1), ("c", 1), ("a", 2), ("b", 2)]
    assert calls[-1][2] == "notes of b"
    assert run_log.status == "finished"
    assert run_log.results[0]["status"] == "error"


def test_quota_stops_the_run_and_resume_retries_it():
    def solve_until_quota(question, pass_number, model_id, lessons, run_log):
        status = "quota" if question["task_id"] == "b" else "answered"
        return make_result(question["task_id"], pass_number, status)

    run_log = FakeRunLog()
    run_questions(QUESTIONS, run_log, solve=solve_until_quota)
    assert run_log.status == "stopped_quota"
    assert len(run_log.results) == 2

    calls = []

    def solve(question, pass_number, model_id, lessons, run_log):
        calls.append(question["task_id"])
        return make_result(question["task_id"], pass_number)

    run_questions(QUESTIONS, run_log, solve=solve)

    assert calls == ["b", "c"]
    assert run_log.status == "finished"


def test_outside_problems_are_tried_again_on_resume(tmp_path):
    from gaia_agent.run_log import RunLog
    from gaia_agent.runner import find_finished_attempts

    run_log = RunLog(tmp_path / "missing_file", {})
    result = {"task_id": "a", "pass_number": 1, "status": "error"}
    run_log.write_result({**result, "error": "AttachmentDownloadError: Cannot download a.png"})
    run_log.write_result({**result, "task_id": "c", "error": "AgentGenerationError: broken"})
    run_log.write_result({**result, "task_id": "b", "error": "ValueError: something else"})

    assert list(find_finished_attempts(run_log)) == [("b", 1)]

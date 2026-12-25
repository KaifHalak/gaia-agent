"""
Runs a list of questions in two passes, and can continue a run that stopped.

    pass 1: the cheaper model answers every question
    pass 2: the stronger model retries only the flagged questions
"""

from smolagents import AgentGenerationError

from gaia_agent import config
from gaia_agent.agent import solve_attempt
from gaia_agent.attachments import AttachmentDownloadError


# Errors that are not the agent's fault, so "resume" tries these questions again
OUTSIDE_PROBLEMS = (AttachmentDownloadError.__name__, AgentGenerationError.__name__)


# =====================================================================
# Helpers
# =====================================================================

def make_error_result(question, pass_number, model_id, error):
    """Returns a result (dict) for an attempt that crashed."""
    return {
        "task_id": question["task_id"],
        "pass_number": pass_number,
        "model": model_id,
        "status": "error",
        "raw_answer": "",
        "answer_before_check": "",
        "final_answer": "",
        "sources": [],
        "flags": ["error", "no_answer"],
        "lessons": "",
        "steps_used": 0,
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 0.0,
        "error": f"{type(error).__name__}: {error}",
    }


def find_finished_attempts(run_log):
    """Find the attempts that do not need to run again.

    An attempt that stopped on the daily quota is NOT finished. The same goes for one whose
    file could not be downloaded or whose model request failed. Those say nothing about how well
    the agent solves the question.

    Returns:
        A dict of (task_id, pass_number) -> result.
    """
    finished_attempts = {}
    for result in run_log.read_results():
        error_message = result.get("error") or ""
        has_outside_problem = error_message.startswith(OUTSIDE_PROBLEMS)

        if result["status"] != "quota" and not has_outside_problem:
            finished_attempts[(result["task_id"], result["pass_number"])] = result

    return finished_attempts


def run_one_attempt(question, pass_number, model_id, lessons, run_log, solve):
    """Run one attempt and save its result. A crash is recorded instead of raised.

    Returns:
        The result (dict).
    """
    print(f"Pass {pass_number}, question {question['task_id']} ({model_id})")
    run_log.write_event(
        "question",
        task_id=question["task_id"],
        pass_number=pass_number,
        model=model_id,
        question=question.get("question"),
        file_name=question.get("file_name"),
    )

    try:
        result = solve(question, pass_number, model_id, lessons, run_log)
    except Exception as error:
        result = make_error_result(question, pass_number, model_id, error)

    run_log.write_result(result)
    flags = ", ".join(result["flags"]) or "none"
    print(f"    status: {result['status']}, flags: {flags}")

    return result


# =====================================================================
# The run
# =====================================================================

def run_questions(questions, run_log, solve=solve_attempt, first_pass_only=False):
    """Run both passes over the questions, and finish the log.

    solve can be replaced by the tests. first_pass_only leaves out the second pass, which is
    the fair way to compare two models.
    """
    finished_attempts = find_finished_attempts(run_log)
    passes = [(1, config.FIRST_PASS_MODEL), (2, config.SECOND_PASS_MODEL)]
    if first_pass_only:
        passes = passes[:1]

    for pass_number, model_id in passes:
        for question in questions:
            task_id = question["task_id"]
            if (task_id, pass_number) in finished_attempts:
                continue

            lessons = ""
            if pass_number == 2:
                first_result = finished_attempts.get((task_id, 1))
                if first_result is None or not first_result["flags"]:
                    continue  # the first answer is good enough
                lessons = first_result["lessons"]

            result = run_one_attempt(question, pass_number, model_id, lessons, run_log, solve)

            if result["status"] == "quota":
                print("The daily quota, the credits or our spending limit is used up. Use resume later.")
                run_log.finish("stopped_quota")
                return

            finished_attempts[(task_id, pass_number)] = result

    run_log.finish("finished")

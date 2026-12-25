"""
Sends the answers of one saved run to the course API.

Nothing is sent before we have seen everything and typed "yes".
"""

import json

import requests

from gaia_agent import config
from gaia_agent.checks import clean_answer
from gaia_agent.questions import load_course_task_ids, load_questions
from gaia_agent.run_log import RunLog, choose_final_results, has_answer


# =====================================================================
# Settings
# =====================================================================

CONFIRMATION_WORD = "yes"  # the only reply that sends the answers
RESPONSE_FILE_NAME = "submission_response.json"


# =====================================================================
# Payload
# =====================================================================

def build_payload(username, code_link, answers):
    """Put the answers into the shape the course API expects.

    answers is a dict of task_id -> answer.

    Returns:
        A dict with the keys username, agent_code (the link to our code) and answers
        (a list of {"task_id", "submitted_answer"}).
    """
    answer_list = []
    for task_id, answer in answers.items():
        answer_list.append({"task_id": task_id, "submitted_answer": str(answer).strip()})

    return {
        "username": username.strip(),
        "agent_code": code_link.strip(),
        "answers": answer_list,
    }


# =====================================================================
# Submitting
# =====================================================================

def collect_answers(run_folder, questions):
    """Take the final answer of every course question from a run.

    Returns:
        A tuple (answers, doubts): dicts of task_id -> answer and task_id -> note (str),
        empty for an answer without doubt.
    """
    run_log = RunLog.open(run_folder)
    if run_log.is_from_version_one():
        raise ValueError("This run is from version 1. Submit it from the branch version-1.")
    final_results = choose_final_results(run_log.read_results())

    answers = {}
    doubts = {}
    missing_task_ids = []
    for question in questions:
        task_id = question["task_id"]
        result = final_results.get(task_id)

        if result is None or not has_answer(result):
            missing_task_ids.append(task_id)
            continue

        answers[task_id] = clean_answer(str(result["final_answer"]))
        doubts[task_id] = "ran out of steps" if result.get("hit_step_limit") else ""

    if missing_task_ids:
        raise ValueError(
            f"The run has no answer for {len(missing_task_ids)} questions: "
            + ", ".join(missing_task_ids)
        )

    return answers, doubts


def submit_run(run_folder, username, code_link, ask_user=input):
    """Show the answers of a run, and send them if the user types yes.

    Returns:
        The reply of the course API (dict), or None if nothing was sent.
    """
    if not username.strip() or not code_link.strip():
        raise ValueError("Both the username and the code link are needed")

    load_course_task_ids()  # stops here if we do not have all 20 questions
    answers, doubts = collect_answers(run_folder, load_questions())

    # The course compares the text exactly, so "FINAL ANSWER" would make an answer wrong.
    for task_id, answer in answers.items():
        if "final answer" in answer.lower():
            raise ValueError(f"The answer of {task_id} still contains 'FINAL ANSWER'")

    # ---- Show everything ----

    print(f"Username:  {username}")
    print(f"Code link: {code_link}")
    print(f"Run:       {run_folder}")
    print()
    for number, (task_id, answer) in enumerate(answers.items(), start=1):
        doubt_note = f"   [{doubts[task_id]}]" if doubts[task_id] else ""
        print(f"{number:2}. {task_id}: {answer}{doubt_note}")

    # ---- Ask ----

    reply = ask_user(f"\nType {CONFIRMATION_WORD} to send these answers: ")
    if reply.strip() != CONFIRMATION_WORD:
        print("Nothing was sent.")
        return None

    # ---- Send and save the reply ----

    response = requests.post(
        f"{config.COURSE_API_URL}/submit",
        json=build_payload(username, code_link, answers),
        timeout=config.WEB_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    reply_data = response.json()

    response_file = RunLog.open(run_folder).run_folder / RESPONSE_FILE_NAME
    response_file.write_text(json.dumps(reply_data, ensure_ascii=False, indent=2), encoding="utf-8")

    return reply_data

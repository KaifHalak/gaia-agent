"""
Gets the 20 course questions.

We download them once from the course API and keep a copy (a cache) on disk. After that,
every run reads the copy, so we do not depend on the website being up.
"""

import json

import requests

from gaia_agent import config


# =====================================================================
# Settings
# =====================================================================

QUESTIONS_FILE = config.DATA_FOLDER / "questions.json"  # our saved copy of the questions
NUMBER_OF_COURSE_QUESTIONS = 20  # the course scores exactly this many questions


# =====================================================================
# Loading
# =====================================================================

def load_questions(refresh: bool = False) -> list[dict]:
    """Load the course questions, from the saved copy when there is one.

    Returns:
        A list of dicts with the keys task_id, question, Level and file_name
        (file_name is "" when the question has no attachment).
    """
    # ---- Use the saved copy ----

    if QUESTIONS_FILE.exists() and not refresh:
        return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    # ---- Download ----

    response = requests.get(
        f"{config.COURSE_API_URL}/questions",
        timeout=config.WEB_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()  # turns an error page (404, 500, etc.) into an error here
    questions = response.json()

    # We never save an empty or strange reply, or every later run would reuse it.
    if not isinstance(questions, list) or not questions:
        raise ValueError("The course API did not return a list of questions")

    # ---- Save ----

    QUESTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(questions, ensure_ascii=False, indent=2)
    QUESTIONS_FILE.write_text(text, encoding="utf-8")

    return questions


def load_course_task_ids():
    """Get the ids of the 20 course questions, and make sure we have all of them.

    Other modules use these ids to keep the real questions away from the practice data,
    so a partial list is not good enough.

    Returns:
        A set with the 20 task ids (str).
    """
    course_task_ids = {question["task_id"] for question in load_questions()}

    if len(course_task_ids) != NUMBER_OF_COURSE_QUESTIONS:
        raise ValueError(
            f"Expected {NUMBER_OF_COURSE_QUESTIONS} course questions, "
            f"found {len(course_task_ids)}. Delete {QUESTIONS_FILE} and try again."
        )

    return course_task_ids

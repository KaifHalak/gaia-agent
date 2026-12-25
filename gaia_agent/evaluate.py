"""
Practice questions and their scoring.

This is the ONLY module that reads answers. GAIA keeps the practice answers and the answers of
the 20 course questions in the same file, so the rules here are strict:
    1. the 20 course questions are removed BEFORE anything else happens to the file
    2. answers are never printed or logged
    3. practice questions and practice answers are saved in two SEPARATE files
    4. the downloaded file is deleted again
"""

import json
import operator
import random
import tempfile
from pathlib import Path

import pandas
from huggingface_hub import hf_hub_download

from gaia_agent import config
from gaia_agent.questions import load_course_task_ids
from gaia_agent.run_log import RunLog, choose_final_results
from gaia_agent.scoring import is_right_for_gaia


# =====================================================================
# Settings
# =====================================================================

PRACTICE_FOLDER = config.DATA_FOLDER / "practice"
PRACTICE_QUESTIONS_FILE = PRACTICE_FOLDER / "questions.json"
PRACTICE_ANSWERS_FILE = PRACTICE_FOLDER / "answers.json"

METADATA_FILE_NAME = "metadata.level1.parquet"  # parquet = a compact table file format
METADATA_COLUMNS = ["task_id", "Question", "Level", "Final answer", "file_name"]

# The same seed gives the same "random" choice every time, so runs can be compared.
PRACTICE_SEED = 42

# The course questions include attachments of these types, so the practice set should too.
PRACTICE_ATTACHMENT_EXTENSIONS = [".png", ".jpg", ".mp3", ".py", ".xlsx"]
NUMBER_OF_PRACTICE_ATTACHMENTS = 4


# =====================================================================
# Building the practice set
# =====================================================================

def read_practice_rows(course_task_ids):
    """Download the metadata file, read every row that is NOT a course question, delete it.

    Returns:
        A list of dicts, one per question, with the columns of METADATA_COLUMNS.
    """
    if not config.HF_TOKEN:
        raise RuntimeError("HF_TOKEN is missing. Add a read token to the .env file.")

    # The temporary folder and everything in it is deleted at the end of the with block,
    # even if something goes wrong in between.
    with tempfile.TemporaryDirectory() as temporary_folder:
        metadata_path = hf_hub_download(
            repo_id=config.GAIA_DATASET_NAME,
            repo_type="dataset",
            filename=f"{config.GAIA_VALIDATION_FOLDER}/{METADATA_FILE_NAME}",
            token=config.HF_TOKEN,
            local_dir=temporary_folder,
        )

        # The filter is applied while reading, so the course rows never reach our table.
        practice_df = pandas.read_parquet(
            metadata_path,
            columns=METADATA_COLUMNS,
            filters=[("task_id", "not in", sorted(course_task_ids))],
        )

    return practice_df.to_dict("records")


def choose_practice_rows(rows):
    """Pick the practice questions: a few with attachments, the rest without.

    Returns:
        A list of NUMBER_OF_PRACTICE_QUESTIONS rows (fewer if there are not enough).
    """
    # Sorting first means the choice does not depend on the order of the rows in the file.
    sorted_rows = sorted(rows, key=operator.itemgetter("task_id"))

    rows_with_attachment = []
    rows_without_attachment = []
    other_rows = []
    for row in sorted_rows:
        file_name = row["file_name"] or ""
        extension = Path(file_name).suffix.lower()

        if not file_name:
            rows_without_attachment.append(row)
        elif extension in PRACTICE_ATTACHMENT_EXTENSIONS:
            rows_with_attachment.append(row)
        else:
            other_rows.append(row)

    random_generator = random.Random(PRACTICE_SEED)
    random_generator.shuffle(rows_with_attachment)
    random_generator.shuffle(rows_without_attachment)
    random_generator.shuffle(other_rows)

    # ---- Attachments first, then fill up with the others ----

    chosen_rows = rows_with_attachment[:NUMBER_OF_PRACTICE_ATTACHMENTS]
    spare_rows = (
        rows_without_attachment
        + rows_with_attachment[NUMBER_OF_PRACTICE_ATTACHMENTS:]
        + other_rows
    )
    number_still_needed = config.NUMBER_OF_PRACTICE_QUESTIONS - len(chosen_rows)
    chosen_rows = chosen_rows + spare_rows[:number_still_needed]

    return chosen_rows


def save_json(file_path, content):
    """Write a value to a JSON file."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, ensure_ascii=False, indent=2)
    file_path.write_text(text, encoding="utf-8")


def build_practice_set(refresh: bool = False) -> list[dict]:
    """Make the practice set, or load it if we have already made it.

    Returns:
        The practice questions ONLY (no answers), as dicts with the keys
        task_id, question, Level and file_name.
    """
    already_built = PRACTICE_QUESTIONS_FILE.exists() and PRACTICE_ANSWERS_FILE.exists()
    if already_built and not refresh:
        return json.loads(PRACTICE_QUESTIONS_FILE.read_text(encoding="utf-8"))

    # We get the course ids BEFORE downloading. If we cannot, we stop here.
    course_task_ids = load_course_task_ids()
    chosen_rows = choose_practice_rows(read_practice_rows(course_task_ids))

    # ---- Split into questions and answers ----

    questions = []
    answers = {}
    for row in chosen_rows:
        questions.append(
            {
                "task_id": row["task_id"],
                "question": row["Question"],
                "Level": str(row["Level"]),
                "file_name": row["file_name"] or "",
            }
        )
        answers[row["task_id"]] = str(row["Final answer"])

    save_json(PRACTICE_QUESTIONS_FILE, questions)
    save_json(PRACTICE_ANSWERS_FILE, answers)

    return questions


# =====================================================================
# Scoring
# =====================================================================

def check_answers(task_answers):
    """Check a list of (task_id, answer) pairs against the practice answers. Course questions
    are refused.

    "strict" is the exact match of the course, after removing spaces at the start and end.
    "gaia" is the comparison of GAIA's own scorer.

    Returns:
        A list of dicts {"strict": bool, "gaia": bool} in the same order as the pairs.
    """
    course_task_ids = load_course_task_ids()
    for task_id, _ in task_answers:
        if task_id in course_task_ids:
            raise ValueError("This run holds course questions, which are never scored here")

    correct_answers = json.loads(PRACTICE_ANSWERS_FILE.read_text(encoding="utf-8"))

    verdicts = []
    for task_id, answer in task_answers:
        if task_id not in correct_answers:
            raise ValueError(f"Task {task_id} is not in the practice set")

        given_answer = str(answer or "").strip()
        correct_answer = correct_answers[task_id].strip()
        verdicts.append({
            "strict": given_answer == correct_answer,
            # An empty answer is never right, whatever the comparison would say.
            "gaia": bool(given_answer) and is_right_for_gaia(given_answer, correct_answer),
        })

    return verdicts


def score_run(run_folder) -> dict[str, dict]:
    """Score the final answers of a practice run.

    Returns:
        A dict of task_id -> {"strict": bool, "gaia": bool}.
    """
    run_log = RunLog.open(run_folder)
    final_results = choose_final_results(run_log.read_results())

    task_answers = []
    for task_id, result in final_results.items():
        task_answers.append((task_id, result.get("final_answer")))

    verdicts = check_answers(task_answers)

    scores = {}
    for (task_id, _), verdict in zip(task_answers, verdicts):
        scores[task_id] = verdict

    return scores

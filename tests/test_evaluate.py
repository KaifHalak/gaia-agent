"""Tests for the practice set and scoring. All answers here are made up."""

import json
from pathlib import Path

import pandas
import pytest

from gaia_agent import config, evaluate
from gaia_agent.run_log import RunLog


COURSE_TASK_IDS = {f"course-{number}" for number in range(20)}


@pytest.fixture(autouse=True)
def use_temporary_folders(tmp_path, monkeypatch):
    """Point everything at temporary folders and fake the course ids."""
    practice_folder = tmp_path / "practice"
    monkeypatch.setattr(config, "RUNS_FOLDER", tmp_path / "runs")
    monkeypatch.setattr(config, "HF_TOKEN", "fake-token")
    monkeypatch.setattr(config, "NUMBER_OF_PRACTICE_QUESTIONS", 10)  # the fake table is small
    monkeypatch.setattr(evaluate, "PRACTICE_QUESTIONS_FILE", practice_folder / "questions.json")
    monkeypatch.setattr(evaluate, "PRACTICE_ANSWERS_FILE", practice_folder / "answers.json")
    monkeypatch.setattr(evaluate, "load_course_task_ids", lambda: COURSE_TASK_IDS)


@pytest.fixture
def downloaded_files(monkeypatch):
    """Fake the download with a made-up metadata table, and remember where it was put."""
    rows = []
    for task_id in sorted(COURSE_TASK_IDS):
        rows.append([task_id, "course question", "1", "made up", ""])
    for number in range(8):
        rows.append([f"file-{number}", "question", "1", "made up", f"file-{number}.png"])
    for number in range(15):
        rows.append([f"plain-{number}", "question", "1", " made up ", ""])

    paths = []

    def fake_download(local_dir, **named_arguments):
        path = Path(local_dir) / "metadata.level1.parquet"
        pandas.DataFrame(rows, columns=evaluate.METADATA_COLUMNS).to_parquet(path)
        paths.append(path)
        return str(path)

    monkeypatch.setattr(evaluate, "hf_hub_download", fake_download)

    return paths


def test_course_rows_are_dropped_as_soon_as_the_file_is_read(downloaded_files):
    rows = evaluate.read_practice_rows(COURSE_TASK_IDS)

    assert len(rows) == 23
    assert not COURSE_TASK_IDS & {row["task_id"] for row in rows}


def test_practice_set_has_no_answers_and_deletes_the_download(downloaded_files):
    questions = evaluate.build_practice_set()

    task_ids = {question["task_id"] for question in questions}
    assert len(questions) == config.NUMBER_OF_PRACTICE_QUESTIONS
    assert not task_ids & COURSE_TASK_IDS
    assert sum(bool(question["file_name"]) for question in questions) == 4
    assert all(set(question) == {"task_id", "question", "Level", "file_name"}
               for question in questions)
    assert "made up" not in evaluate.PRACTICE_QUESTIONS_FILE.read_text(encoding="utf-8")
    assert set(json.loads(evaluate.PRACTICE_ANSWERS_FILE.read_text())) == task_ids
    assert not downloaded_files[0].exists()


def test_the_same_seed_gives_the_same_practice_set(downloaded_files):
    assert evaluate.build_practice_set() == evaluate.build_practice_set(refresh=True)


def test_score_run_gives_both_scores(downloaded_files):
    questions = evaluate.build_practice_set()
    log = RunLog.create("practice", {})
    for question, answer in zip(questions, ["made up  ", "Made Up", ""]):
        log.write_result(
            {"task_id": question["task_id"], "attempt_name": "first", "final_answer": answer}
        )

    scores = evaluate.score_run(log.run_folder)

    assert scores == {
        questions[0]["task_id"]: {"strict": True, "gaia": True},
        questions[1]["task_id"]: {"strict": False, "gaia": True},
        questions[2]["task_id"]: {"strict": False, "gaia": False},
    }


def test_score_run_refuses_course_questions():
    log = RunLog.create("real", {})
    log.write_result({"task_id": "course-1", "attempt_name": "first", "final_answer": "x"})

    with pytest.raises(ValueError, match="course"):
        evaluate.score_run(log.run_folder)

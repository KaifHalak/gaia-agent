"""Tests for loading the course questions. No network is used."""

import pytest

from gaia_agent import questions


class FakeResponse:
    """Stands in for a requests response."""

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    """Fake the download and count how often it happens."""
    called_urls = []
    replies = [[{"task_id": "a", "question": "q", "Level": "1", "file_name": ""}]]

    def fake_get(url, timeout):
        called_urls.append(url)
        return FakeResponse(replies[0])

    monkeypatch.setattr(questions, "QUESTIONS_FILE", tmp_path / "data" / "questions.json")
    monkeypatch.setattr(questions.requests, "get", fake_get)

    return called_urls, replies


def test_questions_are_downloaded_once_and_then_cached(downloads):
    called_urls, _ = downloads

    assert questions.load_questions() == questions.load_questions()
    assert len(called_urls) == 1
    assert called_urls[0].endswith("/questions")


def test_refresh_downloads_again(downloads):
    called_urls, _ = downloads

    questions.load_questions()
    questions.load_questions(refresh=True)

    assert len(called_urls) == 2


def test_an_empty_reply_is_not_cached(downloads):
    _, replies = downloads
    replies[0] = []

    with pytest.raises(ValueError):
        questions.load_questions()
    assert not questions.QUESTIONS_FILE.exists()


def test_a_partial_question_list_is_refused_for_course_ids(downloads):
    with pytest.raises(ValueError):
        questions.load_course_task_ids()

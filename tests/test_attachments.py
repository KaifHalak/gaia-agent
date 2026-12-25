"""Tests for attachments: which files are refused and where the files come from."""

import httpx2
import pytest
from huggingface_hub.errors import GatedRepoError

from gaia_agent import attachments, config


QUESTION = {"task_id": "abc-123", "file_name": "abc-123.png"}


class FakeResponse:
    """Stands in for a requests response."""

    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


@pytest.fixture(autouse=True)
def stay_offline(tmp_path, monkeypatch):
    """Use a temporary folder and a made-up token. Downloads fail unless a test fakes them."""
    def unexpected_download(*arguments, **named_arguments):
        raise AssertionError("This test should not download anything")

    monkeypatch.setattr(config, "ATTACHMENTS_FOLDER", tmp_path / "attachments")
    monkeypatch.setattr(config, "HF_TOKEN", "fake-token")
    monkeypatch.setattr(attachments.requests, "get", unexpected_download)
    monkeypatch.setattr(attachments, "hf_hub_download", unexpected_download)


@pytest.mark.parametrize(
    "task_id, file_name",
    [
        ("abc-123", "metadata.jsonl"),
        ("abc-123", "metadata.level1.parquet"),
        ("metadata", "metadata.parquet"),
        ("abc-123", "../abc-123.png"),
        ("abc-123", "abc-123.level1.parquet"),
        ("abc-123", "other-456.png"),
        ("../abc", "../abc.png"),
    ],
)
def test_files_that_do_not_match_the_task_id_are_refused(task_id, file_name):
    with pytest.raises(attachments.AttachmentNotAllowedError):
        attachments.fetch_attachment({"task_id": task_id, "file_name": file_name})


def test_no_file_name_means_no_attachment():
    assert attachments.fetch_attachment({"task_id": "abc-123", "file_name": ""}) is None


def test_course_api_is_tried_first_and_the_copy_is_reused(monkeypatch):
    called_urls = []

    def fake_get(url, timeout):
        called_urls.append(url)
        return FakeResponse(200, b"picture")

    monkeypatch.setattr(attachments.requests, "get", fake_get)

    first_path = attachments.fetch_attachment(QUESTION)
    second_path = attachments.fetch_attachment(QUESTION)

    assert first_path == second_path
    assert first_path.read_bytes() == b"picture"
    assert len(called_urls) == 1


def test_the_dataset_is_used_when_the_course_api_has_no_file(tmp_path, monkeypatch):
    requested_files = []

    def fake_download(filename, local_dir, **named_arguments):
        requested_files.append(filename)
        downloaded_path = tmp_path / "downloaded.png"
        downloaded_path.write_bytes(b"from dataset")
        return str(downloaded_path)

    monkeypatch.setattr(attachments.requests, "get", lambda url, timeout: FakeResponse(404))
    monkeypatch.setattr(attachments, "hf_hub_download", fake_download)

    assert attachments.fetch_attachment(QUESTION).read_bytes() == b"from dataset"
    assert requested_files == ["2023/validation/abc-123.png"]


def test_a_missing_token_gives_a_clear_message(monkeypatch):
    monkeypatch.setattr(attachments.requests, "get", lambda url, timeout: FakeResponse(404))
    monkeypatch.setattr(config, "HF_TOKEN", "")

    with pytest.raises(attachments.AttachmentDownloadError, match="HF_TOKEN is missing"):
        attachments.fetch_attachment(QUESTION)


def test_terms_that_are_not_accepted_give_a_clear_message(monkeypatch):
    def refuse_download(**named_arguments):
        request = httpx2.Request("GET", "https://example.test")
        raise GatedRepoError("gated", response=httpx2.Response(403, request=request))

    monkeypatch.setattr(attachments.requests, "get", lambda url, timeout: FakeResponse(404))
    monkeypatch.setattr(attachments, "hf_hub_download", refuse_download)

    with pytest.raises(attachments.AttachmentDownloadError, match="accept the terms"):
        attachments.fetch_attachment(QUESTION)

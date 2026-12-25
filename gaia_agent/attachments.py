"""
Downloads the file that belongs to a question (an image, a sound file, a spreadsheet, etc.).

We first ask the course API. If it does not have the file, we take the same file from the
GAIA dataset on Hugging Face, which needs a token and accepting the dataset terms.

The dataset folder also holds the metadata files, and those contain the ANSWERS. This is why
we only download a file whose name is exactly <task_id>.<extension>.
"""

import os
import re
import shutil
import tempfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from gaia_agent import config


# =====================================================================
# Settings
# =====================================================================

# Task ids are made of letters, digits, "-" and "_". No dots or slashes, so a task id can
# never point to another folder.
TASK_ID_PATTERN = r"[A-Za-z0-9_-]+"
EXTENSION_PATTERN = r"[A-Za-z0-9]+"  # for example png, mp3, xlsx
FORBIDDEN_NAME_START = "metadata"  # the files with the answers are called metadata.<something>


# =====================================================================
# Errors
# =====================================================================

class AttachmentNotAllowedError(ValueError):
    """The file name is not one we are allowed to download."""


class AttachmentDownloadError(RuntimeError):
    """The file is allowed, but we could not download it."""


# =====================================================================
# Fetching
# =====================================================================

def check_file_name_is_allowed(task_id, file_name):
    """Stop with an error unless the file name is exactly <task_id>.<extension>."""
    allowed_name_pattern = re.escape(task_id) + r"\." + EXTENSION_PATTERN

    is_safe_task_id = re.fullmatch(TASK_ID_PATTERN, task_id) is not None
    matches_task_id = re.fullmatch(allowed_name_pattern, file_name) is not None
    is_metadata_file = file_name.lower().startswith(FORBIDDEN_NAME_START)

    if not is_safe_task_id or not matches_task_id or is_metadata_file:
        raise AttachmentNotAllowedError(
            f"Refusing to download {file_name!r}: it must be <task_id>.<extension>"
        )


def download_from_course_api(task_id, destination):
    """Try to get the file from the course API.

    Returns:
        True if the file was saved, False if the course API could not give it to us.
    """
    try:
        response = requests.get(
            f"{config.COURSE_API_URL}/files/{task_id}",
            timeout=config.WEB_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return False

    if response.status_code != 200 or not response.content:
        return False

    destination.write_bytes(response.content)
    return True


def download_from_dataset(file_name, destination):
    """Get the file from the GAIA dataset on Hugging Face and save it at the destination."""
    if not config.HF_TOKEN:
        raise AttachmentDownloadError(
            f"Cannot download {file_name}: HF_TOKEN is missing. Add a read token to the .env file."
        )

    # We download into a temporary folder and only copy the finished file over. This way a
    # half downloaded file is never mistaken for a saved one.
    with tempfile.TemporaryDirectory() as temporary_folder:
        try:
            downloaded_path = hf_hub_download(
                repo_id=config.GAIA_DATASET_NAME,
                repo_type="dataset",
                filename=f"{config.GAIA_VALIDATION_FOLDER}/{file_name}",
                token=config.HF_TOKEN,
                local_dir=temporary_folder,
            )
        # A gated dataset answers like this when the terms are not accepted or the token is wrong.
        # GatedRepoError is a kind of RepositoryNotFoundError, so one line could catch both,
        # but we name both to make clear what we mean.
        except (GatedRepoError, RepositoryNotFoundError) as error:
            raise AttachmentDownloadError(
                f"Cannot download {file_name}: accept the terms on the "
                f"{config.GAIA_DATASET_NAME} page on Hugging Face, and check your HF_TOKEN."
            ) from error
        except (HfHubHTTPError, OSError) as error:
            raise AttachmentDownloadError(f"Cannot download {file_name}: {error}") from error

        shutil.copyfile(downloaded_path, destination)


def fetch_attachment(question) -> Path | None:
    """Get the attachment of a question, downloading it only if we do not have it yet.

    Returns:
        The path of the saved file, or None when the question has no attachment.
    """
    file_name = question.get("file_name")
    if not file_name:
        return None

    task_id = question["task_id"]
    check_file_name_is_allowed(task_id, file_name)

    # ---- Reuse a saved copy ----

    config.ATTACHMENTS_FOLDER.mkdir(parents=True, exist_ok=True)
    destination = config.ATTACHMENTS_FOLDER / file_name
    if destination.exists():
        return destination

    # ---- Download: course API first, then the dataset ----

    # Two attempts at one question can download the same file at the same time. Each one writes
    # its own temporary file, so that nobody ever reads a half written one.
    partial_file = destination.with_name(f"{destination.name}.{os.getpid()}.part")
    if not download_from_course_api(task_id, partial_file):
        download_from_dataset(file_name, partial_file)

    try:
        partial_file.replace(destination)
    except OSError:
        if not destination.exists():
            raise
        partial_file.unlink(missing_ok=True)  # another process saved it first

    return destination

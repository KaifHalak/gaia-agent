"""
Records everything that happens in a run.

Every run gets its own folder, which holds three files:
    run.json        the settings of the run, plus the totals at the end
    events.jsonl    every single event, one per line, in the order they happened
    results.jsonl   one line for every attempt at a question

JSONL = one JSON object per line. The purpose of this is that we can keep adding lines to the
end of the file, so if the program stops halfway we still have everything before that.
"""

import json
import math
import subprocess
import threading
from datetime import datetime
from pathlib import Path

from gaia_agent import config


# =====================================================================
# Settings
# =====================================================================

SECRET_REPLACEMENT = "[removed]"  # written in place of a key or token
FINISH_STATUSES = ["finished", "stopped_quota"]  # the only two ways a run can end
FOLDER_TIME_FORMAT = "%Y-%m-%d_%H%M"  # for example 2026-12-25_1830


# =====================================================================
# Cleaning values before they are written
# =====================================================================

def remove_secrets(text):
    """Replace every key and token inside the text.

    Returns:
        The same text (str), with each secret replaced by SECRET_REPLACEMENT.
    """
    for secret in config.SECRET_VALUES:
        text = text.replace(secret, SECRET_REPLACEMENT)

    return text


def clean_text(text):
    """Remove the secrets from one text, then cut it if it is too long.

    Returns:
        The cleaned text (str). A cut text ends with a note that gives the original length.
    """
    # Secrets go FIRST. If we cut first, half of a key could be left at the end of the text,
    # and half a key no longer matches the full one.
    text = remove_secrets(text)

    original_length = len(text)
    if original_length > config.MAX_LOGGED_CHARACTERS:
        kept_text = text[:config.MAX_LOGGED_CHARACTERS]
        text = f"{kept_text}... [cut, original length: {original_length} characters]"

    return text


def clean_value(value):
    """Make any value safe to write, including everything nested inside it.

    Returns:
        A copy of the value that only holds JSON types (dict, list, str, number, bool, None).
    """
    # None, True, False and whole numbers can be written as they are.
    if value is None or isinstance(value, (bool, int)):
        return value

    # JSON has no way of writing "not a number" or infinity, so those become text.
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return str(value)

    if isinstance(value, str):
        return clean_text(value)

    # Dictionaries and lists are cleaned item by item, so nested secrets are caught as well.
    if isinstance(value, dict):
        cleaned_dictionary = {}
        for key, item in value.items():
            cleaned_dictionary[clean_text(str(key))] = clean_value(item)
        return cleaned_dictionary

    if isinstance(value, (list, tuple)):
        return [clean_value(item) for item in value]

    # Anything else (a Path, an error object, etc.) becomes its text form.
    return clean_text(str(value))


# =====================================================================
# Small file helpers
# =====================================================================

def read_json_lines(file_path):
    """Read a JSONL file.

    Returns:
        A list with one dict per line. Empty if the file does not exist yet.
    """
    if not file_path.exists():
        return []

    records = []
    for line in file_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue

        # If the program was killed while writing, the last line can be half finished.
        # We skip such a line instead of losing the whole file.
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    return records


def end_with_new_line(file_path):
    """Add a missing line break to the end of a file, so the next record gets its own line."""
    if not file_path.exists():
        return

    content = file_path.read_bytes()
    if content and not content.endswith(b"\n"):
        with file_path.open("ab") as log_file:
            log_file.write(b"\n")


def find_git_commit():
    """Find the version of the code that is running.

    Returns:
        The git commit id (str), or None when there is no commit or no git.
    """
    try:
        completed_command = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.PROJECT_FOLDER,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return completed_command.stdout.strip()


def current_time():
    """Returns the local time as text, for example 2026-12-25T18:30:05+05:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


# =====================================================================
# The run log
# =====================================================================

class RunLog:
    """The log of one run. Use RunLog.create for a new run and RunLog.open to resume one."""

    def __init__(self, run_folder, settings):
        """Point the log at a folder, and write run.json if this is a new run."""
        self.run_folder = Path(run_folder)
        self.run_folder.mkdir(parents=True, exist_ok=True)

        self.run_id = self.run_folder.name  # the folder name is the run id
        self.settings = settings
        self.show_event = None  # main.py puts the live view here, tests leave it empty

        self.run_file = self.run_folder / "run.json"
        self.events_file = self.run_folder / "events.jsonl"
        self.results_file = self.run_folder / "results.jsonl"

        # smolagents runs the agent's code in another thread, so two threads can try to write
        # at the same time. The lock makes them take turns.
        self.lock = threading.Lock()

        # A resumed run already has these files. We only repair a half-finished last line.
        end_with_new_line(self.events_file)
        end_with_new_line(self.results_file)

        if not self.run_file.exists():
            run_information = {
                "run_id": self.run_id,
                "started_at": current_time(),
                "ended_at": None,
                "status": "running",
                "git_commit": find_git_commit(),
                "first_pass_model": config.FIRST_PASS_MODEL,
                "second_pass_model": config.SECOND_PASS_MODEL,
                "prompt_version": config.PROMPT_VERSION,
                "max_steps_per_attempt": config.MAX_STEPS_PER_ATTEMPT,
                "settings": settings,
            }
            self._write_run_file(run_information)

    @classmethod
    def create(cls, label, settings):
        """Start a new run in runs/<date>_<time>_<label>/.

        Returns:
            The RunLog of the new run.
        """
        start_time = datetime.now().strftime(FOLDER_TIME_FORMAT)
        folder_name = f"{start_time}_{label}"
        run_folder = config.RUNS_FOLDER / folder_name

        # Nothing is ever overwritten. A second run in the same minute gets _2, _3 and so on.
        copy_number = 2
        while run_folder.exists():
            run_folder = config.RUNS_FOLDER / f"{folder_name}_{copy_number}"
            copy_number += 1

        return cls(run_folder, settings)

    @classmethod
    def open(cls, folder):
        """Open an existing run, so that we can add to it or read it.

        Returns:
            The RunLog of that run, with the settings it was started with.
        """
        run_file = Path(folder) / "run.json"
        if not run_file.exists():
            raise FileNotFoundError(f"This is not a run folder, it has no run.json: {folder}")

        run_information = json.loads(run_file.read_text(encoding="utf-8"))

        return cls(folder, run_information.get("settings", {}))

    # ---- Writing ----

    def write_event(self, event_type, task_id=None, pass_number=None, step_number=None, **details):
        """Add one event to events.jsonl. Extra named values are saved along with it."""
        event = {
            "time": current_time(),
            "run_id": self.run_id,
            "event_type": event_type,
            "task_id": task_id,
            "pass_number": pass_number,
            "step_number": step_number,
        }
        event.update(details)

        self._append_line(self.events_file, event)

        if self.show_event is not None:
            self.show_event(clean_value(event))  # cleaned, so no key reaches the screen

    def write_result(self, result):
        """Add the result of one attempt to results.jsonl."""
        self._append_line(self.results_file, result)

    def _append_line(self, file_path, record):
        """Clean a record and add it to the end of a file as one line."""
        line = json.dumps(clean_value(record), ensure_ascii=False)

        with self.lock:
            # Closing the file (end of the with block) flushes the line to disk straight away.
            with file_path.open("a", encoding="utf-8") as log_file:
                log_file.write(line + "\n")

    def _write_run_file(self, run_information):
        """Clean the run information and write it to run.json."""
        text = json.dumps(clean_value(run_information), ensure_ascii=False, indent=2)
        self.run_file.write_text(text, encoding="utf-8")

    # ---- Reading ----

    def read_results(self):
        """Returns every line of results.jsonl as a list of dicts, oldest first."""
        return read_json_lines(self.results_file)

    def read_events(self):
        """Returns every line of events.jsonl as a list of dicts, oldest first."""
        return read_json_lines(self.events_file)

    # ---- Finishing ----

    def finish(self, status):
        """Write the end time, the status and the totals to run.json.

        The totals are counted from the files, so a resumed run includes its earlier work.
        """
        if status not in FINISH_STATUSES:
            raise ValueError(f"Status must be one of {FINISH_STATUSES}, not {status!r}")

        total_requests = 0
        total_input_tokens = 0
        total_output_tokens = 0
        for event in self.read_events():
            if event.get("event_type") != "model_call":
                continue

            total_requests += 1
            # "or 0" covers a failed call, where the token count is None.
            total_input_tokens += event.get("input_tokens") or 0
            total_output_tokens += event.get("output_tokens") or 0

        total_seconds = 0.0
        for result in self.read_results():
            total_seconds += result.get("seconds") or 0.0

        with self.lock:
            run_information = json.loads(self.run_file.read_text(encoding="utf-8"))
            run_information["status"] = status
            run_information["ended_at"] = current_time()
            run_information["totals"] = {
                "requests": total_requests,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "seconds": round(total_seconds, 1),
            }
            self._write_run_file(run_information)


# =====================================================================
# Choosing between the two attempts
# =====================================================================

def has_answer(result):
    """Returns True if this attempt ended with a non-empty final answer."""
    final_answer = result.get("final_answer")
    if final_answer is None:
        return False

    return str(final_answer).strip() != ""


def choose_final_results(results):
    """Pick the attempt that counts for every question.

    The second attempt wins only if it answered without any flag. Otherwise the first one
    stays, unless the first has no answer and the second has one.

    Returns:
        A dict of task_id -> the chosen result (dict).
    """
    # ---- Group the attempts of each question by pass number ----

    # A resumed run can hold two lines for the same attempt (the first one hit the quota).
    # Later lines overwrite earlier ones here, so the newest line is the one we keep.
    attempts_of_each_task = {}
    for result in results:
        attempts = attempts_of_each_task.setdefault(result["task_id"], {})
        attempts[result["pass_number"]] = result

    # ---- Choose one attempt per question ----

    final_results = {}
    for task_id, attempts in attempts_of_each_task.items():
        first_attempt = attempts.get(1)
        second_attempt = attempts.get(2)

        if second_attempt is None:
            final_results[task_id] = first_attempt
            continue
        if first_attempt is None:
            final_results[task_id] = second_attempt
            continue

        second_is_clean = (
            second_attempt.get("status") == "answered"
            and not second_attempt.get("flags")
            and has_answer(second_attempt)
        )
        only_second_has_answer = not has_answer(first_attempt) and has_answer(second_attempt)

        if second_is_clean or only_second_has_answer:
            final_results[task_id] = second_attempt
        else:
            final_results[task_id] = first_attempt

    return final_results

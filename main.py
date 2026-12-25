"""
The command line of the project.

    python main.py practice               run the practice questions
    python main.py run                    run the 20 course questions
    python main.py resume <folder>        continue a run that stopped
    python main.py report <folder>        summarise a run
    python main.py compare <first> <second>
    python main.py submit <folder>        show the answers, and send them after you type yes

Many attempts run at once, each in its own process (--workers).
"""

import argparse
import sys

from gaia_agent import config, spending, tools
from gaia_agent.evaluate import build_practice_set
from gaia_agent.questions import load_questions
from gaia_agent.report import compare_runs, summarise_run
from gaia_agent.run_log import RunLog
from gaia_agent.runner import run_questions
from gaia_agent.submit import submit_run


# =====================================================================
# Settings
# =====================================================================

PRACTICE_SET = "practice"
COURSE_SET = "course"


# =====================================================================
# Questions
# =====================================================================

def load_question_set(question_set):
    """Returns the questions (list of dicts) of the practice or the course set."""
    if question_set == PRACTICE_SET:
        return build_practice_set()

    return load_questions()


def select_questions(questions, task_ids=None, limit=None):
    """Keep only the chosen questions.

    Returns:
        The questions whose id is in task_ids (all if None), at most "limit" of them.
    """
    if task_ids is not None:
        # The first characters of an id are enough, ie 3f57289b.
        questions = [
            question for question in questions
            if question["task_id"].startswith(tuple(task_ids))
        ]
    if limit is not None:
        questions = questions[:limit]

    return questions


# =====================================================================
# Commands
# =====================================================================

def run_and_summarise(questions, run_log, worker_count):
    """Run the questions, then print the overview of the run."""
    print(f"Logs: {run_log.run_folder}")
    run_questions(questions, run_log, worker_count=worker_count)
    print(summarise_run(run_log.run_folder))
    print(spending.describe_spending())


def start_run(question_set, task_ids, limit, worker_count):
    """Start a new run of the practice or the course questions."""
    questions = select_questions(load_question_set(question_set), task_ids, limit)
    if not questions:
        raise SystemExit("No question matches.")

    # Saved in run.json, so that "resume" knows what this run was about.
    settings = {
        "question_set": question_set,
        "task_ids": [question["task_id"] for question in questions],
        "workers": worker_count,
        "tool_levels": tools.TOOL_LEVELS,
        "use_tool_cache": tools.USE_TOOL_CACHE,
        "code_timeout_seconds": config.CODE_TIMEOUT_SECONDS,
    }
    run_and_summarise(questions, RunLog.create(question_set, settings), worker_count)


def resume_run(run_folder, worker_count):
    """Continue a run where it stopped."""
    run_log = RunLog.open(run_folder)
    if run_log.is_from_version_one():
        raise SystemExit("This run is from version 1. Resume it from the branch version-1.")

    questions = load_question_set(run_log.settings["question_set"])
    questions = select_questions(questions, run_log.settings["task_ids"])

    run_and_summarise(questions, run_log, worker_count)


def read_worker_count(text):
    """Returns the value of --workers (int), which must be at least 1."""
    worker_count = int(text)
    if worker_count < 1:
        raise argparse.ArgumentTypeError("at least 1 worker is needed")

    return worker_count


def build_parser():
    """Describe the commands and their options.

    Returns:
        An argparse.ArgumentParser.
    """
    parser = argparse.ArgumentParser(description="Agent for the GAIA questions of Unit 4.")
    commands = parser.add_subparsers(dest="command", required=True)

    for command_name, help_text in [
        ("practice", "run the practice questions"),
        ("run", "run the 20 course questions"),
    ]:
        command = commands.add_parser(command_name, help=help_text)
        command.add_argument("--task-id", nargs="+", help="run only these questions")
        command.add_argument("--limit", type=int, help="run only the first N questions")
        command.add_argument("--no-cache", action="store_true", help="run every tool again")
        command.add_argument("--workers", type=read_worker_count, default=config.WORKERS,
                             help="attempts that run at the same time")

    resume = commands.add_parser("resume", help="continue a run that stopped")
    resume.add_argument("folder")
    resume.add_argument("--no-cache", action="store_true", help="run every tool again")
    resume.add_argument("--workers", type=read_worker_count, default=config.WORKERS,
                        help="attempts that run at the same time")

    report = commands.add_parser("report", help="summarise one run")
    report.add_argument("folder")

    compare = commands.add_parser("compare", help="compare two runs")
    compare.add_argument("first")
    compare.add_argument("second")

    submit = commands.add_parser("submit", help="send the answers of a run")
    submit.add_argument("folder")
    submit.add_argument("--username", help="your Hugging Face username")
    submit.add_argument("--code-link", help="address of your public Space code")

    return parser


# =====================================================================
# Entry point
# =====================================================================

def main():
    """Read the command and carry it out."""
    # The Windows console cannot print every character. Replace those instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")

    arguments = build_parser().parse_args()
    if getattr(arguments, "no_cache", False):
        tools.USE_TOOL_CACHE = False

    if arguments.command == "practice":
        start_run(PRACTICE_SET, arguments.task_id, arguments.limit, arguments.workers)
    elif arguments.command == "run":
        start_run(COURSE_SET, arguments.task_id, arguments.limit, arguments.workers)
    elif arguments.command == "resume":
        resume_run(arguments.folder, arguments.workers)
    elif arguments.command == "report":
        print(summarise_run(arguments.folder))
    elif arguments.command == "compare":
        print(compare_runs(arguments.first, arguments.second))
    else:
        username = arguments.username or input("Hugging Face username: ")
        code_link = arguments.code_link or input("Link to your Space code: ")
        submit_run(arguments.folder, username, code_link)


if __name__ == "__main__":
    main()

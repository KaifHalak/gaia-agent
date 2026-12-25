"""
Shows in the terminal how a run is going.

Many attempts run at once, so there is only one line when an attempt starts, one when it ends,
and one when a tie-break is needed. Everything else is in events.jsonl.
"""

from rich.console import Console

from gaia_agent.run_log import remove_secrets


# =====================================================================
# Settings
# =====================================================================

MAX_SHOWN_CHARACTERS = 100  # the full text is always in the logs
SHOWN_ID_CHARACTERS = 8  # the start of a task id is enough to tell questions apart

CONSOLE = Console(highlight=False)

STATUS_MESSAGES = {
    "finished": "The run is finished.",
    "stopped_quota": "The credits or our spending limit are used up. Use resume later.",
    "stopped_run_cost": (
        "This run reached its cost limit (MAX_RUN_COST_USD), so no new attempts were started."
    ),
    "interrupted": "The run was stopped. Use resume to carry on.",
}


# =====================================================================
# Printing
# =====================================================================

def shorten(value):
    """Returns the value as one line without keys (str), cut when it is too long."""
    text = " ".join(remove_secrets(str(value or "")).split())
    if len(text) <= MAX_SHOWN_CHARACTERS:
        return text

    return text[:MAX_SHOWN_CHARACTERS] + "..."


def show(label, task_id, attempt_name, text, style):
    """Print one line about one attempt."""
    short_id = task_id[:SHOWN_ID_CHARACTERS]
    line = f"{label:10} {short_id:{SHOWN_ID_CHARACTERS}} {attempt_name:9} {shorten(text)}"

    # markup=False: "[x]" in a text must not be read as a colour code.
    CONSOLE.print(line, style=style, markup=False, soft_wrap=True)


def show_start(job, model_id):
    """An attempt starts."""
    show("START", job.question["task_id"], job.attempt_name, model_id, "dim")


def show_end(result):
    """An attempt ended."""
    text = f"{result.get('seconds')}s, {result.get('steps_used')} steps: "
    if result.get("status") == "answered":
        text += str(result.get("final_answer"))
        style = "green"
    else:
        text += f"{result.get('status')}: {result.get('error')}"
        style = "red"
    if result.get("hit_step_limit"):
        text += " (step limit)"

    show("END", result["task_id"], result["attempt_name"], text, style)


def show_tie_break(job):
    """The first two attempts do not agree."""
    text = "needed, earlier answers: " + " / ".join(job.earlier_answers or ["(none)"])
    show("TIE-BREAK", job.question["task_id"], job.attempt_name, text, "yellow")


def show_crash(job):
    """The process of an attempt died, and the attempt is run again."""
    show("CRASH", job.question["task_id"], job.attempt_name, "running it again", "red")


def show_status(status):
    """The run ended."""
    CONSOLE.print(STATUS_MESSAGES[status], markup=False)

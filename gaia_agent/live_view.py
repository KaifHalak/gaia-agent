"""
Shows in the terminal what the agent is doing, while it is doing it.

The run log hands every event to show_event right after saving it. So the terminal shows the
same things as events.jsonl, only shorter, and with the keys already removed.
"""

from rich.console import Console

from gaia_agent import spending


# =====================================================================
# Settings
# =====================================================================

MAX_SHOWN_CHARACTERS = 600  # the full text is always in events.jsonl

CONSOLE = Console(highlight=False)


# =====================================================================
# Printing
# =====================================================================

def shorten(value):
    """Returns the value as text (str), cut when it is too long for the terminal."""
    text = str(value or "").strip()
    if len(text) <= MAX_SHOWN_CHARACTERS:
        return text

    hidden_count = len(text) - MAX_SHOWN_CHARACTERS

    return f"{text[:MAX_SHOWN_CHARACTERS]}... [{hidden_count} more characters in the log]"


def show(label, value, style):
    """Print one coloured label, with the text next to it."""
    CONSOLE.print(label.ljust(10), style=f"bold {style}", end=" ")

    # markup=False: "[proven]" in a text must not be read as a colour code.
    CONSOLE.print(shorten(value), markup=False)


# =====================================================================
# One function per kind of event
# =====================================================================

def show_question(event):
    """A new attempt starts."""
    CONSOLE.rule(f"Pass {event['pass_number']} | {event['model']}", style="cyan")
    show("QUESTION", event["question"], "cyan")
    if event.get("file_name"):
        show("FILE", event["file_name"], "cyan")


def show_model_call(event):
    """The model replied. For the agent this holds its thought and its code."""
    if event.get("error"):
        show("MODEL", f"failed: {event['error']}", "red")
    elif not event.get("output"):
        show("MODEL", f"empty reply, reason: {event.get('finish_reason')}", "red")
    elif event.get("purpose") == "agent":
        step = event.get("step_number")
        CONSOLE.print(f"\nStep {step} | {spending.describe_spending()}", style="dim")
        show("THINKS", event.get("output"), "yellow")


def show_tool_call(event):
    """A tool was used."""
    inputs = ", ".join(f"{name}={value!r}" for name, value in event["inputs"].items())
    show("TOOL", f"{event['tool']}({inputs})", "blue")

    notes = [f"{event['duration_seconds']}s"]
    if event.get("cache_hit"):
        notes.append("saved result")
    if event.get("problem"):
        notes.append(f"problem: {event['problem']}")

    style = "red" if event.get("problem") else "green"
    show("RESULT", f"({', '.join(notes)}) {event.get('output')}", style)


def show_agent_step(event):
    """A step ended. The tool results were shown already, so only an error is new."""
    if event.get("error"):
        show("ERROR", event["error"], "red")


def show_guard_block(event):
    """The guard removed something that could give away the answer."""
    show("BLOCKED", f"{event.get('source')}: {event.get('rule')}", "red")


def show_search_backup(event):
    """Tavily could not help, so DuckDuckGo was used."""
    show("BACKUP", f"DuckDuckGo is used, because: {event.get('reason')}", "yellow")


def show_reply_cut(event):
    """The model carried on after its code, so the rest was thrown away."""
    show("CUT", f"{event['removed_characters']} characters after the code removed", "yellow")


def show_answer_check(event):
    """The proposed answer was checked."""
    text = f"{event.get('answer')} -> {event.get('verdict')} ({event.get('method')})"
    if event.get("reason"):
        text += f": {event['reason']}"

    show("CHECK", text, "magenta")


def show_format(event):
    """The answer got its final form."""
    show("ANSWER", event.get("after"), "bold green")


def show_flag(event):
    """Something makes this answer doubtful."""
    show("DOUBT", f"{event.get('flag')}: {event.get('reason')}", "red")


# Event types that are not listed here are only saved in the log.
EVENT_VIEWS = {
    "question": show_question,
    "model_call": show_model_call,
    "tool_call": show_tool_call,
    "agent_step": show_agent_step,
    "guard_block": show_guard_block,
    "search_backup": show_search_backup,
    "reply_cut": show_reply_cut,
    "answer_check": show_answer_check,
    "format": show_format,
    "flag": show_flag,
}


def show_event(event):
    """Print one event of the run log."""
    event_view = EVENT_VIEWS.get(event.get("event_type"))
    if event_view is None:
        return

    # A problem with the display must never stop a run that costs credits.
    try:
        event_view(event)
    except Exception as error:
        print(f"(could not show this event: {error})")

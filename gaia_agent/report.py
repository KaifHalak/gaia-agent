"""
Turns the logs of a run into something we can read.

summarise_run gives an overview of one run, compare_runs shows what changed between two.
Both return Markdown text. All numbers come from events.jsonl and results.jsonl. The correct
answers are never shown, only whether ours was right.
"""

from gaia_agent import checks, config, evaluate
from gaia_agent.run_log import RunLog, choose_final_results, group_attempts
from gaia_agent.scoring import is_same_answer


# =====================================================================
# Settings
# =====================================================================

MAX_CELL_CHARACTERS = 80  # longer texts are shortened inside tables and lists
SHOWN_ID_CHARACTERS = 8
SUMMARY_FILE_NAME = "summary.md"
FAILED_RESULTS = [checks.EMPTY_RESULT, checks.ERROR_TEXT]  # problems that mean a tool failed

VERSION_ONE_MESSAGE = (
    "The run {run_id} is from version 1 of the agent, whose logs look different. "
    "Read it from the branch version-1."
)


# =====================================================================
# Small helpers
# =====================================================================

def shorten(value):
    """Make a value fit on one line of a Markdown table.

    Returns:
        The value as a single line of text, at most MAX_CELL_CHARACTERS long.
    """
    text = " ".join(str(value or "").split())  # removes line breaks and double spaces
    text = text.replace("|", "\\|")  # a bare | would start a new table column

    if len(text) > MAX_CELL_CHARACTERS:
        text = text[:MAX_CELL_CHARACTERS] + "..."

    return text


def make_table(headings, rows):
    """Returns the lines of a Markdown table."""
    lines = [
        "| " + " | ".join(headings) + " |",
        "|" + "---|" * len(headings),
    ]
    for row in rows:
        cells = [str(cell) for cell in row]
        lines.append("| " + " | ".join(cells) + " |")

    return lines


def make_section(title, lines):
    """Returns a heading followed by the lines, or "None." when there is nothing to show."""
    if not lines:
        lines = ["None."]

    return ["", f"## {title}", ""] + lines


def format_ringgit(cost_usd):
    """Returns a cost in ringgit (str), ie "RM0.042"."""
    return f"RM{cost_usd * config.RINGGIT_PER_USD:.3f}"


def add_up_cost(events):
    """Returns what all requests of a run cost, in US dollars (float)."""
    return sum(event.get("cost_usd") or 0.0 for event in events
               if event.get("event_type") == "model_call")


def find_wall_minutes(run_log):
    """Returns how long the run took in minutes (str), or "unknown" when it never ended."""
    wall_seconds = run_log.read_run_information().get("totals", {}).get("wall_seconds")
    if wall_seconds is None:
        return "unknown"

    return f"{wall_seconds / 60:.1f}"


def score_if_practice(run_folder):
    """Score the run, if it is a practice run.

    Returns:
        The scores of evaluate.score_run, or None when the run cannot be scored (course
        questions, or no practice answers on this computer).
    """
    try:
        return evaluate.score_run(run_folder)
    except (ValueError, FileNotFoundError):
        return None


def describe_score(scores, task_id):
    """Returns "right", "right (GAIA only)", "wrong" or "-" (not scored) for one question."""
    if scores is None or task_id not in scores:
        return "-"

    verdict = scores[task_id]
    if verdict["strict"]:
        return "right"
    if verdict["gaia"]:
        return "right (GAIA only)"

    return "wrong"


def describe_total_scores(scores):
    """Returns (strict, gaia) as texts like "20 of 33"."""
    strict_count = sum(verdict["strict"] for verdict in scores.values())
    gaia_count = sum(verdict["gaia"] for verdict in scores.values())

    return f"{strict_count} of {len(scores)}", f"{gaia_count} of {len(scores)}"


# =====================================================================
# Sections of the summary
# =====================================================================

def describe_questions(results, scores):
    """Returns a table with one row per question."""
    headings = ["Question", "Answers agree", "Counted", "Seconds", "Cost"]
    if scores is not None:
        headings.append("Result")

    final_results = choose_final_results(results)
    rows = []
    for task_id, attempts in group_attempts(results).items():
        agree = "-"
        if "first" in attempts and "second" in attempts:
            first_answer = str(attempts["first"].get("final_answer") or "")
            second_answer = str(attempts["second"].get("final_answer") or "")
            agree = "yes" if is_same_answer(first_answer, second_answer) else "no"

        # The seconds of all attempts together. Attempts that run at once overlap in real time.
        seconds = sum(attempt.get("seconds") or 0.0 for attempt in attempts.values())
        cost_usd = sum(attempt.get("cost_usd") or 0.0 for attempt in attempts.values())
        row = [
            task_id[:SHOWN_ID_CHARACTERS],
            agree,
            final_results[task_id]["attempt_name"],
            round(seconds),
            format_ringgit(cost_usd),
        ]
        if scores is not None:
            row.append(describe_score(scores, task_id))
        rows.append(row)

    if not rows:
        return []

    return make_table(headings, rows)


def describe_tool_failures(events):
    """Returns a table of the tools that failed at least once."""
    calls_of_each_tool = {}
    failures_of_each_tool = {}
    for event in events:
        if event.get("event_type") != "tool_call":
            continue

        tool_name = event.get("tool")
        calls_of_each_tool[tool_name] = calls_of_each_tool.get(tool_name, 0) + 1
        if event.get("error") or event.get("problem") in FAILED_RESULTS:
            failures_of_each_tool[tool_name] = failures_of_each_tool.get(tool_name, 0) + 1

    if not failures_of_each_tool:
        return []

    rows = []
    for tool_name, failure_count in failures_of_each_tool.items():
        rows.append([tool_name, failure_count, calls_of_each_tool[tool_name]])

    return make_table(["Tool", "Failed", "Calls"], rows)


def describe_guard_blocks(events):
    """Returns one line for every reason the guard blocked something, with how often."""
    count_of_each_rule = {}
    for event in events:
        if event.get("event_type") == "guard_block":
            # The rule of a search result starts with its address, which we leave out.
            rule = str(event.get("rule")).rsplit(": ", 1)[-1]
            count_of_each_rule[rule] = count_of_each_rule.get(rule, 0) + 1

    return [f"- {shorten(rule)}: {count}" for rule, count in count_of_each_rule.items()]


def describe_errors(results):
    """Returns the lines about attempts that ended in an error."""
    lines = []
    for result in results:
        if not result.get("error"):
            continue

        short_id = result["task_id"][:SHOWN_ID_CHARACTERS]
        lines.append(f"- {short_id} ({result['attempt_name']}): {shorten(result['error'])}")

    return lines


# =====================================================================
# Summary of one run
# =====================================================================

def summarise_run(run_folder) -> str:
    """Build the overview of one run and save it as summary.md in the run folder.

    Returns:
        The summary as Markdown text.
    """
    run_log = RunLog.open(run_folder)
    if run_log.is_from_version_one():
        return VERSION_ONE_MESSAGE.format(run_id=run_log.run_id) + "\n"

    results = run_log.read_results()
    events = run_log.read_events()
    scores = score_if_practice(run_folder)

    # ---- Overview ----

    lines = [
        f"# Run {run_log.run_id}",
        "",
        f"- Status: {run_log.read_run_information().get('status')}",
        f"- Questions: {len(group_attempts(results))}",
        f"- Attempts: {len(results)}",
        f"- Total cost: {format_ringgit(add_up_cost(events))}",
        f"- Wall-clock minutes: {find_wall_minutes(run_log)}",
    ]
    if scores is not None:
        strict_score, gaia_score = describe_total_scores(scores)
        lines.append(f"- Strict score (course): {strict_score}")
        lines.append(f"- GAIA score: {gaia_score}")

    # ---- Sections ----

    lines += make_section("Questions", describe_questions(results, scores))
    lines += make_section("Tool failures", describe_tool_failures(events))
    lines += make_section("Guard blocks", describe_guard_blocks(events))
    lines += make_section("Errors", describe_errors(results))

    summary = "\n".join(lines) + "\n"
    (run_log.run_folder / SUMMARY_FILE_NAME).write_text(summary, encoding="utf-8")

    return summary


# =====================================================================
# Comparing two runs
# =====================================================================

def compare_runs(first, second) -> str:
    """Show which answers, scores and costs changed between two runs.

    Returns:
        The comparison as Markdown text.
    """
    first_log = RunLog.open(first)
    second_log = RunLog.open(second)
    for run_log in (first_log, second_log):
        if run_log.is_from_version_one():
            return VERSION_ONE_MESSAGE.format(run_id=run_log.run_id) + "\n"

    first_finals = choose_final_results(first_log.read_results())
    second_finals = choose_final_results(second_log.read_results())
    first_scores = score_if_practice(first)
    second_scores = score_if_practice(second)

    # ---- One row per question ----

    rows = []
    for task_id in sorted(set(first_finals) | set(second_finals)):
        first_answer = first_finals.get(task_id, {}).get("final_answer")
        second_answer = second_finals.get(task_id, {}).get("final_answer")
        rows.append([
            task_id[:SHOWN_ID_CHARACTERS],
            shorten(first_answer),
            shorten(second_answer),
            "yes" if first_answer != second_answer else "no",
            f"{describe_score(first_scores, task_id)} -> "
            f"{describe_score(second_scores, task_id)}",
        ])

    # ---- Totals ----

    first_cost = add_up_cost(first_log.read_events())
    second_cost = add_up_cost(second_log.read_events())
    lines = [
        f"# {first_log.run_id} compared with {second_log.run_id}",
        "",
        f"- Total cost: {format_ringgit(first_cost)} -> {format_ringgit(second_cost)}",
        f"- Wall-clock minutes: {find_wall_minutes(first_log)} -> "
        f"{find_wall_minutes(second_log)}",
    ]
    if first_scores is not None and second_scores is not None:
        first_strict, first_gaia = describe_total_scores(first_scores)
        second_strict, second_gaia = describe_total_scores(second_scores)
        lines.append(f"- Strict score (course): {first_strict} -> {second_strict}")
        lines.append(f"- GAIA score: {first_gaia} -> {second_gaia}")

    headings = ["Question", "First answer", "Second answer", "Changed", "Result"]
    lines += make_section("Questions", make_table(headings, rows))

    return "\n".join(lines) + "\n"

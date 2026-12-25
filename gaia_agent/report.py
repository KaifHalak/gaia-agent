"""
Turns the logs of a run into something we can read.

summarise_run gives an overview of one run, compare_runs shows what changed between two.
Both return Markdown text. All numbers come from events.jsonl and results.jsonl.
"""

import json

from gaia_agent import evaluate
from gaia_agent.run_log import RunLog, choose_final_results


# =====================================================================
# Settings
# =====================================================================

NUMBER_OF_QUESTIONS_IN_TOP_LISTS = 5  # length of the "slowest" and "most requests" lists
MAX_CELL_CHARACTERS = 80  # longer texts are shortened inside tables and lists
SUMMARY_FILE_NAME = "summary.md"


# =====================================================================
# Small helpers
# =====================================================================

def shorten(value):
    """Make a value fit on one line of a Markdown table.

    Returns:
        The value as a single line of text, at most MAX_CELL_CHARACTERS long.
    """
    if value is None:
        return ""

    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)

    text = " ".join(value.split())  # removes line breaks and double spaces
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


def get_attempt_key(record):
    """Returns (task_id, pass_number), which tells us which attempt a record belongs to."""
    return (record.get("task_id"), record.get("pass_number"))


def add_up_each_task(results):
    """Add up the requests, tokens and time of all attempts at each question.

    Returns:
        A dict of task_id -> dict with the keys requests, tokens and seconds.
    """
    totals_of_each_task = {}
    for result in results:
        totals = totals_of_each_task.setdefault(
            result["task_id"], {"requests": 0, "tokens": 0, "seconds": 0.0}
        )
        totals["requests"] += result.get("requests") or 0
        totals["tokens"] += (result.get("input_tokens") or 0) + (result.get("output_tokens") or 0)
        totals["seconds"] += result.get("seconds") or 0.0

    return totals_of_each_task


def score_if_practice(run_folder):
    """Score the run, if it is a practice run.

    Returns:
        A dict of task_id -> bool, or None when the run cannot be scored (course questions,
        or no practice answers on this computer).
    """
    try:
        return evaluate.score_run(run_folder)
    except (ValueError, FileNotFoundError):
        return None


# =====================================================================
# Sections of the summary
# =====================================================================

def describe_flags_and_failures(final_results):
    """Returns the lines about flagged questions and failure labels."""
    lines = []
    for task_id, result in final_results.items():
        flags = result.get("flags") or []
        failure_label = result.get("failure_label")
        if not flags and not failure_label:
            continue

        line = f"- {task_id}: {', '.join(flags) or 'no flags'}"
        if failure_label:
            line += f" (failure: {failure_label})"
        if result.get("error"):
            line += f" - {shorten(result['error'])}"
        lines.append(line)

    return lines


def describe_top_questions(results, measure):
    """Returns a numbered list of the questions with the highest total of one measure."""
    totals_of_each_task = add_up_each_task(results)
    task_ids = sorted(
        totals_of_each_task,
        key=lambda task_id: totals_of_each_task[task_id][measure],
        reverse=True,
    )

    lines = []
    for position, task_id in enumerate(task_ids[:NUMBER_OF_QUESTIONS_IN_TOP_LISTS], start=1):
        amount = round(totals_of_each_task[task_id][measure], 1)
        lines.append(f"{position}. {task_id}: {amount} {measure}")

    return lines


def describe_tools(events):
    """Returns a table with the calls, errors, empty results and time of every tool."""
    numbers_of_each_tool = {}
    for event in events:
        if event.get("event_type") != "tool_call":
            continue

        numbers = numbers_of_each_tool.setdefault(
            event.get("tool"),
            {"calls": 0, "errors": 0, "empty": 0, "problems": 0, "cache_hits": 0, "seconds": 0.0},
        )
        numbers["calls"] += 1
        numbers["seconds"] += event.get("duration_seconds") or 0.0

        if event.get("error"):
            numbers["errors"] += 1
        if event.get("cache_hit"):
            numbers["cache_hits"] += 1

        # "problem" is what the code found wrong with the result, for example that it is empty.
        problem = event.get("problem")
        output = event.get("output")
        if problem:
            numbers["problems"] += 1

        is_blank_output = not event.get("error") and str(output or "").strip() == ""
        if is_blank_output or "empty" in str(problem or "").lower():
            numbers["empty"] += 1

    if not numbers_of_each_tool:
        return []

    rows = []
    for tool_name, numbers in numbers_of_each_tool.items():
        rows.append(
            [
                tool_name,
                numbers["calls"],
                numbers["errors"],
                numbers["empty"],
                numbers["problems"],
                numbers["cache_hits"],
                round(numbers["seconds"], 1),
            ]
        )

    headings = ["Tool", "Calls", "Errors", "Empty", "Problems", "Cache hits", "Seconds"]
    return make_table(headings, rows)


def describe_answer_checks(results, is_practice):
    """Returns the lines about answer checks that fixed an answer, or broke a correct one."""
    if not is_practice:
        return ["Only known for practice runs."]

    # ---- Find the attempts where the answer changed after the check ----

    # raw_answer = the answer after the check, answer_before_check = the one before it.
    changed_results = []
    for result in results:
        if "answer_before_check" not in result:
            continue

        before = str(result.get("answer_before_check") or "").strip()
        after = str(result.get("raw_answer") or "").strip()
        if before and before != after:
            changed_results.append(result)

    # ---- Compare both versions with the correct answer ----

    lines = []
    for result in changed_results:
        task_id = result["task_id"]
        was_right, is_right = evaluate.check_answers(
            [(task_id, result["answer_before_check"]), (task_id, result["raw_answer"])]
        )

        if is_right and not was_right:
            lines.append(f"- {task_id} (pass {result['pass_number']}): the check FIXED the answer")
        if was_right and not is_right:
            lines.append(f"- {task_id} (pass {result['pass_number']}): the check BROKE the answer")

    return lines


def describe_call(event):
    """Returns a short description of one tool call, for example: search({"query": "..."})."""
    return f"{event.get('tool')}({shorten(event.get('inputs'))})"


def describe_unhelpful_results(events):
    """List the tool calls the agent judged unhelpful, and what it did that then worked.

    The agent judges a result at the START of the next step. So a result_check logged in step 3
    is a verdict about the tool calls of the step before it (step 2).

    Returns:
        One line per unhelpful stretch, ie "these calls did not help -> this one did".
    """
    lines = []

    # Each attempt is handled on its own, since its steps are numbered from 1 again.
    events_of_each_attempt = {}
    for event in events:
        events_of_each_attempt.setdefault(get_attempt_key(event), []).append(event)

    for (task_id, pass_number), attempt_events in events_of_each_attempt.items():
        unjudged_calls = []  # tool calls that no verdict has covered yet
        unhelpful_calls = []  # calls judged "no" or "partly", waiting for a "yes"

        for event in attempt_events:
            if event.get("event_type") == "tool_call":
                unjudged_calls.append(event)
                continue
            if event.get("event_type") != "result_check":
                continue

            # Split the waiting calls into the ones this verdict is about, and the ones made
            # during the verdict's own step (those get judged next time).
            verdict_step = event.get("step_number")
            judged_calls = []
            later_calls = []
            for call in unjudged_calls:
                call_step = call.get("step_number")
                is_from_same_step = (
                    verdict_step is not None
                    and call_step is not None
                    and call_step >= verdict_step
                )
                if is_from_same_step:
                    later_calls.append(call)
                else:
                    judged_calls.append(call)
            unjudged_calls = later_calls

            verdict = event.get("verdict")
            if verdict in ("no", "partly"):
                unhelpful_calls.extend(judged_calls)
            elif verdict == "yes" and unhelpful_calls and judged_calls:
                failed_text = "; ".join(describe_call(call) for call in unhelpful_calls)
                worked_text = "; ".join(describe_call(call) for call in judged_calls)
                lines.append(
                    f"- {task_id} (pass {pass_number}): {failed_text} -> worked: {worked_text}"
                )
                unhelpful_calls = []

        # Whatever is left never led to a useful result.
        if unhelpful_calls:
            failed_text = "; ".join(describe_call(call) for call in unhelpful_calls)
            lines.append(f"- {task_id} (pass {pass_number}): {failed_text} -> nothing worked")

    return lines


def describe_repeated_calls(events):
    """Returns the lines about identical tool calls made more than once in the same attempt."""
    count_of_each_call = {}
    for event in events:
        if event.get("event_type") != "tool_call":
            continue

        inputs_text = json.dumps(event.get("inputs"), sort_keys=True)
        call_key = (get_attempt_key(event), event.get("tool"), inputs_text)
        count_of_each_call[call_key] = count_of_each_call.get(call_key, 0) + 1

    lines = []
    for ((task_id, pass_number), tool_name, inputs_text), count in count_of_each_call.items():
        if count > 1:
            lines.append(
                f"- {task_id} (pass {pass_number}): {tool_name}({shorten(inputs_text)}) "
                f"called {count} times"
            )

    return lines


def describe_errors(events):
    """Returns the lines about steps and model calls that ended in an error."""
    lines = []
    for event in events:
        is_checked_event = event.get("event_type") in ("agent_step", "model_call")
        if not is_checked_event or not event.get("error"):
            continue

        lines.append(
            f"- {event.get('task_id')} (pass {event.get('pass_number')}, "
            f"step {event.get('step_number')}, {event['event_type']}): {shorten(event['error'])}"
        )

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
    results = run_log.read_results()
    events = run_log.read_events()
    final_results = choose_final_results(results)
    scores = score_if_practice(run_folder)

    # ---- Overview ----

    totals_of_each_task = add_up_each_task(results).values()
    lines = [
        f"# Run {run_log.run_id}",
        "",
        f"- Questions: {len(final_results)}",
        f"- Attempts: {len(results)}",
        f"- Requests: {sum(totals['requests'] for totals in totals_of_each_task)}",
        f"- Tokens: {sum(totals['tokens'] for totals in totals_of_each_task)}",
        f"- Seconds: {round(sum(totals['seconds'] for totals in totals_of_each_task), 1)}",
    ]
    if scores is not None:
        lines.append(f"- Score: {sum(scores.values())} of {len(scores)}")

    # ---- Sections ----

    flag_lines = describe_flags_and_failures(final_results)
    lines += make_section("Flagged questions and failures", flag_lines)
    lines += make_section("Slowest questions", describe_top_questions(results, "seconds"))
    lines += make_section("Most requests", describe_top_questions(results, "requests"))
    lines += make_section("Tools", describe_tools(events))

    # The answers before and after the check live in the results, not the events.
    lines += make_section("Answer checks", describe_answer_checks(results, scores is not None))
    lines += make_section("Unhelpful results", describe_unhelpful_results(events))
    lines += make_section("Repeated identical tool calls", describe_repeated_calls(events))
    lines += make_section("Errors", describe_errors(events))

    summary = "\n".join(lines) + "\n"
    (run_log.run_folder / SUMMARY_FILE_NAME).write_text(summary, encoding="utf-8")

    return summary


# =====================================================================
# Comparing two runs
# =====================================================================

def describe_score(scores, task_id):
    """Returns "right", "wrong" or "-" (not scored) for one question."""
    if scores is None or task_id not in scores:
        return "-"

    return "right" if scores[task_id] else "wrong"


def compare_runs(first, second) -> str:
    """Show which answers, scores and costs changed between two runs.

    Returns:
        The comparison as Markdown text.
    """
    first_log = RunLog.open(first)
    second_log = RunLog.open(second)

    first_results = first_log.read_results()
    second_results = second_log.read_results()
    first_finals = choose_final_results(first_results)
    second_finals = choose_final_results(second_results)
    first_totals = add_up_each_task(first_results)
    second_totals = add_up_each_task(second_results)
    first_scores = score_if_practice(first)
    second_scores = score_if_practice(second)

    # ---- One row per question ----

    all_task_ids = sorted(set(first_finals) | set(second_finals))
    rows = []
    for task_id in all_task_ids:
        first_answer = first_finals.get(task_id, {}).get("final_answer")
        second_answer = second_finals.get(task_id, {}).get("final_answer")
        first_cost = first_totals.get(task_id, {})
        second_cost = second_totals.get(task_id, {})

        rows.append(
            [
                task_id,
                shorten(first_answer),
                shorten(second_answer),
                "yes" if first_answer != second_answer else "no",
                f"{describe_score(first_scores, task_id)} -> "
                f"{describe_score(second_scores, task_id)}",
                f"{first_cost.get('requests', '-')} -> {second_cost.get('requests', '-')}",
                f"{first_cost.get('tokens', '-')} -> {second_cost.get('tokens', '-')}",
                f"{round(first_cost.get('seconds', 0), 1)} -> "
                f"{round(second_cost.get('seconds', 0), 1)}",
            ]
        )

    # ---- Totals ----

    lines = [f"# {first_log.run_id} compared with {second_log.run_id}", ""]
    for measure in ["requests", "tokens", "seconds"]:
        first_total = round(sum(totals[measure] for totals in first_totals.values()), 1)
        second_total = round(sum(totals[measure] for totals in second_totals.values()), 1)
        lines.append(f"- {measure.capitalize()}: {first_total} -> {second_total}")

    if first_scores is not None and second_scores is not None:
        lines.append(
            f"- Score: {sum(first_scores.values())} of {len(first_scores)} -> "
            f"{sum(second_scores.values())} of {len(second_scores)}"
        )

    headings = [
        "Task", "First answer", "Second answer", "Changed", "Score", "Requests", "Tokens", "Seconds",
    ]
    lines += make_section("Questions", make_table(headings, rows))

    return "\n".join(lines) + "\n"

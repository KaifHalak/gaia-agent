"""
Solves ONE attempt at ONE question.

smolagents runs the loop: the model writes code, the code runs, the model sees the result.
We connect to it through its two hooks:
    step_callbacks       runs after every step  -> logging, verdicts and checklist
    final_answer_checks  runs before an answer is accepted -> can reject it and carry on
"""

import json
import re
import time
from pathlib import Path

from smolagents import ActionStep, CodeAgent, LogLevel
from smolagents.utils import AgentMaxStepsError, parse_json_blob

from gaia_agent import checks, config, prompts
from gaia_agent.attachments import fetch_attachment
from gaia_agent.executor import GuardedPythonExecutor
from gaia_agent.formatter import format_answer
from gaia_agent.guard import LeakGuard, split_into_words
from gaia_agent.models import LoggedModel, ask_model, is_daily_quota_error, is_daily_quota_text
from gaia_agent.tools import (
    MEDIA_TYPES,
    SPREADSHEET_EXTENSIONS,
    WEB_TOOLS,
    AttemptContext,
    build_tools,
)


# =====================================================================
# Settings
# =====================================================================

FAILED_CHECKS_BEFORE_ACCEPTING = 2  # the answer goes back to the agent once, then is accepted
UNHELPFUL_VERDICTS = ["partly", "no"]

# Calling one of these in the same step as the answer means the result was not read yet.
MUST_READ_TOOLS = WEB_TOOLS + ["ask_media"]
ATTACHMENT_TOOLS = ["ask_media", "read_spreadsheet", "read_text_attachment"]

# What smolagents returns when its extra model call at the step limit fails
FAILED_LAST_CALL_TEXT = "Error in generating final LLM output"


# =====================================================================
# Small helpers
# =====================================================================

def normalise_answer(output):
    """Turn whatever the agent returned into an answer and a list of sources.

    The agent should pass {"answer": ..., "sources": [...]}, but it can also pass plain text
    or a number, and at the step limit smolagents returns plain text.

    Returns:
        answer: str, empty when there is none
        sources: list of str
    """
    if isinstance(output, str):
        # The dict is sometimes written out as JSON text.
        try:
            parsed_output = json.loads(output)
        except json.JSONDecodeError:
            parsed_output = None
        if isinstance(parsed_output, dict) and "answer" in parsed_output:
            output = parsed_output

    sources = []
    if isinstance(output, dict) and "answer" in output:
        sources = output.get("sources") or []
        output = output["answer"]

    if not isinstance(sources, (list, tuple)):
        sources = [sources]

    if output is None:
        answer = ""
    elif isinstance(output, (list, tuple)):
        answer = ", ".join(str(item) for item in output)
    else:
        answer = str(output)

    return answer.strip(), [str(source) for source in sources]


def read_thought(model_output):
    """Returns the text the model wrote before its code block (str)."""
    if not isinstance(model_output, str):
        return ""

    return model_output.split("<code>")[0].strip()


def find_attachment_extension(question):
    """Returns the extension of the question's file, such as ".mp3", or "" without a file."""
    return Path(question.get("file_name") or "").suffix.lower()


def is_media_question(question):
    """Returns True if the question is about an image, audio or video."""
    mentions_youtube = re.search(r"youtube\.com|youtu\.be", question.get("question", ""))

    return find_attachment_extension(question) in MEDIA_TYPES or mentions_youtube is not None


def has_successful_call(context, tool_names):
    """Returns True if one of these tools was called and gave a usable result."""
    return any(call["tool"] in tool_names and call["succeeded"] for call in context.tool_calls)


def used_web_tools(context):
    """Returns True if the agent searched or read a page."""
    return any(call["tool"] in WEB_TOOLS for call in context.tool_calls)


def build_task(question, lessons):
    """Returns the text of the task that the agent is given (str)."""
    task = prompts.TASK.format(question=question["question"])

    file_name = question.get("file_name")
    if file_name:
        extension = find_attachment_extension(question)
        if extension in SPREADSHEET_EXTENSIONS:
            note = prompts.SPREADSHEET_NOTE
        elif extension in MEDIA_TYPES:
            note = prompts.MEDIA_ATTACHMENT_NOTE
        else:
            note = prompts.TEXT_ATTACHMENT_NOTE
        task += note.format(file_name=file_name)

    if lessons:
        task += prompts.LESSONS_NOTE.format(lessons=lessons)

    return task


# =====================================================================
# After every step
# =====================================================================

def find_calls_of_step(context, step_number):
    """Returns the tool calls (list of dicts) that were made in this step."""
    return [call for call in context.tool_calls if call["step"] == step_number]


def have_all_failed(calls):
    """Returns True if there were calls, and not one gave a usable result."""
    return bool(calls) and not any(call["succeeded"] for call in calls)


def make_step_callback(context):
    """Build the function that smolagents calls after every step.

    Returns:
        The callback.
    """
    def handle_step(memory_step, agent):
        thought = read_thought(memory_step.model_output)

        error_message = None
        if memory_step.error is not None:
            error_message = str(memory_step.error.message)

        context.log(
            "agent_step",
            thought=thought,
            code=memory_step.code_action,
            output=memory_step.observations,
            error=error_message,
        )

        # ---- The agent's verdict on the previous result ----

        previous_calls = find_calls_of_step(context, memory_step.step_number - 1)
        current_calls = find_calls_of_step(context, memory_step.step_number)
        streak_before = context.unhelpful_streak

        verdict = checks.read_usefulness(thought)
        if have_all_failed(previous_calls):
            pass  # we counted this failure ourselves, one step ago
        elif verdict in UNHELPFUL_VERDICTS:
            context.unhelpful_streak += 1
        elif verdict is not None or previous_calls:
            context.unhelpful_streak = 0  # a result came back, and the agent did not complain

        if verdict is not None:
            # The verdict is written one step AFTER the calls that it is about.
            for call in previous_calls:
                call["verdict"] = verdict

            context.log("result_check", verdict=verdict,
                        unhelpful_in_a_row=context.unhelpful_streak)

        # ---- Failures we can see ourselves ----

        # The model does not always write a verdict, so we do not wait for it when every call
        # of this step came back with an error, empty or blocked.
        if have_all_failed(current_calls):
            context.unhelpful_streak += 1
            context.log("result_check", verdict="failed",
                        unhelpful_in_a_row=context.unhelpful_streak)

        # ---- The checklist ----

        checklist = checks.read_checklist(thought)
        if checklist:
            context.checklist = checklist
            context.log("checklist", items=checklist)

        # ---- Change of direction ----

        # smolagents has not saved the step yet, so what we add here reaches the model.
        has_grown = context.unhelpful_streak > streak_before
        if has_grown and context.unhelpful_streak >= config.MAX_UNHELPFUL_RESULTS_IN_A_ROW:
            message = prompts.CHANGE_DIRECTION.format(count=context.unhelpful_streak)
            memory_step.observations = (memory_step.observations or "") + message

        # Without requests left there is no point in going on.
        if context.daily_quota_reached:
            agent.interrupt()

    return handle_step


# =====================================================================
# Before an answer is accepted
# =====================================================================

def collect_evidence(memory):
    """Gather what the agent has seen, most recent step first.

    Returns:
        One text of at most MAX_EVIDENCE_CHARACTERS characters.
    """
    evidence = ""
    for step in reversed(memory.steps):
        if isinstance(step, ActionStep) and step.observations:
            evidence += step.observations + "\n\n"
        if len(evidence) >= config.MAX_EVIDENCE_CHARACTERS:
            break

    return evidence[:config.MAX_EVIDENCE_CHARACTERS]


def has_working_code_step(memory):
    """Returns True if an earlier step ran its code without an error."""
    return any(
        isinstance(step, ActionStep) and step.code_action and step.error is None
        for step in memory.steps
    )


def check_evidence_with_model(context, model, answer, memory):
    """Ask the model whether the collected evidence supports the answer.

    Returns:
        verdict: "supported", "unsupported" or "unreadable"
        reason: str
    """
    checklist_lines = [
        f"- [{item['status']}] {item['condition']}" for item in context.checklist
    ]
    prompt = prompts.ANSWER_CHECK.format(
        question=context.question["question"],
        answer=answer,
        checklist="\n".join(checklist_lines) or "(none)",
        evidence=collect_evidence(memory) or "(none)",
    )

    # A broken check must not throw away a finished answer, so any problem lets it pass.
    try:
        reply = ask_model(model, prompt, "answer_check")
        parsed_reply, _ = parse_json_blob(reply)
        supported = parsed_reply["supported"]
        reason = str(parsed_reply.get("reason", ""))
        if not isinstance(supported, bool):
            return "unreadable", reply
    except Exception as error:
        if is_daily_quota_error(error):
            context.daily_quota_reached = True
        return "unreadable", str(error)

    if supported:
        return "supported", reason

    return "unsupported", reason


def judge_answer(context, model, answer, memory):
    """Check the answer with the method that suits the question.

    Returns:
        method: "media", "evidence" or "code"
        verdict: str
        rejection: the message for the agent, or None when the answer passes
    """
    if is_media_question(context.question):
        if has_successful_call(context, ["ask_media"]):
            return "media", "supported", None
        return "media", "unsupported", prompts.NO_MEDIA_RESULT_REJECTION

    if used_web_tools(context):
        verdict, reason = check_evidence_with_model(context, model, answer, memory)
        if verdict == "unsupported":
            return "evidence", verdict, prompts.UNSUPPORTED_REJECTION.format(reason=reason)
        if verdict == "unreadable":
            context.log("answer_check", method="evidence", verdict=verdict, reason=reason,
                        answer=answer)
        return "evidence", verdict, None

    # Reasoning, file and calculation questions: no extra model call.
    if has_working_code_step(memory):
        return "code", "supported", None

    return "code", "unsupported", prompts.NO_CODE_RESULT_REJECTION


def make_answer_check(context, model):
    """Build the function that smolagents calls before it accepts an answer.

    Returns:
        The check. It returns True to accept, and raises ValueError to reject.
    """
    def check_final_answer(final_answer, memory, agent):
        if context.daily_quota_reached:
            return True  # no more model calls today, so there is nothing to check with

        answer, _ = normalise_answer(final_answer)
        context.proposed_answers.append(answer)

        # ---- Code instead of an answer ----

        if checks.looks_like_code(answer):
            context.log("answer_check", method="code_as_answer", verdict="rejected",
                        reason=prompts.CODE_AS_ANSWER_REJECTION, answer=answer)
            raise ValueError(prompts.CODE_AS_ANSWER_REJECTION)

        # ---- The result was not read yet ----

        called_too_late = any(
            call["step"] == agent.step_number and call["tool"] in MUST_READ_TOOLS
            for call in context.tool_calls
        )
        if called_too_late:
            context.log("answer_check", method="same_step", verdict="rejected",
                        reason=prompts.SAME_STEP_REJECTION, answer=answer)
            raise ValueError(prompts.SAME_STEP_REJECTION)

        # ---- The check that suits the type of question ----

        method, verdict, rejection = judge_answer(context, model, answer, memory)
        context.log("answer_check", method=method, verdict=verdict, reason=rejection,
                    answer=answer)

        if rejection is None:
            return True

        context.failed_answer_checks += 1
        if context.failed_answer_checks >= FAILED_CHECKS_BEFORE_ACCEPTING:
            return True  # accepted, but the attempt gets the failed_answer_check flag

        raise ValueError(rejection)

    return check_final_answer


# =====================================================================
# Flags and lessons
# =====================================================================

def find_flags(context, answer, error_message, hit_step_limit):
    """Decide why an attempt is not reliable.

    Returns:
        A dict of flag name -> why it was set. Empty for a clean attempt.
    """
    flags = {}
    if error_message is not None:
        flags["error"] = error_message
    if not answer:
        flags["no_answer"] = "the attempt ended without an answer"
    if hit_step_limit:
        flags["step_limit"] = f"reached {config.MAX_STEPS_PER_ATTEMPT} steps"
    if context.failed_answer_checks >= FAILED_CHECKS_BEFORE_ACCEPTING:
        flags["failed_answer_check"] = "the answer failed the check twice"

    if any(item["status"] != "proven" for item in context.checklist):
        flags["open_checklist"] = "some conditions are still open or disproven"

    # ---- Is there a successful tool result behind the answer? ----

    needs_media = is_media_question(context.question)
    has_file = bool(context.question.get("file_name"))

    if needs_media and not has_successful_call(context, ["ask_media"]):
        flags["no_tool_evidence"] = "no successful media result"
    elif has_file and not has_successful_call(context, ATTACHMENT_TOOLS):
        flags["no_tool_evidence"] = "the attached file was never read successfully"
    elif used_web_tools(context) and not has_successful_call(context, WEB_TOOLS):
        flags["no_tool_evidence"] = "no web tool gave a usable result"

    return flags


def build_lessons(context, flags, answers_to_hide):
    """Write short notes for a second attempt, from what happened in this one.

    The first answer is left out, so that the second attempt is not biased towards it.

    Returns:
        The notes (str).
    """
    tried_lines = []
    useful_sources = []
    for call in context.tool_calls:
        description = ", ".join(f"{name}={value!r}" for name, value in call["inputs"].items())

        if call["problem"] is not None:
            outcome = call["problem"]
        elif call["verdict"] is not None:
            outcome = f"useful: {call['verdict']}"
        else:
            outcome = "not judged"
        tried_lines.append(f"- {call['tool']}({description}) -> {outcome}")

        source = call["inputs"].get("url") or call["inputs"].get("query")
        is_web_source = call["tool"] in ("visit_webpage", "wikipedia_search")
        was_helpful = call["succeeded"] and call["verdict"] != "no"
        if is_web_source and was_helpful and source:
            useful_sources.append(f"- {source}")

    open_items = [
        f"- [{item['status']}] {item['condition']}"
        for item in context.checklist
        if item["status"] != "proven"
    ]

    # ---- Remove every line that gives away an earlier answer ----

    hidden_phrases = []
    for answer in answers_to_hide:
        words = split_into_words(answer)
        if words:
            hidden_phrases.append(" " + " ".join(words) + " ")

    sections = [
        ("Problems of the earlier attempt:", [f"- {name}" for name in flags]),
        ("What was tried:", tried_lines),
        ("Sources that were useful:", useful_sources),
        ("Conditions still not proven:", open_items),
    ]

    lesson_lines = []
    for title, lines in sections:
        safe_lines = []
        for line in lines:
            joined_line = " " + " ".join(split_into_words(line)) + " "
            gives_away_answer = any(phrase in joined_line for phrase in hidden_phrases)
            if not gives_away_answer and line not in safe_lines:
                safe_lines.append(line)

        if safe_lines:
            lesson_lines.append(title)
            lesson_lines.extend(safe_lines)

    return "\n".join(lesson_lines)


# =====================================================================
# The attempt
# =====================================================================

def solve_attempt(question, pass_number, model_id, lessons, run_log, model=None):
    """Run one attempt at one question.

    model can be given by the tests. Normally a LoggedModel is created from model_id.

    Returns:
        The attempt result (dict), one line of results.jsonl.
    """
    start_time = time.time()
    context = AttemptContext(question, pass_number, run_log, LeakGuard(question))
    context.model_id = model_id

    agent = None
    raw_answer = ""
    sources = []
    error_message = None
    hit_step_limit = False

    # ---- Solve ----

    try:
        if model is None:
            model = LoggedModel(model_id, context.log)
        context.model = model
        context.attachment_path = fetch_attachment(question)

        agent = CodeAgent(
            tools=build_tools(context),
            model=model,
            instructions=prompts.WORKFLOW_INSTRUCTIONS,
            max_steps=config.MAX_STEPS_PER_ATTEMPT,
            step_callbacks=[make_step_callback(context)],
            final_answer_checks=[make_answer_check(context, model)],
            additional_authorized_imports=list(config.EXTRA_ALLOWED_IMPORTS),
            executor=GuardedPythonExecutor(
                list(config.EXTRA_ALLOWED_IMPORTS), config.CODE_TIMEOUT_SECONDS
            ),
            verbosity_level=LogLevel.ERROR,
        )
        context.agent = agent

        output = agent.run(build_task(question, lessons))
        raw_answer, sources = normalise_answer(output)

        if raw_answer.startswith(FAILED_LAST_CALL_TEXT):
            if is_daily_quota_text(raw_answer):
                context.daily_quota_reached = True
            error_message = raw_answer
            raw_answer = ""
        elif checks.looks_like_code(raw_answer):
            error_message = "The agent ended with code instead of an answer"
            raw_answer = ""
    except Exception as error:
        if is_daily_quota_error(error):
            context.daily_quota_reached = True
        error_message = f"{type(error).__name__}: {error}"

    if getattr(model, "daily_quota_reached", False):
        context.daily_quota_reached = True

    # ---- Count the steps ----

    steps_used = 0
    if agent is not None:
        for step in agent.memory.steps:
            if not isinstance(step, ActionStep):
                continue
            # The extra entry that smolagents adds at the step limit is not a real step.
            if isinstance(step.error, AgentMaxStepsError):
                hit_step_limit = True
            else:
                steps_used += 1

    # ---- Format ----

    final_answer = raw_answer
    if raw_answer and not context.daily_quota_reached:
        try:
            final_answer = format_answer(question["question"], raw_answer, model)
        except Exception as error:
            # The raw answer is still worth keeping.
            if is_daily_quota_error(error):
                context.daily_quota_reached = True
        context.log("format", before=raw_answer, after=final_answer)

    # ---- Flags, lessons and status ----

    flags = find_flags(context, final_answer, error_message, hit_step_limit)
    for flag_name, reason in flags.items():
        context.log("flag", flag=flag_name, reason=reason)

    answer_before_check = raw_answer
    if context.proposed_answers:
        answer_before_check = context.proposed_answers[0]

    answers_to_hide = context.proposed_answers + [raw_answer, final_answer]
    new_lessons = build_lessons(context, flags, answers_to_hide)
    context.log("lessons", lessons=new_lessons)

    if context.daily_quota_reached:
        status = "quota"
    elif error_message is not None or not final_answer:
        status = "error"
        if error_message is None:
            error_message = "No answer was produced"
    else:
        status = "answered"

    return {
        "task_id": question["task_id"],
        "pass_number": pass_number,
        "model": model_id,
        "status": status,
        "raw_answer": raw_answer,
        "answer_before_check": answer_before_check,
        "final_answer": final_answer,
        "sources": sources,
        "flags": list(flags),
        "lessons": new_lessons,
        "steps_used": steps_used,
        "requests": getattr(model, "request_count", 0),
        "input_tokens": getattr(model, "input_tokens", 0),
        "output_tokens": getattr(model, "output_tokens", 0),
        "seconds": round(time.time() - start_time, 1),
        "error": error_message,
    }

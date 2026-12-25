"""
Solves ONE attempt at ONE question.

smolagents runs the loop: the model writes code, the code runs, the model sees the result.
The attached file is read beforehand by plain code and put into the task.

When the loop does not end with an answer (ie the steps are used up), the model is asked ONCE
more, in plain words, to reply with the answer only.
"""

import time
from pathlib import Path

from smolagents import ActionStep, ChatMessage, CodeAgent, LogLevel, MessageRole
from smolagents.utils import AgentMaxStepsError

from gaia_agent import checks, config, prompts
from gaia_agent.attachment_reader import IMAGE_EXTENSIONS, MEDIA_EXTENSIONS, read_attachment
from gaia_agent.attachments import fetch_attachment
from gaia_agent.executor import GuardedPythonExecutor
from gaia_agent.guard import LeakGuard
from gaia_agent.models import LoggedModel, ask_model, is_out_of_credits, load_image
from gaia_agent.tools import AttemptContext, build_tools


# =====================================================================
# The agent
# =====================================================================

class SingleRequestCodeAgent(CodeAgent):
    """A CodeAgent that sends no request of its own when the steps are used up.

    smolagents would ask the model for a last answer, and models often reply with more code.
    We ask for it ourselves instead (see ask_for_the_answer), so there is only ONE extra request.
    """

    def provide_final_answer(self, task):
        """Returns an empty reply, in place of the request of smolagents."""
        return ChatMessage(role=MessageRole.ASSISTANT, content="")


# =====================================================================
# Small helpers
# =====================================================================

def normalise_answer(output):
    """Turn whatever the agent passed to final_answer into a text.

    Returns:
        The answer (str), empty when there is none.
    """
    if isinstance(output, dict) and "answer" in output:
        output = output["answer"]

    if output is None:
        return ""
    if isinstance(output, (list, tuple)):
        return ", ".join(str(item) for item in output)
    if isinstance(output, float) and output.is_integer():
        return str(int(output))  # 42.0 is the number 42

    return str(output).strip()


def build_task(question_text, attachment_text, attempt_name, earlier_answers):
    """Put together the task that the agent is given.

    Returns:
        The task (str).
    """
    parts = [question_text]
    if attachment_text:
        parts.append(attachment_text)

    # Only the tie-break hears about the other attempts, so that the first two stay independent.
    if attempt_name == "tie_break":
        if earlier_answers:
            answer_lines = "\n".join(f"- {answer}" for answer in earlier_answers)
            parts.append(prompts.TIE_BREAK_NOTE.format(answers=answer_lines))
        else:
            parts.append(prompts.NO_EARLIER_ANSWER_NOTE)

    return "\n\n".join(parts)


def collect_notes(memory):
    """Gather what the agent wrote and saw, step by step.

    Returns:
        The most recent MAX_NOTE_CHARACTERS characters of it (str).
    """
    notes = []
    for step in memory.steps:
        if not isinstance(step, ActionStep):
            continue

        thought = str(step.model_output or "")
        observation = str(step.observations or "")[:config.MAX_NOTE_CHARACTERS_PER_STEP]
        notes.append(f"{thought}\n{observation}")

    return "\n".join(notes)[-config.MAX_NOTE_CHARACTERS:]


def count_steps(memory):
    """Count the steps of the loop.

    Returns:
        steps_used: int
        hit_step_limit: True if the loop ended because there were no steps left
    """
    steps_used = 0
    hit_step_limit = False
    for step in memory.steps:
        if not isinstance(step, ActionStep):
            continue
        # The extra entry that smolagents adds at the step limit is not a real step.
        if isinstance(step.error, AgentMaxStepsError):
            hit_step_limit = True
        else:
            steps_used += 1

    return steps_used, hit_step_limit


def make_step_callback(context):
    """Build the function that smolagents calls after every step. It only logs the step.

    Returns:
        The callback.
    """
    def log_step(memory_step, agent):
        error_message = None
        if memory_step.error is not None:
            error_message = str(memory_step.error.message)

        context.log(
            "agent_step",
            thought=str(memory_step.model_output or "").split("<code>")[0].strip(),
            code=memory_step.code_action,
            output=memory_step.observations,
            error=error_message,
        )

    return log_step


def ask_for_the_answer(model, task, memory, images):
    """Ask once more, in plain words, for the answer only.

    Returns:
        The reply (str).
    """
    prompt = prompts.FINAL_REQUEST.format(
        rules=prompts.RULES, task=task, notes=collect_notes(memory) or "(none)"
    )

    return ask_model(model, prompt, "final_request", images).strip()


# =====================================================================
# The attempt
# =====================================================================

def solve_attempt(question, attempt_name, model_id, run_log, earlier_answers=(), model=None):
    """Run one attempt at one question.

    attempt_name is "first", "second" or "tie_break". earlier_answers are the answers of the
    other attempts, for the tie-break. model can be given by the tests, otherwise a LoggedModel
    is made from model_id.

    Returns:
        The attempt result (dict), one line of results.jsonl.
    """
    start_time = time.time()
    context = AttemptContext(question, attempt_name, run_log, LeakGuard(question))
    context.model_id = model_id

    agent = None
    raw_answer = ""
    final_answer = ""
    error_message = None
    needed_final_request = False
    hit_step_limit = False
    steps_used = 0
    is_out = False  # no credits left

    try:
        if model is None:
            model = LoggedModel(model_id, context.log, getattr(run_log, "run_id", None))
        context.model = model

        # ---- The attached file ----

        attachment_path = fetch_attachment(question)
        attachment_text, variables, image_path = read_attachment(attachment_path)
        if attachment_path is not None:
            extension = Path(attachment_path).suffix.lower()
            if extension in IMAGE_EXTENSIONS + MEDIA_EXTENSIONS:
                context.attachment_path = attachment_path

        images = []
        if image_path is not None:
            images = [load_image(image_path)]

        # ---- Solve ----

        executor = GuardedPythonExecutor(
            list(config.EXTRA_ALLOWED_IMPORTS), config.CODE_TIMEOUT_SECONDS
        )
        executor.send_variables(variables)
        agent = SingleRequestCodeAgent(
            tools=build_tools(context),
            model=model,
            instructions=prompts.RULES,
            max_steps=config.MAX_STEPS_PER_ATTEMPT,
            step_callbacks=[make_step_callback(context)],
            additional_authorized_imports=list(config.EXTRA_ALLOWED_IMPORTS),
            executor=executor,
            verbosity_level=LogLevel.OFF,
        )
        context.agent = agent

        task = build_task(question["question"], attachment_text, attempt_name, earlier_answers)
        raw_answer = normalise_answer(agent.run(task, images=images or None))
        steps_used, hit_step_limit = count_steps(agent.memory)

        # ---- The last request, when there is no answer yet ----

        final_answer = checks.clean_answer(raw_answer)
        if hit_step_limit or checks.is_not_an_answer(final_answer):
            needed_final_request = True
            final_answer = ""  # code is never an answer, even if the request below fails
            reply = checks.clean_answer(ask_for_the_answer(model, task, agent.memory, images))
            if not checks.is_not_an_answer(reply):
                final_answer = reply
    except Exception as error:
        is_out = is_out_of_credits(error)
        error_message = f"{type(error).__name__}: {error}"
        if agent is not None:
            steps_used, hit_step_limit = count_steps(agent.memory)

    # ---- The result ----

    if is_out or getattr(model, "is_out_of_credits", False):
        status = "quota"
    elif error_message is not None or not final_answer:
        status = "error"
        if error_message is None:
            error_message = "No answer was produced"
    else:
        status = "answered"

    return {
        "task_id": question["task_id"],
        "attempt_name": attempt_name,
        "model": model_id,
        "status": status,
        "final_answer": final_answer,
        "raw_answer": raw_answer,
        "needed_final_request": needed_final_request,
        "hit_step_limit": hit_step_limit,
        "steps_used": steps_used,
        "requests": getattr(model, "request_count", 0),
        "input_tokens": getattr(model, "input_tokens", 0),
        "output_tokens": getattr(model, "output_tokens", 0),
        "cost_usd": getattr(model, "cost_usd", 0.0),
        "seconds": round(time.time() - start_time, 1),
        "error": error_message,
    }

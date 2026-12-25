"""
The tools that the agent can call, each one wrapped in a GuardedTool.

The wrapper is what makes a tool safe to use. For every call it:
    1. blocks forbidden web addresses
    2. blocks a search that was already done
    3. reuses a saved result when there is one
    4. runs the tool
    5. saves the result for later runs
    6. removes leaked answers
    7. checks the result for problems
    8. writes everything to the log
"""

import hashlib
import json
import mimetypes
import time
from pathlib import Path
from urllib.parse import unquote

from smolagents import Tool, WikipediaSearchTool
from smolagents.utils import Retrying
from urllib3.util import parse_url

from gaia_agent import checks, config, prompts, spending
from gaia_agent.models import (
    SpendingLimitReachedError,
    ask_about_image,
    describe_error_chain,
    is_daily_quota_error,
    is_temporary_error,
)
from gaia_agent.web_page import BlockedAddressError, VisitWebpageTool
from gaia_agent.web_search import WebSearchTool


# =====================================================================
# Settings
# =====================================================================

# Set to False (main.py --no-cache) to run every tool again, even with a saved result.
USE_TOOL_CACHE = True

# The level of each tool on the ladder: 1 = built in, 2 = library or service, 3 = our own.
TOOL_LEVELS = {
    "web_search": 2,
    "visit_webpage": 2,
    "wikipedia_search": 1,
    "ask_media": 2,
    "read_spreadsheet": 2,
    "read_text_attachment": 3,
}

SEARCH_TOOLS = ["web_search", "wikipedia_search"]  # a repeated query is blocked for these
WEB_TOOLS = ["web_search", "visit_webpage", "wikipedia_search"]  # their output is guarded
WIKIPEDIA_LINK_LABEL = "**Read more:**"  # the Wikipedia tool ends with this and the address
NO_RESULTS_SIGN = "No results found"  # DuckDuckGo's error for a search that finds nothing

SPREADSHEET_EXTENSIONS = [".xlsx", ".xls", ".xlsm"]

# Files that only the media tool can understand, with the type we tell Gemini they are.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")

MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".pdf": "application/pdf",
}

YOUTUBE_HOSTS = ["youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"]
MEDIA_ATTEMPTS = 4  # the first request plus 3 retries
MEDIA_RETRY_WAIT_SECONDS = 20


# =====================================================================
# The state of one attempt
# =====================================================================

class AttemptContext:
    """Everything the tools and the checks need to know about the current attempt."""

    def __init__(self, question, pass_number, run_log, guard, attachment_path=None):
        self.question = question
        self.pass_number = pass_number
        self.run_log = run_log
        self.guard = guard
        self.attachment_path = attachment_path

        self.model = None  # the LoggedModel of this attempt
        self.model_id = None
        self.agent = None

        self.tool_calls = []  # one dict per tool call, oldest first
        self.unhelpful_streak = 0  # unhelpful results in a row
        self.checklist = []  # the latest checklist the agent wrote
        self.proposed_answers = []  # every answer the agent tried to give
        self.failed_answer_checks = 0
        self.daily_quota_reached = False

    @property
    def current_step(self):
        """Returns the step the agent is on, or None before the agent exists."""
        if self.agent is None:
            return None
        return self.agent.step_number

    def log(self, event_type, **details):
        """Write an event, with the question, pass and step filled in."""
        self.run_log.write_event(
            event_type,
            task_id=self.question.get("task_id"),
            pass_number=self.pass_number,
            step_number=self.current_step,
            **details,
        )


# =====================================================================
# Cache
# =====================================================================

def find_media_model(context, source):
    """Decide which model looks at the media.

    Returns:
        The model name (str): the thinking model for an attached image when it runs on
        OpenRouter, otherwise Gemini.
    """
    if source != "attachment" or context.attachment_path is None or not context.model_id:
        return config.MEDIA_MODEL

    extension = Path(context.attachment_path).suffix.lower()
    is_image = extension in IMAGE_EXTENSIONS
    if is_image and spending.find_account(context.model_id) == spending.OPENROUTER:
        return context.model_id

    return config.MEDIA_MODEL


def make_cache_path(tool_name, inputs, context):
    """Work out where the saved result of this exact call lives.

    Returns:
        The path of the cache file (Path).
    """
    key_parts = {"tool": tool_name, "inputs": inputs}

    # A page is saved once per address: "find" only chooses which part of it is shown.
    if tool_name == "visit_webpage":
        key_parts["inputs"] = {"url": inputs.get("url")}
        key_parts["saved_as"] = "full text"

    # A media answer depends on the model, and on the content of the attached file.
    if tool_name == "ask_media":
        key_parts["model"] = find_media_model(context, inputs.get("source"))
        if inputs.get("source") == "attachment" and context.attachment_path is not None:
            file_bytes = Path(context.attachment_path).read_bytes()
            key_parts["file"] = hashlib.sha256(file_bytes).hexdigest()

    key_text = json.dumps(key_parts, sort_keys=True, default=str)
    key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()

    return config.TOOL_CACHE_FOLDER / f"{tool_name}_{key}.json"


def read_cache(cache_path):
    """Returns the saved output (str), or None when there is none."""
    if not cache_path.exists():
        return None

    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))["output"]
    except (json.JSONDecodeError, KeyError):
        return None  # a damaged file, so we simply run the tool again


def write_cache(cache_path, output):
    """Save one tool output for later runs."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"output": output}), encoding="utf-8")


# =====================================================================
# The guarded call
# =====================================================================

def find_earlier_search(context, tool_name, query):
    """Look for an earlier search that makes this one pointless.

    Asking for EXACTLY the same thing again is fine when it worked: the agent often prints only
    the start of a page and wants to read on. That gives the saved result, so it is free.

    Returns:
        The earlier query (str), or None when this search may go ahead.
    """
    for call in context.tool_calls:
        if call["tool"] != tool_name or not call["ran"]:
            continue

        earlier_query = str(call["inputs"].get("query", ""))
        wants_to_read_again = earlier_query == query and call["succeeded"]
        if wants_to_read_again:
            return None

        if checks.is_same_query(earlier_query, query):
            return earlier_query

    return None


def finish_call(context, tool_name, ladder_level, inputs, output, start_time,
                problem=None, error=None, cache_hit=False, ran=True):
    """Record and log one tool call.

    Returns:
        The text that the agent gets to see (str).
    """
    succeeded = error is None and problem in (None, checks.CUT_OFF)
    context.tool_calls.append({
        "tool": tool_name,
        "inputs": inputs,
        "step": context.current_step,
        "problem": problem,
        "error": error,
        "ran": ran,
        "succeeded": succeeded,
        "verdict": None,  # filled in later, from the agent's thoughts
    })

    context.log(
        "tool_call",
        tool=tool_name,
        ladder_level=ladder_level,
        inputs=inputs,
        output=output,
        duration_seconds=round(time.time() - start_time, 2),
        error=error,
        cache_hit=cache_hit,
        problem=problem,
    )

    # Tell the agent clearly what went wrong with the result.
    note = prompts.PROBLEM_NOTES.get(problem)
    if note is not None:
        return f"{output}\n\n{note}"

    return output


def guard_output(context, tool_name, inputs, output):
    """Remove leaked answers from what a web tool returned.

    Returns:
        clean_output: what the agent may see (str)
        is_blocked: True when nothing of the result is left
    """
    if tool_name == "web_search":
        clean_output, reasons = context.guard.filter_search_results(output)
        for reason in reasons:
            context.log("guard_block", source=inputs.get("query"), rule=reason)

        # When results were removed and nothing but our message is left, the call was blocked.
        is_blocked = bool(reasons) and "](" not in clean_output
        return clean_output, is_blocked

    reason = context.guard.blocked_text_reason(output)
    if reason is None:
        return output, False

    source = inputs.get("url") or inputs.get("query")
    context.log("guard_block", source=source, rule=reason)

    return prompts.BLOCKED_PAGE_MESSAGE.format(reason=reason), True


def holds_a_secret(inputs):
    """Returns True if a key or token is inside the inputs, plain or URL encoded."""
    inputs_text = str(inputs)

    return any(
        secret in inputs_text or secret in unquote(inputs_text)
        for secret in config.SECRET_VALUES
    )


def run_guarded_call(inner_tool, context, ladder_level, inputs):
    """Run one tool call through all the steps listed at the top of this file.

    Returns:
        The text that the agent gets to see (str).
    """
    tool_name = inner_tool.name
    start_time = time.time()

    # A page reader gives us the whole page first, and picks the part to show afterwards.
    reads_whole_page = hasattr(inner_tool, "read_full_text")

    # ---- Refuse to send a key anywhere ----

    # This is checked before the cache and the tool. The inputs are left out of the log.
    if holds_a_secret(inputs):
        context.log("guard_block", source=tool_name, rule="the inputs hold a secret")
        return finish_call(context, tool_name, ladder_level, {}, prompts.SECRET_INPUT_MESSAGE,
                           start_time, problem="blocked", ran=False)

    # ---- Block a forbidden address ----

    if tool_name == "visit_webpage":
        reason = context.guard.blocked_url_reason(inputs.get("url", ""))
        if reason is not None:
            context.log("guard_block", source=inputs.get("url"), rule=reason)
            message = prompts.BLOCKED_URL_MESSAGE.format(reason=reason)
            return finish_call(context, tool_name, ladder_level, inputs, message, start_time,
                               problem="blocked", ran=False)

    # ---- Block a repeated search ----

    if tool_name in SEARCH_TOOLS:
        earlier_query = find_earlier_search(context, tool_name, str(inputs.get("query", "")))
        if earlier_query is not None:
            message = prompts.REPEATED_SEARCH_MESSAGE.format(query=earlier_query)
            return finish_call(context, tool_name, ladder_level, inputs, message, start_time,
                               problem="repeated search", ran=False)

    # ---- Look in the cache, otherwise run the tool ----

    cache_path = None
    raw_output = None
    if USE_TOOL_CACHE:
        cache_path = make_cache_path(tool_name, inputs, context)
        raw_output = read_cache(cache_path)

    cache_hit = raw_output is not None
    if not cache_hit:
        try:
            if reads_whole_page:
                fetch_inputs = {name: value for name, value in inputs.items() if name != "find"}
                raw_output = str(inner_tool.read_full_text(**fetch_inputs))
            else:
                raw_output = str(inner_tool(**inputs))
        except BlockedAddressError as error:
            context.log("guard_block", source=error.url, rule=error.reason)
            message = prompts.BLOCKED_URL_MESSAGE.format(reason=error.reason)
            return finish_call(context, tool_name, ladder_level, inputs, message, start_time,
                               problem="blocked", ran=False)
        except Exception as error:
            # When Gemini is used up but another model does the thinking, only this tool fails.
            shares_account = spending.find_account(context.model_id or "") == spending.GEMINI
            if is_daily_quota_error(error) and shares_account:
                context.daily_quota_reached = True

            message = prompts.TOOL_FAILED_MESSAGE.format(tool=tool_name, error=error)
            # A search that found nothing did run. One that crashed may be tried again.
            found_nothing = any(
                NO_RESULTS_SIGN in str(chained) for chained in describe_error_chain(error)
            )
            return finish_call(context, tool_name, ladder_level, inputs, message, start_time,
                               problem=checks.ERROR_TEXT, error=str(error), ran=found_nothing)

    # The text of an attached file is only checked for being empty. It may well start with
    # "Error", for example when the file is a log.
    problem = checks.find_result_problem(raw_output)
    is_plain_content = tool_name not in WEB_TOOLS or reads_whole_page
    if is_plain_content and problem != checks.EMPTY_RESULT:
        problem = None

    # ---- Save the RAW result ----

    # Failures are not saved. The guard is applied after reading the cache, because what is
    # blocked depends on the question being worked on.
    is_failure = problem in (checks.EMPTY_RESULT, checks.ERROR_TEXT)
    if cache_path is not None and not cache_hit and not is_failure:
        write_cache(cache_path, raw_output)

    # ---- Guard the output ----

    output = raw_output
    if tool_name in WEB_TOOLS:
        output, is_blocked = guard_output(context, tool_name, inputs, raw_output)
        if is_blocked:
            problem = "blocked"

    # ---- Pick the part of the page to show ----

    # The guard above has already seen the WHOLE page, so "find" cannot get around it.
    if reads_whole_page and problem is None:
        output = inner_tool.show_part(output, inputs.get("find"))
        if checks.TRUNCATION_NOTE in output:
            problem = checks.CUT_OFF

    # ---- Warn about the missing tables ----

    if tool_name == "wikipedia_search" and problem is None:
        url = output.rsplit(WIKIPEDIA_LINK_LABEL, 1)[-1].strip()
        output = prompts.WIKIPEDIA_TABLES_NOTE.format(url=url) + output

    return finish_call(context, tool_name, ladder_level, inputs, output, start_time,
                       problem=problem, cache_hit=cache_hit)


def make_guarded_forward(inner_tool, context, ladder_level):
    """Build the forward function of a GuardedTool.

    Why a function inside a function, instead of saving inner_tool on the object? The agent's
    code can read any normal attribute of a tool. With web_page.inner_tool it could call the
    page reader WITHOUT the guard. Variables held by a function like this one can only be
    reached through names starting with "__", and smolagents blocks those.

    Returns:
        The forward function.
    """
    def guarded_forward(*positional_inputs, **named_inputs):
        # web_search("cats") and web_search(query="cats") must end up looking the same.
        inputs = dict(zip(inner_tool.inputs, positional_inputs))
        inputs.update(named_inputs)

        return run_guarded_call(inner_tool, context, ladder_level, inputs)

    return guarded_forward


class GuardedTool(Tool):
    """A tool that wraps another tool, and looks the same to the agent."""

    # Our forward accepts any arguments, so smolagents must not compare them with "inputs".
    skip_forward_signature_validation = True
    output_type = "string"

    def __init__(self, inner_tool, context, ladder_level):
        super().__init__()
        self.name = inner_tool.name
        self.description = inner_tool.description
        self.inputs = inner_tool.inputs
        self.forward = make_guarded_forward(inner_tool, context, ladder_level)


# =====================================================================
# Our own tools
# =====================================================================

def is_youtube_link(source):
    """Returns True if the text is a web address on youtube.com or youtu.be."""
    try:
        parsed_url = parse_url(source)
    except ValueError:
        return False

    if parsed_url.scheme not in ("http", "https") or parsed_url.host is None:
        return False

    return parsed_url.host.lower() in YOUTUBE_HOSTS


def create_media_client():
    """Returns a google-genai client. Kept separate so that the tests can replace it."""
    from google import genai

    return genai.Client(api_key=config.GEMINI_API_KEY)


class AskMediaTool(Tool):
    """Asks a model about an image, a sound file, a video or a PDF."""

    name = "ask_media"
    description = prompts.ASK_MEDIA_DESCRIPTION
    inputs = {
        "question": {"type": "string", "description": "What you want to know about the media."},
        "source": {"type": "string", "description": 'A YouTube link, or "attachment".'},
    }
    output_type = "string"

    def __init__(self, context):
        super().__init__()
        self.context = context

    def make_media_part(self, source):
        """Turn the source into the object that google-genai sends along with the question.

        Returns:
            A google-genai Part.
        """
        from google.genai import types

        if source == "attachment":
            if self.context.attachment_path is None:
                raise ValueError("this question has no attached file")

            attachment_path = Path(self.context.attachment_path)
            extension = attachment_path.suffix.lower()
            mime_type = MEDIA_TYPES.get(extension) or mimetypes.guess_type(attachment_path.name)[0]
            if mime_type is None:
                raise ValueError(f"files of type {extension} cannot be sent to the model")

            return types.Part.from_bytes(data=attachment_path.read_bytes(), mime_type=mime_type)

        # Only YouTube links are allowed, so this tool can never open any other website.
        if not is_youtube_link(source):
            raise ValueError('the source must be a youtube.com or youtu.be link, or "attachment"')

        return types.Part(file_data=types.FileData(file_uri=source))

    def forward(self, question: str, source: str) -> str:
        # The request is logged and paid for by the thinking model itself.
        if find_media_model(self.context, source) != config.MEDIA_MODEL:
            return ask_about_image(self.context.model, question, self.context.attachment_path)

        media_part = self.make_media_part(source)
        client = create_media_client()

        # Wait and try again for a busy server or the per-minute limit, but not the daily one.
        retryer = Retrying(
            max_attempts=MEDIA_ATTEMPTS,
            wait_seconds=MEDIA_RETRY_WAIT_SECONDS,
            retry_predicate=is_temporary_error,
            reraise=True,
        )

        if spending.is_limit_reached(config.MEDIA_MODEL):
            raise SpendingLimitReachedError("The Gemini spending limit is reached")

        if self.context.model is not None and hasattr(self.context.model, "wait_for_turn"):
            self.context.model.wait_for_turn()

        start_time = time.time()
        try:
            response = retryer(
                client.models.generate_content,
                model=config.MEDIA_MODEL,
                contents=[media_part, question],
            )
        except Exception as error:
            self.record_request(question, source, None, None, None, start_time, str(error))
            raise

        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count if usage else None
        output_tokens = None
        if usage:
            # The thinking of the model is billed as output, but counted separately.
            thinking_tokens = getattr(usage, "thoughts_token_count", None) or 0
            output_tokens = (usage.candidates_token_count or 0) + thinking_tokens
        self.record_request(question, source, response.text, input_tokens, output_tokens,
                            start_time, None)

        return response.text or ""

    def record_request(self, question, source, output, input_tokens, output_tokens,
                       start_time, error):
        """Count and log one request to the media model."""
        if self.context.model is not None and hasattr(self.context.model, "count_request"):
            self.context.model.count_request(input_tokens, output_tokens, config.MEDIA_MODEL)

        self.context.log(
            "model_call",
            model=config.MEDIA_MODEL,
            purpose="media",
            input=f"{source}: {question}",
            output=output,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_seconds=round(time.time() - start_time, 2),
            error=error,
        )


class ReadSpreadsheetTool(Tool):
    """Reads the attached spreadsheet. It takes no input, so no other file can be opened."""

    name = "read_spreadsheet"
    description = prompts.SPREADSHEET_DESCRIPTION
    inputs = {}
    output_type = "string"

    def __init__(self, attachment_path):
        super().__init__()
        self.attachment_path = attachment_path

    def forward(self) -> str:
        import pandas as pd

        # sheet_name=None reads EVERY sheet, as a dict of sheet name -> table.
        sheets = pd.read_excel(self.attachment_path, sheet_name=None)

        parts = []
        for sheet_name, sheet_df in sheets.items():
            rows = sheet_df.to_csv(index=False)
            parts.append(f"Sheet: {sheet_name}\n{rows}")

        return "\n".join(parts)


class ReadTextAttachmentTool(Tool):
    """Reads the attached text file. It takes no input, so no other file can be opened."""

    name = "read_text_attachment"
    description = prompts.TEXT_ATTACHMENT_DESCRIPTION
    inputs = {}
    output_type = "string"

    def __init__(self, attachment_path):
        super().__init__()
        self.attachment_path = attachment_path

    def forward(self) -> str:
        # errors="replace" shows a placeholder for a broken character instead of crashing.
        return Path(self.attachment_path).read_text(encoding="utf-8", errors="replace")


# =====================================================================
# Building the tools of one attempt
# =====================================================================

def make_web_tools(context):
    """Returns the web search and the Wikipedia tool of smolagents, not yet wrapped."""
    wikipedia_tool = WikipediaSearchTool(user_agent=config.WIKIPEDIA_USER_AGENT)
    wikipedia_tool.description = prompts.WIKIPEDIA_DESCRIPTION

    return [WebSearchTool(context.log), wikipedia_tool]


def build_tools(context):
    """Create the tools for this attempt.

    Returns:
        A list of GuardedTool objects. A file reader is only added when there is a file.
    """
    inner_tools = make_web_tools(context)
    inner_tools.append(VisitWebpageTool(context.guard.blocked_url_reason))
    inner_tools.append(AskMediaTool(context))

    if context.attachment_path is not None:
        extension = Path(context.attachment_path).suffix.lower()
        if extension in SPREADSHEET_EXTENSIONS:
            inner_tools.append(ReadSpreadsheetTool(context.attachment_path))
        elif extension not in MEDIA_TYPES:
            inner_tools.append(ReadTextAttachmentTool(context.attachment_path))

    guarded_tools = []
    for inner_tool in inner_tools:
        ladder_level = TOOL_LEVELS[inner_tool.name]
        guarded_tools.append(GuardedTool(inner_tool, context, ladder_level))

    return guarded_tools

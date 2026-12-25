"""
Simple checks that plain code can do, without asking a model.

There are four kinds of checks here:
    1. Is a tool result broken? (empty, an error, cut off or unreadable)
    2. What did the agent write in its thoughts? (its verdict on a result, and its checklist)
    3. Is the answer really an answer, and not a piece of code?
    4. Did the model carry on after its code, and invent the results?
"""

import ast
import re

from gaia_agent import config
from gaia_agent.guard import split_into_words


# =====================================================================
# Settings
# =====================================================================

# The names of the problems a tool result can have
EMPTY_RESULT = "empty"
ERROR_TEXT = "error text"
CUT_OFF = "cut off"
PDF_CONTENT = "PDF content"

# Some tools do not raise an error when they fail. They return a text that starts like this.
ERROR_STARTS = (
    "Error",
    "The request timed out",
    "An unexpected error",
    "No Wikipedia page found",
    "No results found",
)

TRUNCATION_NOTE = "This content has been truncated"  # written by VisitWebpageTool
PDF_MARKER = "%PDF-"  # the first characters of every PDF file
PDF_MARKER_SEARCH_LENGTH = 1000  # the marker is at the very start of the file


# =====================================================================
# Tool results
# =====================================================================

def find_result_problem(output):
    """Look for an obvious problem in what a tool returned.

    Returns:
        The name of the problem (str), or None when the result looks fine.
    """
    if output is None:
        return EMPTY_RESULT

    text = str(output).strip()
    if not text:
        return EMPTY_RESULT
    if text.startswith(ERROR_STARTS):
        return ERROR_TEXT
    if PDF_MARKER in text[:PDF_MARKER_SEARCH_LENGTH]:
        return PDF_CONTENT
    if TRUNCATION_NOTE in text:
        return CUT_OFF

    return None


def is_same_query(first, second):
    """Decide whether two search queries are (nearly) the same.

    We compare the DIFFERENT words of both queries: the words they share, divided by all the
    words they use together. So the order of the words does not matter.

    Returns:
        True if the overlap reaches SAME_QUERY_WORD_OVERLAP.
    """
    first_words = set(split_into_words(first))
    second_words = set(split_into_words(second))

    all_words = first_words | second_words
    if not all_words:
        return True  # both queries are empty

    shared_words = first_words & second_words

    return len(shared_words) / len(all_words) >= config.SAME_QUERY_WORD_OVERLAP


# =====================================================================
# The agent's thoughts
# =====================================================================

def read_usefulness(text):
    """Find the line "Last result useful: yes|partly|no" in the agent's thoughts.

    Returns:
        "yes", "partly" or "no", or None when there is no verdict.
    """
    # "(?!\s*\|)" skips the template itself, "yes|partly|no", in case the model copies it.
    pattern = r"last result useful\s*:[\s*`]*(yes|partly|no)\b(?!\s*\|)"
    verdicts = re.findall(pattern, text or "", flags=re.IGNORECASE)
    if not verdicts:
        return None

    return verdicts[-1].lower()


def read_checklist(text):
    """Find the checklist lines in the agent's thoughts.

    One line looks like this: - [proven] born in 1990 (wikipedia)

    Returns:
        A list of dicts with "condition", "status" (open, proven or disproven) and "source".
    """
    pattern = r"^\s*[-*]\s*\[(open|proven|disproven)\]\s*(.+?)\s*$"

    checklist = []
    for line in (text or "").split("\n"):
        match = re.match(pattern, line, flags=re.IGNORECASE)
        if match is None:
            continue

        status = match.group(1).lower()
        condition = match.group(2)

        # The source is the last (...) on the line. It is optional.
        source = ""
        source_match = re.match(r"^(.*\S)\s*\(([^()]*)\)$", condition)
        if source_match is not None:
            condition = source_match.group(1)
            source = source_match.group(2)

        checklist.append({"condition": condition, "status": status, "source": source})

    return checklist


# =====================================================================
# The answer
# =====================================================================

def looks_like_code(answer):
    """Decide whether the agent gave us code instead of an answer.

    This happens at the step limit: smolagents asks for a final answer, but the model simply
    carries on with its next code block.

    Returns:
        True if the text is code.
    """
    text = answer.strip()
    if re.search(r"```(python|py)\b|</?code>", text, flags=re.IGNORECASE):
        return True

    # A short answer such as "x = 5" or "3" is also valid Python, so one line is never code.
    if "\n" not in text:
        return False

    try:
        syntax_tree = ast.parse(text)
    except SyntaxError:
        return False

    # ast.Expr is a value on its own, ie a word or a number. Anything else is an instruction.
    return any(not isinstance(node, ast.Expr) for node in syntax_tree.body)


# =====================================================================
# Imagined text
# =====================================================================

def cut_imagined_text(reply):
    """Keep everything up to the end of the FIRST piece of code, and drop the rest.

    The model should stop after its code, so that we can run it. Sometimes it carries on and
    invents the result, the next steps and even the answer. None of that is real.

    Returns:
        The reply without the imagined part (str). Unchanged when there is nothing to cut.
    """
    # The code normally starts with <code>. Some models write ```python instead.
    code_start = re.search(r"<code>", reply)
    uses_code_tag = code_start is not None
    if not uses_code_tag:
        code_start = re.search(r"```(python|py)\b", reply)
    if code_start is None:
        return reply

    # Signs that the code is over. We only look at the START of a line, so that the same words
    # inside a line of code do no harm.
    end_signs = [r"</?code>", r"thought[ \t]*$", r"Thought:", r"Observation:"]
    if not uses_code_tag:
        end_signs.append("```")

    before_code = reply[:code_start.end()]
    after_code = reply[code_start.end():]
    code_end = re.search(r"^[ \t]*(" + "|".join(end_signs) + ")", after_code, flags=re.MULTILINE)
    if code_end is None:
        return reply

    # smolagents adds a missing </code> itself, but not the closing ``` of the other style.
    closing_mark = "" if uses_code_tag else "\n```"

    return before_code + after_code[:code_end.start()].rstrip() + closing_mark

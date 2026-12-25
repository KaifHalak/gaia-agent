"""
Simple checks that plain code can do, without asking a model.

There are three kinds of checks here:
    1. Is a tool result broken? (empty, an error, cut off or unreadable)
    2. Is the answer really an answer, and not code, a tool call or an explanation?
    3. Did the model carry on after its code, and invent the results?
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

# Signs that the model wrote a tool call as text instead of an answer
TOOL_CALL_SIGNS = ["<tool", "tool_call", "<function", "<invoke", "DSML", "final_answer("]

# Marks that can wrap a whole answer without being part of it
WRAPPING_MARKS = [("**", "**"), ('"', '"'), ("'", "'"), ("`", "`"), ("\u201c", "\u201d")]
FINAL_ANSWER_LABEL = r"^\**\s*final answer\s*\**\s*:\s*"

# A full stop is only removed from a few words, never from a whole sentence or an abbreviation.
MAX_WORDS_WITHOUT_FULL_STOP = 5
ABBREVIATIONS = ["co", "corp", "etc", "inc", "jr", "ltd", "sr", "st"]

# Ways in which a model starts to explain instead of answering
EXPLANATION_STARTS = (
    "I could not", "I cannot", "I can't", "I was unable", "I am unable", "I'm unable",
    "Unfortunately", "Based on ", "Thought:",
)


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


def is_not_an_answer(answer):
    """Decide whether the agent ended with something else than an answer.

    Returns:
        True for an empty text, code, a tool call written as text, or an explanation.
    """
    text = answer.strip()
    if not text:
        return True
    if looks_like_code(text):
        return True
    if any(sign in text for sign in TOOL_CALL_SIGNS):
        return True
    if text.startswith(EXPLANATION_STARTS):
        return True

    return len(text.split()) > config.MAX_ANSWER_WORDS


def remove_wrapping_marks(text):
    """Returns the text (str) without quotes or bold marks around the WHOLE of it."""
    for opening_mark, closing_mark in WRAPPING_MARKS:
        is_wrapped = (
            len(text) >= len(opening_mark) + len(closing_mark)
            and text.startswith(opening_mark)
            and text.endswith(closing_mark)
        )
        # '"Alpha" and "Beta"' starts and ends with a quote, but is not ONE quoted text.
        inner_text = text[len(opening_mark):-len(closing_mark)]
        if is_wrapped and opening_mark not in inner_text:
            return inner_text.strip()

    return text


def remove_full_stop(text):
    """Returns the text (str) without the full stop at the end of a short answer."""
    words = text.split()
    has_one_full_stop = text.endswith(".") and text.count(".") == 1
    if not has_one_full_stop or len(words) > MAX_WORDS_WITHOUT_FULL_STOP:
        return text
    if words[-1].rstrip(".").lower() in ABBREVIATIONS:
        return text

    return text[:-1].rstrip()


def clean_answer(answer):
    """Remove marks around an answer that are not part of it. Nothing is ever added.

    Returns:
        The cleaned answer (str).
    """
    text = remove_wrapping_marks(answer.strip())  # ie "**Final answer: 42**"
    text = re.sub(FINAL_ANSWER_LABEL, "", text, flags=re.IGNORECASE).strip()
    text = text.removeprefix("** ").strip()  # left over from "**Final answer:** 42"

    # The full stop can sit inside or outside the quotes, so the marks are removed before and after.
    text = remove_wrapping_marks(text)
    text = remove_full_stop(text)

    return remove_wrapping_marks(text)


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

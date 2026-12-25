"""
Turns a solved answer into the exact format that the question asks for.

The score is exact match, so "1,234 km" and "1234" count as different answers.
"""

import re

from gaia_agent import prompts
from gaia_agent.models import ask_model


QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("`", "`"), ("\u201c", "\u201d")]

CHESS_WORDS = ["chess", "algebraic notation"]
MOVE_NUMBER = r"^\d+\s*(?:\.{1,3}|\u2026)\s*"  # the "9..." of "9...Nf6"
MOVE_COMMENT = r"[!?]+$"  # the "!" of "Nf6!" is praise from a commentator, not part of the move

# A full stop is only removed from an answer of a few words, never from a whole sentence.
MAX_WORDS_WITHOUT_FULL_STOP = 5
LONGEST_ABBREVIATION = 3  # letters, ie "Inc." and "Jr." keep their full stop


def clean_answer(answer):
    """Remove "FINAL ANSWER" and quotation marks that wrap the whole answer.

    Returns:
        The cleaned answer (str).
    """
    text = answer.strip()
    text = re.sub(r"^\**\s*final answer\s*\**\s*:?\**", "", text, flags=re.IGNORECASE).strip()

    for opening_quote, closing_quote in QUOTE_PAIRS:
        is_wrapped = (
            len(text) >= 2
            and text.startswith(opening_quote)
            and text.endswith(closing_quote)
        )
        # '"Alpha" and "Beta"' starts and ends with a quote, but is not ONE quoted text.
        if is_wrapped and opening_quote not in text[1:-1]:
            text = text[1:-1].strip()

    return text


def tidy_answer(question_text, answer):
    """Remove small marks that are not part of the answer, but would break an exact match.

    Returns:
        The tidied answer (str).
    """
    text = answer.strip()

    # ---- Chess moves: "9...Nf6!" becomes "Nf6" ----

    lower_case_question = question_text.lower()
    is_chess_question = any(word in lower_case_question for word in CHESS_WORDS)
    move = re.sub(MOVE_NUMBER, "", text)
    if is_chess_question and len(move.split()) == 1:
        text = re.sub(MOVE_COMMENT, "", move)

    # ---- Short answers: "Certainly." becomes "Certainly" ----

    words = text.split()
    has_one_full_stop = text.endswith(".") and text.count(".") == 1
    if has_one_full_stop and len(words) <= MAX_WORDS_WITHOUT_FULL_STOP:
        last_word = words[-1].rstrip(".")
        if len(last_word) > LONGEST_ABBREVIATION:
            text = text.rstrip(".")

    return text or answer.strip()


def format_answer(question_text, raw_answer, model):
    """Ask the model to apply the question's format rules to the answer.

    Returns:
        The formatted answer (str). The raw answer (cleaned) when the model returns nothing.
    """
    cleaned_raw_answer = clean_answer(raw_answer)
    if not cleaned_raw_answer:
        return ""

    prompt = prompts.FORMAT_ANSWER.format(question=question_text, answer=cleaned_raw_answer)
    formatted_answer = clean_answer(ask_model(model, prompt, "format"))

    if not formatted_answer:
        return tidy_answer(question_text, cleaned_raw_answer)

    return tidy_answer(question_text, formatted_answer)

"""
GAIA's own way of comparing two answers.

It is more forgiving than the exact match of the course: capitals, spaces and punctuation are
ignored, numbers are compared as numbers, and lists are compared item by item.

These are pure functions. They never read any file, so the agent can use them to compare its
own answers without coming near the correct ones.
"""

import re
import string


# =====================================================================
# Settings
# =====================================================================

LIST_SEPARATORS = ",;"
NUMBER_WITH_THOUSANDS_COMMAS = r"-?\d{1,3}(,\d{3})+(\.\d+)?"  # ie 1,234,567.5


# =====================================================================
# Helpers
# =====================================================================

def read_number(text):
    """Read a number from an answer, ignoring $, % and commas.

    Returns:
        The number (float), or infinity when the text is not a number.
    """
    try:
        return float(re.sub(r"[$%,]", "", text))
    except ValueError:
        return float("inf")


def is_number(text):
    """Returns True if the text is a number as it stands."""
    try:
        float(text)
    except ValueError:
        return False

    return True


def simplify(text, remove_punctuation=True):
    """Returns the text (str) in lower case, without spaces and (normally) without punctuation."""
    text = re.sub(r"\s", "", text).lower()
    if remove_punctuation:
        text = text.translate(str.maketrans("", "", string.punctuation))

    return text


def read_single_number(text):
    """Read a text that is clearly ONE number, ie "$1,200" or "45%".

    A comma only counts as a thousands comma when groups of three digits follow it, so the
    list "1,2" is not read as the number 12.

    Returns:
        The number (float), or None.
    """
    bare_text = re.sub(r"[$%\s]", "", text)
    if re.fullmatch(NUMBER_WITH_THOUSANDS_COMMAS, bare_text):
        bare_text = bare_text.replace(",", "")
    if not is_number(bare_text):
        return None

    return float(bare_text)


# =====================================================================
# Comparing
# =====================================================================

def is_right_for_gaia(given, correct):
    """The same steps as the official scorer of GAIA. The correct answer decides how to compare.

    Returns:
        True if the given answer counts as right.
    """
    # ---- A number ----

    if is_number(correct):
        return read_number(given) == float(correct)

    # ---- A list, compared item by item ----

    if any(separator in correct for separator in LIST_SEPARATORS):
        given_items = re.split("[,;]", given)
        correct_items = re.split("[,;]", correct)
        if len(given_items) != len(correct_items):
            return False

        for given_item, correct_item in zip(given_items, correct_items):
            if is_number(correct_item):
                is_same_item = read_number(given_item) == float(correct_item)
            else:
                is_same_item = simplify(given_item, False) == simplify(correct_item, False)
            if not is_same_item:
                return False

        return True

    # ---- Text ----

    return simplify(given) == simplify(correct)


def is_same_answer(first, second):
    """Decide whether two of the agent's OWN answers say the same thing.

    Neither side is "the correct one", so both directions give the same result. Two single
    numbers are compared as numbers. Anything else must match in both directions, because
    calling two different answers the same would skip the tie-break.

    Returns:
        True if they are the same. An empty answer is the same as nothing.
    """
    first = first.strip()
    second = second.strip()
    if not first or not second:
        return False

    first_number = read_single_number(first)
    second_number = read_single_number(second)
    if first_number is not None and second_number is not None:
        return first_number == second_number

    return is_right_for_gaia(first, second) and is_right_for_gaia(second, first)

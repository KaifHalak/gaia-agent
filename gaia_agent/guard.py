"""
Keeps the published GAIA answers away from the agent.

The answers of this dataset are copied onto some websites. So every web address and every web
result goes through the LeakGuard first, and anything that looks like a copy of the dataset is
blocked. This is what keeps our score honest.
"""

import ipaddress
import re
import unicodedata
from urllib.parse import unquote

from urllib3.util import parse_url

from gaia_agent import config


# =====================================================================
# Settings
# =====================================================================

ALLOWED_SCHEMES = ["http", "https"]  # this rules out addresses such as file://
SEARCH_RESULTS_HEADER = "## Search Results"  # first line of every web search result

# Each search result starts with a line that looks like [title](https://...).
# We only split at such a line, so a blank line inside a snippet does not cut a result in two.
START_OF_NEXT_RESULT = r"\n\n(?=\[[^\n]*\]\(https?://)"

# A text that names GAIA (in capitals, as a whole word) together with one of these words is
# about the benchmark, and may print its answers. The Gaia space mission is not written so.
BENCHMARK_NAME = r"\bGAIA\b"
BENCHMARK_TALK = r"(?i:benchmark)|\bAI [Aa]gents?\b|\bLLMs?\b"

ALL_RESULTS_BLOCKED_MESSAGE = (
    "All search results were blocked, because they copy the question or are published answers. "
    "Search for the facts themselves in different words."
)


# =====================================================================
# Text helpers
# =====================================================================

def split_into_words(text):
    """Turn a text into plain words, so that two texts can be compared.

    Returns:
        A list of words in lower case, without punctuation. "It's HERE!" gives ["it", "s", "here"].
    """
    text_without_punctuation = re.sub(r"[^\w\s]|_", " ", text.lower())

    return text_without_punctuation.split()


def find_website(text, websites):
    """Look for one of these websites anywhere inside a web address.

    We search the WHOLE address and not only the host name, because proxy and archive sites
    carry the real address inside their own, ie https://web.archive.org/web/https://hf.co/...

    Returns:
        The website that was found (str), or None.
    """
    for website in websites:
        # The character before and after must not be a letter, digit or "-".
        # So "cdn.hf.co" (subdomain) is blocked, but "nothf.co" is not.
        pattern = r"(?<![a-z0-9-])" + re.escape(website) + r"(?![a-z0-9-])"
        if re.search(pattern, text):
            return website

    return None


def is_local_host(host):
    """Returns True if the host is this computer or a private network."""
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return True

    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        # Not a normal IP address. A real domain name ends in letters (".com"), so an ending
        # that is a number (127.1, 2130706433) is just another way of writing an IP address.
        last_part = host.split(".")[-1]
        return last_part.isdigit() or last_part.startswith("0x")

    return not address.is_global


# =====================================================================
# The guard
# =====================================================================

class LeakGuard:
    """Decides what the agent may see while it works on ONE question."""

    def __init__(self, question):
        """Remember the things that would give away a copy of this question."""
        self.task_id = str(question.get("task_id", "")).lower()
        self.question_words = split_into_words(question.get("question", ""))

        # A question about GAIA itself must be able to read about it.
        question_text = question.get("question", "")
        self.is_question_about_gaia = re.search(BENCHMARK_NAME, question_text, re.IGNORECASE)

    def blocked_url_reason(self, url):
        """Check a web address before we open it.

        Returns:
            Why the address is blocked (str), or None when it is allowed.
        """
        # Addresses can be disguised: "%66" is just "f", and some unusual characters look like
        # normal ones. We undo both before comparing.
        readable_url = unquote(unquote(str(url).strip()))
        readable_url = unicodedata.normalize("NFKC", readable_url).lower()

        try:
            # parse_url is what the requests library uses, so we read the address the same way.
            parsed_url = parse_url(str(url).strip())
        except ValueError:
            return "the web address could not be read"

        if parsed_url.scheme is None or parsed_url.scheme.lower() not in ALLOWED_SCHEMES:
            return "only http and https addresses can be opened"

        if not parsed_url.host:
            return "the web address has no host name"

        host = unicodedata.normalize("NFKC", unquote(parsed_url.host)).lower().rstrip(".")
        if is_local_host(host):
            return "local and private addresses cannot be opened"

        full_address = f"{host} {readable_url}"
        website = find_website(full_address, config.BLOCKED_WEBSITES)
        if website is not None:
            return f"blocked website {website}"

        # ---- Published runs of a benchmark ----

        if find_website(full_address, config.CODE_WEBSITES) is not None:
            for word in config.BENCHMARK_WORDS:
                if word in readable_url:
                    return f"published benchmark files ({word})"

        return None

    def blocked_text_reason(self, text):
        """Check a page or a search result for signs that it copies the dataset.

        Returns:
            Why the text is blocked (str), or None when it is allowed.
        """
        lower_case_text = text.lower()
        if "task_id" in lower_case_text:
            return "contains a task_id field"
        if self.task_id and self.task_id in lower_case_text:
            return "contains the id of this question"

        if not self.is_question_about_gaia:
            if re.search(BENCHMARK_NAME, text) and re.search(BENCHMARK_TALK, text):
                return "discusses the benchmark"

        # ---- Look for a long run of words copied from the question ----

        # Spaces are added at both ends, so that only WHOLE words can match.
        joined_text = " " + " ".join(split_into_words(text)) + " "

        # A window = 12 words in a row. We slide it over the question: words 1-12, 2-13, 3-14.
        # A question shorter than 12 words has no window, so it is never blocked this way.
        last_start = len(self.question_words) - config.LEAK_MATCH_WORDS
        for start in range(last_start + 1):
            window = self.question_words[start:start + config.LEAK_MATCH_WORDS]
            if " " + " ".join(window) + " " in joined_text:
                return f"repeats {config.LEAK_MATCH_WORDS} words of the question"

        return None

    def filter_search_results(self, text):
        """Remove the leaking results from a list of search results, and keep the others.

        Returns:
            clean_text: the results that are allowed (str)
            reasons: one line for every result that was removed (list of str)
        """
        header = ""
        body = text
        if text.startswith(SEARCH_RESULTS_HEADER):
            header = SEARCH_RESULTS_HEADER + "\n\n"
            body = text[len(SEARCH_RESULTS_HEADER):]

        kept_results = []
        reasons = []
        for search_result in re.split(START_OF_NEXT_RESULT, body.strip()):
            # The first line is [title](address), so the address sits between "](" and ")".
            first_line = search_result.split("\n")[0]
            url = None
            if "](" in first_line:
                url = first_line.rsplit("](", 1)[1].removesuffix(")")

            reason = None
            if url is not None:
                reason = self.blocked_url_reason(url)
            if reason is None:
                reason = self.blocked_text_reason(search_result)

            if reason is None:
                kept_results.append(search_result)
            else:
                reasons.append(f"{url or 'search result'}: {reason}")

        if not reasons:
            return text, reasons
        if not kept_results:
            return ALL_RESULTS_BLOCKED_MESSAGE, reasons

        return header + "\n\n".join(kept_results), reasons

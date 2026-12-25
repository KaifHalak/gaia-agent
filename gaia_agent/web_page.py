"""
Our own page reader, the visit_webpage tool.

The reader built into smolagents was not enough: Wikipedia refused it, PDFs came back as raw
data, and a long page was cut with no way to read the rest. This one:
    - names itself with our own user agent
    - turns web pages into markdown and PDFs into text with page numbers
    - can show only the parts of a page around a word or phrase (find)
    - checks every address it is redirected to
"""

import io
import re
from urllib.parse import urljoin

import requests
from markdownify import markdownify
from pypdf import PdfReader
from smolagents import Tool

from gaia_agent import config, prompts


# =====================================================================
# Settings
# =====================================================================

MAX_PAGE_CHARACTERS = 40_000  # the most text shown to the agent in one go
MAX_DOWNLOAD_BYTES = 30_000_000  # about 30 MB
DOWNLOAD_CHUNK_BYTES = 65_536  # we download in pieces, so that we can stop at the limit
MAX_REDIRECTS = 5
REDIRECT_STATUS_CODES = [301, 302, 303, 307, 308]
MATCH_CONTEXT_CHARACTERS = 500  # text shown before and after each match


class BlockedAddressError(Exception):
    """The page, or an address it redirects to, may not be opened."""

    def __init__(self, url, reason):
        super().__init__(f"{url}: {reason}")
        self.url = url
        self.reason = reason


# =====================================================================
# Downloading
# =====================================================================

def download(url, check_address):
    """Download one address, following redirects ourselves so that each one is checked.

    check_address is a function that returns why an address is blocked, or None.

    Returns:
        content: the downloaded bytes
        content_type: the Content-Type header (str), for example "text/html; charset=utf-8"
    """
    # One request for the address itself, plus one for each redirect.
    for _ in range(MAX_REDIRECTS + 1):
        reason = check_address(url)
        if reason is not None:
            raise BlockedAddressError(url, reason)

        response = requests.get(
            url,
            headers={"User-Agent": config.WIKIPEDIA_USER_AGENT},
            timeout=config.WEB_REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
            stream=True,  # do not download the body until we ask for it
        )
        with response:
            location = response.headers.get("Location")
            if response.status_code in REDIRECT_STATUS_CODES and location:
                url = urljoin(url, location)  # a redirect can be relative, ie "/wiki/Other"
                continue

            response.raise_for_status()

            content = bytearray()
            for chunk in response.iter_content(DOWNLOAD_CHUNK_BYTES):
                content.extend(chunk)
                if len(content) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"the page is larger than {MAX_DOWNLOAD_BYTES} bytes")

            return bytes(content), response.headers.get("Content-Type", "")

    raise ValueError(f"more than {MAX_REDIRECTS} redirects")


# =====================================================================
# Turning the download into text
# =====================================================================

def read_pdf(content):
    """Returns the text of a PDF (str), with "[Page N]" before each page."""
    reader = PdfReader(io.BytesIO(content))

    pages = []
    has_text = False
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        has_text = has_text or bool(page_text)
        pages.append(f"[Page {page_number}]\n{page_text}")

    # A scanned PDF only holds pictures. Page numbers alone would look like a result.
    if not has_text:
        return ""

    return "\n\n".join(pages)


def convert_to_text(content, content_type):
    """Turn downloaded bytes into readable text.

    Returns:
        Markdown for a web page, plain text for a PDF or a text file (str).
    """
    lower_case_type = content_type.lower()
    if "application/pdf" in lower_case_type or content.startswith(b"%PDF"):
        return read_pdf(content)

    charset_match = re.search(r"charset=[\"']?([\w-]+)", lower_case_type)
    charset = charset_match.group(1) if charset_match else "utf-8"
    try:
        text = content.decode(charset, errors="replace")
    except LookupError:
        text = content.decode("utf-8", errors="replace")  # the page named an unknown charset

    if "html" in lower_case_type or "<html" in text[:1000].lower():
        # Scripts and styles are program code, not page content.
        text = re.sub(r"(?is)<(script|style)\b.*?</\1\s*>", "", text)
        text = markdownify(text)

    # "\xa0" is a space that does not break a line. It would stop "find" from matching.
    text = text.replace("\xa0", " ")

    return re.sub(r"\n{3,}", "\n\n", text).strip()


# =====================================================================
# Showing part of a page
# =====================================================================

def find_table_header(text, position):
    """Find the header of the markdown table that the position is inside.

    A markdown table looks like:
        | Player | Runs |
        | ------ | ---- |
        | Smith  | 10   |

    Returns:
        The header rows (str). Empty when the position is not inside a table, or when it is
        already at the top of one.
    """
    lines = text.split("\n")
    line_number = text.count("\n", 0, position)
    if not lines[line_number].startswith("|"):
        return ""

    # Walk up until the first row of the table.
    first_row = line_number
    while first_row > 0 and lines[first_row - 1].startswith("|"):
        first_row -= 1

    # The separator row (| --- |) marks the end of the header.
    for row in range(first_row, line_number):
        if re.fullmatch(r"\|[\s:|-]*-[\s:|-]*", lines[row]):
            header_lines = lines[first_row:row + 1]

            # Some tables have an empty header, and the column names are in the next row.
            is_empty_header = not "".join(lines[first_row:row]).strip("| ")
            if is_empty_header and row + 1 < line_number:
                header_lines.append(lines[row + 1])

            return "\n".join(header_lines)

    return ""


def find_passages(text, phrase):
    """Find the parts of the text around every match, ignoring upper and lower case.

    Returns:
        match_count: how many matches there are
        passages: list of (start, end) positions. Parts that overlap are joined into one.
    """
    matches = list(re.finditer(re.escape(phrase), text, flags=re.IGNORECASE))

    passages = []
    for match in matches:
        start = max(0, match.start() - MATCH_CONTEXT_CHARACTERS)
        end = min(len(text), match.end() + MATCH_CONTEXT_CHARACTERS)

        # Widen to whole lines, so that no table row is cut in half.
        start = text.rfind("\n", 0, start) + 1
        next_line_break = text.find("\n", end)
        end = len(text) if next_line_break == -1 else next_line_break

        if passages and start <= passages[-1][1]:
            passages[-1] = (passages[-1][0], max(end, passages[-1][1]))
        else:
            passages.append((start, end))

    return len(matches), passages


def show_matches(text, phrase):
    """Returns the passages around the phrase (str), with how many matches there were."""
    match_count, passages = find_passages(text, phrase)
    if match_count == 0:
        return (
            f"No matches for {phrase!r} in this page ({len(text)} characters). "
            "Try a shorter or different word."
        )

    output = f"{match_count} matches for {phrase!r} in this page ({len(text)} characters)."
    for start, end in passages:
        passage = text[start:end]
        header = find_table_header(text, start)
        if header:
            passage = f"{header}\n...\n{passage}"

        output += f"\n\n--- at character {start} ---\n{passage}"

        if len(output) > MAX_PAGE_CHARACTERS:
            return (
                output[:MAX_PAGE_CHARACTERS]
                + "\n\nThis content has been truncated. Use a more specific find."
            )

    return output


def show_page(text, find=None):
    """Choose what the agent sees of a page.

    Returns:
        The passages around "find", or the start of the page without it (str).
    """
    if find and str(find).strip():
        return show_matches(text, str(find).strip())

    if len(text) <= MAX_PAGE_CHARACTERS:
        return text

    return (
        f"{text[:MAX_PAGE_CHARACTERS]}\n\n"
        f"This content has been truncated to {MAX_PAGE_CHARACTERS} of {len(text)} characters. "
        'Call visit_webpage again with find="a word or phrase" to read other parts.'
    )


# =====================================================================
# The tool
# =====================================================================

class VisitWebpageTool(Tool):
    """Reads a web page or PDF.

    Reading and showing are two separate steps, so that the guard can check the WHOLE page,
    and the cache can keep it, whatever part the agent asks to see.
    """

    name = "visit_webpage"
    description = prompts.VISIT_WEBPAGE_DESCRIPTION
    inputs = {
        "url": {"type": "string", "description": "The address of the page or PDF."},
        "find": {
            "type": "string",
            "description": "Optional word or phrase. Only the parts around it are returned.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, check_address):
        super().__init__()
        self.check_address = check_address

    def read_full_text(self, url):
        """Returns the whole page as text (str)."""
        content, content_type = download(url, self.check_address)

        return convert_to_text(content, content_type)

    def show_part(self, full_text, find=None):
        """Returns the part of the page that the agent asked for (str)."""
        return show_page(full_text, find)

    def forward(self, url: str, find: str | None = None) -> str:
        return self.show_part(self.read_full_text(url), find)

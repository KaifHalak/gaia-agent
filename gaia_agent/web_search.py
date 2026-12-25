"""
Our web search. It asks Tavily first, and DuckDuckGo when Tavily cannot help.

DuckDuckGo needs no key, but in our first runs it often found nothing. Tavily is more reliable
and has a free number of searches per month.
"""

import requests
from smolagents import DuckDuckGoSearchTool, Tool

from gaia_agent import config, prompts


# =====================================================================
# Settings
# =====================================================================

TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = 8
SEARCH_DEPTH = "basic"  # costs 1 credit per search, "advanced" costs 2


# =====================================================================
# Tavily
# =====================================================================

def put_on_one_line(text):
    """Returns the text (str) without line breaks or double spaces."""
    return " ".join(str(text or "").split())


def format_results(results):
    """Write the results in the same layout as the DuckDuckGo tool.

    The LeakGuard reads this layout to check every result separately, so it must stay the same.

    Returns:
        One text with a [title](address) line and a summary for every result (str).
    """
    blocks = []
    for result in results:
        title = put_on_one_line(result.get("title"))
        summary = put_on_one_line(result.get("content"))
        blocks.append(f"[{title}]({result['url']})\n{summary}")

    return "## Search Results\n\n" + "\n\n".join(blocks)


def search_tavily(query):
    """Send one search to Tavily.

    Returns:
        The results as text (str).
    """
    if not config.TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is missing from the .env file")

    response = requests.post(
        TAVILY_URL,
        headers={"Authorization": f"Bearer {config.TAVILY_API_KEY}"},
        json={
            "query": query,
            "max_results": MAX_RESULTS,
            "search_depth": SEARCH_DEPTH,
            # The guard would remove these anyway. This way we get useful results instead.
            "exclude_domains": list(config.BLOCKED_WEBSITES),
        },
        timeout=config.WEB_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()

    results = response.json().get("results") or []
    if not results:
        raise RuntimeError("Tavily found no results")

    return format_results(results)


# =====================================================================
# The tool
# =====================================================================

class WebSearchTool(Tool):
    """Searches the web with Tavily, or with DuckDuckGo when that fails."""

    name = "web_search"
    description = prompts.WEB_SEARCH_DESCRIPTION
    inputs = {"query": {"type": "string", "description": "What to search for."}}
    output_type = "string"

    def __init__(self, log_event=None):
        """log_event is a function that writes to the run log. The tests can leave it out."""
        super().__init__()
        self.log_event = log_event
        self.backup_tool = DuckDuckGoSearchTool()

    def forward(self, query: str) -> str:
        try:
            return search_tavily(query)
        except Exception as error:
            # Saved in the log, so that we notice when Tavily stops working.
            if self.log_event is not None:
                self.log_event("search_backup", query=query, reason=str(error))

        return self.backup_tool(query)

"""Tests for the page reader. requests.get is replaced by fakes, so nothing goes online."""

import pytest

from gaia_agent import config, tools, web_page
from gaia_agent.guard import LeakGuard


QUESTION = {
    "task_id": "abc-123",
    "question": "In what year did the imaginary town of Brookfield open its very first public "
                "library building to all residents?",
    "file_name": "",
}


class FakeResponse:
    def __init__(self, content=b"", content_type="text/html", status_code=200, location=None):
        self.content = content
        self.status_code = status_code
        self.headers = {"Content-Type": content_type}
        if location:
            self.headers["Location"] = location

    def __enter__(self):
        return self

    def __exit__(self, *error_details):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code}")

    def iter_content(self, chunk_size):
        yield self.content


class FakeRunLog:
    def __init__(self):
        self.events = []

    def write_event(self, event_type, **details):
        self.events.append({"event_type": event_type, **details})


@pytest.fixture(autouse=True)
def use_temporary_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOOL_CACHE_FOLDER", tmp_path / "cache")


def serve(monkeypatch, responses):
    """Make requests.get return the given responses in order. Returns the list of requests."""
    requests_made = []
    waiting_responses = list(responses)

    def fake_get(url, **settings):
        requests_made.append((url, settings))
        return waiting_responses.pop(0)

    monkeypatch.setattr(web_page.requests, "get", fake_get)

    return requests_made


def make_visit_tool():
    context = tools.AttemptContext(QUESTION, "first", FakeRunLog(), LeakGuard(QUESTION))
    inner_tool = web_page.VisitWebpageTool(context.guard.blocked_url_reason)

    return tools.GuardedTool(inner_tool, context, 2), context


def make_html(body):
    return f"<html><body>{body}</body></html>".encode("utf-8")


def make_pdf(text):
    """Build a tiny one page PDF by hand."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    # The table at the end of a PDF lists the byte position of every object.
    pdf = b"%PDF-1.4\n"
    positions = []
    for number, content in enumerate(objects, start=1):
        positions.append(len(pdf))
        pdf += b"%d 0 obj\n%s\nendobj\n" % (number, content)

    table_position = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n"
    for position in positions:
        pdf += b"%010d 00000 n \n" % position
    pdf += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % table_position

    return pdf


def test_sends_our_user_agent_and_does_not_follow_redirects_itself(monkeypatch):
    requests_made = serve(monkeypatch, [FakeResponse(make_html("<p>Hello</p>"))])
    visit, _ = make_visit_tool()

    output = visit("https://example.org/a")

    settings = requests_made[0][1]
    assert output == "Hello"
    assert settings["headers"]["User-Agent"] == "GaiaCourseAgent/1.0"
    assert settings["allow_redirects"] is False


def test_redirect_to_a_blocked_site_is_refused(monkeypatch):
    redirect = FakeResponse(status_code=302, location="https://huggingface.co/datasets/x")
    requests_made = serve(monkeypatch, [redirect])
    visit, context = make_visit_tool()

    output = visit("https://example.org/a")

    assert "blocked" in output
    assert len(requests_made) == 1
    assert context.run_log.events[0]["source"] == "https://huggingface.co/datasets/x"
    assert context.tool_calls[0]["succeeded"] is False


def test_follows_a_relative_redirect_and_stops_after_five(monkeypatch):
    redirect = FakeResponse(status_code=301, location="/next")
    requests_made = serve(monkeypatch, [redirect] * 6)
    visit, _ = make_visit_tool()

    output = visit("https://example.org/a")

    assert "redirects" in output
    assert len(requests_made) == 6
    assert requests_made[1][0] == "https://example.org/next"


def test_refuses_a_download_that_is_too_large(monkeypatch):
    monkeypatch.setattr(web_page, "MAX_DOWNLOAD_BYTES", 10)
    serve(monkeypatch, [FakeResponse(b"x" * 11, "text/plain")])
    visit, _ = make_visit_tool()

    assert "larger than" in visit("https://example.org/a")


def test_reads_a_pdf_with_page_numbers(monkeypatch):
    serve(monkeypatch, [FakeResponse(make_pdf("Green door"), "application/octet-stream")])
    visit, _ = make_visit_tool()

    output = visit("https://example.org/a.pdf")

    assert "[Page 1]" in output
    assert "Green door" in output


def test_match_inside_a_table_keeps_its_header(monkeypatch):
    rows = "".join(f"<tr><td>Player {number}</td><td>{number}</td></tr>" for number in range(200))
    table = f"<table><tr><th>Name</th><th>Home runs</th></tr>{rows}</table>"
    serve(monkeypatch, [FakeResponse(make_html(table))])
    visit, _ = make_visit_tool()

    output = visit("https://example.org/a", find="player 150")

    assert "1 matches" in output
    assert "| Name | Home runs |" in output
    assert "Player 150" in output
    assert "Player 20 " not in output


def test_says_when_there_is_no_match(monkeypatch):
    serve(monkeypatch, [FakeResponse(make_html("<p>Hello</p>"))])
    visit, _ = make_visit_tool()

    assert "No matches for 'zebra'" in visit("https://example.org/a", "zebra")


def test_long_page_is_cut_and_downloaded_only_once(monkeypatch):
    text = "a" * 50_000 + " needle"
    requests_made = serve(monkeypatch, [FakeResponse(text.encode("utf-8"), "text/plain")])
    visit, context = make_visit_tool()

    cut_output = visit("https://example.org/a")
    found_output = visit("https://example.org/a", find="needle")

    assert f"of {len(text)} characters" in cut_output
    assert 'find="' in cut_output
    assert context.tool_calls[0]["problem"] == "cut off"
    assert "1 matches" in found_output
    assert len(requests_made) == 1


def test_find_cannot_get_around_the_leak_check(monkeypatch):
    copied_question = "<p>" + QUESTION["question"] + "</p>"
    filler = "<p>filler</p>" * 300
    page = make_html(copied_question + filler + "<p>needle 1999</p>")
    serve(monkeypatch, [FakeResponse(page)])
    visit, context = make_visit_tool()

    output = visit("https://example.org/a", find="needle")

    assert "blocked" in output
    assert "1999" not in output
    assert context.tool_calls[0]["succeeded"] is False

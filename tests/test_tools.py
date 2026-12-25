"""Tests for the guarded tools. The wrapped tools are small fakes, so nothing goes online."""

import pytest
from smolagents import LocalPythonExecutor, Tool

from gaia_agent import config, tools
from gaia_agent.guard import LeakGuard


QUESTION = {"task_id": "abc-123", "question": "Which colour is the imaginary door?",
            "file_name": ""}


class FakeRunLog:
    def __init__(self):
        self.events = []

    def write_event(self, event_type, **details):
        self.events.append({"event_type": event_type, **details})


class FakePageTool(Tool):
    name = "visit_webpage"
    description = "Fake page reader."
    inputs = {"url": {"type": "string", "description": "address"}}
    output_type = "string"
    calls = 0
    page = "The door is green."

    def forward(self, url: str) -> str:
        self.calls += 1
        return self.page


class FakeSearchTool(Tool):
    name = "web_search"
    description = "Fake search."
    inputs = {"query": {"type": "string", "description": "query"}}
    output_type = "string"
    calls = 0

    def forward(self, query: str) -> str:
        self.calls += 1
        if "crash" in query:
            raise RuntimeError("search is down")
        return "## Search Results\n\n[Door](https://example.org/door)\nIt is green."


@pytest.fixture(autouse=True)
def use_temporary_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOOL_CACHE_FOLDER", tmp_path / "cache")


def make_context(attachment_path=None):
    return tools.AttemptContext(QUESTION, 1, FakeRunLog(), LeakGuard(QUESTION), attachment_path)


def wrap(inner_tool, context):
    return tools.GuardedTool(inner_tool, context, 1)


def test_blocked_url_never_reaches_the_tool():
    context = make_context()
    page_tool = FakePageTool()

    output = wrap(page_tool, context)("https://huggingface.co/x")

    assert "blocked" in output
    assert page_tool.calls == 0
    assert context.run_log.events[0]["event_type"] == "guard_block"


def test_repeated_search_is_not_run_again():
    context = make_context()
    search_tool = FakeSearchTool()
    search = wrap(search_tool, context)

    search(query="imaginary door colour")
    output = search("colour imaginary door")

    assert "already searched" in output
    assert search_tool.calls == 1


def test_same_successful_search_can_be_read_again_from_the_cache():
    context = make_context()
    search_tool = FakeSearchTool()
    search = wrap(search_tool, context)

    first_output = search(query="imaginary door colour")
    second_output = search(query="imaginary door colour")

    assert second_output == first_output
    assert search_tool.calls == 1


def test_failed_call_gives_a_message_and_may_be_tried_again():
    context = make_context()
    search_tool = FakeSearchTool()
    search = wrap(search_tool, context)

    output = search(query="crash please")
    search(query="crash please")

    assert "search is down" in output
    assert search_tool.calls == 2
    assert not list(config.TOOL_CACHE_FOLDER.glob("*.json"))


def test_cache_keeps_the_raw_output_and_guards_it_every_time():
    page_tool = FakePageTool()
    page_tool.page = "Leaked line: task_id abc"

    first_output = wrap(page_tool, make_context())("https://example.org/a")
    second_context = make_context()
    second_output = wrap(page_tool, second_context)("https://example.org/a")

    assert page_tool.calls == 1
    assert "blocked" in first_output and "blocked" in second_output
    cache_file = next(config.TOOL_CACHE_FOLDER.glob("*.json"))
    assert "Leaked line" in cache_file.read_text(encoding="utf-8")
    assert second_context.tool_calls[0]["succeeded"] is False


def test_media_tool_rejects_other_websites(monkeypatch):
    monkeypatch.setattr(tools, "create_media_client", lambda: None)
    context = make_context()
    ask_media = wrap(tools.AskMediaTool(context), context)

    output = ask_media(question="what?", source="https://youtube.com.evil.example/watch")

    assert "youtube.com or youtu.be" in output
    assert tools.is_youtube_link("https://youtu.be/abc")
    assert tools.is_youtube_link("https://www.youtube.com/watch?v=abc")


def test_daily_quota_inside_the_media_tool_is_remembered(monkeypatch):
    class QuotaModels:
        def generate_content(self, **request):
            raise RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProject quota")

    class QuotaClient:
        models = QuotaModels()

    monkeypatch.setattr(tools, "create_media_client", QuotaClient)
    context = make_context()

    wrap(tools.AskMediaTool(context), context)("what?", "https://youtu.be/abc")

    assert context.daily_quota_reached


def test_file_readers_are_only_added_for_an_attachment(tmp_path):
    attached_file = tmp_path / "abc-123.py"
    attached_file.write_text("print(1)", encoding="utf-8")

    names_without_file = [tool.name for tool in tools.build_tools(make_context())]
    tools_with_file = tools.build_tools(make_context(attached_file))

    assert "read_text_attachment" not in names_without_file
    assert tools_with_file[-1]() == "print(1)"


def make_executor(guarded_tools):
    executor = LocalPythonExecutor(list(config.EXTRA_ALLOWED_IMPORTS))
    executor.send_tools({tool.name: tool for tool in guarded_tools})
    return executor


@pytest.mark.parametrize("code", [
    "import requests",
    "import os",
    "import pandas",
    "import subprocess",
    "open('secret.txt')",
    # The wrapped tool and the context must not be reachable through the guarded tool.
    "visit_webpage.inner_tool",
    "visit_webpage.context",
    "visit_webpage.forward.__closure__",
])
def test_agent_code_cannot_reach_the_internet_or_files(code):
    context = make_context()
    executor = make_executor([wrap(FakePageTool(), context)])

    with pytest.raises(Exception):
        executor(code)


def test_guarded_tool_holds_no_reference_to_what_it_wraps():
    guarded_tool = wrap(FakePageTool(), make_context())

    for value in vars(guarded_tool).values():
        assert not isinstance(value, (Tool, tools.AttemptContext))


def test_wikipedia_result_starts_with_the_note_about_tables(monkeypatch):
    article = "An article.\n\n**Read more:** https://en.wikipedia.org/wiki/Door"
    monkeypatch.setattr(FakeSearchTool, "name", "wikipedia_search")
    monkeypatch.setattr(FakeSearchTool, "forward", lambda self, query: article)

    output = wrap(FakeSearchTool(), make_context())(query="Door")

    assert output.startswith("NOTE: tables are missing")
    assert 'visit_webpage("https://en.wikipedia.org/wiki/Door"' in output
    assert output.endswith(article)


@pytest.mark.parametrize("model_id, stops_the_run", [
    ("gemini-3.8-flash", True),
    ("deepseek/some-model", False),  # it has its own account, so it can carry on
])
def test_gemini_limit_only_stops_a_gemini_run(monkeypatch, model_id, stops_the_run):
    monkeypatch.setattr(config, "SPENDING_LIMIT_USD", 0)
    context = make_context()
    context.model_id = model_id
    ask_media = wrap(tools.AskMediaTool(context), context)
    monkeypatch.setattr(tools, "create_media_client", lambda: None)

    output = ask_media(question="what?", source="https://www.youtube.com/watch?v=x")

    assert "spending limit" in output
    assert context.daily_quota_reached == stops_the_run


@pytest.mark.parametrize("model_id, file_name, source, goes_to_gemini", [
    ("deepseek/some-model", "board.png", "attachment", False),
    ("deepseek/some-model", "memo.mp3", "attachment", True),
    ("deepseek/some-model", "board.png", "https://youtu.be/abc", True),
    ("gemini-3.8-flash", "board.png", "attachment", True),
])
def test_chooses_who_looks_at_the_media(tmp_path, model_id, file_name, source, goes_to_gemini):
    context = make_context(tmp_path / file_name)
    context.model_id = model_id

    chosen_model = tools.find_media_model(context, source)

    assert (chosen_model == config.MEDIA_MODEL) == goes_to_gemini


def test_an_image_is_sent_to_the_thinking_model(tmp_path):
    from PIL import Image
    from smolagents import ChatMessage, MessageRole

    class SeeingModel:
        purpose = "agent"

        def generate(self, messages):
            self.purpose_during_call = self.purpose
            self.content = messages[0].content
            return ChatMessage(role=MessageRole.ASSISTANT, content="a red square")

    image_path = tmp_path / "board.png"
    Image.new("RGB", (4, 4), "red").save(image_path)
    context = make_context(image_path)
    context.model_id = "deepseek/some-model"
    context.model = SeeingModel()

    output = wrap(tools.AskMediaTool(context), context)("what?", "attachment")

    assert "a red square" in output
    assert context.model.content[1]["image"].size == (4, 4)
    assert (context.model.purpose_during_call, context.model.purpose) == ("media", "agent")

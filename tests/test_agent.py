"""
Tests for the agent. A scripted fake model returns prepared code, and the real smolagents loop
runs it. The web tools are fakes, so nothing goes online.
"""

import pytest
from smolagents import ChatMessage, MessageRole, Model, Tool

from gaia_agent import agent as agent_module
from gaia_agent import config, tools
from gaia_agent.models import DailyQuotaReachedError


QUESTION = {"task_id": "abc-123", "question": "What is six times seven?", "Level": "1",
            "file_name": ""}


class FakeRunLog:
    def __init__(self):
        self.events = []

    def write_event(self, event_type, **details):
        self.events.append({"event_type": event_type, **details})

    def of_type(self, event_type):
        return [event for event in self.events if event["event_type"] == event_type]


class ScriptedModel(Model):
    """Returns the prepared replies in order. An exception in the list is raised."""

    def __init__(self, replies):
        super().__init__(model_id="scripted")
        self.replies = list(replies)
        self.inputs = []

    def generate(self, messages, **arguments):
        self.inputs.append(str([message.content for message in messages]))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        return ChatMessage(role=MessageRole.ASSISTANT, content=reply)


class FakeSearchTool(Tool):
    name = "web_search"
    description = "Fake search."
    inputs = {"query": {"type": "string", "description": "query"}}
    output_type = "string"

    def forward(self, query: str) -> str:
        return f"## Search Results\n\n[Page](https://example.org/a)\nSomething about {query}."


@pytest.fixture(autouse=True)
def stay_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOOL_CACHE_FOLDER", tmp_path / "cache")
    monkeypatch.setattr(tools, "make_web_tools", lambda context: [FakeSearchTool()])
    monkeypatch.setattr(agent_module, "fetch_attachment", lambda question: None)


def step(code, thought="Thinking."):
    return f"{thought}\n<code>\n{code}\n</code>"


def solve(replies, lessons="", pass_number=1):
    model = ScriptedModel(replies)
    run_log = FakeRunLog()
    result = agent_module.solve_attempt(
        QUESTION, pass_number, "scripted", lessons, run_log, model=model
    )

    return result, model, run_log


ANSWER_STEP = step('final_answer({"answer": "42", "sources": ["6 * 7"]})')


def test_normal_solved_question():
    result, _, run_log = solve([step("print(6 * 7)"), ANSWER_STEP, "42"])

    assert result["status"] == "answered"
    assert result["final_answer"] == "42"
    assert result["sources"] == ["6 * 7"]
    assert result["flags"] == []
    assert result["steps_used"] == 2
    assert len(run_log.of_type("agent_step")) == 2
    assert run_log.of_type("format")[0]["after"] == "42"


def test_blind_answer_is_rejected_then_accepted():
    blind_step = step('print(web_search("six times seven"))\nfinal_answer("41")')
    supported_reply = '{"supported": true, "reason": "ok"}'

    result, model, run_log = solve([blind_step, ANSWER_STEP, supported_reply, "42"])

    assert result["final_answer"] == "42"
    assert result["answer_before_check"] == "41"
    assert result["flags"] == []
    assert run_log.of_type("answer_check")[0]["method"] == "same_step"
    assert "have not read" in model.inputs[1]


def test_unsupported_twice_is_accepted_and_flagged():
    unsupported_reply = '{"supported": false, "reason": "no proof"}'
    replies = [
        step('print(web_search("six times seven"))'),
        ANSWER_STEP, unsupported_reply,
        ANSWER_STEP, unsupported_reply,
        "42",
    ]

    result, _, _ = solve(replies)

    assert result["final_answer"] == "42"
    assert result["flags"] == ["failed_answer_check"]


def test_answer_without_a_code_step_is_sent_back():
    result, model, _ = solve([ANSWER_STEP, step("print(6 * 7)"), ANSWER_STEP, "42"])

    assert "Confirm the answer with code" in model.inputs[1]
    assert result["flags"] == []


def test_two_unhelpful_results_add_the_change_direction_message():
    unhelpful = "I wanted the product.\nLast result useful: no\nTry again."
    replies = [
        step('print(web_search("first"))'),
        step('print(web_search("second"))', unhelpful),
        step('print(web_search("third"))', unhelpful),
        step("print(6 * 7)", "Last result useful: yes"),
        ANSWER_STEP,
        '{"supported": true, "reason": "ok"}',
        "42",
    ]

    result, model, run_log = solve(replies)

    assert "DIFFERENT direction" not in model.inputs[2]
    assert "DIFFERENT direction" in model.inputs[3]
    streaks = [event["unhelpful_in_a_row"] for event in run_log.of_type("result_check")]
    assert streaks == [1, 2, 0]
    assert result["status"] == "answered"


def test_step_limit_is_flagged(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS_PER_ATTEMPT", 2)
    replies = [step("print(1)"), step("print(2)"), "I think it is 42.", "42"]

    result, _, _ = solve(replies)

    assert result["flags"] == ["step_limit"]
    assert result["final_answer"] == "42"
    assert result["steps_used"] == 2


def test_daily_quota_gives_the_quota_status():
    result, _, _ = solve([DailyQuotaReachedError("429 PerDay quota")])

    assert result["status"] == "quota"
    assert result["final_answer"] == ""


def test_open_checklist_item_is_flagged():
    thought = "- [open] must be even (none)"

    result, _, run_log = solve([step("print(6 * 7)", thought), ANSWER_STEP, "42"])

    assert result["flags"] == ["open_checklist"]
    assert run_log.of_type("checklist")[0]["items"][0]["condition"] == "must be even"


def test_second_pass_gets_the_lessons_without_the_first_answer():
    unsupported_reply = '{"supported": false, "reason": "no proof"}'
    first_result, _, _ = solve([
        step('print(web_search("six times seven"))'),
        step('print(web_search("is it 42"))'),
        ANSWER_STEP, unsupported_reply,
        ANSWER_STEP, unsupported_reply,
        "42",
    ])

    lessons = first_result["lessons"]
    assert "six times seven" in lessons
    assert "42" not in lessons

    _, second_model, _ = solve([step("print(6 * 7)"), ANSWER_STEP, "42"], lessons, 2)

    assert "An earlier attempt" in second_model.inputs[0]
    assert "six times seven" in second_model.inputs[0]


def test_normalises_every_kind_of_output():
    assert agent_module.normalise_answer({"answer": 3, "sources": "a"}) == ("3", ["a"])
    assert agent_module.normalise_answer('{"answer": "x", "sources": []}') == ("x", [])
    assert agent_module.normalise_answer(["a", "b"]) == ("a, b", [])
    assert agent_module.normalise_answer(None) == ("", [])


def test_failed_searches_change_the_direction_without_a_verdict(monkeypatch):
    def search_nothing(self, query):
        raise RuntimeError("No results found.")

    monkeypatch.setattr(FakeSearchTool, "forward", search_nothing)
    replies = [
        step('print(web_search("red apples"))'),
        step('print(web_search("green pears"))'),
        step("print(6 * 7)"),
        ANSWER_STEP, '{"supported": true, "reason": "ok"}',
        "42",
    ]

    _, model, run_log = solve(replies)

    assert "unhelpful results in a row" not in model.inputs[1]
    assert "2 unhelpful results in a row" in model.inputs[2]
    assert [event["verdict"] for event in run_log.of_type("result_check")] == ["failed"] * 2


def test_failure_with_a_verdict_is_counted_once(monkeypatch):
    def search_nothing(self, query):
        raise RuntimeError("No results found.")

    monkeypatch.setattr(FakeSearchTool, "forward", search_nothing)
    replies = [
        step('print(web_search("red apples"))'),
        step("print(6 * 7)", "Last result useful: no"),
        ANSWER_STEP, '{"supported": true, "reason": "ok"}',
        "42",
    ]

    _, _, run_log = solve(replies)

    streaks = [event["unhelpful_in_a_row"] for event in run_log.of_type("result_check")]
    assert streaks == [1, 1]


def test_code_at_the_step_limit_is_not_an_answer(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS_PER_ATTEMPT", 1)

    result, _, _ = solve([step("print(6 * 7)"), "```python\nprint(6 * 7)\n```"])

    assert result["status"] == "error"
    assert result["final_answer"] == ""
    assert "no_answer" in result["flags"]


def test_code_given_as_the_answer_is_sent_back():
    code_answer = step('final_answer("import re\\nx = 6 * 7")')

    result, model, _ = solve([step("print(6 * 7)"), code_answer, ANSWER_STEP, "42"])

    assert "You gave code as the answer" in model.inputs[2]
    assert result["final_answer"] == "42"

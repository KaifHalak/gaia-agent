"""
Tests for the agent. A scripted fake model returns prepared code, and the real smolagents loop
runs it. The web tools are fakes, so nothing goes online.
"""

import openpyxl
import pytest
from smolagents import ChatMessage, MessageRole, Model, Tool

from gaia_agent import agent as agent_module
from gaia_agent import config, tools
from gaia_agent.models import CreditsUsedUpError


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


def solve(replies, attempt_name="first", earlier_answers=()):
    model = ScriptedModel(replies)
    run_log = FakeRunLog()
    result = agent_module.solve_attempt(
        QUESTION, attempt_name, "scripted", run_log, earlier_answers, model=model
    )

    return result, model, run_log


ANSWER_STEP = step('final_answer("42")')


def test_normal_solved_question_needs_no_extra_request():
    result, model, run_log = solve([step("print(6 * 7)"), ANSWER_STEP])

    assert (result["status"], result["final_answer"]) == ("answered", "42")
    assert result["steps_used"] == 2
    assert not result["needed_final_request"] and not result["hit_step_limit"]
    assert len(model.inputs) == 2
    assert len(run_log.of_type("agent_step")) == 2
    assert "tie_break" not in model.inputs[0]


def test_at_the_step_limit_one_plain_request_is_made(monkeypatch):
    monkeypatch.setattr(config, "MAX_STEPS_PER_ATTEMPT", 2)

    result, model, _ = solve([step("print(111)"), step("print(222)"), "**FINAL ANSWER:** 42."])

    assert result["final_answer"] == "42"
    assert result["needed_final_request"] and result["hit_step_limit"]
    assert result["steps_used"] == 2
    assert len(model.inputs) == 3  # the two steps and ONE request, none by smolagents
    final_prompt = model.inputs[2]
    assert "six times seven" in final_prompt and "Reply with the answer only" in final_prompt
    assert "222" in final_prompt and "Format of the answer" in final_prompt


@pytest.mark.parametrize("bad_answer", [
    "import re\\nx = 6 * 7",
    "<tool_call>search</tool_call>",
    "I was unable to find the number.",
])
def test_something_else_than_an_answer_is_asked_again(bad_answer):
    result, _, _ = solve([step(f'final_answer("{bad_answer}")'), "42"])

    assert result["needed_final_request"] and not result["hit_step_limit"]
    assert result["final_answer"] == "42"


def test_code_is_never_the_answer():
    code_reply = "```python\nprint(6 * 7)\n```"

    result, _, _ = solve([step('final_answer("```python\\nprint(1)\\n```")'), code_reply])

    assert (result["status"], result["final_answer"]) == ("error", "")


def test_the_answer_gets_no_unit_added():
    result, model, _ = solve([step('final_answer("1200")')])

    assert result["final_answer"] == result["raw_answer"] == "1200"
    assert len(model.inputs) == 1  # there is no formatter


def test_only_the_tie_break_hears_the_earlier_answers():
    _, tie_break_model, _ = solve([ANSWER_STEP], "tie_break", ["41", "43"])
    _, second_model, _ = solve([ANSWER_STEP], "second", ["41", "43"])

    assert "- 41\\n- 43" in tie_break_model.inputs[0]
    assert "All of them may be wrong" in tie_break_model.inputs[0]
    assert "All of them may be wrong" not in second_model.inputs[0]


def test_the_attached_file_is_in_the_task_and_in_python(tmp_path, monkeypatch):
    workbook = openpyxl.Workbook()
    workbook.active["A1"] = "hidden-word"
    workbook.save(tmp_path / "abc-123.xlsx")
    monkeypatch.setattr(agent_module, "fetch_attachment",
                        lambda question: tmp_path / "abc-123.xlsx")
    code = 'final_answer(sheets["Sheet"][0][0]["value"])'

    result, model, _ = solve([step(code)])

    assert "A1=" in model.inputs[0] and "hidden-word" in model.inputs[0]
    assert result["final_answer"] == "hidden-word"


def test_no_credits_give_the_quota_status():
    result, _, _ = solve([CreditsUsedUpError("402 payment required")])

    assert (result["status"], result["final_answer"]) == ("quota", "")


def test_normalises_every_kind_of_output():
    assert agent_module.normalise_answer({"answer": 3, "sources": "a"}) == "3"
    assert agent_module.normalise_answer(["a", "b"]) == "a, b"
    assert agent_module.normalise_answer(42.0) == "42"
    assert agent_module.normalise_answer(None) == ""

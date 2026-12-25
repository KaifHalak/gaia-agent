"""Tests for the formatter, using a fake model."""

import pytest
from smolagents import ChatMessage, MessageRole, Model

from gaia_agent.formatter import clean_answer, format_answer, tidy_answer


class FakeModel(Model):
    def __init__(self, reply):
        super().__init__(model_id="fake")
        self.reply = reply
        self.prompts = []

    def generate(self, messages, **arguments):
        self.prompts.append(messages[0].content[0]["text"])
        return ChatMessage(role=MessageRole.ASSISTANT, content=self.reply)


def test_removes_final_answer_and_wrapping_quotes():
    assert clean_answer('FINAL ANSWER: "Paris"') == "Paris"
    assert clean_answer('"Alpha" and "Beta"') == '"Alpha" and "Beta"'


def test_sends_question_and_answer_to_the_model():
    model = FakeModel("FINAL ANSWER: 1234")

    assert format_answer("How many km?", "1,234 km", model) == "1234"
    assert "How many km?" in model.prompts[0]
    assert "1,234 km" in model.prompts[0]


def test_keeps_the_raw_answer_when_the_model_returns_nothing():
    assert format_answer("q", "'42'", FakeModel("")) == "42"


@pytest.mark.parametrize("question, answer, expected", [
    ("Give the chess move.", "12...Nf6!?", "Nf6"),
    ("Give the move in algebraic notation.", "3. Qxe5+", "Qxe5+"),
    ("Give the chess move.", "O-O", "O-O"),
    ("Give the chess moves.", "1. e4 e5!", "1. e4 e5!"),  # a whole line of moves stays
    ("Which year?", "9...Nf6!", "9...Nf6!"),  # not a chess question
    ("What does she shout?", "Hello!", "Hello!"),
    ("What does he say?", "Certainly.", "Certainly"),
    ("Which company?", "Acme Inc.", "Acme Inc."),
    ("Which country?", "U.S.A.", "U.S.A."),
    ("How much?", "3.50", "3.50"),
    ("What is the full sentence?", "The cat sat on the old mat.", "The cat sat on the old mat."),
])
def test_tidies_small_marks(question, answer, expected):
    assert tidy_answer(question, answer) == expected

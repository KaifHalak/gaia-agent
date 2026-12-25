"""Tests that the prompt templates can be filled in."""

from gaia_agent import prompts


def test_templates_fill_in():
    answer_check = prompts.ANSWER_CHECK.format(
        question="q", answer="a", checklist="c", evidence="e"
    )

    assert '{"supported": true or false' in answer_check
    assert "q" in prompts.FORMAT_ANSWER.format(question="q", answer="a")
    assert 'final_answer({"answer": ..., "sources": [...]})' in prompts.WORKFLOW_INSTRUCTIONS

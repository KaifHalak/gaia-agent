"""Tests for the plain-code checks."""

from gaia_agent import checks


def test_finds_broken_results():
    assert checks.find_result_problem("   ") == checks.EMPTY_RESULT
    assert checks.find_result_problem(None) == checks.EMPTY_RESULT
    assert checks.find_result_problem("Error fetching the webpage: 404") == checks.ERROR_TEXT
    assert checks.find_result_problem("%PDF-1.7 binary") == checks.PDF_CONTENT
    cut_text = "text\n..._This content has been truncated to stay below 40000 characters_..."
    assert checks.find_result_problem(cut_text) == checks.CUT_OFF
    assert checks.find_result_problem("A normal page about errors.") is None


def test_recognises_repeated_queries():
    assert checks.is_same_query("Brookfield library opening year",
                                "opening year Brookfield LIBRARY?")
    assert not checks.is_same_query("Brookfield library", "Brookfield mayor")


def test_reads_the_usefulness_verdict():
    assert checks.read_usefulness("I wanted X.\nLast result useful: partly\nNext...") == "partly"
    assert checks.read_usefulness("**Last result useful:** No") == "no"
    assert checks.read_usefulness("Last result useful: yes|partly|no") is None
    assert checks.read_usefulness("nothing here") is None


def test_reads_the_checklist():
    thought = "- [open] born in 1990 (wikipedia)\n- [proven] only one (two) left\nother text"

    checklist = checks.read_checklist(thought)

    assert checklist[0] == {"condition": "born in 1990", "status": "open", "source": "wikipedia"}
    assert checklist[1]["status"] == "proven"
    assert len(checklist) == 2


def test_code_is_not_an_answer():
    assert checks.looks_like_code("```python\nprint(1)")
    assert checks.looks_like_code("<code>x</code>")
    assert checks.looks_like_code("import re\nx = re.findall('a', 'b')")


def test_normal_answers_are_not_code():
    for answer in ["3", "x = 5", "Paris, London", "a\nb", "apples, pears", "3.14", "Nf6",
                   "```\n3\n```", "import"]:
        assert not checks.looks_like_code(answer), answer


def test_imagined_text_after_the_code_is_cut():
    kept = "Thought: search first.\n<code>\nprint(web_search('a'))"

    for imagined in ["thought\nIt failed.", "Thought: next\n<code>\nx = 1", "Observation: 42",
                     "</code>\nThe result is 42.", "<code>\nfinal_answer(3)"]:
        assert checks.cut_imagined_text(f"{kept}\n{imagined}") == kept, imagined


def test_other_code_style_keeps_its_closing_mark():
    reply = "```python\nprint(1)\n```\nThe result is 1.\n```python\nprint(2)\n```"

    assert checks.cut_imagined_text(reply) == "```python\nprint(1)\n```"


def test_normal_replies_are_not_cut():
    for reply in ["Just text", "", "Thought: a\n<code>\nthought = 1\nprint('<code>', thought)",
                  "<code>\nprint('Thought: x')\nif a:\n    print(1)\n"]:
        assert checks.cut_imagined_text(reply) == reply

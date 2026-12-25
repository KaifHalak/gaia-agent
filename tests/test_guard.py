"""Tests for the leak guard. Everything here is made up, and runs offline."""

from gaia_agent.guard import LeakGuard


QUESTION = {
    "task_id": "abc-123",
    "question": "In what year did the imaginary town of Brookfield open its very first public "
                "library building to all residents?",
}


def test_blocks_leaking_websites_and_their_subdomains():
    guard = LeakGuard(QUESTION)

    for url in [
        "https://huggingface.co/datasets/x",
        "https://cdn.hf.co/file",
        "https://my-space.hf.space",
        "https://HuggingFace.co./datasets",
        "https://hugging%66ace.co/datasets",
        "https://user@hf-mirror.com/x",
        "https://web.archive.org/web/2024/https://huggingface.co/x",
    ]:
        assert guard.blocked_url_reason(url) is not None, url


def test_blocks_local_files_and_private_addresses():
    guard = LeakGuard(QUESTION)

    for url in [
        "file:///C:/secret.txt",
        "http://localhost:8000/x",
        "http://127.0.0.1/x",
        "http://127.1/x",
        "http://192.168.1.1/",
        "http://[::1]/",
        "example.com/without-scheme",
    ]:
        assert guard.blocked_url_reason(url) is not None, url


def test_allows_normal_addresses():
    guard = LeakGuard(QUESTION)

    assert guard.blocked_url_reason("https://nothf.co/page") is None
    assert guard.blocked_url_reason("https://en.wikipedia.org/wiki/Library") is None


def test_blocks_text_that_copies_the_question():
    guard = LeakGuard(QUESTION)
    copied_text = "Puzzle: in what year did the imaginary town of Brookfield OPEN its very first!"

    assert guard.blocked_text_reason(copied_text) is not None
    assert guard.blocked_text_reason('{"task_id": "zzz"}') is not None
    assert guard.blocked_text_reason("see abc-123 for details") is not None
    assert guard.blocked_text_reason("Brookfield opened its library in spring.") is None


def test_filters_only_the_leaking_search_results():
    guard = LeakGuard(QUESTION)
    results = (
        "## Search Results\n\n"
        "[Dataset](https://huggingface.co/datasets/x)\nanswers inside\n\n"
        "[Town history](https://example.org/brookfield)\nThe library opened in spring."
    )

    clean_text, reasons = guard.filter_search_results(results)

    assert "Town history" in clean_text
    assert "answers inside" not in clean_text
    assert len(reasons) == 1


def test_blocks_published_benchmark_runs():
    guard = LeakGuard(QUESTION)

    for url in [
        "https://raw.githubusercontent.com/someone/trail-benchmark/main/data/run.json",
        "https://deepwiki.com/someone/trail-benchmark/8.2-example",
        "https://github.com/someone/my-GAIA-agent",
        "https://web.archive.org/web/2025/https://github.com/someone/gaia-runs",
    ]:
        assert guard.blocked_url_reason(url) is not None, url


def test_allows_other_code_pages_and_the_gaia_space_mission():
    guard = LeakGuard(QUESTION)

    assert guard.blocked_url_reason("https://github.com/someone/chess/blob/main/a.epd") is None
    assert guard.blocked_url_reason("https://www.esa.int/Science_Exploration/Gaia") is None


def test_the_preview_of_a_published_run_is_removed():
    guard = LeakGuard(QUESTION)
    results = (
        "## Search Results\n\n"
        "[Run](https://raw.githubusercontent.com/x/trail-benchmark/main/a.json)\nthe secret\n\n"
        "[Town history](https://example.org/brookfield)\nThe library opened in spring."
    )

    clean_text, _ = guard.filter_search_results(results)

    assert "the secret" not in clean_text
    assert "Town history" in clean_text


def test_blocks_talk_about_the_benchmark():
    guard = LeakGuard(QUESTION)

    for text in [
        "We test on the GAIA benchmark.",
        "GAIA is hard for an AI agent.",
        "Which LLM tops GAIA?",
    ]:
        assert guard.blocked_text_reason(text) == "discusses the benchmark", text

    for text in [
        "The Gaia mission is a benchmark for star maps.",
        "GAIA measured a billion stars.",
        "GAIAX benchmark",
    ]:
        assert guard.blocked_text_reason(text) is None, text


def test_a_question_about_gaia_may_read_about_it():
    guard = LeakGuard({"task_id": "x", "question": "Who made the GAIA benchmark?"})

    assert guard.blocked_text_reason("The GAIA benchmark was made by a team.") is None

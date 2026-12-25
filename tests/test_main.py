"""Tests for the command line."""

import pytest

import main


def test_reads_the_options():
    arguments = main.build_parser().parse_args(["practice", "--limit", "2", "--task-id", "x"])

    assert (arguments.command, arguments.limit, arguments.task_id) == ("practice", 2, ["x"])


def test_selects_questions():
    questions = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]

    assert main.select_questions(questions, ["b"]) == [{"task_id": "b"}]
    assert main.select_questions(questions, limit=2) == questions[:2]


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as exit_information:
        main.build_parser().parse_args(["--help"])

    assert exit_information.value.code == 0


def test_reads_the_workers():
    parser = main.build_parser()

    assert parser.parse_args(["practice"]).workers == 12
    assert parser.parse_args(["resume", "x", "--workers", "3"]).workers == 3
    for bad_arguments in [["run", "--workers", "0"], ["run", "--models", "gemini"],
                          ["run", "--first-pass-only"]]:
        with pytest.raises(SystemExit):
            parser.parse_args(bad_arguments)


def test_the_start_of_an_id_is_enough():
    questions = [{"task_id": "abc-1"}, {"task_id": "abd-2"}]

    assert main.select_questions(questions, ["abc"]) == [{"task_id": "abc-1"}]

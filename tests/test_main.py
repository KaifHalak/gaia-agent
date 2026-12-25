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


def test_chooses_the_models(monkeypatch):
    monkeypatch.setattr(main.config, "FIRST_PASS_MODEL", "")
    monkeypatch.setattr(main.config, "SECOND_PASS_MODEL", "")

    main.use_model_set("deepseek")

    assert main.config.FIRST_PASS_MODEL.startswith("deepseek/")
    assert main.config.SECOND_PASS_MODEL.startswith("deepseek/")  # it retries its own questions


def test_the_start_of_an_id_is_enough():
    questions = [{"task_id": "abc-1"}, {"task_id": "abd-2"}]

    assert main.select_questions(questions, ["abc"]) == [{"task_id": "abc-1"}]

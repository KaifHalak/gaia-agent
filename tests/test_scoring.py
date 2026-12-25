"""Tests for GAIA's comparison of answers. All answers are made up."""

import pytest

from gaia_agent.scoring import is_right_for_gaia, is_same_answer


@pytest.mark.parametrize("given, correct", [
    ("$1,200", "1200"),
    ("50%", "50"),
    ("new york", "New York."),
    ("a; b", "A, B"),
])
def test_official_rules_accept(given, correct):
    assert is_right_for_gaia(given, correct)


@pytest.mark.parametrize("given, correct", [("12 km", "12"), ("a, b", "a, b, c"), ("b, a", "a, b")])
def test_official_rules_refuse(given, correct):
    assert not is_right_for_gaia(given, correct)


@pytest.mark.parametrize("first, second, expected", [
    ("1,000", "1000", True),
    ("$5", "5", True),
    ("3", "3.0", True),
    ("The Cat", "the cat.", True),
    ("a,b", "ab", False),  # the official rule accepts this in one direction only
    ("1,2", "12", False),
    ("-5", "5", False),
    ("", "", False),
    ("x", "", False),
])
def test_own_answers_are_compared_the_same_both_ways(first, second, expected):
    assert is_same_answer(first, second) == expected
    assert is_same_answer(second, first) == expected

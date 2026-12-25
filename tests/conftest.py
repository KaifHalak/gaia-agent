"""Shared set-up for all tests."""

import pytest

from gaia_agent import config


@pytest.fixture(autouse=True)
def use_a_temporary_spending_file(tmp_path, monkeypatch):
    """Keep the tests away from the real spending total."""
    monkeypatch.setattr(config, "SPENDING_FILE", tmp_path / "spending.json")

"""Shared set-up for all tests."""

import os
import socket

# Stops LiteLLM from downloading its price list when it is imported.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import pytest

from gaia_agent import config


LOCAL_HOSTS = ["127.0.0.1", "::1", "localhost"]
original_connect = socket.socket.connect


def connect_only_locally(connection, address):
    """Refuse every connection that leaves this computer, so that no test can cost money."""
    if isinstance(address, tuple) and address[0] not in LOCAL_HOSTS:
        raise RuntimeError(f"A test tried to reach {address[0]}")

    return original_connect(connection, address)


@pytest.fixture(autouse=True)
def stay_on_this_computer(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", connect_only_locally)


@pytest.fixture(autouse=True)
def use_a_temporary_spending_file(tmp_path, monkeypatch):
    """Keep the tests away from the real spending total."""
    monkeypatch.setattr(config, "SPENDING_FILE", tmp_path / "spending.json")

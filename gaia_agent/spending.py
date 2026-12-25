"""
Keeps the project inside its spending limit.

The credits are limited, so we add up the cost of every request, over ALL runs, and stop as soon
as a limit is reached. Gemini and OpenRouter are paid from different accounts, so each has its
own total and its own limit. The cost of every single run is added up as well.

OpenRouter tells us what it charged. Gemini does not, so its cost is estimated from the price list.
"""

import json
import os
import time

from gaia_agent import config, shared_lock


# =====================================================================
# Settings
# =====================================================================

TOKENS_PER_PRICE_UNIT = 1_000_000  # prices are given per 1 million tokens

GEMINI = "Gemini"
OPENROUTER = "OpenRouter"

# The names used in the spending file
RECORD_NAMES = {GEMINI: "gemini_usd", OPENROUTER: "openrouter_usd"}
RUNS_NAME = "runs"  # holds the cost of each run, by run id

# Windows refuses to replace a file while another program (ie a virus scanner) reads it.
REPLACE_ATTEMPTS = 5
REPLACE_WAIT_SECONDS = 0.1


class SpendingRecordError(RuntimeError):
    """The saved total cannot be read, so we do not know how much is left."""


# =====================================================================
# Prices
# =====================================================================

def find_account(model_id):
    """Returns which account pays for this model (str)."""
    model_name = model_id.removeprefix("gemini/")  # LiteLLM writes "gemini/gemini-3.8-flash"
    if "/" in model_name:
        return OPENROUTER

    return GEMINI


def find_price(model_id):
    """Returns the price of a model per 1 million tokens: (input, output)."""
    model_name = model_id.split("/")[-1]  # "gemini/gemini-3.8-flash" -> "gemini-3.8-flash"

    # A model that is not in our list gets the highest price, so that we never guess too low.
    highest_price = max(config.MODEL_PRICES_USD.values())

    return config.MODEL_PRICES_USD.get(model_name, highest_price)


def estimate_cost(model_id, input_tokens, output_tokens):
    """Work out what one request costs, in US dollars.

    Returns:
        The estimated cost (float).
    """
    input_price, output_price = find_price(model_id)
    total_price = input_tokens * input_price + output_tokens * output_price

    return total_price / TOKENS_PER_PRICE_UNIT


# =====================================================================
# The record
# =====================================================================

def read_record():
    """Read the spending file.

    Returns:
        A dict with one total in US dollars per name of RECORD_NAMES, and "runs",
        a dict of run id -> US dollars.
    """
    record = {name: 0.0 for name in RECORD_NAMES.values()}
    record[RUNS_NAME] = {}

    with shared_lock.hold():
        if not config.SPENDING_FILE.exists():
            return record

        # A damaged file must not count as "nothing spent", so we stop instead.
        try:
            saved_record = json.loads(config.SPENDING_FILE.read_text(encoding="utf-8"))
            for name in RECORD_NAMES.values():
                record[name] = float(saved_record[name])
            record[RUNS_NAME] = dict(saved_record[RUNS_NAME])
        except (ValueError, KeyError, TypeError) as error:
            raise SpendingRecordError(f"Cannot read {config.SPENDING_FILE}: {error}") from error

    return record


def write_record(record):
    """Save the record. The caller must hold the shared lock."""
    config.SPENDING_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Write to a second file first, so that a crash cannot leave a half written total.
    temporary_file = config.SPENDING_FILE.with_suffix(f".{os.getpid()}.tmp")
    temporary_file.write_text(json.dumps(record), encoding="utf-8")

    for attempt_number in range(1, REPLACE_ATTEMPTS + 1):
        try:
            temporary_file.replace(config.SPENDING_FILE)
            return
        except PermissionError:
            if attempt_number == REPLACE_ATTEMPTS:
                raise
            time.sleep(REPLACE_WAIT_SECONDS)


def add_spending(model_id, cost_usd, run_id=None):
    """Add the cost of one request to the total of its account, and to the total of its run."""
    # Reading and writing happen under one lock, so that no other process can slip in between.
    with shared_lock.hold():
        record = read_record()
        record[RECORD_NAMES[find_account(model_id)]] += cost_usd
        if run_id is not None:
            record[RUNS_NAME][run_id] = record[RUNS_NAME].get(run_id, 0.0) + cost_usd

        write_record(record)


def read_total_spent(account):
    """Returns the cost of all runs so far on one account, in US dollars (float)."""
    return read_record()[RECORD_NAMES[account]]


def read_run_cost(run_id):
    """Returns what one run has cost so far, in US dollars (float)."""
    return read_record()[RUNS_NAME].get(run_id, 0.0)


# =====================================================================
# Limits
# =====================================================================

def find_limit(account):
    """Returns the spending limit of an account, in US dollars (float)."""
    if account == OPENROUTER:
        return config.OPENROUTER_LIMIT_USD

    return config.GEMINI_LIMIT_USD


def is_limit_reached(model_id):
    """Returns True when no more requests may be sent to this model."""
    account = find_account(model_id)

    return read_total_spent(account) >= find_limit(account)


def is_run_limit_reached(run_id):
    """Returns True when this run may not start any new attempt."""
    return read_run_cost(run_id) >= config.MAX_RUN_COST_USD


def describe_spending():
    """Returns one line about what was spent so far, in ringgit (str)."""
    parts = []
    for account in RECORD_NAMES:
        spent_ringgit = read_total_spent(account) * config.RINGGIT_PER_USD
        limit_ringgit = find_limit(account) * config.RINGGIT_PER_USD
        parts.append(f"{account} RM{spent_ringgit:.2f} of RM{limit_ringgit:.2f}")

    return "Spending of all runs: " + ", ".join(parts)

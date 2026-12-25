"""
Keeps the project inside its spending limit.

The Gemini credits are shared with other projects. So we add up the estimated cost of every
request, over ALL runs, and stop as soon as the limit is reached. Gemini and OpenRouter are paid
from different accounts, so each has its own total and its own limit.
"""

import json

from gaia_agent import config


TOKENS_PER_PRICE_UNIT = 1_000_000  # prices are given per 1 million tokens

GEMINI = "Gemini"
OPENROUTER = "OpenRouter"

# The names used in the spending file. Gemini has the older name, from when it was the only one.
RECORD_NAMES = {GEMINI: "total_usd", OPENROUTER: "openrouter_usd"}


class SpendingRecordError(RuntimeError):
    """The saved total cannot be read, so we do not know how much is left."""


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


def read_record():
    """Returns the saved totals: a dict of account -> US dollars."""
    totals = {account: 0.0 for account in RECORD_NAMES}
    if not config.SPENDING_FILE.exists():
        return totals

    # A damaged file must not count as "nothing spent", so we stop instead.
    try:
        record = json.loads(config.SPENDING_FILE.read_text(encoding="utf-8"))
        totals[GEMINI] = float(record[RECORD_NAMES[GEMINI]])
        # An older file only knows Gemini.
        totals[OPENROUTER] = float(record.get(RECORD_NAMES[OPENROUTER], 0.0))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise SpendingRecordError(f"Cannot read {config.SPENDING_FILE}: {error}") from error

    return totals


def read_total_spent(account=GEMINI):
    """Returns the estimated cost of all runs so far on one account, in US dollars (float)."""
    return read_record()[account]


def add_spending(model_id, input_tokens, output_tokens):
    """Add the cost of one request to the saved total of its account."""
    totals = read_record()
    totals[find_account(model_id)] += estimate_cost(model_id, input_tokens, output_tokens)
    record = {RECORD_NAMES[account]: total for account, total in totals.items()}

    # Write to a second file first, so that a crash cannot leave a half written total.
    config.SPENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = config.SPENDING_FILE.with_suffix(".tmp")
    temporary_file.write_text(json.dumps(record), encoding="utf-8")
    temporary_file.replace(config.SPENDING_FILE)


def find_limit(account):
    """Returns the spending limit of an account, in US dollars (float)."""
    if account == OPENROUTER:
        return config.OPENROUTER_LIMIT_USD

    return config.SPENDING_LIMIT_USD


def is_limit_reached(model_id):
    """Returns True when no more requests may be sent to this model."""
    account = find_account(model_id)

    return read_total_spent(account) >= find_limit(account)


def describe_spending():
    """Returns one line about what was spent so far, in ringgit (str)."""
    parts = []
    for account, spent in read_record().items():
        spent_ringgit = spent * config.RINGGIT_PER_USD
        limit_ringgit = find_limit(account) * config.RINGGIT_PER_USD
        parts.append(f"{account} RM{spent_ringgit:.2f} of RM{limit_ringgit:.2f}")

    return "Estimated spending of all runs: " + ", ".join(parts)

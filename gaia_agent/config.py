"""
All the settings of the project live in this one file.

Every other module imports its numbers, names and folder paths from here. The purpose of
this is that we can change how the agent behaves without searching through the code.
"""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv


# =====================================================================
# Folders
# =====================================================================

# This file sits in <project>/gaia_agent/config.py, so the project folder is two levels up.
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

RUNS_FOLDER = PROJECT_FOLDER / "runs"  # one sub-folder per run, holds all the logs
DATA_FOLDER = PROJECT_FOLDER / "data"  # questions, attachments and practice questions
ATTACHMENTS_FOLDER = DATA_FOLDER / "attachments"
TOOL_CACHE_FOLDER = PROJECT_FOLDER / ".cache" / "tools"  # saved tool results, reused by later runs


# =====================================================================
# Keys (secrets)
# =====================================================================

# Read the .env file and copy its values into the environment variables.
# The .env file is ignored by git, so the keys never end up in the public code.
load_dotenv(PROJECT_FOLDER / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# The logger removes every one of these values before it writes anything to disk.
ALL_KEYS = [GEMINI_API_KEY, HF_TOKEN, TAVILY_API_KEY, OPENROUTER_API_KEY]
SECRET_VALUES = [secret for secret in ALL_KEYS if secret]


# =====================================================================
# Course API and GAIA dataset
# =====================================================================

COURSE_API_URL = "https://agents-course-unit4-scoring.hf.space"
GAIA_DATASET_NAME = "gaia-benchmark/GAIA"
GAIA_VALIDATION_FOLDER = "2023/validation"  # folder inside the dataset that holds the attachments
WEB_REQUEST_TIMEOUT_SECONDS = 60

# Websites such as Wikipedia ask every program to name itself. No personal details are sent.
WIKIPEDIA_USER_AGENT = "GaiaCourseAgent/1.0"


# =====================================================================
# Models
# =====================================================================

# Every question is tried by two cheap models at once. When their answers differ, a stronger
# model makes a third attempt. A name with a "/" goes through OpenRouter.
FIRST_MODEL = "deepseek/deepseek-v4.1-flash-1214"
SECOND_MODEL = "anthropic/claude-haiku-5.5"
TIE_BREAK_MODEL = "anthropic/claude-sonnet-5.6"

# Audio, video and PDF files always go to Gemini, whichever model does the thinking.
# Images go to the thinking model itself.
MEDIA_MODEL = "gemini-3.8-flash"

# Many companies host the same model on OpenRouter. We refuse every host that asks more than
# this, in US dollars per 1 million tokens: (input, output).
MODEL_MAX_PRICES_USD = {
    FIRST_MODEL: (0.15, 0.60),
    SECOND_MODEL: (0.13, 0.65),
    TIE_BREAK_MODEL: (2.60, 13.00),
}

# How hard a model thinks before it answers. A model that is not listed keeps its own setting.
REASONING_EFFORT = {
    SECOND_MODEL: "medium",
    TIE_BREAK_MODEL: "medium",
}

# Each process waits between its requests so that it stays under this number.
OPENROUTER_REQUESTS_PER_MINUTE = 120
REQUEST_TIMEOUT_SECONDS = 300  # a model request that takes longer than this is given up


# =====================================================================
# Running
# =====================================================================

# How many attempts run at the same time, each one in its own process. Threads would not help,
# because smolagents runs the agent's code in pure Python, which keeps one processor busy.
WORKERS = 12

# A process that dies (ie out of memory) is replaced, and its attempt is run once more.
CRASH_RETRIES = 1

# How long a process waits for the shared lock. It is only ever held for a few milliseconds, so
# waiting this long means that its holder died.
LOCK_WAIT_SECONDS = 30


# =====================================================================
# Spending
# =====================================================================

# Google sells Flash at half price up to and including this day.
FLASH_DISCOUNT_END = date(2026, 12, 31)
FLASH_PRICE = (0.75, 3.75) if date.today() <= FLASH_DISCOUNT_END else (1.50, 7.50)

# Prices in US dollars per 1 million tokens: (input, output). Only used to ESTIMATE a cost,
# when the service does not tell us what it charged.
MODEL_PRICES_USD = {
    "gemini-3.8-flash": FLASH_PRICE,
    "deepseek-v4.1-flash-1214": (0.15, 0.60),
    "claude-haiku-5.5": (0.10, 0.50),
    "claude-sonnet-5.6": (2.00, 10.00),
}

RINGGIT_PER_USD = 4.16  # exchange rate on 2026-12-25
GEMINI_LIMIT_USD = 3 / RINGGIT_PER_USD  # RM3 of Gemini for the whole rebuild, over all runs
OPENROUTER_LIMIT_USD = 15 / RINGGIT_PER_USD  # RM15 of OpenRouter, counted separately
MAX_RUN_COST_USD = 6 / RINGGIT_PER_USD  # after RM6 one run starts no new attempts
SPENDING_FILE = DATA_FOLDER / "spending_rebuild.json"


# =====================================================================
# Agent limits
# =====================================================================

# One step = the agent writes code, the code runs, the agent sees the result.
# This is the limit for one attempt at ONE question, not for the whole run.
MAX_STEPS_PER_ATTEMPT = 20

# The longest reply a model may write in one request, in tokens. The hidden thinking of the model
# counts as well, so a much lower number could cut off a good reply.
MAX_REPLY_TOKENS = 16_000

# smolagents stops a code snippet after 30 seconds by default, and that includes the tools
# it calls. Watching a video or listening to audio can take longer, so we raise it.
CODE_TIMEOUT_SECONDS = 300

# Extra modules the agent's own code may import. None of these can reach the internet.
# pandas is left out on purpose, because pandas can open web addresses.
# string is left out too, because string.Formatter can read hidden attributes (ie our keys).
EXTRA_ALLOWED_IMPORTS = ["json", "decimal", "fractions"]

# The most text of an attached file that is put into the task, in characters.
MAX_ATTACHMENT_CHARACTERS = 100_000

# What the model is reminded of when we ask it once more for the answer only.
MAX_NOTE_CHARACTERS_PER_STEP = 6_000
MAX_NOTE_CHARACTERS = 60_000

# An "answer" with more words than this is an explanation, not an answer.
MAX_ANSWER_WORDS = 50


# =====================================================================
# Checking tool results
# =====================================================================

# Two search queries count as "the same" when this share of their words overlaps.
# For example, 0.9 means 9 out of 10 different words appear in both queries.
SAME_QUERY_WORD_OVERLAP = 0.9


# =====================================================================
# Answer protection
# =====================================================================

# The GAIA answers are published on these websites, so the agent may not open them.
BLOCKED_WEBSITES = ["huggingface.co", "hf.co", "hf.space", "hf-mirror.com"]

# Many projects publish their solved GAIA runs on these websites. Their pages often do not copy the
# question word for word, so we block every address there that names a benchmark.
CODE_WEBSITES = ["github.com", "githubusercontent.com", "github.io", "gitlab.com", "deepwiki.com"]
BENCHMARK_WORDS = ["gaia", "benchmark", "agenthallu", "agentrx"]

# A page that repeats this many words of the question in a row is probably a copy of the
# question, and the answer may be printed right next to it.
LEAK_MATCH_WORDS = 12


# =====================================================================
# Logging and practice
# =====================================================================

MAX_LOGGED_CHARACTERS = 50_000  # longer texts are cut in the log
NUMBER_OF_PRACTICE_QUESTIONS = 33  # every Level 1 question with a known answer, minus the 20 of the course
PROMPT_VERSION = "5"  # raise this whenever a prompt changes, so runs can be compared

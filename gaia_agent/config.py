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

# The models of a run, chosen with "main.py run --models <name>": (first pass, second pass).
# A name with a "/" goes through OpenRouter, the others go straight to Gemini.
MODEL_SETS = {
    "gemini": ("gemini-3.8-flash", "gemini-helium"),
    "deepseek": ("deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-1214"),
}
DEFAULT_MODEL_SET = "gemini"

# First pass: the base model answers every question. Flash-Lite was cheaper, but in our first
# run it used up all its steps, so its failed attempts cost money for nothing.
# Second pass: the stronger model retries ONLY the questions we are not sure about.
FIRST_PASS_MODEL = os.getenv("FIRST_PASS_MODEL", MODEL_SETS[DEFAULT_MODEL_SET][0])
SECOND_PASS_MODEL = os.getenv("SECOND_PASS_MODEL", MODEL_SETS[DEFAULT_MODEL_SET][1])

# Audio and videos always go to Gemini, whichever model does the thinking. Images go to the
# thinking model itself when it runs on OpenRouter.
MEDIA_MODEL = "gemini-3.8-flash"

# The free tier also limits how many requests we can send per minute.
# smolagents waits between requests so that we stay under this number.
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "5"))
OPENROUTER_REQUESTS_PER_MINUTE = 20


# =====================================================================
# Spending
# =====================================================================

# Google sells Flash at half price up to and including this day.
FLASH_DISCOUNT_END = date(2026, 12, 31)
FLASH_PRICE = (0.75, 3.75) if date.today() <= FLASH_DISCOUNT_END else (1.50, 7.50)

# Prices in US dollars per 1 million tokens: (input, output).
MODEL_PRICES_USD = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": FLASH_PRICE,
    "gemini-helium": (1.50, 7.50),
    "gemini-4-carbon": (4.00, 20.00),
    "deepseek-v4.1-flash-1214": (0.15, 0.60),
}

RINGGIT_PER_USD = 4.16  # exchange rate on 2026-12-25
SPENDING_LIMIT_USD = 10 / RINGGIT_PER_USD  # RM10 of Gemini for the whole project, over all runs
OPENROUTER_LIMIT_USD = 5 / RINGGIT_PER_USD  # RM5 of OpenRouter, counted separately
SPENDING_FILE = DATA_FOLDER / "spending.json"


# =====================================================================
# Agent limits
# =====================================================================

# One step = the agent writes code, the code runs, the agent sees the result.
# This is the limit for one attempt at ONE question, not for the whole run.
MAX_STEPS_PER_ATTEMPT = 12

# The longest reply the agent may write in one step, in tokens. The hidden thinking of the model
# counts as well, so a much lower number could cut off a good reply. A normal step needs 150-400.
MAX_REPLY_TOKENS = 4096
OPENROUTER_MAX_REPLY_TOKENS = 12_000  # these models think longer, and cost much less

# smolagents stops a code snippet after 30 seconds by default, and that includes the tools
# it calls. Watching a video or listening to audio can take longer, so we raise it.
CODE_TIMEOUT_SECONDS = 300

# Extra modules the agent's own code may import. None of these can reach the internet.
# pandas is left out on purpose, because pandas can open web addresses.
# string is left out too, because string.Formatter can read hidden attributes (ie our keys).
EXTRA_ALLOWED_IMPORTS = ["json", "decimal", "fractions"]


# =====================================================================
# Checking tool results
# =====================================================================

# Two search queries count as "the same" when this share of their words overlaps.
# For example, 0.9 means 9 out of 10 different words appear in both queries.
SAME_QUERY_WORD_OVERLAP = 0.9

# After this many unhelpful results in a row, we tell the agent to change direction.
MAX_UNHELPFUL_RESULTS_IN_A_ROW = 2

# How much of the agent's collected evidence we show to the model that checks the answer.
MAX_EVIDENCE_CHARACTERS = 40_000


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
PROMPT_VERSION = "4"  # raise this whenever a prompt changes, so runs can be compared

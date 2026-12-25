# GAIA agent

An AI agent that answers questions from the [GAIA benchmark](https://huggingface.co/datasets/gaia-benchmark/GAIA). It searches the web, reads files, looks at images, listens to audio, watches videos and writes its own Python code.

I built it as the final project of the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) (Unit 4). The first version scored **90% (18 of 20)** on the course questions, where 30% is enough to pass. This is the second version, rebuilt to be faster and more accurate.

## How it works

![The path of a question, from reading the file through two separate attempts to the final answer](docs/images/project-flow.svg)

1. Plain code reads the attached file, if there is one.
2. DeepSeek and Claude Haiku answer the question separately.
3. If they agree, that's the answer. If they don't, Claude Sonnet makes a third attempt.

Each attempt is a [smolagents](https://github.com/huggingface/smolagents) `CodeAgent`: the model writes Python, the code runs, the model reads the result, and it repeats for up to 20 steps. More detail is in [docs/how-it-works.md](docs/how-it-works.md).

## Results

Both versions answered the same 33 easy (Level 1) GAIA questions. None of them are course questions.

| | Version 1 | Version 2 |
|---|---|---|
| GAIA's own scoring | 22 of 33 (67%) | **29 of 33 (88%)** |
| Exact match, like the course | 19 of 33 (58%) | **26 of 33 (79%)** |
| Time | About an hour | **11.5 minutes** |

What to keep in mind:

- This is one run, so a few answers could change by chance.
- Eight of the 33 questions were also used while designing version 2, so its score may be slightly flattering.
- DeepSeek alone also got 29 of 33 in that run. Haiku and Sonnet haven't yet proved that they are worth their cost.
- Version 2 hasn't been submitted to the course. The 90% belongs to version 1.

## Keeping the score honest

GAIA answers have been copied onto many websites, so an agent can find them by accident. This project tries to prevent that:

- Known answer sites, and pages that copy the question or discuss the benchmark, are blocked.
- The agent's code can't open files or reach the internet, except through the checked tools.
- The practice answers are kept in a separate file that is only used for scoring.

No filter catches everything, so every search and page is also logged.

## Setup

You need Python 3.12 and keys for these services:

| Key | Used for |
|---|---|
| `OPENROUTER_API_KEY` | DeepSeek, Haiku and Sonnet (paid) |
| `GEMINI_API_KEY` | Audio, video and attached PDF files |
| `TAVILY_API_KEY` | Web search |
| `HF_TOKEN` | The GAIA dataset. Accept its terms on Hugging Face first |

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Then put your keys in `.env`. Git ignores that file, so it's never uploaded.

## Usage

```powershell
python main.py practice --limit 3      # try 3 practice questions
python main.py practice                # all practice questions, with a score
python main.py run                     # the 20 course questions
python main.py resume <run folder>     # continue a run that stopped
python main.py report <run folder>     # summary of a run
python main.py compare <first> <second>
python main.py submit <run folder>     # shows the answers, sends them after you type yes
```

**Runs cost money.** The full practice run cost about US$1.15. One run stops starting new attempts after about US$1.45, and there are limits over all runs too. You can change them in [config.py](gaia_agent/config.py).

To run the tests, which use no paid services:

```powershell
python -m pytest
```

## Project layout

| Path | What it holds |
|---|---|
| `main.py` | The commands |
| `gaia_agent/` | The agent, its tools, the answer guard, scoring and logs |
| `tests/` | The tests |
| `docs/` | How both versions work, and the design notes |

## Versions

- `main`: version 2, the current one
- `version-1`: the first version, which made the 90% course submission. See [how it worked](docs/how-it-works-version-1.md)

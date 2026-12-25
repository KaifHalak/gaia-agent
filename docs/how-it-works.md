# How the project works

Two AI models answer each question separately. If they agree, that's the answer. If they don't, a stronger model decides. Ordinary code around them reads the files, controls what they can see and limits the spending.

This describes the current version, on the `main` branch. The first version is described in [how-it-works-version-1.md](how-it-works-version-1.md), and [the last section](#what-changed-since-version-1) lists the differences.

## The whole project

![The path of a question, from reading the file through two separate attempts to the final answer](images/project-flow.svg)

- **Attempts run side by side.** Each one has its own process, 12 at a time unless you choose another number with `--workers`.
- **The file is read before the agent starts.** Text goes straight into the question, and images go straight to the model. Sound, video and PDF files stay behind a tool that asks Gemini.
- **The first two attempts don't know about each other.** This makes it more meaningful when they agree.
- **The tie-break is told both answers, and that both may be wrong.** If it fails, DeepSeek's answer is used, then Haiku's.
- **Every attempt is pushed to answer.** If the steps run out, the model gets one last request for the answer only.

## Inside one attempt

Each attempt is a smolagents `CodeAgent`. The model writes a piece of Python, the code runs, the model reads the result, and this repeats for up to 20 steps. The code can use the tools below, but it can't open files or reach the internet by itself.

![One tool call, from the checks before it to the result the agent reads](images/tool-call.svg)

- **The answer guard works on both sides.** It blocks forbidden addresses before a call, and hides pages that copy the question or discuss the benchmark after it.
- **Saved copies are only for tool results.** The text of an attached file is read fresh every time, because saved copies caused the wrong-file bug in version 1.

## Limits

| Limit | Value |
|---|---|
| Steps per attempt | 20 |
| Cost of one run | RM6, then no new attempts start |
| OpenRouter, whole rebuild | RM15 |
| Gemini, whole rebuild | RM3 |

A run that stops early keeps its finished attempts, and `python main.py resume <folder>` carries on from there. After the RM6 limit, it only carries on once that limit is raised.

## Where each part lives

| Part | File |
|---|---|
| Running attempts at once, comparing answers, tie-breaks | [runner.py](../gaia_agent/runner.py) |
| One attempt | [agent.py](../gaia_agent/agent.py) |
| Reading attached files | [attachment_reader.py](../gaia_agent/attachment_reader.py) |
| Instructions for the models | [prompts.py](../gaia_agent/prompts.py) |
| Code runner | [executor.py](../gaia_agent/executor.py) |
| Tools and the checks around them | [tools.py](../gaia_agent/tools.py) |
| Answer guard | [guard.py](../gaia_agent/guard.py) |
| Comparing and scoring answers | [scoring.py](../gaia_agent/scoring.py) |
| Spending limits | [spending.py](../gaia_agent/spending.py) |
| Logs | [run_log.py](../gaia_agent/run_log.py) |
| Submitting | [submit.py](../gaia_agent/submit.py) |
| All the settings | [config.py](../gaia_agent/config.py) |

To follow the code, start with `runner.py`, then read `solve_attempt` in `agent.py`.

## What changed since version 1

| | Version 1 | Now |
|---|---|---|
| Questions | One at a time | Many attempts at once |
| Attached files | Read by a tool, which could return the wrong file | Read by plain code first, with cell colours, slides and Word tables |
| Finding mistakes | An extra AI call and warning flags | Two different models compared |
| When in doubt | The same model tried again | A stronger model makes a tie-break |
| Answer format | A separate AI call, which sometimes added units | GAIA's format rules in the instructions |
| Out of steps (was 12, now 20) | Often ended with code instead of an answer | One last request for the answer only |
| Cost | Estimated, and too high | What OpenRouter reports. Gemini is still estimated |

Results on the same 33 practice questions:

| | Version 1 | Now |
|---|---|---|
| GAIA's scoring | 22 of 33 | 29 of 33 |
| Exact match (the course) | 19 of 33 | 26 of 33 |
| Time | About an hour | 11.5 minutes |

Eight of these questions were also used while designing the new version, so its score may be slightly flattering. DeepSeek alone also got 29 of 33 in that run, so Haiku and Sonnet still have to prove they are worth their cost.

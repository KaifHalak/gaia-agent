# How the project works

One agent does all the thinking. Ordinary code around it controls what it can see, checks its answers and limits its spending.

## The whole project

Every question starts at the top. The agent loops until it has an answer, and that answer goes through checks before it's saved. The model shown is DeepSeek, which was used for the submitted run.

![The path of a question, from the runner through the agent loop and checks to the final score](images/project-flow.svg)

- **Second attempts wait until the end.** All 20 questions get a first try, then only the doubtful ones run again. The notes say what was tried, but leave out the first answer.
- **The answer check depends on the question.** For web questions, DeepSeek checks whether the evidence supports the answer. For the rest, plain code checks that a media tool or the agent's own code really worked.
- **An answer is only sent back once by that check.** If it fails twice, it's accepted but flagged, which leads to a second attempt.

## One tool call

This is a closer look at the "Tools" box. The agent never uses a tool directly. Every call passes through the same checks on the way in and out.

![One tool call, from the checks before it to the result the agent reads](images/tool-call.svg)

- **"Ask media" uses two models.** DeepSeek looks at attached images, while Gemini handles audio and YouTube videos.

## Where each part lives

| Part of the diagram | File |
|---|---|
| Runner and second attempts | [runner.py](../gaia_agent/runner.py) |
| Agent loop, answer check and warning flags | [agent.py](../gaia_agent/agent.py) |
| Code runner | [executor.py](../gaia_agent/executor.py) |
| Tools and the checks around them | [tools.py](../gaia_agent/tools.py) |
| Answer guard | [guard.py](../gaia_agent/guard.py) |
| Formatter | [formatter.py](../gaia_agent/formatter.py) |
| Spending limit | [spending.py](../gaia_agent/spending.py) |
| Logs | [run_log.py](../gaia_agent/run_log.py) |
| Submitting | [submit.py](../gaia_agent/submit.py) |
| All the settings | [config.py](../gaia_agent/config.py) |

To follow the code, start with `runner.py`, then read `solve_attempt` in `agent.py`. Together they cover most of the first diagram.

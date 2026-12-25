# Working rules

## Delegating work to Sonnet subagents

The main thread runs on Opus. Its job is brainstorming, design decisions, and
reviewing results. To save tokens, hand work to a Sonnet subagent when that is
genuinely cheaper.

The user has given standing permission to spawn subagents in this project. Decide
for yourself each time; don't ask first.

### Delegate or do it here

- **Delegate** (Agent tool, `model: "sonnet"`) when the task is big enough that the
  savings outweigh the cost of writing a brief and starting cold. Typical cases:
  building a tool or module, writing tests, running the question set, debugging
  with lots of output, long research.
- **Do it in the main thread** when the task is small (a short edit, a quick check,
  a few commands), when it depends heavily on this conversation, or when
  explaining it would take about as much work as doing it.
- If it's a close call, do it in the main thread.

### Reuse a subagent or start a new one

When more work comes up after a subagent finishes, choose the cheaper option:

- **Continue the same subagent** (SendMessage) when it already holds the context the
  new task needs, such as the same files or a follow-up on its own work.
- **Start a new one** when the task is unrelated, or when the old subagent's context
  is long and mostly irrelevant.

### How to delegate

- Don't use `subagent_type: "fork"` to save tokens: a fork always runs on the main
  thread's model.
- Give a self-contained brief: goal, relevant file paths, constraints, and what done
  looks like. Point to files instead of pasting their contents.
- Ask for a short report: what changed, test results, and open problems. No full
  files or logs.
- Never have two subagents edit the same files at the same time.
- Before telling the user the work is done, check the diff and test results in the
  main thread. Don't redo the work.

### Protect the main thread's cache

Don't switch the main thread's model to save tokens. Delegate instead.

### If you are a subagent

This section is for the main thread. Do the task yourself and don't delegate further.

## Coding style

Write all code, comments and docstrings with the user's `voice` skill (its programming
style). This applies to subagents too: they must load the skill before writing code.

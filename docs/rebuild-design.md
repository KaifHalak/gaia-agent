# Rebuild design (version 2)

The first agent is kept on the branch `version-1`. It scored 18/20 on the course questions, and
19/33 on practice questions it had never seen.

**Goal:** 90% or more on the 33 practice questions, in under 10 minutes.
**Budget:** RM20 for the whole rebuild, tests included.

## What the tests showed

8 questions (7 of them were wrong before), about two tries per setup, on 2026-12-26.

| Guess | Result | Decision |
|---|---|---|
| DeepSeek is good enough | DeepSeek 8/15, Haiku 5.5 7/16, GLM-5.3 7/15. A tie, and all miss the same ones | Use DeepSeek and Haiku together. Drop GLM: it sometimes thinks so long that no answer comes back |
| A stronger model helps | Sonnet 5.6 got 2 of the 4 most stubborn questions, about RM0.24 each | Use it only when the cheap models disagree |
| smolagents is the right framework | 7/15, against 8/15 for our own loop. A tie | Keep smolagents |
| 20 questions can run at once | No rate limits with 32 at once. But the spending file broke, and one Python process is too slow for all of them | One process per attempt, with a shared lock |

These are small numbers, so a difference of one or two answers means nothing.

## How one question is answered

1. **Two attempts at the same time**, one by DeepSeek and one by Haiku. They don't see each other.
2. **Compare the answers** with GAIA's own rules (case, spaces and punctuation are ignored).
3. **Same answer:** done.
4. **Different or missing:** Sonnet makes a third attempt. It is told both answers, and
   that both may be wrong. Its answer is final. If it fails, DeepSeek's answer is used, then Haiku's.

This replaces the old answer check, checklist, lessons, second pass and formatter call. Those cost
money and gained no marks: 12 second attempts, 0 extra right answers.

## Known problems, each with its fix

| Problem | Fix |
|---|---|
| Saved file results had no file name, so questions got the WRONG file | The file is read once by plain code and put in the task. It is never cached |
| Cell colours, slides and Word tables were not readable | Our own reader for xlsx (value and colour of each cell), pptx, docx and text |
| The formatter added units | No formatter. GAIA's format rules are in the instructions |
| At the step limit the model wrote code instead of an answer | One extra plain request: "reply with the answer only" |
| Pages discussing the benchmark got past the guard | Block any page or result that names GAIA together with "benchmark", "AI agent" or "LLM" |
| Parallel writes broke the spending file | One lock shared by all processes |
| Our cost estimate was about 4 times too high | Use the cost that OpenRouter reports |

## Rules

- The agent never sees the GAIA answers. Its Python has no files and no internet.
- Improvements must be general rules. Nothing may be written for one known question.
- Stop when a run costs more than RM6, or when the same error comes back twice.
- The final exam is a set of GAIA Level 2 questions, because the easy ones are used up.

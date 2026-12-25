# GAIA Agent: Design

Date: 2026-12-25
Status: awaiting user review

## 1. Goal

Build a Python agent for the Hugging Face Agents Course Unit 4 final project. It
answers 20 GAIA Level 1 questions, scored by exact match.

- Required score: 30% (6 of 20)
- Target: 100%
- Spend as little as possible. The Gemini credit is shared with other projects, so use
  `gemini-3.8-flash` first and `gemini-helium` only for flagged questions, and no top-priced
  models (decided 2026-12-25, after Flash-Lite failed the first test question). Other services stay free.
- The score must be earned: the agent never sees the published answers.
- Use an existing agent framework. Don't build our own.

## 2. What the questions need

| Type | Count | Needs |
|---|---|---|
| Web research | 10 | Search, web pages, PDFs, Wikipedia tables and past versions |
| Attached files | 5 | 1 image, 2 MP3s, 1 Python file, 1 Excel file |
| Pure reasoning | 3 | Model and Python |
| YouTube | 2 | Video understanding |

Known constraint: `GET /files/{task_id}` returned 404 for all five attachments on
2026-12-25. The same files exist in the gated `gaia-benchmark/GAIA` dataset.

## 3. Decisions

| Topic | Decision | Reason |
|---|---|---|
| Framework | smolagents, one `CodeAgent` | Writing code suits tables and counting, and can take fewer model calls |
| Model | Gemini free tier | One key covers text, images, audio and YouTube links |
| Tools | Three-level ladder (section 5) | Avoid building what we don't need |
| Search leaks | All web access goes through a guard | Keeps the score honest |
| Logging | Local files, one folder per run | Simple, searchable, no extra service |

Not chosen: LangGraph (more setup for no clear gain here), multiple agents
(unnecessary for independent questions), a hosted tracing service (local files are
enough for now).

### Patterns used

- **ReAct with code actions (CodeAct):** the main loop, provided by smolagents' `CodeAgent`
- **Corrective RAG:** judge search results and change approach when they are poor
- **Reflexion:** pass lessons from a failed attempt to the next one

Not used, because they need too many requests: multi-agent debate, and voting over many
generated answers.

### Framework first

If smolagents already does something, use it. Our own code only fills gaps, and connects
through smolagents' official hooks. We don't modify or replace its agent loop.

| smolagents handles | We add |
|---|---|
| The think, act, observe loop and its memory | Instructions for our workflow |
| Running the agent's code, with import and operation limits | The list of allowed modules |
| Passing code and tool errors back to the agent so it can recover | Clear messages for poor but error-free results |
| Step limit, and a best answer when it is reached | Flagging and the second pass |
| Retrying when the model's rate limit is hit | Stopping and resuming when the daily quota runs out |
| `step_callbacks`: run code after each step | Writing the logs |
| `final_answer_checks`: reject an answer and continue | The rules for what to reject |
| Built-in tools | Answer protection, and tools for missing abilities |

Behaviour confirmed in the smolagents source, to handle in the build:

- Each code snippet has a 30-second limit by default, including the tools it calls.
  Raise it, because video, audio and large pages can take longer.
- A failed model call ends that question instead of returning to the agent. `runner`
  must catch it so the other questions continue.
- The best answer given at the step limit skips `final_answer_checks`, so it is always
  flagged.

## 4. Components

Each part has one job and can be tested alone.

| Module | Job |
|---|---|
| `config` | Model names, limits and paths. Reads keys from `.env`. |
| `questions` | Fetch the 20 questions from the course API and cache them |
| `attachments` | Fetch allowed attachments: course API first, then the GAIA dataset |
| `guard` | Block sources that leak answers, including published benchmark runs on code websites; cache tool results |
| `tools` | Tools given to the agent. Each is wrapped by the guard and the logger. |
| `agent` | Build the `CodeAgent` with its instructions and limits |
| `checks` | Check tool results, repeated queries and final answers |
| `formatter` | Turn a solved answer into the exact format requested |
| `run_log` | Record everything that happens in a run |
| `runner` | Run questions, resume, retry, apply the two passes |
| `evaluate` | Score practice runs. The only module that reads practice answers. |
| `report` | Summarise one run or compare two |
| `submit` | Preview and send answers to the course API |

## 5. Tools

### The ladder

1. **Level 1:** smolagents built-ins
2. **Level 2:** existing libraries or services with a generous free tier
3. **Level 3:** our own custom tools

A tool moves up only when a saved run shows the tool caused the failure. Wrapping a
tool with the guard and logger does not count as making it custom.

### Starting set and planned upgrades

| Need | Start with | Upgrade if logs show a problem |
|---|---|---|
| Web search | L2 Tavily (1,000 free credits a month), DuckDuckGo as backup (moved up on 2026-12-25) | Not expected |
| Web pages | L2 requests, markdownify and pypdf, with find-in-page (moved up on 2026-12-25) | Not expected |
| Wikipedia | L1 `WikipediaSearchTool` | L2 Wikipedia API with tables and past versions |
| Calculation | L1 Python execution | Not expected |
| Audio | L1 `SpeechToTextTool` | L2 Gemini audio, also used if local speech-to-text is impractical on the 4 GB GPU |
| Images and YouTube | L2 Gemini | Stronger Gemini model |
| Attachments | L2 `huggingface_hub` | Not expected |
| Excel | L2 pandas, inside a tool that returns rows | Not expected |
| Attached Python file | L1 Python execution | L2 separate process with a time limit |
| Chess | L2 Gemini reads the board, model picks the move | L2 `python-chess` with Stockfish |

Weak spots already seen in the Level 1 tools, to watch for in the first logs:

- The Wikipedia tool uses plain text, which drops table contents.

The built-in page reader was replaced before the first run. A live check showed that
Wikipedia refuses it (403) and that it returns PDFs as raw data.

## 6. Answer protection

The course API's questions contain no answers. The risk is the GAIA dataset's
metadata files and web pages that republish them.

- `attachments` downloads only filenames listed by the questions being run. It never
  downloads metadata files.
- GAIA keeps practice answers and the 20 real answers in the same metadata file. Only
  `evaluate` may open it. It removes the 20 real task IDs first, never prints or logs
  them, and saves a practice-only copy. It scores after the agent finishes.
- The agent has no tool that can read local files other than its question's attachment.
- The guard blocks Hugging Face sites, including the course Spaces.
- The guard drops any search result or page that contains a `task_id`, or that repeats
  12 or more consecutive words of the current question. Each block is logged.
- The agent's code may import only a short list of safe standard modules. It has no
  networking modules, and no pandas, because pandas can open URLs.
- Keys and the Hugging Face token are never passed to the agent or its prompt. Its code
  runs in a stricter version of the smolagents executor (`executor.py`), because a test
  showed that `str.format` could read them from memory. Tool calls holding a key are refused.

Limits: a model may have seen GAIA during training, and we cannot detect that. The
local Python executor reduces risk but is not a full sandbox.

## 7. Workflow

### Per question

1. **Prepare:** load the question and any attachment.
2. **Solve:** run the agent loop, with a maximum of 12 steps per attempt. One step is
   one round of writing code, running it and reading the result. It can include several
   tool calls. The agent returns an answer and the sources or calculation behind it.
3. **Check the answer:** the method depends on the question.
   - *Web research:* a separate model call compares the answer and checklist with the
     evidence collected.
   - *Reasoning and calculation:* the agent must confirm the answer with code. No extra
     model call, because models are poor at correcting their own reasoning unaided.
   - *Image, audio and video:* the answer must come from a successful media tool result.

   If the check fails, the agent gets the reason and goes back once, using its remaining
   steps. A second failure flags the question. The answer from before the check is also
   saved, because checking can sometimes replace a correct answer.
4. **Format:** a separate model call applies the question's format rules. It may not
   change facts. The answer before and after formatting is saved. Plain code then removes small marks: `9...Nf6!`
   becomes `Nf6`, and a short answer loses its full stop.
5. **Save:** write the result and logs before starting the next question.

### Question checklist

In its first step, the agent lists every condition the answer must meet, such as dates,
names, "only", tie-break rules and the output format. In each later step it marks each
one `proven`, `disproven` or `open`, and names the source. It should work on open items
next, and not answer while any remain open unless it is running out of steps. This is
part of its normal steps, so it needs no extra model call.

### Judging tool results

The agent must not carry on with a result just because a tool returned one.

1. **Plain code checks every result** for problems: empty, failed, blocked or cut off.
   The agent is told clearly what went wrong.
2. **The agent judges usefulness.** At the start of the next step it states what it was
   looking for, whether the result contains it (`yes`, `partly` or `no`), and what it
   will do next. This is part of its normal step, so it needs no extra model call.
3. **If the answer is `partly` or `no`, it changes approach.** For web search:
   - reword the query: other names, key terms, dates, or the original language
   - split the question and search for one fact at a time
   - open a promising page instead of relying on search snippets
   - go to the likely primary source, such as Wikipedia, the paper or an official site
4. **Code stops it going in circles.** A repeated or nearly identical query returns a
   reminder instead of running again. After two unhelpful results in a row, the agent is
   told to try a different direction, not just different wording.
5. **It must read before answering.** An answer is rejected if it is given in the same
   step as a search or page read, because the agent has not yet seen that result.

The same idea applies to other tools: for example, ask about a specific part of a video
again, or search within a long page that was cut off.

### Two passes

1. **First pass:** Gemini Flash-Lite answers every question.
2. **Second pass:** Gemini Flash retries flagged questions only.

A question is flagged when any of these is true:

- it ended in an error or without an answer
- it reached the step limit (the agent still gives its best answer so far)
- it failed the answer check twice
- its checklist still has open or disproven items
- it is a web, file or video question and no successful tool result supports the answer

The second pass receives short notes from the first: what was tried, what did not work,
which sources were useful and which checklist items are open. It is not shown the first
answer, so that it isn't biased towards it.

The second answer replaces the first only if it finishes without a flag. Both are kept.
There is no third attempt: a question still flagged is marked low confidence for review.

### Errors and limits

- Temporary errors: retry up to 3 times with increasing waits.
- Daily quota reached: save progress and stop. The next run resumes from there.
- Any other failure: record it and continue with the next question.
- Identical tool calls use the cache, so reruns save quota. The cache can be turned off.

### Improvement loop

1. Run about 10 other Level 1 GAIA questions with a similar mix of types.
2. Run the real 20 once practice results look good.
3. Label each failure: `tool`, `reasoning`, `format` or `quota`.
4. Fix one cause, then rerun the affected questions.
5. Compare with the previous run before keeping the change.

For the real 20, correctness is unknown, so review relies on flags and logs.

## 8. Logging

Every run and every step of every agent loop is stored. Nothing is overwritten.

```
runs/
  2026-12-25_1830_flash-lite/
    run.json            settings and totals
    events.jsonl        every event, in order
    results.jsonl       one line per attempt at a question
    summary.md          readable overview
```

**`run.json`**: run ID, start and end time, question set, code version (git commit),
model names, prompt version, tool levels in use, limits, and total requests, tokens
and time.

**`events.jsonl`**: one line per event. Every event has a time, run ID, task ID, pass
and step number.

| Event | Also records |
|---|---|
| `model_call` | Model, purpose, input, output, tokens, duration, retries |
| `agent_step` | Agent's reasoning text, the code it wrote, output, error |
| `tool_call` | Tool, ladder level, inputs, output, duration, error, cache hit |
| `result_check` | Problems found by code, the agent's usefulness verdict, next approach |
| `checklist` | Each condition, its status and source |
| `answer_check` | Method, verdict, reason, and the answer before and after |
| `lessons` | Notes passed to the second attempt |
| `guard_block` | Source and the rule that blocked it |
| `format` | Answer before and after formatting |
| `flag` | Why the question was flagged |

smolagents records steps, but tool calls made inside a code snippet need their own
entries. The tool wrapper records those.

**`results.jsonl`**: task ID, final answer, sources, status, flags, steps used,
requests, tokens, duration, failure label, and correct or not for practice questions.

### Using the logs

`report` shows, for one run:

- score (practice only), flagged questions and failure labels
- slowest questions and those using the most requests
- errors, empty results and time per tool
- answer checks that fixed an answer, or broke a correct one (practice only)
- searches judged unhelpful, and which change of approach then worked
- repeated identical tool calls and steps that ended in an error

It also compares two runs, showing which answers, scores and costs changed. This is
the evidence for upgrading a tool or paying for a model.

### Safety

- Keys and tokens are removed before anything is written.
- Tool outputs over 50,000 characters are cut in the log, with the original length noted.
- `runs/`, `data/` and `.cache/` stay out of git, because they can contain material
  from the gated dataset.

## 9. Submission

- Run locally, then publish the code in a public Hugging Face Space.
- `submit` uses the answers of a chosen saved run. It shows the username, code link and
  all 20 answers first, and sends only after the user confirms.
- Answers contain no "FINAL ANSWER" text.
- The response is saved in the run folder. It gives only a total score, and we do not
  use repeated submissions to work out individual answers.

## 10. Testing

Automated tests run offline, without model calls:

- `guard`: blocks leaks and allows normal pages
- `attachments`: refuses files that are not on the list
- `run_log`: writes all event types and removes keys
- `runner`: resumes, isolates failures and applies the flag rules
- result checks: detect bad results and repeated queries, trigger a change of direction,
  and reject answers given before the result was read
- `formatter`: request and output handling, using a fake model
- `submit`: builds the correct payload and never sends without confirmation

One live check per tool confirms it works before the first practice run.

## 11. Needed from the user

- Google AI Studio (Gemini) key
- Hugging Face account, acceptance of the GAIA dataset terms, and a read token
- Tavily key, only if web search moves to Level 2

Keys go in `.env`, which git ignores. Actual free limits should be checked in AI
Studio: the figures found so far (about 20 requests a day for Flash and 500 for
Flash-Lite) are third-party reports.

## 12. Build order

1. Configuration, questions, attachments and logging
2. Guard and Level 1 tools
3. Agent, formatter and runner
4. Practice scoring and reports
5. First practice run, then tool upgrades based on the logs
6. Real run, Space and submission

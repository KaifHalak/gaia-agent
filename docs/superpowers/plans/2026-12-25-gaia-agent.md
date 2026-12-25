# GAIA Agent Implementation Plan

**Goal:** a smolagents agent that answers the 20 course questions, with full logs.
**Spec:** `docs/superpowers/specs/2026-12-25-gaia-agent-design.md` (read it first)
**Stack:** Python 3.12, smolagents 1.26.2, LiteLLM, google-genai, pytest. Venv in `.venv`.

## Global constraints

- Follow the voice skill's programming style. `gaia_agent/config.py` is the style example.
- Use smolagents features and hooks. Don't replace or patch its agent loop.
- Settings come from `gaia_agent.config`. No magic numbers elsewhere.
- Tests run offline: no network, no model calls. Use small fakes.
- Never read, print or log GAIA answers for the 20 course questions.
- Don't commit. The main thread does that when the user asks.

## Shared data shapes

**Question** (dict, same keys as the course API):
`{"task_id": str, "question": str, "Level": str, "file_name": str}`

**Attempt result** (dict, one line in `results.jsonl` per attempt):
`{"task_id", "pass_number", "model", "status", "raw_answer", "answer_before_check",
"final_answer", "sources": list[str], "flags": list[str], "lessons": str,
"steps_used": int, "requests": int, "input_tokens": int, "output_tokens": int,
"seconds": float, "error": str | None}`
`status` is `"answered"`, `"error"` or `"quota"`.

**Flags:** `error`, `no_answer`, `step_limit`, `failed_answer_check`, `open_checklist`,
`no_tool_evidence`.

## Task A: data, logs, scoring, submission

Files: `questions.py`, `attachments.py`, `run_log.py`, `evaluate.py`, `report.py`,
`submit.py`, and `tests/test_<module>.py` for each.

- `questions.load_questions() -> list[dict]`: GET `/questions`, cache to
  `data/questions.json`, use the cache when it exists. `refresh: bool = False` parameter.
- `attachments.fetch_attachment(question) -> Path | None`: None if there is no file.
  Reuse a saved copy. Try the course API, then `hf_hub_download` from
  `2023/validation/<file_name>` with `HF_TOKEN`. Raise `AttachmentNotAllowedError` unless
  `file_name` is exactly `<task_id>.<extension>`: this keeps metadata files out. Clear
  message when the token is missing or the dataset terms are not accepted.
- `run_log.RunLog(run_folder, settings)`:
  - `RunLog.create(label, settings)` makes `runs/<date>_<time>_<label>/`; `RunLog.open(folder)` resumes one
  - `write_event(event_type, task_id=None, pass_number=None, step_number=None, **details)`
  - `write_result(result)`, `read_results() -> list[dict]`, `read_events() -> list[dict]`
  - `finish(status)`: writes totals to `run.json`. Status `finished` or `stopped_quota`.
  - Flush every line. Remove `SECRET_VALUES` everywhere. Cut texts over the limit and
    record the original length. Values that aren't JSON become strings. Thread-safe,
    because smolagents runs agent code in another thread.
  - `run.json` includes the git commit, or `None` when there isn't one.
- `run_log.choose_final_results(results) -> dict[str, dict]`: the second attempt wins only
  if it is answered with no flags; otherwise the first attempt stays. If the first has no
  answer and the second has one, use the second.
- `evaluate.build_practice_set() -> list[dict]`: download
  `2023/validation/metadata.level1.parquet` to a temporary folder, drop the 20 course task
  IDs BEFORE anything else, pick `NUMBER_OF_PRACTICE_QUESTIONS` with a fixed seed (about 4
  with .png/.jpg/.mp3/.py/.xlsx attachments), save questions and answers in two separate
  files under `data/practice/`, delete the download. Return questions only.
- `evaluate.score_run(run_folder) -> dict[str, bool]`: exact match after stripping outer
  spaces. Refuse course task IDs.
- `report.summarise_run(run_folder) -> str` and `report.compare_runs(first, second) -> str`:
  Markdown. Everything listed in spec section 8, "Using the logs". Also writes `summary.md`.
- `submit.build_payload(username, code_link, answers)` and
  `submit.submit_run(run_folder, username, code_link, ask_user=input)`: needs answers for
  all 20 questions, shows everything, POSTs only if the user types `yes`, saves the response.

## Task B: tools, agent, runner

Files: `guard.py`, `checks.py`, `tools.py`, `models.py`, `prompts.py`, `agent.py`,
`formatter.py`, `runner.py`, `main.py` (project root), and tests.

- `guard.LeakGuard(question)`: `blocked_url_reason(url)`, `blocked_text_reason(text)`
  (both `str | None`), `filter_search_results(text) -> (clean_text, reasons)`. Subdomains
  are blocked too; `nothf.co` is not. Compare words in lower case without punctuation.
- `checks`:
  - `find_result_problem(output) -> str | None`: empty, error text, cut off, `%PDF` content
  - `is_same_query(first, second) -> bool`
  - `read_usefulness(text) -> "yes" | "partly" | "no" | None`
  - `read_checklist(text) -> list[dict]` with `condition`, `status`, `source`
- `tools.AttemptContext`: state of one attempt: question, pass number, run log, guard,
  attachment path, agent, tool call records, unhelpful streak, latest checklist,
  `daily_quota_reached`. `current_step` comes from `agent.step_number`.
- `tools.GuardedTool(inner_tool, context, ladder_level)`: a smolagents `Tool` that wraps
  another one. Order: block URL, block repeated search, cache lookup, run, save to cache,
  guard the output, check the result, log `tool_call`. Cache the RAW output and guard it
  every time, because the guard depends on the question. Don't cache failures. A tool that
  raises returns a clear message instead.
- Tools: DuckDuckGo search, `VisitWebpageTool`, `WikipediaSearchTool` (generic user agent
  without an email; description says tables are missing), `ask_media`, and, only when the
  question has an attachment, `read_spreadsheet` or `read_text_attachment`.
  `ask_media(question, source)` takes a YouTube link or `"attachment"` and uses
  google-genai. It also handles audio: the built-in speech tool needs a multi-GB download.
- `models.LoggedModel(LiteLLMModel)`: overrides `generate` to log `model_call` and count
  requests and tokens. Raises `DailyQuotaReachedError` for a per-day 429.
- `prompts.py`: all prompt text. Workflow instructions go in `CodeAgent(instructions=...)`.
  The agent writes `Last result useful: yes|partly|no` and checklist lines
  `- [open] condition (source)` in its thoughts, and calls
  `final_answer({"answer": ..., "sources": [...]})`.
- `agent.solve_attempt(question, pass_number, model_id, lessons, run_log) -> dict`: builds
  the `CodeAgent`, runs it, formats the answer and returns an attempt result.
  - `step_callbacks`: log the step, verdict and checklist. After two unhelpful results,
    add the change-direction message to the step's `observations`.
  - `final_answer_checks`: reject an answer given in the same step as a search, page,
    Wikipedia or media call. Then check by type (spec section 7). First failure rejects;
    second failure accepts and adds `failed_answer_check`.
  - The step limit skips `final_answer_checks`, so add `step_limit` there.
  - Lessons are built by code from the logs of the attempt, without the answer.
- `formatter.format_answer(question_text, raw_answer, model) -> str`: removes "FINAL ANSWER"
  and wrapping quotes. Keeps the raw answer if the model returns nothing.
- `runner.run_questions(questions, run_log, solve=solve_attempt) -> None`: first pass on
  all, second pass on flagged. Skips finished attempts when resuming. One failure never
  stops the rest. Status `quota` stops the run and is retried on resume.
- `main.py` commands: `practice`, `run`, `resume <folder>`, `report <folder>`,
  `compare <first> <second>`, `submit <folder>`. `practice` and `run` accept
  `--task-id` and `--limit`.

## Task C: join and review (main thread)

- [ ] Run all tests, review both parts against the spec
- [ ] One offline end-to-end run with a fake model
- [ ] Live check of each tool that needs no key
- [ ] With keys: one practice question, then the practice set

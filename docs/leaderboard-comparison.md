# How the 100% projects work, compared with ours

Written on 25 December 2026. Leaderboard: Agents Course Unit 4, 20 GAIA Level 1 questions.

## Short version

- The three highest-placed 100% projects we could read all keep GAIA's own answers in a database and
  look up the question being asked. Their score does not show that they can solve the questions.
- The next project, bstraehle's, looks like a real agent. We found no answer lookup in it.
- Our agent scored 90% (18 of 20) without access to the answers.

## How the projects were chosen

885 people are tied on 100%. The leaderboard puts the earliest submission first.

| Place | Project | Submitted | Used here? |
|---|---|---|---|
| 1 and 2 | baixianger/RobotPai | 29 Apr 2025 | No, the code is not public |
| 3 | fisherman611/gaia-agent | 30 Apr 2025 | **Yes** |
| 4 | ZeroTimo/RobotPai | 30 Apr 2025 | **Yes** |
| 5 to 11 | Links to the projects above, one near copy of ZeroTimo's, one private | | No |
| 12 | Gabriel382/Final_Assignment_Template | 5 May 2025 | **Yes** |
| 13 | bstraehle/gaia | 5 May 2025 | **Yes, as an extra** |

bstraehle was added because it is the first readable project without an answer file.

**How it was checked:** Sonnet subagents read the code, and the main claims were then confirmed in the
code by the main thread. Nothing was run. The code is what is public today, which may differ from what
was submitted.

## The shared shortcut

The first three projects include `metadata.jsonl`. We checked it: 165 GAIA questions with their final
answers, including all 20 course questions.

Two of the projects also show the next step in full: every question is saved together with its answer in
a searchable database (Supabase). Gabriel382's notebook does the same upload. When a question comes in,
the database returns the closest match, which should be the same question with its answer.

## 1. fisherman611: the answer is put in the prompt

**Flow:** question -> database lookup -> model (with tools) -> submitted answer

- **Framework and model:** LangGraph with Qwen3 32B on Groq.
- **Lookup:** always on, before the model starts. The closest match is added to the prompt as "a similar
  question and answer for reference" (`agent.py`, `retriever`).
- **Tools:** 21, including web search, Wikipedia, arithmetic, spreadsheets, code and image editing.
- **What is missing:** the submitting script never downloads the attached files. There is no tool for
  audio or YouTube, and no model that can look at a picture. So the chess, audio, video and spreadsheet
  questions could not really be solved from their files.
- **Answer format:** it cuts the first 14 characters (the length of "FINAL ANSWER: ") without checking
  that they are there.
- **Safety:** code written by the model runs without real restrictions.
- **Openness:** the README says that the database holds GAIA questions and answers.

## 2. ZeroTimo: the answer is returned directly

**Flow:** question -> database lookup -> submitted answer

- **Framework:** LangGraph, but with a single step.
- **Model:** a Gemini model and tools are set up and then **never used**. The part that connects them is
  commented out.
- **Lookup:** it takes the closest match, cuts out the text after "Final answer :" and submits that.
- **What happens with a new question:** it would return the answer to some other question, because there
  is no check on how close the match is.
- **Reach:** 59 of the perfect scores link to this one project.

This is a lookup table, not an agent.

## 3. Gabriel382: the answer is put in the prompt, with tidier code

**Flow:** question -> database lookup -> model (with tools) -> submitted answer

- **Framework and model:** LangGraph with QwQ 32B on Groq.
- **Lookup:** the same as fisherman611. Its notebook names that project and RobotPai as inspiration.
- **Tools:** 21, neatly split into files. From reading the code, some look broken: `square_root` uses a
  module that is never imported, and web search seems to be called in the wrong way.
- **What is missing:** the same as fisherman611, so attached files never arrive, and there is no audio,
  video or picture understanding.
- **Difference from ZeroTimo:** the model is really used, so it could in theory ignore the given answer.

## 4. bstraehle: a team of specialists

**Flow:** question -> manager agent -> one or more of 11 specialists -> separate formatting step -> answer

- **Framework:** CrewAI. A manager plans the work and passes it to specialists for web search, browsing,
  images, audio, video, YouTube, documents, arithmetic, code and chess.
- **Models today:** GPT-6.2 Sol for the agents, Gemini 3.1 Pro for media, search and code, and Claude
  Sonnet 5.5 for browsing. These are newer than the May 2025 score, so other models were used then.
- **Chess:** a clear three-step route: picture to position, position to a chess engine, engine move to
  normal notation. This is more reliable than asking a model for the best move.
- **Real answers:** they are loaded to show next to the examples on the page, but are not passed to the
  agent.
- **What is missing:** no check of the final answer, no tests, no cost limit, and nothing that blocks
  websites with published answers.
- **What we cannot confirm:** the app answers one question at a time and has no submit step. It also
  refuses questions of more than 500 characters, which would reject some course questions. So today's
  app is not exactly what earned the 100%.

## Side by side

| | fisherman611 | ZeroTimo | Gabriel382 | bstraehle | Ours |
|---|---|---|---|---|---|
| **Score** | 100% | 100% | 100% | 100% | 90% |
| **Where answers come from** | Given in the prompt | Returned directly | Given in the prompt | Worked out | Worked out |
| **Framework** | LangGraph | LangGraph | LangGraph | CrewAI | smolagents |
| **Design** | One agent | No agent | One agent | Manager and 11 specialists | One agent that writes code |
| **Main model** | Qwen3 32B | None used | QwQ 32B | GPT-6.2 Sol | DeepSeek V4.1 Flash |
| **Opens attached files** | No | No | No | Yes | Yes |
| **Images, audio, YouTube** | No | No | No | Yes | Yes |
| **Checks its answer** | No | No | No | No | Yes |
| **Second attempt** | No | No | No | No | Yes, if flagged |
| **Blocks published answers** | No | No | No | No | Yes, with small gaps |
| **Cost limit** | No | Not needed | No | No | Yes |
| **Full logs and tests** | No | No | No | No | Yes |

## How ours differs

1. **We solve the question instead of looking it up.** This is the main difference, and it explains most
   of the gap between 90% and their 100%.
2. **We use one agent, bstraehle uses twelve.** Ours is simpler and cheaper: the final run cost about
   RM1.88. Theirs has better specialist tools.
3. **We check results as we go.** Every result is judged, the final answer is checked, and doubtful
   questions get a second attempt with notes.
4. **We can explain our mistakes.** The logs showed that the grocery list was a judgement error.

**Our own limits, to be fair**
- We compared our answers with the official ones once before submitting, as right or wrong only. The
  original answers scored 80% on our strict check. Two general formatting fixes brought that to 90%.
- On the chemistry question, a few search previews from a published GAIA run got past our guard. The
  agent had already found the answer in the original textbook.
- Our checker accepted the wrong grocery list, because the code ran without errors.

## What is worth borrowing

| Idea | From | Why |
|---|---|---|
| A chess route with a real engine | bstraehle | Our agent had to find online engines by itself and ran out of steps |
| Solved examples in the prompt | fisherman611, Gabriel382 | Fair **only** if the examples exclude every question being tested |
| A real browser tool | bstraehle | Helps with pages that our reader cannot open |

## How common is the answer file?

We looked at the file names of the projects behind all 885 perfect scores:

| | People |
|---|---|
| Project could be read | 499 |
| ... and includes a file named like GAIA's answer file | **264 (53%)** |
| Private, missing, no usable link, or not checked because of a request limit | 386 |

This only looks at file names, so it does not prove that each of them used the answers. The other 235 may
also have used them in a way that this check cannot see.

# Memory Assistant

[![tests](https://github.com/munendra07-tech/memory-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/munendra07-tech/memory-assistant/actions/workflows/tests.yml)

**Long-term memory for AI assistants, one user at a time.** It remembers what each person tells it,
keeps their memories separate from everyone else's, updates facts when they change, and measures how
well it all works. Use it as a REST service or plug it into Claude Desktop and other agents over
[MCP](https://modelcontextprotocol.io). Built on [Qdrant](https://qdrant.tech/).

**Try it live: [memory-assistant-demo.onrender.com](https://memory-assistant-demo.onrender.com)** (a public demo: do not enter personal information; memories are deleted
after 24 hours; replies come from an offline echo, so it shows the memory, not a language model; on the free plan the
first visit after a quiet spell can take about a minute to wake it).

![The live demo: store two facts, recall one in a new chat, replace a fact that changed, forget everything](docs/media/demo.gif)

**Write-up:** [I measured my AI memory layer on two public benchmarks. Here is what moved the numbers.](https://dev.to/ravi07/i-measured-my-ai-memory-layer-on-two-public-benchmarks-here-is-what-moved-the-numbers-3gk) (dev.to)

## At a glance

**What it does:** stores short facts about each user, finds the relevant ones later, replaces a fact when it
changes, and never shows one user another's memories. Same code behind a REST API and an MCP server, so Claude
Desktop can use it.

**Headline results** (every number links to a raw file or a command in [the evidence below](#every-claim-and-its-evidence)):

- **Finds the right memory:** on LoCoMo, a public benchmark (retrieval only), evidence recall@5 is **0.486** with a
  real embedding model against 0.233 for the offline baseline, and **0.655** with the opt-in reranker.
- **On a second public benchmark, LongMemEval-S (retrieval only, 419 scored questions):** the evidence session is among the
  top 10 for all of its evidence for **93.8%** of questions with a real embedding model, against 66.6% for the offline baseline.
- **Hybrid search is the default:** embedding + BM25 keywords, fused by rank, raises LoCoMo recall@5 from 0.486 to
  **0.561** and LongMemEval-S turn-level all@5 from 0.613 to **0.716**, with the same score on this repo's own sets; search
  is about 3 times slower (p50 193 ms against 66 ms on a laptop).
- **Memory makes the model answer correctly:** with `claude-haiku-5-5` answering and judging, LoCoMo accuracy goes
  from **2.0%** with no memory to **37.2%** with the top 10 memories (**44.9%** with the reranker), and LongMemEval-S
  from **1.5%** to **81.5%** (**86.2%**), on 392 and 130 sampled questions. A second run of the same setup measured
  35.5% (45.7%) and 77.7% (83.1%); about $0.53 in all.
- **Keeps users apart:** **0** results from another user in 1,536 LoCoMo queries across 10 users, and isolation is
  tested through the REST API, the MCP tools, MCP over HTTP and a real Qdrant server.
- **Handles changed facts:** a new value for the same key replaces the old one; the update cases pass 6/6 (4 of 6 failed
  before the feature existed).
- **Works in a real assistant:** in Claude Desktop, a fact stored in one chat was recalled in a brand-new chat
  (one manual run, Windows).
- **Checked on every push:** 320 tests, Python 3.10 and 3.12, a real Qdrant server, the Docker image and the full
  compose stack.

**Honest limits:** the two eval sets are small and synthetic (51 cases), the answer accuracy is two runs on a
sample with the same model as judge and is not comparable with published scores, and the only deployment is a public
demo with an offline echo instead of a language model. Reasons and trade-offs:
[docs/DESIGN.md](docs/DESIGN.md).

## Try it in 30 seconds

```bash
pip install -e ".[dev]" && python examples/demo.py     # offline: no key, no server, no download
```

```text
2. A changed fact replaces the old one; it does not pile up
 asha says: "I live in Mumbai."
        -> updated: User lives in Mumbai  (was: User lives in Pune)
        asha now holds 3 memories, not 4

3. Each user only ever sees their own memories
 asha asks: "Which city does the user live in?"
        -> User lives in Mumbai
 ravi asks: "Which city does the user live in?"
        -> User lives in Delhi
```

(That is real output, and a test fails if it ever changes. `--embedder fastembed` runs the same tour with a real model.)

## Every claim, and its evidence

**What makes it different is that every claim is measured and every gap is written down.**

| Claim | Evidence |
|---|---|
| Real embeddings beat the offline baseline where it matters | Ranking cases (right fact among 6, must be top-1): **1/6 hash baseline vs 6/6 bge-small-en-v1.5**; 17/27 vs 26/27 overall. [Table below.](#evaluation) |
| One user can never read or delete another's memories | Enforced on every Qdrant call, tested through the REST API, the MCP tools and over HTTP |
| A changed fact replaces the old one | Update cases written first; 4 of 6 failed before the feature existed, all pass now |
| A harder second eval set, written before it was run | 24 cases: **12/24 hash baseline vs 23/24 real model**; isolation 6/6 on both; the one miss is shown ([details](#a-harder-second-set-24-cases)) |
| A real language model as the fact extractor, measured with token counts | `claude-haiku-5-5`: **27/27** and **23/24**, 81 model calls in all, 21,187 input + 3,900 output tokens, about **$0.004** at list price; the one miss is shown ([details](#with-a-real-language-model-as-the-extractor)) |
| The reply the user reads is right, end to end through `POST /chat` | `claude-haiku-5-5` writing the reply: **26/27** and **23/24** on strict string match, **0 answers leaking another user's data**, 51 model calls, 5,113 input + 1,040 output tokens, about **$0.001**; both misses reviewed by hand and shown ([details](#end-to-end-the-reply-the-user-reads)) |
| On a public benchmark (LoCoMo, ACL 2024), the right turn comes back | Evidence recall@5 over 1,536 questions: **0.233 hash baseline vs 0.486 bge-small-en-v1.5** (recall@10 0.310 vs 0.580); search p50 **9.9 ms** on a Qdrant server; an opt-in cross-encoder reranker lifts recall@5 to **0.655**, at 611 ms p50 per search; **0 cross-user leaks** with 10 users; retrieval only, not an answer-accuracy score ([details](#public-benchmark-locomo-retrieval)) |
| On a second public benchmark (LongMemEval-S, ICLR 2025), the evidence comes back | 419 scored questions, the authors' own protocol and metrics (checked against their code, 0 mismatches in 30,000 comparisons): session-level recall_all@10 **0.938 vs 0.666** for the offline baseline, turn-level **0.780 vs 0.489**; the weakest are multi-turn questions (turn-level all@5 0.438 multi-session, 0.528 temporal); retrieval only, and the replace-a-fact feature is not exercised ([details](#public-benchmark-longmemeval-retrieval)) |
| With memory, the model answers correctly; without it, it cannot | `claude-haiku-5-5` answering, the same model judging, top 10 memories from bge-small: LoCoMo (392 questions) **0.020 none -> 0.372 memory -> 0.449 reranked**, LongMemEval-S (130) **0.015 -> 0.815 -> 0.862**; 3,132 calls, **$0.257** for the two full runs; memory made 3 LoCoMo answers wrong and 141 right; LoCoMo category 2 stays at 0.19-0.20 even when the evidence is retrieved; a second run measured 0.355 / 0.457 and 0.777 / 0.831; a sample, no human grading ([details](#answer-accuracy-with-and-without-memory-locomo-and-longmemeval-s-claude-haiku-5-5)) |
| Hybrid search (embedding + BM25 keywords) beats embedding search on both benchmarks | LoCoMo recall@5 **0.486 -> 0.561**; LongMemEval-S turn-level all@5 **0.613 -> 0.716**, session-level all@5 0.857 -> 0.907; own sets unchanged (26/27, 23/24); search p50 66 -> 193 ms; slightly lower on 30 preference questions ([details](#hybrid-search-embedding--bm25-keywords-now-the-default-for-new-collections)) |
| When a fact without a key changes, recency-aware ranking (on by default) puts the new value first more often | LongMemEval-S knowledge-update questions (70): the new value ranks above the old **0.471 -> 0.729**, and the old value is alone at the top **0.300 -> 0.100**. The first version lost cases on this repo's own sets (23/24 -> 16/24) because facts from one message were stored microseconds apart; with one timestamp per message (a reader's suggestion) it keeps 26/27 and 23/24 and met all four conditions of a rule written before the run, so it is **on by default** (`RECENCY=0` turns it off) ([details](#changed-facts-does-the-new-value-come-first-recency-aware-ranking-on-by-default)) |
| Anyone can try it | Live public demo at [memory-assistant-demo.onrender.com](https://memory-assistant-demo.onrender.com) on Render's free plan: the smoke test (page, store, recall, another visitor sees nothing, forget) passed against it on 2026-12-05, a message took 0.7-1.1 s, and the rate limit held at 30 per minute per visitor even with forged `X-Forwarded-For` headers ([DEPLOY.md](DEPLOY.md#option-c-the-public-demo-on-render-free-plan)) |
| It works against a real Qdrant server, in a container | Image builds, runs as non-root, memory survives an app restart (2026-11-27, [DEPLOY.md](DEPLOY.md)) |
| Guarded when exposed | `X-API-Key` on the REST API (the compose file refuses to start without it), optional per-user keys (`USER_KEYS`: a user's key gets 403 for any other user on every route, tested), bearer key on MCP-over-HTTP (the server refuses to start without it), rate limiting on `/chat` |
| 364 tests, checked on every push | 361 pass locally; the other 3 need a real Qdrant server and run in CI. CI runs them on Python 3.10 and 3.12, runs the store and MCP server against a real Qdrant server (`qdrant/qdrant:v1.20.0`), builds the Docker image and checks it, runs the real compose stack end to end (a fact survives an app restart), and fails if the eval score drops |

What is **not** verified yet is just as visible: the real Claude API has been called only by the eval's fact
extractor, the chat reply path and the answer-accuracy eval (where the same model is also the judge, and no human
graded the answers); the Claude Desktop connection is confirmed by one manual run on one machine
(a fact stored in one chat was recalled in a new chat); and the only deployment is the public demo, with no language
model, no persistence and no MCP. See
[DEPLOY.md](DEPLOY.md) for the full verified / not-verified table.

Why it is built this way, with the trade-offs and what is not done: [docs/DESIGN.md](docs/DESIGN.md).

## How it works

```
POST /chat {user_id, message}
   1. recall   search this user's memories by embedding + keywords             (app/memory.py)
   2. answer   give the recalled facts to the language model as context        (app/llm.py)
   3. remember extract new facts from the message; store new ones, replace changed ones,
               skip repeats                                                    (app/extract.py)
```

- **Per-user isolation:** every Qdrant read and write is filtered by `user_id`. Deleting
  another user's memory returns 404.
- **Updating facts:** single-valued facts carry a key (`lives_in`, `name`, `works_as`, ...). A new
  value for the same key replaces the old one in place: same record, original `created_at` kept,
  old text kept as `previous_text`. Multi-valued facts (likes, possessions) have no key and
  accumulate. Both extractors assign keys; the LLM extractor may only use a fixed list of keys
  (with a real model it assigned `lives_in` and `works_as` and left likes and possessions keyless).
- **Hybrid search:** each memory is found by meaning (embedding) and by exact words (BM25); the two
  ranked lists, each filtered to the user, are merged by rank. `RETRIEVAL=dense` uses the embedding only.
- **Recency (on by default, `RECENCY=0` turns it off):** within the top 20, a newer memory can move up at most 3
  places, so a changed fact without a key is more likely to show its new value first. Facts from one message share
  one timestamp, so they are never ordered by their position in the sentence. The MCP server leaves it off unless
  `RECENCY=1`: an assistant stores facts with quick separate `remember` calls, which that fix does not cover.
- **Duplicate control:** a keyless fact whose embedding is almost identical (cosine >= 0.97) to an
  existing one is not stored twice.
- **Abuse limits:** `/chat` is rate limited per client address (`RATE_LIMIT_PER_MINUTE`, default 30)
  and returns 429 with `Retry-After`. `DELETE /memories/{user_id}` erases one user's data.
- **Input validation:** user ids, message length and search limits are validated and return
  422 on bad input. A language-model failure returns 502 and stores nothing.
- **Pluggable parts:** `Embedder`, `FactExtractor` and `LLM` are small interfaces, so the
  offline baselines can be swapped for real models.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                          # unit and API tests (CI runs them on Python 3.10 and 3.12)
python evals/run_evals.py       # memory evals (offline baseline)
uvicorn app.main:app --reload   # serve at http://127.0.0.1:8000/docs
```

### Try a real embedding model

```bash
pip install -e ".[local]"                       # adds fastembed (local ONNX model, no API key)
python evals/run_evals.py --embedder fastembed  # downloads BAAI/bge-small-en-v1.5 once
EMBEDDER=fastembed uvicorn app.main:app         # serve with it
```

The eval results below include a run with this model. The server path with `EMBEDDER=fastembed`
has not been exercised.

### Use Claude as the language model (optional, costs money)

```bash
pip install -e ".[anthropic]"
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=...        # from your Anthropic console; never commit it
export LLM_MODEL=<model id>         # the Claude model you chose
export LLM_EFFORT=low               # or "none" for a model that does not take an effort setting

# optional: a different model per job (each overrides LLM_MODEL for that job only)
export EXTRACTOR_LLM_MODEL=<small model id>   # fact extraction, runs on every message
export REPLY_LLM_MODEL=<better model id>      # the reply the user reads

# measure it: one model call per conversation turn, hard-capped (uses EXTRACTOR_LLM_MODEL if set)
python evals/run_evals.py --extractor llm --embedder fastembed --max-llm-calls 60

# end to end: store each case's facts, ask its question through the real POST /chat, check the reply
python evals/answer_eval.py --embedder fastembed --max-llm-calls 30    # one call per case

# serve with it
EXTRACTOR=llm uvicorn app.main:app
```

The eval prints how many calls were planned and refuses to start if they exceed `--max-llm-calls`;
afterwards it prints the calls and tokens actually used, so you can work out the real cost. Set a monthly
spend limit in the Anthropic console before running anything. The client is tested offline (a fake client
and real SDK response objects) and was run against the real API for the extractor eval on 2026-11-28
([results](#with-a-real-language-model-as-the-extractor)), and for the reply path on 2026-11-29
([results](#end-to-end-the-reply-the-user-reads)).

By default memory is held in Qdrant's in-memory mode and is lost on restart. Set `QDRANT_URL`
to use a real server. To use a language model set `LLM_API_KEY` and `LLM_MODEL` (and
`LLM_BASE_URL` for non-OpenAI servers); without them the app runs in an offline echo mode.

## Use it from an AI assistant (MCP)

`app/mcp_server.py` exposes the memory store over the [Model Context Protocol](https://modelcontextprotocol.io)
with three tools: `remember`, `recall` and `forget`. It calls no language model, so it needs no API key.
The assistant decides what is worth remembering and passes it in.

```bash
pip install -e ".[mcp]"
python -m app.mcp_server        # speaks MCP over stdio; clients launch this themselves
```

### Connect Claude Desktop (one command)

```bash
pip install -e ".[mcp]"                    # once, from this folder
docker run -d --name memory-assistant-qdrant --restart unless-stopped   -p 127.0.0.1:6333:6333 -v memory_assistant_qdrant:/qdrant/storage qdrant/qdrant:v1.20.0
python scripts/connect_claude_desktop.py --qdrant-url http://127.0.0.1:6333   # check, then add it to Claude Desktop
```

Use a Qdrant server for Claude Desktop, not a folder. Claude Desktop starts more than one copy of an MCP
server: on 2026-11-29 it started one for chat, and its retries to start more for Cowork and Code sessions failed
9 times in about 4 minutes because the on-disk folder (`QDRANT_PATH`) allows one process at a time. With
`--qdrant-url`, every copy shares the one server. A copy that does find the folder in use now exits with one line
saying to use `QDRANT_URL`, instead of a traceback.

The script first starts the server the way Claude Desktop will and calls `remember`, `recall` and `forget`
once; if that fails it writes nothing. Otherwise it adds a `memory-assistant` entry to
`claude_desktop_config.json` (keeping your other servers, after saving a timestamped backup, and refusing to touch
a file that is not valid JSON). On Windows it uses the config file that already exists, which on a Microsoft
Store install is under `%LOCALAPPDATA%\Claude-Data\` rather than `%APPDATA%\Claude`; if it finds more than one,
it stops and asks for `--config`. It writes no API key. With `--qdrant-url` memory lives in the Qdrant server's
volume; without it, memory is kept on disk in `~/.memory-assistant/<embedder>` (fine for a single client, not
for Claude Desktop). Then quit Claude Desktop completely and reopen it. Useful flags: `--dry-run` (show, change nothing), `--remove`, `--embedder fastembed` (real model,
downloads about 130 MB on first use).

The entry it writes is just:

```json
{ "mcpServers": { "memory-assistant": {
    "command": "/path/to/your/python", "args": ["-m", "app.mcp_server"],
    "env": { "EMBEDDER": "hash", "QDRANT_URL": "http://127.0.0.1:6333" } } } }
```

(There is no `cwd`: it is not a documented field, so the package is pip-installed instead.) On-disk mode lets
one process use the folder at a time. For a shared or multi-client setup use `QDRANT_URL` with a Qdrant server.
The script and the config it writes are tested end to end here (including launching the server from the written
config in a separate process and recalling a stored fact). On a real Claude Desktop (Windows, Microsoft Store
build, 2026-11-29, Qdrant server, hash embedder) the server started and answered `initialize` and `tools/list`,
and **a fact stored with `remember` in one chat was recalled in a brand-new chat**. That is one manual run on one
machine, reported by the owner; it is not an automated test.

If the tools do not appear after the script succeeds, Desktop was probably not restarted: closing the window, or
the taskbar's "Close window", leaves the app running with the old config (on 2026-11-29 every Claude process had
started seven minutes *before* the config was written). End Claude completely (`Stop-Process -Name claude -Force`
in PowerShell, after making sure no session is mid-task), start it again, and check that the process start times
are later than the config backup's time stamp.

For a server other machines can reach, there is an opt-in HTTP mode with a required bearer key:

```bash
MCP_API_KEY=<a long random value> python -m app.mcp_server --http    # 127.0.0.1:8000/mcp
```

It refuses to start without the key, and `MCP_USER_ID` pins all calls to one user. It has no TLS and
one key (per-user keys, `USER_KEYS`, are for the REST API); see [DEPLOY.md](DEPLOY.md) before exposing it.

With neither `QDRANT_URL` nor `QDRANT_PATH` the memory lives inside the server process and is lost when the client
closes it. The test suite starts the server as a subprocess and calls all three tools over stdio, over HTTP, and
against on-disk and server-backed storage.

## Docker and deployment

```bash
cp .env.example .env        # set API_KEY
docker compose up --build   # app + Qdrant server, memories persist
```

The API requires an `X-API-Key` header whenever `API_KEY` is set. See [DEPLOY.md](DEPLOY.md) for the
security checklist, deployment options, and exactly which parts have and have not been verified
(the image build and a real Qdrant server were run on 2026-11-27 and are now checked by CI on every push; fastembed in Docker and a hosted Qdrant have not been run; `docker compose up` was run on 2026-11-27 via `scripts/compose_smoke.sh`).

## Evaluation

`evals/cases.jsonl` holds 27 small conversations. Each plays facts into a fresh store, asks one
question, and passes if the top-K retrieved memories (K=3, or 1 for the `ranked` cases) contain the
expected text and none of another user's text.

Measured with `python evals/run_evals.py [--embedder fastembed]` on 2026-11-18. The fact extractor
is the rule-based one in both columns, so only the embedder differs.

| Category | Cases | Hash baseline | Real model (bge-small-en-v1.5) |
|---|---|---|---|
| direct (word overlap with the question) | 8 | 8 | 8 |
| isolation (no leakage between users) | 2 | 2 | 2 |
| update (a changed fact replaces the old one) | 6 | 6 | 6 |
| paraphrase, one stored fact | 4 | 0 | 4 |
| ranked, right fact among 6, must be top-1 | 6 | 1 | 6 |
| extraction (fact not stated as "I ...") | 1 | 0 | 0 |
| **overall** | **27** | **17** | **26** |

How to read this:
- The `paraphrase` cases store a single fact, so a real model returns it whatever it understands.
  They were too easy, which is why the `ranked` cases exist: the right fact must beat five
  distractors. The hash baseline gets 1 of 6 there, the real model 6 of 6. That is the meaningful comparison.
- The one remaining failure is the rule-based extractor, which only understands plain first-person
  sentences ("I live in / moved to ...", "I work at ...", "I like ...", "Call me ...", joined with "and" or not).
  With a language model as the extractor it passes
  ([below](#with-a-real-language-model-as-the-extractor)).
- The update cases were written first: before the update feature existed, 4 of the 6 failed.
- Twenty-seven cases and one model is a small test. Treat the numbers as a regression check and a
  fair comparison, not a benchmark. CI runs the hash baseline and fails below 17 of 27.

### A harder second set (24 cases)

`evals/cases_extra.jsonl` holds 24 harder cases, **written and committed before they were run** so they
could not be tuned to a result: ranking among six facts with no word overlap, near-identical facts across
users, multi-step updates and a few mixed cases. Run with `--cases evals/cases_extra.jsonl`. Measured on
2026-11-27, rule-based extractor in both columns:

| Category | Cases | Hash baseline | Real model (bge-small-en-v1.5) |
|---|---|---|---|
| ranked-hard (right fact among 6, top-1, question shares no words) | 10 | 1 | 9 |
| isolation-hard (near-identical facts across users, no leaks) | 6 | 6 | 6 |
| update-hard (several moves, accumulation, repeats) | 6 | 5 | 6 |
| mixed (negation, two facts needed) | 2 | 0 | 2 |
| **overall** | **24** | **12** | **23** |

- The one real-model miss is `rank2-transport`: for "How does the user get around?" the top result was
  "User works as a teacher", not "User has a bicycle". The extractor stored the bicycle fact correctly, so
  this is a genuine retrieval miss of a small model, and it stays in the table.
- Isolation held in every case with both embedders (6/6): no user's text leaked into another's results.
- The hash baseline's 12/24 is a regression guard in CI (`--min-pass 12`), not an achievement.
- Same caveat as before: 24 more cases is still a small test, not a benchmark.

### With a real language model as the extractor

Measured on 2026-11-28 with `claude-haiku-5-5` as the fact extractor (effort `low`, the code's default;
`max_tokens` 1024) and bge-small-en-v1.5 as the embedder, so the right-hand column of the tables above is
the comparison: only the extractor differs.

```bash
LLM_PROVIDER=anthropic EXTRACTOR_LLM_MODEL=claude-haiku-5-5 \
  python evals/run_evals.py --extractor llm --embedder fastembed --max-llm-calls 40
LLM_PROVIDER=anthropic EXTRACTOR_LLM_MODEL=claude-haiku-5-5 \
  python evals/run_evals.py --extractor llm --embedder fastembed --max-llm-calls 50 --cases evals/cases_extra.jsonl
```

| Set | Rules extractor | Haiku 5.5 extractor | Model calls (cap) | Input tokens | Output tokens | Cost at list price |
|---|---|---|---|---|---|---|
| original, 27 cases | 26/27 | **27/27** | 36 (40) | 9,388 | 1,599 | $0.0017 |
| harder, 24 cases | 23/24 | **23/24** | 44 (50) | 11,509 | 2,176 | $0.0022 |
| one-case diagnosis (below) | | | 1 (1) | 290 | 125 | $0.0001 |
| **total** | | | **81** | **21,187** | **3,900** | **$0.0041** |

Token counts are the `usage` the API returned on each response, summed by the client. Cost is computed
from them at Haiku 5.5's list price ($0.10 per million input tokens, $0.50 per million output, for prompts
under 100K tokens); it is not read from an invoice. Output tokens include the model's thinking.
Raw output: [`results/`](results).

Per category, Haiku 5.5: direct 8/8, isolation 2/2, update 6/6, paraphrase 4/4, ranked 6/6, extraction 1/1;
ranked-hard 9/10, isolation-hard 6/6, update-hard 6/6, mixed 2/2.

- The rules extractor's one miss on the original set (`implicit-fact`, a fact not stated as "I ...") passes
  with the language model.
- The update cases pass (6/6 and 6/6), so the keys the model assigns do trigger replacement.
- Isolation held in every case: no user's text leaked into another's results.
- **The one failure is `rank2-transport`, the same case the rules extractor misses.** Expected `bicycle`
  in the top-1 result for "How does the user get around?". In a separate one-call rerun of that case the
  model extracted all six facts correctly, including "User owns a bicycle" (no key), and the embedder
  ranked it 4th of 6, behind "User works as a teacher", "User has a cat" and "User lives in Kochi". So this
  is a retrieval miss, not an extraction miss; a better extractor does not fix it. (The rerun is a fresh
  call, so its output could differ from the eval run's; the eval only records pass/fail.)
- One model, one run per set, no repeats: model output is not deterministic, so a rerun could score
  differently. These are measurements of one run, not averages.
- The raw output for the harder set says "36 calls planned", but 44 calls were made. That was a harness
  bug, since fixed: the planned count always read `cases.jsonl`, even with `--cases`; it now counts the
  file actually run. The hard cap (`--max-llm-calls`) is enforced separately on every call and was not
  affected.

### End to end: the reply the user reads

`evals/answer_eval.py` stores each case's facts with the rule-based extractor (no model call), then sends the
question through the real `POST /chat` route, which recalls memories and asks the model for the reply. A
reply passes if it contains every expected phrase and none of another user's text. Matching is strict
(contractions are expanded, nothing else), and every failed reply is printed in full.

Measured on 2026-11-29 with `claude-haiku-5-5` writing the reply (effort `low`), bge-small for recall. Raw
output: [27 cases](results/answer_haiku55_cases.txt), [24 cases](results/answer_haiku55_cases_extra.txt).

| Set | Offline ceiling (stand-in that repeats the recalled facts) | Haiku 5.5, strict match | Leaks | Model calls (cap) | Input tokens | Output tokens | Cost at list price |
|---|---|---|---|---|---|---|---|
| original, 27 cases | 26/27 | **26/27** | 0 | 27 (30) | 2,628 | 515 | $0.0005 |
| harder, 24 cases | 24/24 | **23/24** | 0 | 24 (30) | 2,485 | 525 | $0.0005 |

Both misses, read by hand:
- `implicit-fact`: the rule-based extractor stored nothing for "Honestly, Pune has been home for five years now.", so the model was given
  no facts and replied "I don't know. I don't have any remembered facts about you yet". That is the extractor's
  known gap, and the reply did what the system prompt asks instead of guessing.
- `rank2-avoid`: the reply was "Based on what I remember, the user avoids eggs." It is correct; it fails only
  the strict phrase "not eat eggs". It is counted as a fail in the table anyway.

The key was entered in the user's own terminal and never written to a file. Cost uses the same list price as the
extractor run above; it is not read from an invoice.

### Public benchmark: LoCoMo retrieval

[LoCoMo](https://github.com/snap-research/locomo) (Maharana et al., ACL 2024) has 10 long two-person
conversations (5,882 turns) and 1,986 questions, each labelled with the turns that hold its answer.
`evals/locomo_retrieval.py` stores every turn through the normal `add()` path, one user per conversation
(the speaker's name is kept, and a shared photo's caption is appended), then asks each question through
`search()`. The score is evidence recall@k: the share of a question's answer-bearing turns found in the top k,
averaged over questions. That is the same measure as LoCoMo's own RAG evaluation.

Measured on 2026-11-29 (Intel i5-11320H, Python 3.12, in-process Qdrant). Raw output:
[hash](results/locomo_retrieval_hash.txt), [bge-small](results/locomo_retrieval_fastembed.txt).

| Category | Questions | Hash recall@5 | Hash recall@10 | bge-small recall@5 | bge-small recall@10 |
|---|---|---|---|---|---|
| 1 (multi-hop) | 282 | 0.073 | 0.117 | 0.280 | 0.387 |
| 2 | 321 | 0.253 | 0.330 | 0.613 | 0.679 |
| 3 | 92 | 0.059 | 0.086 | 0.262 | 0.318 |
| 4 | 841 | 0.298 | 0.391 | 0.531 | 0.636 |
| **all (1-4)** | **1,536** | **0.233** | **0.310** | **0.486** | **0.580** |

- At least one evidence turn was in the top 5 for 54.5% of questions with bge-small (26.3% with hash).
- Isolation held at scale: 0 results from another conversation in 1,536 queries over 10 users, with both embedders.
- Multi-hop questions (category 1) are the weakest. Their answers are spread over 3.13 evidence turns on
  average, against 1.06 for category 4, and a single search with the question finds few of them. That is
  where query decomposition or a reranker would go next.
- This measures retrieval only. No model writes an answer, and turns are stored raw rather than as extracted
  facts, so these numbers are **not comparable** with published LoCoMo scores, which are mostly answer accuracy. Answer accuracy is measured separately, [below](#answer-accuracy-with-and-without-memory-locomo-and-longmemeval-s-claude-haiku-5-5).
- Category 5 (adversarial, no answer in the conversation) is left out because it has nothing to retrieve.
  The authors' evaluation code names category 1 (multi-hop) and 5 (adversarial) but not 2-4 individually, so
  those are shown by number. 3 evidence labels in the dataset could not be parsed, which removed 4 questions.
- Search latency per question, bge-small, including embedding the question: **p50 9.9 ms / p95 23.6 ms on a
  Qdrant server** (`qdrant/qdrant:v1.20.0` in Docker on the same laptop, `--qdrant-url`), against p50 90 ms /
  p95 114 ms with in-process Qdrant, which compares the question with every stored turn. Recall was identical
  to three decimals in both setups ([raw](results/locomo_retrieval_fastembed_qdrant_server.txt)). The hash
  baseline in-process took p50 74 ms / p95 94 ms. The server run used its own throwaway collection and deleted it.
- The dataset (CC BY-NC 4.0) is not in this repo; the download command is at the top of the script.

#### Second-stage reranking (opt-in, `RERANKER=minilm`)

`app/rerank.py` can re-order the top 50 embedding results with a cross-encoder
(`Xenova/ms-marco-MiniLM-L-6-v2`, about 80 MB), which reads the question and each memory together.
Measured on 2026-11-29, same machine, in-process Qdrant, so compare its latency with the 90 ms in-process figure, not the server one ([raw output](results/locomo_retrieval_fastembed_minilm.txt)):

| LoCoMo, bge-small | recall@1 | recall@5 | recall@10 | multi-hop recall@5 | search p50 / p95 |
|---|---|---|---|---|---|
| embedding only | 0.244 | 0.486 | 0.580 | 0.280 | 90 / 114 ms |
| + reranker | **0.443** | **0.655** | **0.710** | **0.416** | 611 / 881 ms |

It is **off by default** because it is a trade-off, not a free upgrade:

- On this repo's own eval sets it is slightly **worse**: 25/27 instead of 26/27, and 22/24 instead of 23/24
  ([raw](results/evals_cases_fastembed_minilm.txt), [raw](results/evals_cases_extra_fastembed_minilm.txt)).
  Both new misses need one step of inference: for "Can the user eat chicken?" it ranked "User loves spicy food"
  above "User is vegetarian", and for "What should I call the user?" it ranked "User works as a tailor" above
  "User's name is Ishaan". A model trained on web search passages favours the memory that shares the topic.
- Search gets about 7 times slower on a laptop CPU.
- So it fits long raw conversation logs, where LoCoMo shows a large gain, better than a small set of short
  extracted facts. Turn it on with `RERANKER=minilm` (needs the `[local]` extra); `python evals/run_evals.py
  --reranker minilm` and `python evals/locomo_retrieval.py --reranker minilm` measure it.


### Public benchmark: LongMemEval retrieval

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025; MIT licence on its Hugging Face card) has 500
questions across five memory abilities (information extraction, multi-session reasoning, temporal reasoning,
knowledge updates, abstention). Each question comes with its own long chat history in which the evidence is buried; in
LongMemEval-S that is about 48 sessions and 115k tokens. Evidence turns are flagged `has_answer`.

`evals/longmemeval_retrieval.py` follows the authors' own retrieval protocol (their `run_retrieval.py` and
`eval_utils.py`): only the user's turns are indexed, either one document per turn or one per session; a question is
scored on `recall_any@k` (any evidence found), `recall_all@k` (all evidence found) and nDCG@k; turn-level results can
also be scored per session (their `turn2session`); abstention questions and questions with no evidence in a user turn
are not scored, which leaves **419 of 500**. The metric functions were checked against the authors' code on 30,000
random comparisons with 0 mismatches. Each question gets its own private in-memory store, every document goes through
the normal `add()` path with a unique key (so near-duplicate merging cannot change the ranking), and text is cut to the
store's 2,000-character limit (that touches 0.68% of user turns and 1 of the 842 evidence turns).

Measured on 2026-11-29 (Linux container, CPU only, in-process Qdrant; 2,503 s for the real-model run). Raw output:
[hash](results/longmemeval_retrieval_hash.txt), [bge-small](results/longmemeval_retrieval_fastembed.txt). Each cell is
**hash baseline -> bge-small-en-v1.5**; "any" means at least one evidence item is in the top k, "all" means every one is.

| Question type | Questions | Session any@5 | Session all@10 | Turn all@10 | Turn all@50 |
|---|---|---|---|---|---|
| knowledge-update | 72 | 0.958 -> 0.986 | 0.806 -> 0.972 | 0.736 -> 0.972 | 0.889 -> 1.000 |
| multi-session | 121 | 0.843 -> 0.983 | 0.587 -> 0.917 | 0.314 -> 0.653 | 0.636 -> 0.901 |
| single-session-user | 64 | 0.734 -> 0.953 | 0.859 -> 0.984 | 0.844 -> 0.953 | 0.953 -> 0.984 |
| single-session-preference | 30 | 0.467 -> 0.867 | 0.567 -> 0.900 | 0.267 -> 0.767 | 0.733 -> 0.967 |
| temporal-reasoning | 127 | 0.748 -> 0.921 | 0.575 -> 0.921 | 0.386 -> 0.701 | 0.803 -> 0.961 |
| single-session-assistant (only 5 scored) | 5 | 1.000 -> 1.000 | 1.000 -> 1.000 | 0.600 -> 1.000 | 0.800 -> 1.000 |
| **all** | **419** | **0.792 -> 0.952** | **0.666 -> 0.938** | **0.489 -> 0.780** | **0.788 -> 0.955** |

The full files also give recall at 5 and 10, nDCG, and the authors' turn-to-session conversion. How to read this:
- **The real embedding model clearly beats the offline baseline,** most where several pieces of evidence are needed
  (turn-level recall_all@10: 0.489 -> 0.780).
- **The baseline is already decent at session level** (any@5 0.792): LongMemEval-S's filler sessions rarely share the
  question's wording, so a word-overlap match finds the right session often. Do not read the baseline as a weak system.
- **The hard cases are the ones that need several turns.** Turn-level `all@5` is 0.528 for temporal-reasoning and 0.438
  for multi-session, rising to 0.961 and 0.901 at top 50: the evidence is there, but not near the top. That is where a
  reranker, query decomposition or a larger k would go.
- **Knowledge-update here only shows the evidence can be found.** Turns are stored raw with unique keys, so this run does
  **not** exercise the store's replace-a-changed-fact feature. Which value comes first, the new or the old, is measured
  separately: [Changed facts](#changed-facts-does-the-new-value-come-first-recency-aware-ranking-on-by-default).
- **Retrieval only.** No model reads the results or answers, so this is not comparable with published answer-accuracy
  scores. For orientation only: the paper's Table 9 reports, for plain indexing, Recall@5 of 0.634 (BM25), 0.723
  (Contriever) and 0.720 (Stella V5 1.5B) at session level and 0.472, 0.589 and 0.660 at round level. Those are not
  comparable with the figures above: the caption does not name the split (the paper's main retrieval tables use the
  10-times-larger M version), "Recall" is not defined as any-hit or all-hit, and the paper's "round" is not the code's
  "turn". Higher numbers here do not mean a better system.
- **The reranker helps most where several turns are needed** (next section), which is where this list said it would.
- Two questions were checked by hand (the labelled evidence is the right turns and the ranks look sensible), and the
  metric code matches the authors' on 30,000 random comparisons. One run per embedder.
- Reproduce: the download command and `python evals/longmemeval_retrieval.py --embedder fastembed` are at the top of the script.

#### With the opt-in cross-encoder reranker (`RERANKER=minilm`)

Same 419 questions, same code, one extra pass: the top 50 turns (or sessions) from bge-small are re-ordered by the
ms-marco MiniLM cross-encoder, and both orderings are scored in the one run. The embedding half reproduced the earlier
bge-small run exactly (every cell identical), so the comparison is like for like. Raw output:
[results/longmemeval_retrieval_fastembed_minilm.txt](results/longmemeval_retrieval_fastembed_minilm.txt). Each cell is
**bge-small -> bge-small + reranker**. Run time was 4,283 s against 2,503 s, about 1.7 times as long overall.

| Question type | Questions | Session all@5 | Session all@10 | Turn all@5 | Turn all@10 | Turn all@50 |
|---|---|---|---|---|---|---|
| knowledge-update | 72 | 0.944 -> 1.000 | 0.972 -> 1.000 | 0.736 -> 0.958 | 0.972 -> 1.000 | 1.000 -> 1.000 |
| multi-session | 121 | 0.802 -> 0.926 | 0.917 -> 0.975 | 0.438 -> 0.678 | 0.653 -> 0.785 | 0.901 -> 0.901 |
| single-session-user | 64 | 0.953 -> 1.000 | 0.984 -> 1.000 | 0.922 -> 0.984 | 0.953 -> 0.984 | 0.984 -> 0.984 |
| single-session-preference | 30 | 0.867 -> 0.833 | 0.900 -> 0.933 | 0.667 -> 0.600 | 0.767 -> 0.800 | 0.967 -> 0.967 |
| temporal-reasoning | 127 | 0.803 -> 0.890 | 0.921 -> 0.953 | 0.528 -> 0.740 | 0.701 -> 0.819 | 0.961 -> 0.961 |
| single-session-assistant (only 5 scored) | 5 | 1.000 -> 1.000 | 1.000 -> 1.000 | 1.000 -> 0.800 | 1.000 -> 0.800 | 1.000 -> 1.000 |
| **all** | **419** | **0.857 -> 0.933** | **0.938 -> 0.974** | **0.613 -> 0.788** | **0.780 -> 0.864** | **0.955 -> 0.955** |

- **It helps overall and most on the multi-turn questions:** turn-level all@5 0.438 -> 0.678 (multi-session) and
  0.528 -> 0.740 (temporal-reasoning).
- **It is not better everywhere.** On single-session-preference (30 questions) session all@5 and turn all@5 went down
  (0.867 -> 0.833, 0.667 -> 0.600), and on single-session-assistant (5 questions, so one question is 20 points) turn
  all@5 fell from 1.000 to 0.800. These categories are small, so treat those drops as a warning, not as an estimate.
- **Turn-level all@50 is unchanged by construction:** the reranker only re-orders the 50 candidates, so it cannot find
  evidence that was not already in them. The 0.955 ceiling there is what a better first stage would have to raise.
- **Cost:** about 4 more seconds per question on CPU (50 candidates scored per question), which is why it stays off by
  default. One run per setting; retrieval only, as above.

### Hybrid search: embedding + BM25 keywords (now the default for new collections)

A new collection stores two vectors per memory: the embedding, and a BM25 keyword vector (`app/sparse.py`: the term
frequency part is computed in the app, Qdrant applies the IDF). `search()` takes the best 50 by embedding and the best
50 by keywords, **each filtered to the user**, and merges the two lists with reciprocal rank fusion (RRF), which uses
only the ranks, so the two kinds of score never need to be put on one scale. `RETRIEVAL=dense` keeps embedding search
only. A collection created by an earlier version has no keyword vectors; it keeps working in dense mode and the server
logs one warning saying how to switch.

Why: an embedding finds paraphrases but can rank a memory that shares the topic above the one that shares the exact
name, date or place; keywords do the opposite. The rule set before measuring: make it the default only if it beats
embedding-only recall@5 on **both** public benchmarks and loses no case on this repo's own eval sets. It met all three.

**LoCoMo** (1,536 questions, bge-small, in-process Qdrant, laptop CPU; the first three rows were run within half an
hour of each other on 2026-11-30, and hybrid + reranker on 2026-12-04; raw:
[dense re-check](results/locomo_retrieval_fastembed_dense_recheck.txt), [keywords](results/locomo_retrieval_fastembed_sparse.txt),
[hybrid](results/locomo_retrieval_fastembed_hybrid.txt), [hybrid + reranker](results/locomo_retrieval_fastembed_hybrid_minilm.txt)):

| LoCoMo, bge-small | recall@1 | recall@5 | recall@10 | multi-hop recall@5 | search p50 / p95 |
|---|---|---|---|---|---|
| embedding only | 0.244 | 0.486 | 0.580 | 0.280 | 66 / 78 ms |
| keywords only (BM25) | 0.279 | 0.489 | 0.569 | 0.195 | 81 / 119 ms |
| **hybrid** | **0.285** | **0.561** | **0.649** | **0.287** | 193 / 617 ms |
| hybrid + reranker | 0.464 | 0.678 | 0.740 | 0.420 | 1,026 / 2,133 ms |

For comparison, embedding + reranker measured 0.443 / 0.655 / 0.710 (multi-hop 0.416) and p50 611 ms on 2026-11-29.
With the reranker on, hybrid search takes about a second per search on a laptop CPU.

**LongMemEval-S** (419 scored questions, all five rankings scored in one pass over the same stored documents; the
embedding-only and embedding + reranker rows reproduced the earlier runs exactly; raw:
[results/longmemeval_retrieval_fastembed_hybrid_minilm.txt](results/longmemeval_retrieval_fastembed_hybrid_minilm.txt)):

| LongMemEval-S, bge-small | Session any@5 | Session all@5 | Session all@10 | Turn any@5 | Turn all@5 | Turn all@10 | Turn all@50 |
|---|---|---|---|---|---|---|---|
| embedding only | 0.952 | 0.857 | 0.938 | 0.876 | 0.613 | 0.780 | 0.955 |
| keywords only (BM25) | 0.955 | 0.845 | 0.914 | 0.874 | 0.649 | 0.773 | 0.885 |
| **hybrid** | **0.981** | **0.907** | **0.962** | **0.916** | **0.716** | **0.838** | **0.981** |
| embedding + reranker | 0.971 | 0.933 | 0.974 | 0.947 | 0.788 | 0.864 | 0.955 |
| hybrid + reranker | 0.971 | 0.933 | 0.974 | 0.955 | 0.797 | 0.883 | 0.981 |

**This repo's own eval sets:** 26/27 and 23/24 with hybrid, the same per case as embedding only
([raw](results/evals_cases_fastembed_hybrid.txt), [raw](results/evals_cases_extra_fastembed_hybrid.txt)).

How to read this:
- **Neither list alone is much better; together they are.** Keywords alone tie the embedding on LoCoMo recall@5
  (0.489 against 0.486) but are far worse on multi-hop (0.195 against 0.280); fused, recall@5 is 0.561. On
  LongMemEval-S, turn-level all@5 goes from 0.613 to 0.716.
- **It raises the ceiling the reranker could not.** Turn-level all@50 on LongMemEval-S goes from 0.955 to 0.981: the
  reranker only re-orders the first stage's 50 candidates, and hybrid puts more of the evidence into those 50.
- **Not better everywhere.** On LongMemEval-S single-session-preference (30 questions) turn-level all@5 fell from 0.667
  to 0.633 and any@5 from 0.800 to 0.767; session level rose. On LoCoMo multi-hop, recall@10 fell from 0.387 to 0.375
  while recall@5 rose slightly.
- **With the reranker on, hybrid adds little:** LongMemEval-S session level is identical and turn all@5 is 0.797
  against 0.788; LoCoMo recall@5 is 0.678 against 0.655.
- **Cost: slower search.** Two queries and a fusion instead of one: p50 193 ms against 66 ms, p95 617 ms against 78 ms
  on a laptop CPU with in-process Qdrant (one run each). Storage grows by one small sparse vector per memory.
- **Cost: keyword scores depend slightly on other users.** Qdrant computes the IDF (how rare a word is) over the whole
  collection, so the words in other users' memories shift a user's keyword scores. No other user's memory is ever
  returned (both lists are filtered, 0 leaks on LoCoMo, tested through the API, MCP and a real Qdrant server), but
  someone who could run many searches and watch the scores could in principle learn whether a rare word is common in
  the collection. See [DESIGN.md](docs/DESIGN.md#decisions-and-their-costs).
- One run per setting; retrieval only, as above. Reproduce: `python evals/locomo_retrieval.py --embedder fastembed
  --retrieval hybrid` and `python evals/longmemeval_retrieval.py --embedder fastembed --hybrid --reranker minilm
  --checkpoint run.jsonl` (the checkpoint lets a run that takes hours resume after an interruption).

### Changed facts: does the new value come first? (recency-aware ranking, on by default)

A fact with a key is replaced in place, so the two values never compete. Most facts have no key ("my 5K personal best
is 27:12", weeks later "25:50"), so the store keeps both, and search ranks them by match alone. LongMemEval-S has 78
knowledge-update questions where the user said the same thing twice with a different value; the dataset flags both
turns, and the sessions are dated, so the new and the old evidence can be told apart. 70 can be scored this way (6
are abstention questions, 2 have no old evidence flagged). `evals/longmemeval_updates.py` asks, per question:
**new first** (the best new-evidence turn ranks above every old one) and **old only@5** (the top 5 holds the old value
and not the new one: a reader of the top 5 sees only an outdated value; lower is better).

**Recency-aware ranking** re-orders only the top 20 results: each gets a freshness from 0 (oldest of the 20) to 1
(newest), and they are sorted by `position - 3 * freshness`, so a memory moves up at most 3 places for being newer and
never past anything outside the top 20. The method, its two parameters and the rule for making it the default were
committed before it was run: [docs/decisions/recency-ranking-rule.md](docs/decisions/recency-ranking-rule.md).

| LongMemEval-S knowledge updates (70), bge-small | new first | new@1 | new@5 | old only@1 | old only@5 |
|---|---|---|---|---|---|
| embedding only | 0.429 | 0.257 | 0.771 | 0.286 | 0.200 |
| keywords only (BM25) | 0.514 | 0.271 | 0.914 | 0.386 | 0.071 |
| hybrid (the default) | 0.471 | 0.286 | 0.929 | 0.300 | 0.057 |
| embedding + recency | 0.657 | 0.386 | 0.857 | 0.157 | 0.086 |
| **hybrid + recency** | **0.729** | **0.500** | 0.929 | **0.100** | 0.057 |

([raw](results/longmemeval_updates_fastembed.txt)). With today's default, the outdated value comes first in more than
half of these questions; with recency it comes first in about a quarter.

**The rule, and how it came out** (all with bge-small and hybrid search, one run each):

| Condition for making it the default | Result | |
|---|---|---|
| 1. Knowledge updates: new first rises by at least 0.05, old only@5 does not rise | 0.471 -> 0.729, 0.057 -> 0.057 | met |
| 2. Every other LongMemEval-S type and all questions: turn and session all@5 drop by at most 0.02 | largest drop 0.016 (multi-session turn all@5 0.512 -> 0.496); all questions turn all@5 0.716 -> 0.711, session all@5 0.907 -> 0.905 | met |
| 3. LoCoMo recall@5 drops by at most 0.01 | 0.561 -> 0.558 (but recall@1 0.285 -> 0.247) | met |
| 4. The repo's own eval sets lose no case | **26/27 -> 24/27, 23/24 -> 16/24** | **failed** |

**So the first version shipped off by default.** Why the own sets failed: their facts are all written in one message,
a few microseconds apart, so "newer" only meant "later in the sentence", and recency promoted whichever fact came
last ([raw](results/evals_cases_fastembed_hybrid_recency.txt), [raw](results/evals_cases_extra_fastembed_hybrid_recency.txt)).

**Second version: one timestamp per message.** A reader of the write-up (reidmarlow, on dev.to) suggested giving all
facts from one message the same time. `POST /chat` and the eval now read the clock once per message, so facts said
together tie, and ties keep the search order. Nothing else changed (same window, weight and tie rule). A new rule,
committed before the change was run ([docs/decisions/recency-per-message-rule.md](docs/decisions/recency-per-message-rule.md)),
used the same four conditions:

| Condition | Result | |
|---|---|---|
| 1. Knowledge updates | 0.471 -> 0.729, old only@5 0.057 -> 0.057 | met |
| 2. Other LongMemEval-S types | largest drop 0.016 | met |
| 3. LoCoMo recall@5 | 0.561 -> 0.558 | met |
| 4. Own eval sets | **26/27 and 23/24**, the same failing case as without recency | **met** |

**So recency is on by default** (`RECENCY=0` turns it off). Conditions 1-3 came out exactly as in the first run, as
expected: the benchmarks already stored one timestamp per turn, and each turn is one message
([raw](results/longmemeval_updates_fastembed_per_message.txt),
[raw](results/longmemeval_retrieval_fastembed_hybrid_recency_per_message.txt),
[raw](results/locomo_retrieval_fastembed_hybrid_recency_per_message.txt),
[raw](results/evals_cases_fastembed_hybrid_recency_per_message.txt),
[raw](results/evals_cases_extra_fastembed_hybrid_recency_per_message.txt)). What it still costs: LoCoMo recall@1 falls
from 0.285 to 0.247, because separate turns seconds apart do compete there. And a keyless fact changed twice inside
one message ("27 minutes, no, 25") is a tie, so search order decides, not recency (a test records this). The window
and weight were never tuned; both rules and both results are kept.

Raw LoCoMo: [hybrid](results/locomo_retrieval_fastembed_hybrid_rerun.txt) (reproduces the earlier hybrid run exactly),
[hybrid + recency](results/locomo_retrieval_fastembed_hybrid_recency.txt). Raw LongMemEval-S:
[results/longmemeval_retrieval_fastembed_hybrid_recency.txt](results/longmemeval_retrieval_fastembed_hybrid_recency.txt).
Limits: retrieval only (nothing checks that a model's answer uses the new value), eval timestamps are each session's
date plus one second per turn, and keyed facts are not tested here because they never compete. Reproduce:
`python evals/longmemeval_updates.py --embedder fastembed`, `python evals/locomo_retrieval.py --embedder fastembed
--retrieval hybrid --recency`, `python evals/run_evals.py --embedder fastembed --retrieval hybrid --recency`.

### Answer accuracy with and without memory (LoCoMo and LongMemEval-S, `claude-haiku-5-5`)

The retrieval runs above show the evidence comes back. This run checks whether a model then **answers correctly**.
`evals/answer_accuracy.py` asks `claude-haiku-5-5` (effort `low`) each question three ways:

- **none:** the question alone, no memory;
- **memory:** the question plus the top 10 memories from this repo's store (bge-small), each with its session date;
- **rerank:** the same, but the top 50 re-ordered by the opt-in MiniLM reranker before taking 10.

The answer is graded by `claude-haiku-5-5` as judge. The judge is shown the question, the gold answer and the
response, writes one sentence comparing them, then `Verdict: yes` or `Verdict: no`. Retrieval reuses the
LoCoMo and LongMemEval retrieval code above unchanged. Questions are a stratified sample with a fixed seed (0).
Every call is counted against a hard cap on both calls and dollars, and cost is computed from the token counts
at list price ($0.10 per million input tokens, $0.50 per million output).

Measured on 2026-11-29 (Windows laptop, CPU, in-process Qdrant). The key was never printed or written to a file.

#### LoCoMo: 392 questions (100 per category 1, 2, 4; all 92 of category 3)

Raw output: [summary](results/answer_accuracy_haiku55_locomo.txt), [per question](results/answer_accuracy_haiku55_locomo_raw.jsonl)
(the per-question file holds dataset questions and gold answers, CC BY-NC 4.0, Maharana et al.).

| Category | n | none | memory | rerank | evidence recall@10, memory / rerank | memory hurt / helped |
|---|---|---|---|---|---|---|
| 1 (multi-hop) | 100 | 0.000 | 0.290 | 0.360 | 0.397 / 0.536 | 0 / 29 |
| 2 | 100 | 0.000 | 0.190 | 0.200 | 0.630 / 0.750 | 0 / 19 |
| 3 | 92 | 0.065 | 0.380 | 0.467 | 0.318 / 0.466 | 2 / 31 |
| 4 | 100 | 0.020 | 0.630 | 0.770 | 0.680 / 0.870 | 1 / 62 |
| **all** | **392** | **0.020** | **0.372** | **0.449** | **0.510 / 0.659** | **3 / 141** |

95% Wilson intervals: none 0.010-0.040, memory 0.326-0.421, rerank 0.400-0.498. Mean token F1: 0.034, 0.281, 0.334.
2,352 calls (cap 2,352), 942,264 input + 167,389 output tokens, **$0.178**. 0 failed calls, 0 unparseable verdicts.

#### LongMemEval-S: 130 questions (25 per type; all 5 scorable single-session-assistant)

Raw output: [summary](results/answer_accuracy_haiku55_longmemeval.txt), [per question](results/answer_accuracy_haiku55_longmemeval_raw.jsonl).
The memories are the user's turns only, as in the retrieval run; evidence recall is turn-level within the top 10.

| Question type | n | none | memory | rerank | evidence recall@10, memory / rerank | memory hurt / helped |
|---|---|---|---|---|---|---|
| knowledge-update | 25 | 0.000 | 1.000 | 1.000 | 0.980 / 1.000 | 0 / 25 |
| multi-session | 25 | 0.000 | 0.680 | 0.840 | 0.774 / 0.941 | 0 / 17 |
| single-session-assistant | 5 | 0.200 | 0.800 | 0.800 | 1.000 / 0.800 | 0 / 3 |
| single-session-preference | 25 | 0.000 | 0.600 | 0.600 | 0.827 / 0.867 | 0 / 15 |
| single-session-user | 25 | 0.000 | 0.960 | 1.000 | 0.960 / 1.000 | 0 / 24 |
| temporal-reasoning | 25 | 0.040 | 0.840 | 0.880 | 0.847 / 0.940 | 0 / 20 |
| **all** | **130** | **0.015** | **0.815** | **0.862** | **0.882 / 0.944** | **0 / 104** |

95% Wilson intervals: none 0.004-0.054, memory 0.740-0.873, rerank 0.792-0.911. Mean token F1: 0.042, 0.439, 0.441.
780 calls (cap 780), 420,000 input + 75,074 output tokens, **$0.080**. 0 failed calls, 0 unparseable verdicts.

#### What this shows, and where memory does not help

- **Memory is what makes the answers possible.** Without it the model got 8 of 392 LoCoMo and 2 of 130 LongMemEval
  questions right, mostly by guessing; with the top 10 memories, 146 and 106; with the reranker, 176 and 112.
- **LoCoMo category 2 barely moves even when the evidence is there.** Accuracy is 0.19 with memory and 0.20 with the
  reranker, though evidence recall is 0.63 and 0.75. With the reranker, 73 of these questions had every evidence turn
  in the top 10 and only 16 were answered right. In the 3 such misses I checked, the right turn was in context but the
  model either took the date from a similar turn or worked out a relative date ("last Friday") wrongly. Better
  retrieval alone will not fix this.
- **Memory made 3 LoCoMo answers wrong** (and 0 on LongMemEval). In all 3 the no-memory model hedged a guess that
  named the right answer, and with memory it gave a confident wrong one ("smartwatch" for "fitness tracker", "fall"
  for "Christmas", a vague "a book, course, or resource" for "dream interpretation book").
- **The reranker is not better everywhere.** On LoCoMo it turned 55 wrong answers right and 25 right answers wrong.
  On LongMemEval it changed nothing on single-session-preference (0.600 both) and single-session-assistant
  (0.800 both, and its evidence recall there fell from 1.000 to 0.800); its 4 losses there were all preference
  questions, which are graded against a rubric and are the softest grades in this run.
- **When the evidence is retrieved, answers are mostly right; when it is not, they are mostly wrong.** On LoCoMo with
  plain memory: 97/169 right when every evidence turn was in the top 10, 25/150 when none was.

#### A second run of the same setup

Both sets were run a second time by accident: two sessions ran the same command, with the same seed, at the same time on
2026-11-29. The second run is kept as a measure of run-to-run noise. The questions and the retrieved memories are
identical (same ids, same evidence recall); only the model's answers and the judge's verdicts can differ.
Raw output: LoCoMo [summary](results/answer_accuracy_haiku55_locomo_run2.txt), [per question](results/answer_accuracy_haiku55_locomo_run2_raw.jsonl);
LongMemEval-S [summary](results/answer_accuracy_haiku55_longmemeval_run2.txt), [per question](results/answer_accuracy_haiku55_longmemeval_run2_raw.jsonl)
(the summaries were renamed afterwards, so their last line still names the first run's file).

| Set | Arm | Run 1 | Run 2 | Questions whose verdict differs between runs |
|---|---|---|---|---|
| LoCoMo (392) | none | 0.020 | 0.033 | 9 |
| | memory | 0.372 | 0.355 | 21 |
| | rerank | 0.449 | 0.457 | 21 |
| LongMemEval-S (130) | none | 0.015 | 0.008 | 1 |
| | memory | 0.815 | 0.777 | 7 |
| | rerank | 0.862 | 0.831 | 8 |

- **What holds in both runs:** memory against no memory (0.02-0.03 against 0.36-0.37 on LoCoMo, 0.01-0.02 against
  0.78-0.82 on LongMemEval), rerank above memory overall on both sets, and LoCoMo category 2 low (0.17-0.22).
- **What moves:** 5-6% of verdicts in the memory and rerank arms flip between runs (1-2% with no memory), so
  overall accuracy moved by up to 3.8 points. Memory
  made 5 LoCoMo answers wrong in run 2 (3 in run 1). On single-session-preference, rerank went from equal to memory
  (0.600 both) in run 1 to below it (0.480 against 0.520) in run 2, so that difference is noise at n=25.
- Run 2 cost: 3,132 calls, $0.257 (LoCoMo $0.177, LongMemEval $0.080).

#### Limits

- **Sample size:** 392 + 130 questions, not the full sets. Single-session-assistant has 5 questions, so one question
  is 20 points. Differences of a few points between memory and rerank are inside the intervals above.
- **Two runs** of each, both at effort `low`, seed 0 (see above). Two runs show the noise is a few points; they are
  too few to put an interval on it.
- **The judge is `claude-haiku-5-5`, the same model that answered,** not the GPT-4o judge the LongMemEval authors use.
  Its prompt is written here, following the authors' per-type rules (off-by-one allowed on day counts for temporal
  questions, the updated answer accepted for knowledge updates, a rubric for preferences). No human graded these
  answers; I read about 20 judge reasons by hand as a spot check, which does not measure how often the judge is wrong.
- **The judge format was chosen from one case.** In the first 10-question dry run, a bare yes/no judge marked a correct
  answer wrong 3 times out of 3 at effort `low`; asking for one sentence of reasoning before `Verdict: yes/no` fixed
  that case 3 of 3 ([diagnosis](results/answer_accuracy_haiku55_judge_diag.txt)). Both dry runs are kept
  ([first](results/answer_accuracy_haiku55_dryrun1.txt), [second](results/answer_accuracy_haiku55_dryrun2.txt)).
- **Left out:** LoCoMo category 5 (adversarial) and LongMemEval abstention questions, so refusing to answer is not
  tested. LongMemEval questions with no evidence in a user turn are left out, as in the retrieval run.
- **Not comparable with published scores.** Different judge, a sample, raw turns stored instead of extracted facts,
  k=10 and a short-answer prompt. Read these as with-versus-without memory in this repo, not as a leaderboard entry.
- Total spend for everything in this section, including both dry runs, the judge diagnosis and the second run:
  about **$0.53**.
- Reproduce: `LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-5-5 LLM_EFFORT=low python evals/answer_accuracy.py
  --locomo-per-category 100 --reranker minilm --max-calls 2352 --max-usd 0.60` (and `--longmemeval-per-type 25
  --max-calls 780` for the second set). `ANTHROPIC_BASE_URL` must be unset; the script refuses to start otherwise.

## Roadmap

- [x] Run the evals with a real embedding model and record the numbers (see Evaluation).
- [x] Run the evals with `--extractor llm` and record the real numbers (2026-11-28, `claude-haiku-5-5`: 27/27 and 23/24, see Evaluation).
- [x] Let the LLM extractor assign keys, so it can trigger replacement too (keys limited to a fixed list).
- [x] Add a memory-update path (a changed fact replaces the old one).
- [x] Build the image and run it against a real Qdrant server (2026-11-27, including `docker compose up` via `scripts/compose_smoke.sh`).
- [x] MCP server (`remember`, `recall`, `forget`) with an opt-in HTTP mode, bearer auth and user pinning.
- [x] Measure retrieval on a public benchmark (LoCoMo, 2026-11-29; see Evaluation).
- [x] Run the chat reply path against the real Claude API, end to end (2026-11-29: 26/27 and 23/24, 0 leaks).
- [x] Opt-in reranker, measured both ways: +0.169 recall@5 on LoCoMo, -1 case on each own eval set.
- [x] Hybrid search (embedding + BM25, RRF), measured on both benchmarks and made the default for new collections.
- [x] Confirm the MCP server inside Claude Desktop (2026-11-29, Windows Store build, Qdrant server: a fact stored in one chat was recalled in a new chat; one manual run).
- [x] Measure answer accuracy with and without memory on LoCoMo and LongMemEval-S (2026-11-29, `claude-haiku-5-5`, two runs on a sample).
- [x] Measure which value comes first when a fact changes (LongMemEval-S knowledge updates) and add opt-in recency-aware ranking, decided by a rule written first.
- [x] Deploy a public demo: [memory-assistant-demo.onrender.com](https://memory-assistant-demo.onrender.com) (2026-12-05, Render free plan, demo mode).

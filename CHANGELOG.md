# Changelog

All notable changes. Numbers are measured and tied to raw files in [`results/`](results) or to a command in the
[README](README.md); where something was run once or by hand, it says so.

## Unreleased

### Changed
- `opentelemetry-api` may now be 1.46.x (cap raised to below 1.47, PR #53): FastAPI 0.168.0 works with 1.46.1, so the
  TypeError that made us cap it below 1.46 is gone. All 5 CI jobs passed with those versions.

## 0.4.1 - 2026-12-11

Notes: [docs/release-notes/v0.4.1.md](docs/release-notes/v0.4.1.md).

### Changed
- **Recency-aware ranking is now on by default** (`RECENCY=0` turns it off). Facts extracted from one chat message
  now share one timestamp, so recency can no longer order them by their position in the sentence (suggested by a
  reader of the write-up). Under a rule committed before the run
  (`docs/decisions/recency-per-message-rule.md`), all four conditions held: knowledge updates 0.471 -> 0.729, largest
  other LongMemEval-S drop 0.016, LoCoMo recall@5 0.561 -> 0.558, own sets 26/27 and 23/24 (the first version lost
  cases: 24/27 and 16/24). LoCoMo recall@1 still falls 0.285 -> 0.247. `MemoryStore(recency=...)` stays off unless
  asked for; the server default comes from `RECENCY`.

### Fixed
- Recency compared stored times as text, so times with different UTC offsets could sort out of order. Times are now
  stored in UTC and compared as times.
- The MCP server keeps recency off unless `RECENCY=1`: assistants store facts with quick separate `remember` calls,
  which one timestamp per chat message does not cover, and that path was not measured.

## 0.4.0 - 2026-12-06

Notes: [docs/release-notes/v0.4.0.md](docs/release-notes/v0.4.0.md). The last feature release; maintenance mode from here.

### Added (retrieval)
- **Measured which value comes first when a fact changes**: `evals/longmemeval_updates.py` splits the evidence of
  LongMemEval-S knowledge-update questions into new and old by session date. With hybrid search the new value ranks
  first in 0.471 of 70 questions.
- **Opt-in recency-aware ranking** (`RECENCY=1`, `MemoryStore(recency=True)`, `search(recency=...)`): within the top
  20, a newer memory moves up at most 3 places. New value first 0.471 -> 0.729. Off by default under a rule written
  before the run, because it lost cases on the repo's own eval sets (26/27 -> 24/27, 23/24 -> 16/24).
- `MemoryStore.add(created_at=...)` (timezone-aware), so evals can store dated conversations; LoCoMo and LongMemEval
  runs now pass each turn's session date. `--recency` on `run_evals.py`, `locomo_retrieval.py` and
  `longmemeval_retrieval.py`.

### Added (security)
- Dependabot (`.github/dependabot.yml`): weekly update PRs for Python packages, GitHub Actions and the three
  Docker base images; each runs the full CI before it can be merged.
- **Per-user access keys** (`USER_KEYS=user_id:key,...`): a request with a user's key may only touch that user;
  any other `user_id` gets 403 on every route before the store is read or written. `API_KEY` still works for any
  user. A malformed value, a repeated key, a key shorter than 16 characters or one equal to `API_KEY` stops the
  server at start; demo mode refuses it. REST API only: MCP over HTTP still has one key.

### Changed
- The rule-based extractor understands more everyday sentences: moves ("I moved to Delhi", "I'm based in Mumbai") now
  replace where the user lives; "I now work at", "I started working at", "I'm working as" replace the job or
  employer; "Call me" and "I'm called" set the name; plus "I've got", "I can't eat", "I speak", "I study at". Sentences
  joined with "and"/"but" are split into separate facts (before, "I like tea and I live in Pune" was stored as one
  garbled fact and the city was not recognised). Leading or trailing "now" is dropped, and attribute keys hold only
  letters, digits and underscores. Both eval sets score the same as before, with the same failing cases (26/27 and
  23/24 with bge-small; 17/27 and 12/24 with the hash baseline). "I'm a teacher" is still not treated as a job, on
  purpose: "I'm a vegetarian" looks the same to a rule.

### Added
- **Public demo mode** (`DEMO=1`): a page at `/` with a privacy banner and a random user id per browser; refuses to
  start with an `API_KEY`; memories older than `DEMO_RETENTION_HOURS` (24) are deleted, and new messages get 503 once
  `DEMO_MAX_MEMORIES` (5000) are stored. Off by default.
- `render.yaml` and `deploy/render/Dockerfile`: the demo on Render's free plan, built from this repository (about
  280 MB of memory at peak, measured on a laptop). `deploy/hf-space/`: the same demo as a Hugging Face Space, which
  needs a PRO account for Docker Spaces. The `docker` CI job builds both images from the commit under test and uses
  them end to end with `scripts/demo_smoke.sh` (page, store, recall, isolation, forget, non-root user).
- `TRUST_PROXY_HOPS`: rate-limit each visitor behind a proxy, using only the addresses the proxies appended. Render
  needs 3 (measured live with `SHOW_CLIENT_ADDRESS=1`, a diagnostic route that is off by default): with 1, no visitor
  was ever limited.
- **Live demo** at https://memory-assistant-demo.onrender.com (deployed 2026-12-05): `scripts/demo_smoke.sh` passed
  against it, and the rate limit allowed 30 requests per minute per visitor, then 429, even with forged
  `X-Forwarded-For` headers. Linked from the README; DEPLOY.md and DESIGN.md no longer say nothing is deployed.

## 0.3.0 - 2026-12-04

### Added
- **Hybrid search** (embedding + BM25 keywords, fused by rank): LoCoMo recall@5 0.486 -> 0.561; LongMemEval-S turn-level
  all@5 0.613 -> 0.716 and session-level all@5 0.857 -> 0.907; own eval sets unchanged (26/27, 23/24). One run each.
- `RETRIEVAL` setting (`auto`, `hybrid`, `dense`); `--retrieval` on the LoCoMo and own-set evals, `--hybrid` on LongMemEval.
- `--checkpoint` on the LongMemEval eval: each question is saved as it is scored, so a run of several hours resumes after
  an interruption with the same report.

### Changed
- **Hybrid is now the default for new collections.** Search is slower (p50 66 -> 193 ms on a laptop CPU), and keyword
  scores use word statistics from the whole collection (see docs/DESIGN.md). Existing collections keep dense search
  and log a warning; set `RETRIEVAL=dense` to keep the old behaviour everywhere.

### Fixed
- The LongMemEval eval crashed on Windows reading the dataset (the default text encoding there is not UTF-8); it now
  reads and writes UTF-8 explicitly.
- `opentelemetry-api` is capped below 1.46: 1.46.0 made `get_logger()` keyword-only, and FastAPI 0.165.1 still calls it
  positionally, so every request failed. The cap comes off once FastAPI is fixed.

## 0.2.0 - 2026-11-29

### Added
- **MCP server** (`remember`, `recall`, `forget`) over stdio, and an opt-in HTTP mode that refuses to start without
  `MCP_API_KEY`, checks the bearer token in constant time, and can pin every call to one user with `MCP_USER_ID`.
- **Claude Desktop connection:** `scripts/connect_claude_desktop.py` checks the server the way Desktop will start it,
  then merges a `memory-assistant` entry into the config (with a backup, refusing invalid JSON, finding the right file
  on a Microsoft Store install). Confirmed by one manual run on Windows: a fact stored in one chat was recalled in a new chat.
- **Storage modes:** in-memory, an on-disk folder (`QDRANT_PATH`, single process) and a Qdrant server (`QDRANT_URL`).
- **LLM fact extractor** and a **chat reply path** measured with the real Claude API (`claude-haiku-5-5`): 27/27 and 23/24
  for extraction; 26/27 and 23/24 for the end-to-end reply with 0 answers leaking another user's data. Calls are capped and
  counted, and cost is computed from token counts (about $0.005 in all).
- **Public benchmark:** LoCoMo retrieval (1,536 questions, 10 users): evidence recall@5 0.486 with bge-small against 0.233
  for the offline baseline, 0 cross-user results.
- **Second public benchmark:** LongMemEval-S retrieval (419 scored questions, the authors' protocol, metric code checked against theirs):
  session-level recall_all@10 0.938 with bge-small against 0.666 for the offline baseline; retrieval only.
  With the opt-in reranker: session recall_all@10 0.974 and turn-level recall_all@5 0.788 (from 0.613), but lower on the
  small preference and assistant categories (see README).
- **Opt-in reranker** (`RERANKER=minilm`): recall@5 0.655 on LoCoMo, slightly worse on this repo's own short-fact sets
  (25/27 and 22/24 against 26/27 and 23/24) and about 7 times slower, so it is off by default.
- **A harder second eval set** (24 cases, written and committed before they were run) and `docs/DESIGN.md`.
- **CI:** a real Qdrant server job, a Docker build job and a full Docker Compose job, plus gates on both offline eval sets.
- Offline demo `examples/demo.py` (its output is guarded by a test), MIT licence, `SECURITY.md`, `CONTRIBUTING.md`.
- **Answer accuracy with and without memory** (`evals/answer_accuracy.py`), `claude-haiku-5-5` answering and
  judging, top 10 memories from bge-small, first run on a stratified sample: LoCoMo (392 questions) 0.020 with no
  memory, 0.372 with memory, 0.449 with the reranker; LongMemEval-S (130) 0.015, 0.815, 0.862. 3,132 calls,
  $0.257 from token counts (about $0.27 with the two 10-question dry runs and a judge check). Memory made 3 LoCoMo
  answers wrong; LoCoMo category 2 stays at 0.19-0.20 even when the evidence is retrieved. Raw output in `results/`.
  Calls and dollars are capped, and the script refuses to start with `ANTHROPIC_BASE_URL` set.
- **A second run of the same answer-accuracy setup** (same questions and retrieved memories): LoCoMo 0.033, 0.355,
  0.457; LongMemEval-S 0.008, 0.777, 0.831. 5-6% of memory and rerank verdicts differ between the runs, so overall accuracy
  moved by up to 3.8 points; the reranker's tie with memory on preference questions became a loss (0.480 against
  0.520). $0.257; about $0.53 for the whole section.

### Fixed
- Importing the web module built the app and opened the store, so the MCP server opened an on-disk folder twice in one
  process; the app is now created on first lookup.
- The eval's "calls planned" line counted the wrong case file when `--cases` was used.
- On a Microsoft Store install of Claude Desktop the connect script now uses the config file Desktop actually reads.

### Known limits
- The two eval sets are small and synthetic (51 cases); LoCoMo here measures retrieval only and is not comparable with
  published answer-accuracy scores.
- Not deployed; no TLS, per-user keys or MCP rate limit (see [DEPLOY.md](DEPLOY.md)).
- The Claude Desktop confirmation is one manual run on one machine.
- Answer accuracy: two runs, a sample, the same model as judge, no human grading; refusal questions left out. Not comparable with
  published scores.

## 0.1.0

First version: per-user memory on Qdrant behind a FastAPI service (fact replacement, rate limit, API key), an offline
evaluation suite, and a Docker setup.

# Design notes

Why Memory Assistant is built the way it is: the decisions, what each one costs, and the evidence behind it.
Numbers come from the raw files in [`results/`](../results) and are repeated in the [README](../README.md);
none of them is read from an invoice or a leaderboard.

## What it is, and what it is not

A per-user long-term memory layer for AI assistants. It stores short facts about each person, finds the
relevant ones for a question, and keeps one person's memories invisible to everyone else. It has three front
doors over the same store: a REST API (`/chat`), an MCP server over stdio, and an MCP server over HTTP with a key.

It is **not** a chatbot, a general RAG system, or a hosted product. The only deployment is a public demo (offline echo,
no persistence, data deleted after 24 hours), and the
evaluations are small, retrieval-only, or two runs on a sample (see "Known limits").

## Shape

```
REST /chat ──┐
MCP stdio  ──┼──►  MemoryStore (app/memory.py)  ──►  Qdrant (in-memory, a folder, or a server)
MCP HTTP   ──┘        │
                      ├─ Embedder (hash baseline | fastembed bge-small)
                      ├─ BM25 keyword vectors (app/sparse.py; hybrid search, the default)
                      └─ optional Reranker (cross-encoder, off by default)
```

One memory is one Qdrant point: the vector is the embedding of the text, and the payload holds `user_id`,
`text`, `created_at`, and optionally `key`, `previous_text` and `updated_at`. `/chat` does three things in
order: recall (search this user's memories), answer (give them to the model as context), remember (extract new
facts from the message and store them). The MCP tools skip the model entirely: the calling assistant decides
what is worth remembering.

## Decisions and their costs

**1. Isolation by a filter on every call, in one shared collection.**
Every read, write and delete filters on `user_id`. *Why:* one collection is simple to run and back up.
*Cost:* the guarantee depends on never forgetting the filter; a collection per user would isolate harder but
costs more to operate. *Evidence:* isolation is tested through the REST API, the store, the MCP tools, HTTP
mode and a real Qdrant server, and held with 0 results from another user in 1,536 LoCoMo queries over 10 users
with both embedders.

**2. A fact with a key replaces the old value in place.**
"I live in Pune" then "I live in Delhi" leaves one memory, with the old text kept as `previous_text` and the
original `created_at`. *Why:* an append-only log would keep returning the stale city. *Cost:* it only works when
the extractor assigns the key; keyless facts (likes, possessions) accumulate, and a keyless fact that is almost
identical (cosine >= 0.97) to an existing one is skipped. The LLM extractor may only use a fixed list of keys,
so a model cannot invent new ones.

**3. A hash embedder as the baseline, a real model as the measured upgrade.**
The hash embedder needs no download, so tests and CI run offline; it is a word-overlap baseline, not a product.
*Evidence:* on the 27 original cases it scores 17/27 against 26/27 for bge-small, and on the ranking cases (right
fact among six, must be top-1) 1/6 against 6/6. On LoCoMo retrieval, recall@5 is 0.233 against 0.486.

**4. Rule-based extraction by default, an LLM extractor as an option.**
Rules are free and predictable but only understand plain first-person sentences ("I live in / moved to ...", "I work
at ...", "Call me ...", several joined with "and"). With `claude-haiku-5-5` the
original 27 cases went from 26/27 to 27/27 (single run, 36 calls, about $0.0017 at list price), including the one
case rules cannot do ("Honestly, Pune has been home for five years now."). On the 24 harder cases both score 23/24.
*Cost:* a model call per message, and non-deterministic output.

**5. The reranker is off by default.**
A cross-encoder re-orders the top 50 results. On LoCoMo it raises recall@5 from 0.486 to 0.655 (recall@1 from 0.244
to 0.443). On this repo's own short-fact cases it is slightly worse (25/27 against 26/27, and 22/24 against 23/24),
and search is about 7 times slower on a laptop CPU (p50 611 ms against 90 ms). *Decision rule:* it fits long raw
conversation logs, not a small set of extracted facts, so it is opt-in (`RERANKER=minilm`) and the trade-off is written down.

**6. Hybrid search (embedding + BM25 keywords) is the default for new collections.**
Each memory also gets a BM25 keyword vector; search takes the best 50 by embedding and the best 50 by keywords, both
filtered to the user, and fuses them by rank (RRF). *Decision rule, set before measuring:* default only if it beats
embedding-only recall@5 on both public benchmarks and loses no own-set case. *Evidence:* LoCoMo recall@5 0.486 ->
0.561; LongMemEval-S turn-level all@5 0.613 -> 0.716 and session-level all@5 0.857 -> 0.907; own sets 26/27 and 23/24,
the same per case. *Costs:* (a) search p50 66 -> 193 ms and p95 78 -> 617 ms on a laptop CPU; (b) Qdrant computes the
keyword IDF over the whole collection, so other users' words shift a user's keyword scores slightly. No other user's
memory is returned, since both lists are filtered, but scores are not fully independent of other users; a deployment
that needs that should use one collection per tenant or `RETRIEVAL=dense`; (c) it is slightly worse on LongMemEval-S
preference questions (turn all@5 0.667 -> 0.633, 30 questions). *Upgrade:* a collection created before this has no
keyword vectors and cannot gain them in place, so the default ("auto") keeps it on dense and logs a warning, while an
explicit `RETRIEVAL=hybrid` on it refuses to start with a message, rather than silently searching half the data.

**7. The MCP server makes no model calls.**
The calling assistant decides what to remember and passes the text in. *Why:* it needs no API key and costs nothing
to run. In HTTP mode it refuses to start without `MCP_API_KEY`, compares the bearer token in constant time, and can
pin every call to one user with `MCP_USER_ID` (the `user_id` argument is then ignored). *Cost:* the tool signature
still requires `user_id`, and one shared key means anyone holding it is the pinned user.

**8. Claude Desktop needs a Qdrant server, not a folder.**
Found on a real Desktop (Windows, 2026-11-29): it started one copy of the server for chat, and its attempts to
start more for other sessions failed because the on-disk folder (`QDRANT_PATH`) allows one process at a time.
So the connect script defaults to a server (`--qdrant-url`), and a copy that finds the folder in use now exits with
one line saying so. A related bug was found by a test: importing the web module built the app, which opened the
store, so the MCP server opened the same folder twice in one process; `app` is now created on first lookup.

**9. How the evaluations are run.**
Cases are written and committed before they are run (the 24 harder cases were), failures stay in the tables,
matching is strict, model calls are capped and counted, and cost is computed from token counts. CI gates the offline
baselines (17/27 and 12/24) so a regression cannot slip in quietly.

**10. Recency-aware ranking is on by default (since the second rule).**
A changed fact without a key leaves two memories that both match. Recency re-orders the top 20 by
`position - 3 * freshness` (freshness by rank of write time among the 20). *Decision rule, committed before the run*
([docs/decisions/recency-ranking-rule.md](decisions/recency-ranking-rule.md)): default only if knowledge updates
improve, nothing else on LongMemEval-S or LoCoMo gets worse beyond small margins, and no own-set case is lost.
*Evidence:* new value first 0.471 -> 0.729 on 70 LongMemEval-S update questions; LoCoMo recall@5 0.561 -> 0.558;
own sets 26/27 -> 24/27 and 23/24 -> 16/24, because facts from one message were ordered by their position in it. *So:*
first shipped off. *Second version:* one timestamp per message (a reader's suggestion), under a second rule committed
before its run ([docs/decisions/recency-per-message-rule.md](decisions/recency-per-message-rule.md)): conditions 1-3
unchanged, own sets back to 26/27 and 23/24, so it is now **on by default** (`RECENCY=0` turns it off). *Costs:*
LoCoMo recall@1 0.285 -> 0.247 (separate turns seconds apart do compete); a keyless value changed twice inside one
message is a tie, so search order decides. A better signal would be "these two memories say different things about
the same subject", which this does not detect.

**11. Per-user keys are a list in an environment variable, checked on every route.**
`USER_KEYS=user_id:key,...` binds each key to one user; a request with that key for any other `user_id` gets 403
before the store is touched, on all four routes. `API_KEY` keeps working and can act for anyone. *Why an environment
variable:* keys stay out of code and git, in the same place as `API_KEY`, and no key store or admin API is needed
for a handful of clients. *Why fail at start:* a malformed value, a repeated key or a key equal to `API_KEY` is a
configuration mistake that would otherwise lock a user out or hand them everyone's data. Keys are compared in
constant time, against every key without stopping at a match. *Cost:* adding or revoking a key means a restart, and
the keys are stored as given (not hashed), so whoever can read the environment can read them. MCP over HTTP is not
covered; it still has one key.

## Known limits

- The two case sets are small, hand-written and synthetic (51 cases). They show the method works, not how it
  performs on real users.
- LoCoMo and LongMemEval here measure **retrieval only** (evidence recall@k, raw turns stored, so the replace-a-fact feature is not exercised). It is not comparable with published
  LoCoMo scores, which are mostly answer accuracy.
- Answer accuracy is measured twice, on a sample (392 LoCoMo and 130 LongMemEval-S questions), with
  `claude-haiku-5-5` both answering and judging and no human grading. With the top 10 memories accuracy goes from
  0.020 to 0.372 (LoCoMo) and 0.015 to 0.815 (LongMemEval-S) in run 1, and 0.033 to 0.355 and 0.008 to 0.777 in
  run 2; 5-6% of verdicts with memory flip between runs. LoCoMo category 2 stays at 0.17-0.22 even when the
  evidence is retrieved, so the reader's date reasoning, not retrieval, is the limit there. Memory made 3 LoCoMo
  answers wrong in run 1 and 5 in run 2. Refusal (LoCoMo category 5, LongMemEval abstention) is not tested.
- Multi-hop questions are the weakest (recall@5 of 0.280 with bge-small, 0.287 with hybrid; 0.416 with the
  reranker, 0.420 with hybrid + reranker).
- When a fact without a key changes, both values are kept and the old one can rank first (0.471 of LongMemEval-S
  update questions put the new one first without recency; 0.729 with it, the default since decision 10).
- Recency is off for the MCP server unless `RECENCY=1`: an assistant stores several facts with quick separate
  `remember` calls, so call order would act as "newer", and that path was not measured. Re-saying a fact that is
  already stored (a near-duplicate) does not refresh its time, so under recency a value said again can still rank
  below a newer different one.
- Hybrid keyword scores use word statistics from the whole collection, so they depend slightly on other users'
  memories (decision 6).
- Only a public demo is deployed (Render free plan: an offline echo, no persistence, no MCP). For a real deployment
  there is still no MCP rate limit, and MCP over HTTP has one shared key (see [DEPLOY.md](../DEPLOY.md)).
- The Claude Desktop connection is confirmed by one manual run (Windows, Microsoft Store build, 2026-11-29): a
  fact stored in one chat was recalled in a new chat. It is not an automated test and has not been repeated on
  other machines or Desktop versions.

## What I would do next

1. Query decomposition for multi-hop questions, measured on LoCoMo category 1.
2. ~~An answer-accuracy run with a model as judge, inside a fixed spend cap~~ (done 2026-11-29, see the README).
   A second run (done) moved overall accuracy by up to 3.8 points. Next on that: have a person grade a sample to
   check the judge, and add the refusal questions. It is still not comparable with published numbers (different judge, a sample, raw turns).
3. ~~Per-user keys~~ (done for the REST API: `USER_KEYS`, decision 11). TLS behind a proxy and OpenTelemetry
   traces, then a small public deployment.

## Questions I should be able to answer

- *Why filter by `user_id` instead of one collection per user?* Simplicity and cost; the price is that the filter
  must never be skipped, which is why isolation is tested at every layer and at scale.
- *What happens when a fact changes?* If it has a key, it is replaced in place and the old text is kept; otherwise
  it accumulates. The key comes from the extractor.
- *Why is your best retrieval setting not the default?* The reranker helps long logs and hurts short facts on
  this repo's own sets, and is 7 times slower; I report both.
- *Why make hybrid search the default when it is three times slower?* It met a rule written before the runs: better
  recall@5 on both public benchmarks and no own-set case lost. 193 ms is still well under a model call, and
  `RETRIEVAL=dense` turns it off. Its real cost is that keyword scores use collection-wide word statistics, which I
  wrote down.
- *Why are your LoCoMo numbers not comparable with papers?* The retrieval numbers measure whether the evidence
  turn is retrieved. The answer-accuracy runs do measure answers, but on a sample, twice, with the same model as
  judge, and without the adversarial questions, so it compares with and without memory here, not with papers.
- *Does memory ever make answers worse?* Yes, measured: 3 of 392 LoCoMo questions were right without memory and
  wrong with it, and the reranker turned 25 right LoCoMo answers wrong while fixing 55.
- *What did you build and what did an AI assistant build?* I built it with Claude Code as a pair. What I can
  stand behind is the verification: every claim in the README is tied to a command, a test or a raw file, the
  failures are kept, and I can explain each design decision above.

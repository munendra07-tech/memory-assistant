# Resume and profile text (draft)

Every number below is measured and has a raw file in `results/` or a command in the README. Edit the wording to
your own voice, and only keep a line you can explain. Do not add numbers that are not in the repo.

## Resume bullets (pick 3 or 4)

- Built **Memory Assistant**, a per-user long-term memory service (FastAPI, Qdrant, MCP server for Claude Desktop):
  stores facts, retrieves them by meaning, replaces a fact when it changes, and keeps each user's data separate.
  Live demo: https://memory-assistant-demo.onrender.com
- Evaluated retrieval on two public benchmarks, using the authors' own protocols: **LoCoMo** evidence recall@5
  **0.486** (1,536 questions, 10 users) and **LongMemEval-S** session recall_all@10 **0.938** (419 questions);
  0 results from another user across all 1,536 LoCoMo queries.
- Measured end-to-end answer accuracy with and without memory (`claude-haiku-5-5` answering, same model judging, two runs
  on a sample): LoCoMo 0.020-0.033 with no memory against 0.355-0.372 with memory and 0.449-0.457 with the reranker;
  LongMemEval-S 0.008-0.015 against 0.777-0.815 and 0.831-0.862. About $0.53 of API spend, with hard call and dollar caps.
- Added **hybrid search** (embedding + BM25 keywords, fused by rank) under a decision rule written before measuring:
  LoCoMo recall@5 **0.486 -> 0.561** and LongMemEval-S turn-level all@5 **0.613 -> 0.716**, with no case lost on the
  repo's own eval sets, so it became the default; the costs (search about 3 times slower, keyword statistics shared
  across users) are written down, and older installs keep working unchanged.
- Measured an opt-in cross-encoder reranker and reported where it hurts: LoCoMo recall@5 0.486 -> 0.655 and
  LongMemEval turn-level all@5 0.613 -> 0.788, but lower on two small question types and about 1.7 times slower, so it
  ships off by default.
- Added an MCP server with bearer-key auth and a pinned user id, on-disk and server Qdrant storage, and a CI pipeline
  of 5 jobs (two Python versions, a real Qdrant server, Docker build, full Docker Compose run).
- Measured a Claude-based fact extractor and chat reply path with a hard call cap: 27/27 and 23/24 for extraction,
  26/27 and 23/24 end to end, 0 answers leaking another user's data.
- Deployed a **public demo** (https://memory-assistant-demo.onrender.com) on Render's free plan, in a demo mode built for it: no API key, an
  offline echo instead of a language model, memories deleted after 24 hours, a cap on stored memories. Found by
  measuring the live headers that the per-visitor rate limit had to read the third address from the right of
  `X-Forwarded-For` (set to the last one, it never limited any visitor); verified live: 30 requests a minute per visitor,
  then 429, even with forged headers.
- Opened a pull request to **fastembed** (Qdrant's embedding library) that chains the original download error
  (open; not merged at the time of writing).

## Profile / repo description (about 60 words)

Per-user long-term memory for AI assistants. FastAPI and Qdrant behind a REST API and an MCP server that Claude
Desktop can use. Hybrid search (embedding + keywords) by default: LoCoMo recall@5 0.561 (0.486 embedding only) and
LongMemEval-S, with every claim linked to a raw result file, including the cases where something is worse.
Live demo: https://memory-assistant-demo.onrender.com

## Two-minute interview story

1. **Problem:** assistants forget between chats, and a shared memory store can leak one user's data to another.
2. **Design:** one Qdrant point per memory, a user filter on every call, keyed facts replaced in place, near-duplicates
   skipped at cosine 0.97 (see `docs/DESIGN.md`, 9 decisions).
3. **Evidence:** two public benchmarks with the authors' metrics, checked against their code; every number links to a
   file.
4. **A surprise:** the reranker lifts multi-turn questions a lot, yet lowers the small preference and assistant
   categories, so it is opt-in. I report that rather than hiding it.
5. **A decision made by a rule, not a feeling:** before running hybrid search I wrote down when it would become the
   default (better on both benchmarks, no own-set case lost). It passed, so it shipped, with its costs listed.
6. **Putting it online:** the rate limit looked fine in tests but limited no one behind Render's proxies, because it
   read the wrong `X-Forwarded-For` entry. I added a temporary route to see the real headers, set the proxy count from
   what they showed (3), and checked it live with forged headers before calling it done.
7. **Limits I state myself:** the retrieval benchmarks are retrieval only; answer accuracy was measured on samples, twice,
   with the same model as judge and no human grading; run-to-run movement is up to about 4 points; small categories
   are noisy.

## Do not claim

- That the fastembed PR or the Mem0 pull request (#7923) is merged, or that any Mem0 issue was accepted: all are
  open and waiting on maintainers.
- Answer accuracy as a score comparable with published ones: it was measured on samples (392 LoCoMo and 130 LongMemEval
  questions), twice, with the answering model also acting as the judge and no human grading.
- That scores are comparable with published leaderboards (different metric and split).
- That the demo is a chatbot or a production service: its replies are an offline echo, not a language model; it runs
  on a free plan that sleeps when idle; it keeps no data across restarts and deletes memories after 24 hours.

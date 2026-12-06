# What I learned measuring a memory layer for AI assistants (draft)

Published version (2026-12-06): https://dev.to/ravi07/i-measured-my-ai-memory-layer-on-two-public-benchmarks-here-is-what-moved-the-numbers-3gk

Draft for you to rewrite in your own voice. Every number is in `results/` or the README; keep only what you can explain.

![The live demo: store two facts, recall one in a new chat, replace a fact that changed, forget everything](media/demo.gif)

Try it: https://memory-assistant-demo.onrender.com (a public demo; replies are an offline echo, so it shows the memory, not a language model).

## The problem
Assistants forget between chats, and a shared memory store can show one user another's data. Memory Assistant is a small
service (FastAPI, Qdrant, an MCP server for Claude Desktop) that stores short facts per user, finds them by meaning,
replaces a fact when it changes, and filters every call by user.

## Measure it on someone else's benchmark
I did not trust my own test cases alone, so I ran two public benchmarks using the authors' protocols:

- **LoCoMo** (1,536 questions, 10 users): evidence recall@5 0.486 with bge-small, against 0.233 for an offline
  word-hash baseline. 0 results from another user.
- **LongMemEval-S** (419 scored questions): the right session had all its evidence in the top 10 for 93.8% of questions,
  against 66.6% for the baseline.

These two runs are retrieval only: no model answers anything. They are not comparable with published answer-accuracy scores.

## The surprise: a reranker that helps and hurts
A cross-encoder reranker lifted LoCoMo recall@5 from 0.486 to 0.655 and LongMemEval turn-level all@5 from 0.613 to 0.788;
multi-session questions went from 0.438 to 0.678. But on the 30 preference questions it went down (0.667 to 0.600), and
on the 5 assistant questions from 1.000 to 0.800. It is also about 1.7 times slower overall. So it ships off by default,
and the README shows both sides.

## Keywords plus embeddings, decided by a rule written first
An embedding finds paraphrases but can rank a memory about the same topic above the one with the exact name or date;
keyword search (BM25) does the opposite. Before running anything I wrote down the rule: hybrid becomes the default only
if it beats embedding search on both benchmarks and loses no case on my own sets. Neither list alone was much better
(keywords tied embeddings on LoCoMo recall@5, 0.489 against 0.486), but fused by rank they gave 0.561, and LongMemEval
turn-level all@5 went from 0.613 to 0.716. It passed, so it is the default now. The costs are written down too: search
is about 3 times slower, and keyword statistics are computed across all users, so one user's scores depend slightly
on everyone else's words (never their memories).

## Does the answer improve? Measured, twice
I then had `claude-haiku-5-5` answer sampled questions three ways: with no memory, with the top 10 memories, and with the
top 10 after the reranker. The same model judged each answer.

| Set | No memory | Memory | Memory + reranker |
|---|---|---|---|
| LoCoMo, 392 questions | 0.020 and 0.033 | 0.372 and 0.355 | 0.449 and 0.457 |
| LongMemEval-S, 130 questions | 0.015 and 0.008 | 0.815 and 0.777 | 0.862 and 0.831 |

Each cell shows run 1 and run 2 of the same setup. Memory is what moves the answer. The reranker adds a few points
overall, but on LongMemEval preference questions it tied memory in run 1 (0.600 each) and fell below it in run 2 (0.480
against 0.520), and 5 to 6% of verdicts flip between runs. LoCoMo category 2 stays low (0.17 to 0.22) even when the
evidence is retrieved. All of it cost about $0.53 with hard call and dollar caps.

## Putting it online: measure what the proxy sends
The public demo runs on Render's free plan. Its rate limit passed every test, yet on Render it limited no one: it
trusted the last address in `X-Forwarded-For`, and behind Render's proxies that is a proxy, not the visitor. A temporary
route that echoed the headers showed the real shape (the visitor is the third address from the right), so the setting
became 3. Checked live afterwards: 30 requests a minute per visitor, then 429, including with forged headers.

## What I would tell another builder
1. Check your metric code against the authors' code (mine matched on 30,000 random comparisons).
2. Report the categories where the fancy thing is worse, and run it twice so you know how much one run can move.
3. Before trusting `X-Forwarded-For`, look at what your host's proxies actually send.
4. Say what you did not measure: human-graded answers (the same model judged here), the full benchmarks (these were
   samples), and replace-a-fact behaviour on these benchmarks.

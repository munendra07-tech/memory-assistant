# What I learned measuring a memory layer for AI assistants (draft)

Draft for you to rewrite in your own voice. Every number is in `results/` or the README; keep only what you can explain.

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

Retrieval only. No model answers anything in these runs, so they are not comparable with published answer-accuracy scores.

## The surprise: a reranker that helps and hurts
A cross-encoder reranker lifted LoCoMo recall@5 from 0.486 to 0.655 and LongMemEval turn-level all@5 from 0.613 to 0.788;
multi-session questions went from 0.438 to 0.678. But on the 30 preference questions it went down (0.667 to 0.600), and
on the 5 assistant questions from 1.000 to 0.800. It is also about 1.7 times slower overall. So it ships off by default,
and the README shows both sides.

## What I would tell another builder
1. Check your metric code against the authors' code (mine matched on 30,000 random comparisons).
2. Report the categories where the fancy thing is worse.
3. Say what you did not measure: answer accuracy, more than one run, replace-a-fact behaviour on these benchmarks.

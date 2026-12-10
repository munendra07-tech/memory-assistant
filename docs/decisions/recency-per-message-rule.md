# Decision rule: one timestamp per message for recency-aware ranking (written before it was measured)

Written on 2026-12-10, before the change below existed or was run. It follows
[recency-ranking-rule.md](recency-ranking-rule.md), whose method and parameters are unchanged.

## Why

Recency-aware ranking (top 20, `position - 3 * freshness`) passed three of its four conditions and failed the last:
the repo's own eval sets fell from 26/27 to 24/27 and from 23/24 to 16/24. The cause: facts extracted from one message
were stored microseconds apart, so "newer" meant "later in the sentence". A reader of the write-up (reidmarlow, on
dev.to, 2026-12-06) suggested giving all facts from one message the same timestamp.

## The change, fixed in advance

* `POST /chat` and `evals/run_evals.py` read the time once per message and pass it as `created_at` to every fact
  extracted from that message. Facts from one message then tie on freshness, and ties keep the search order.
* Nothing else changes: same window (20), same weight (3), same freshness definition, same tie rule. The MCP
  `remember` tool stores one text per call and is unchanged. The LongMemEval-S and LoCoMo evals already store one
  timestamp per turn (one message each), so their code path is unchanged; they are re-run anyway, to confirm.

## When recency becomes the default

The same four conditions as before, on one run each, with bge-small and hybrid retrieval:

1. **Knowledge updates improve:** on LongMemEval-S knowledge-update questions, `new_first` rises by at least 0.05 over
   hybrid without recency, and `old_only@5` does not rise.
2. **Nothing else on LongMemEval-S gets worse beyond 0.02:** for every other question type and for all questions,
   turn-level and session-level all@5.
3. **LoCoMo does not get worse:** evidence recall@5 drops by no more than 0.01.
4. **The repo's own eval sets lose no case:** at least 26/27 and 23/24 with recency on.

If all four hold, `RECENCY` defaults to on (`RECENCY=0` turns it off) and `MemoryStore(recency=...)` keeps its
explicit argument. If any fails, recency stays opt-in and the README reports both runs. No other change is tried.

## What this does not fix

* A fact changed twice inside one message ("my best is 27 minutes, no, 25"): both values tie, so recency does not
  decide between them; search order does. A test records this. A keyed fact in one message is still replaced in
  place, so the last value wins there.
* LoCoMo recall@1 (0.285 -> 0.247 with recency): there, separate turns seconds apart compete. Not one of the four
  conditions; reported either way.

## Outcome (added after the runs, 2026-12-10; nothing above was changed)

1. Knowledge updates: `new_first` 0.471 -> 0.729, `old_only@5` 0.057 -> 0.057. **Met.**
2. Other LongMemEval-S types: largest drop 0.016 (multi-session turn all@5). **Met.**
3. LoCoMo recall@5 0.561 -> 0.558. **Met.**
4. Own eval sets with recency: 26/27 and 23/24, the same failing case as without it. **Met.**

Conditions 1-3 matched the first run exactly, as expected (those evals already stored one timestamp per turn).
So `RECENCY` now defaults to on. Raw files: `results/*_per_message.*`.

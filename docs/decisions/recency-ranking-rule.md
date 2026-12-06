# Decision rule: recency-aware ranking (written before it was measured)

Written on 2026-12-06, before any recency-aware ranking existed or was run. The baseline it is compared with
(`results/longmemeval_updates_fastembed.txt`, today's ranking on LongMemEval-S knowledge-update questions) was
running while this was written; its numbers were not used to choose the method or the parameters below.

## The problem

When a fact changes and no key ties the two versions together (the rule-based extractor gives keys only to a few
attributes such as `lives_in`; most facts have none), the store keeps both memories. Search ranks them by match
alone, so the outdated value can come first.

## The method, fixed in advance

Recency-aware ranking re-orders only the top results, and only by a bounded amount:

* take the top `N = 20` results of the normal search (dense or hybrid, whatever the store uses);
* give each a freshness between 0 (the oldest of these 20) and 1 (the newest), from `updated_at` if the memory was
  replaced, otherwise `created_at`, by rank among the 20 (so no time scale has to be chosen);
* sort the 20 by `position - P * freshness`, with `P = 3`; ties keep the original order;
* everything below the top 20 stays where it was.

In words: a memory can move up at most 3 places for being newer, and never past results outside the top 20. One
value of each parameter, chosen before measuring. No other values are tried for the default; if other values
are reported at all, they are labelled as exploration and cannot be used to make the default.

## When it becomes the default

All of these must hold, on one run each, with bge-small and hybrid retrieval (the current default):

1. **Knowledge updates improve:** on LongMemEval-S knowledge-update questions, `new_first` rises by at least
   0.05 (about 4 of the 70 questions) and `old_only@5` does not rise.
2. **Nothing else on LongMemEval-S gets worse beyond run-to-run noise:** for every other question type and for all
   questions, turn-level all@5 and session-level all@5 drop by no more than 0.02.
3. **LoCoMo does not get worse:** evidence recall@5 drops by no more than 0.01.
4. **The repo's own eval sets lose no case:** 26/27 and 23/24 stay at least that.

If 1 fails, it is not shipped at all. If 1 holds but 2, 3 or 4 fails, it ships off by default (opt-in, like the
reranker), and the README shows the numbers both ways.

## What this does not measure

Whether the model's *answer* uses the new value (that needs a language model reading the results), and updates
the extractor could have keyed (those are replaced in place and never compete).

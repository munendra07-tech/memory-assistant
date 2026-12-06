"""Knowledge updates on LongMemEval-S: when a fact changed, does search() put the new value above the old one?

LongMemEval-S's knowledge-update questions (Wu et al., ICLR 2025) ask about something the user said twice, with
a different value the second time ("my 5K personal best is 27:12", then weeks later "25:50"). The question asks
for the current value. The dataset flags both turns as evidence (`has_answer`), and every session has a date, so
the turns can be split into the NEW evidence (the turns in the latest evidence session) and the OLD evidence (the
turns in earlier ones).

The recall metrics in longmemeval_retrieval.py count both as correct. This script asks the question they cannot:
which one comes first. Per question and per ranking ("arm"):

  * new_first: the best-ranked new evidence turn is above every old evidence turn;
  * new@k: a new evidence turn is in the top k;
  * old_only@k: an old evidence turn is in the top k and no new one is, so a reader of the top k sees only an
    outdated value. Lower is better.

Questions with no old evidence turn (the old value was not flagged) cannot be scored this way and are skipped,
as are abstention questions. Indexing and ranking are exactly those of longmemeval_retrieval.py (user turns only,
one document per turn, one private store per question). Retrieval only: no model reads or answers anything.

    python evals/longmemeval_updates.py --embedder fastembed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from app.embeddings import embedder_from_name  # noqa: E402
from longmemeval_retrieval import DEFAULT_DATA, build_corpora, is_scored, rank_arms  # noqa: E402

KS = (1, 5, 10)
ARMS = ("dense", "sparse", "hybrid")


def session_time(text: str) -> datetime:
    """LongMemEval dates look like '2023/05/23 (Tue) 13:01'."""
    return datetime.strptime(f"{text[:10]} {text[-5:]}", "%Y/%m/%d %H:%M")


def split_evidence(entry: dict, turn_ids: list) -> tuple[set, set]:
    """(positions of new evidence turns, positions of old evidence turns) in turn_ids."""
    when = {sid: session_time(d) for sid, d in zip(entry["haystack_session_ids"], entry["haystack_dates"])}
    evidence = [(when[doc_id.rsplit("_", 1)[0]], i) for i, doc_id in enumerate(turn_ids) if "answer" in doc_id]
    if not evidence:
        return set(), set()
    latest = max(t for t, _ in evidence)
    return {i for t, i in evidence if t == latest}, {i for t, i in evidence if t < latest}


def score_ranking(ranking: list, new: set, old: set) -> dict:
    position = {doc: rank for rank, doc in enumerate(ranking)}
    best_new = min((position[i] for i in new if i in position), default=len(ranking))
    best_old = min((position[i] for i in old if i in position), default=len(ranking))
    out = {"new_first": float(best_new < best_old)}
    for k in KS:
        out[f"new@{k}"] = float(best_new < k)
        out[f"old_only@{k}"] = float(best_old < k <= best_new)
    return out


def score_question(entry: dict, embedder) -> dict | None:
    turns, _ = build_corpora(entry)
    turn_ids = [d for d, _ in turns]
    new, old = split_evidence(entry, turn_ids)
    if not new or not old:
        return None
    rankings, _, _ = rank_arms(turns, entry["question"], embedder, hybrid=True)
    return {arm: score_ranking(rankings[arm], new, old) for arm in ARMS}


def evaluate(entries: list, embedder, progress: bool = False) -> dict:
    per_arm = {arm: {} for arm in ARMS}
    scored, skipped, seconds = 0, {"abstention or no user evidence": 0, "no old evidence flagged": 0}, 0.0
    for n, entry in enumerate(entries, 1):
        if entry["question_type"] != "knowledge-update":
            continue
        if not is_scored(entry)[0]:
            skipped["abstention or no user evidence"] += 1
            continue
        began = time.perf_counter()
        result = score_question(entry, embedder)
        seconds += time.perf_counter() - began
        if result is None:
            skipped["no old evidence flagged"] += 1
            continue
        scored += 1
        for arm, metrics in result.items():
            for name, value in metrics.items():
                per_arm[arm].setdefault(name, []).append(value)
        if progress and scored % 10 == 0:
            print(f"  {scored} scored, {seconds:.0f}s", file=sys.stderr, flush=True)
    means = {arm: {m: sum(v) / len(v) for m, v in ms.items()} for arm, ms in per_arm.items() if ms}
    return {"scored": scored, "skipped": skipped, "seconds": seconds, "metrics": means}


def format_report(r: dict, embedder: str) -> str:
    cols = ["new_first"] + [f"new@{k}" for k in KS] + [f"old_only@{k}" for k in KS]
    lines = [f"LongMemEval-S knowledge updates, embedder: {embedder}", "",
             f"scored questions: {r['scored']} | skipped: {r['skipped']} | run time: {r['seconds']:.0f} s", "",
             "| Arm | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for arm, m in r["metrics"].items():
        lines.append(f"| {arm} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
    lines += ["", "new_first and new@k: higher is better. old_only@k (only the outdated value in the top k): lower is better."]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    parser.add_argument("--limit", type=int, default=0, help="only the first N knowledge-update questions")
    parser.add_argument("--json", type=Path, default=None, help="also write the summary as JSON")
    args = parser.parse_args(argv)
    if not args.data.exists():
        print(f"dataset not found: {args.data}\nSee the download command in longmemeval_retrieval.py.", file=sys.stderr)
        return 2
    entries = [e for e in json.loads(args.data.read_text(encoding="utf-8")) if e["question_type"] == "knowledge-update"]
    if args.limit:
        entries = entries[: args.limit]
    result = evaluate(entries, embedder_from_name(args.embedder), progress=True)
    print(format_report(result, args.embedder))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

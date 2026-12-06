"""Retrieval benchmark on LongMemEval (Wu et al., ICLR 2025): does search() find the turn or session that holds the answer?

LongMemEval-S has 500 questions. Each one comes with its own chat history of about 48 sessions (about 115k
tokens) in which the evidence is buried; evidence turns are flagged `has_answer`. This script follows the
authors' own retrieval protocol (src/retrieval/run_retrieval.py and eval_utils.py in their repository):

  * only the USER's turns are indexed, one document per turn (turn level) or one per session, made of the
    session's user turns joined together (session level);
  * a turn's id is "<session id>_<position>"; evidence is the user turns flagged `has_answer`, and evidence
    sessions are the ones with at least one such turn;
  * metrics are recall_any@k, recall_all@k and nDCG@k, and turn-level results can be converted to session
    level (the authors' `evaluate_retrieval_turn2session`, copied here);
  * abstention questions (id ends in `_abs`) and questions with no evidence in a user turn are not scored.

Each question gets its own private in-memory MemoryStore (one user per question), so isolation holds by
construction and nothing leaks between questions. Every document goes through the normal add() path, with a
unique key per document so the store's near-duplicate merging cannot change the ranking being measured.
Text is cut to the store's 2,000-character limit; in LongMemEval-S that touches 0.68% of user turns and 1 of
the 842 evidence turns (the embedding model reads only about 512 tokens anyway).

With --reranker minilm the same pass also scores the opt-in second stage the app offers (RERANKER=minilm): the top
`candidates` (50) embedding results are re-ordered by a cross-encoder and everything below stays in embedding order,
exactly as MemoryStore.search() does. Both orderings come from one embedding pass over identical candidates.

With --hybrid the same pass also scores keyword search alone (BM25, app/sparse.py) and hybrid search (embedding and
keyword lists fused by RRF, as MemoryStore does with retrieval="hybrid"), plus hybrid + reranker with --reranker.
Every arm ranks the same stored documents, so the comparison is like for like.

With --checkpoint FILE every scored question is appended to FILE (one JSON line each) as soon as it is done, and a
rerun with the same FILE and settings skips the questions already there. A full hybrid + reranker run takes hours,
so an interrupted run (sleep, a killed process) resumes instead of starting again. The report is the same either
way, since the saved per-question metrics are exactly the numbers that would be recomputed; its run time is the
sum of the per-question times, so it counts work done, not time spent waiting.

It measures retrieval only: no language model reads the results or answers. Not comparable with
answer-accuracy scores. nDCG here uses the authors' DCG definition (ranks 1 and 2 weighted equally).

The dataset is not in this repo (277 MB; MIT licence on the Hugging Face card). Download it once:

    mkdir -p .data/longmemeval && curl -L -o .data/longmemeval/longmemeval_s_cleaned.json \\
        https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
    python evals/longmemeval_retrieval.py --embedder fastembed
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embeddings import embedder_from_name  # noqa: E402
from app.memory import DENSE, HYBRID, MAX_TEXT_LENGTH, SPARSE, MemoryStore, recency_order  # noqa: E402
from app.rerank import reranker_from_name  # noqa: E402

DEFAULT_DATA = ROOT / ".data" / "longmemeval" / "longmemeval_s_cleaned.json"
SESSION_KS = (5, 10)
TURN_KS = (5, 10, 50)
USER = "q"  # each question has its own store, so one fixed user id is enough
# Each ranking ("arm") and the prefix its metrics are stored under; "" keeps the original dense names.
ARM_PREFIX = {"dense": "", "dense+rerank": "rr_", "sparse": "sp_", "hybrid": "hy_", "hybrid+rerank": "hyrr_",
              "dense+recency": "rc_", "hybrid+recency": "hyrc_"}


# --- the authors' metrics (src/retrieval/eval_utils.py), without numpy --------------------------------------

def dcg(relevances: list, k: int) -> float:
    rel = list(relevances)[:k]
    if not rel:
        return 0.0
    return rel[0] + sum(r / math.log2(i + 1) for i, r in enumerate(rel) if i >= 1)


def ndcg(rankings: list, correct_docs: list, corpus_ids: list, k: int) -> float:
    correct = set(correct_docs)
    relevances = [1 if doc in correct else 0 for doc in corpus_ids]
    actual = dcg([relevances[i] for i in rankings[:k]], k)
    ideal = dcg(sorted(relevances, reverse=True), k)
    return 0.0 if ideal == 0 else actual / ideal


def evaluate_retrieval(rankings: list, correct_docs: list, corpus_ids: list, k: int) -> tuple:
    recalled = {corpus_ids[i] for i in rankings[:k]}
    recall_any = float(any(doc in recalled for doc in correct_docs))
    recall_all = float(all(doc in recalled for doc in correct_docs))
    return recall_any, recall_all, ndcg(rankings, correct_docs, corpus_ids, k)


def evaluate_retrieval_turn2session(rankings: list, correct_docs: list, corpus_ids: list, k: int) -> tuple:
    """Turn-level results scored at session level: k is widened until k distinct sessions are covered."""

    def strip_turn_id(doc_id: str) -> str:
        return "_".join(doc_id.split("_")[:-1])

    correct_sessions = list({strip_turn_id(d) for d in correct_docs})
    session_ids = [strip_turn_id(d) for d in corpus_ids]
    effective_k = k
    unique = {session_ids[i] for i in rankings[:effective_k]}
    while effective_k <= len(session_ids) and len(unique) < k:
        effective_k += 1
        unique = {session_ids[i] for i in rankings[:effective_k]}
    return evaluate_retrieval(rankings, correct_sessions, session_ids, effective_k)


# --- corpus and labels (src/retrieval/run_retrieval.py, process_item_flat_index) -------------------------------

def is_scored(entry: dict) -> tuple[bool, str]:
    """(scored?, reason if not). The authors skip abstention questions and questions without a user-side target."""
    if "_abs" in entry["question_id"]:
        return False, "abstention"
    has_target = any(
        t.get("has_answer") for sess in entry["haystack_sessions"] for t in sess if t["role"] == "user"
    )
    return (True, "") if has_target else (False, "no user-side evidence")


def build_corpora(entry: dict) -> tuple[list, list]:
    """Returns (turn_docs, session_docs), each a list of (document id, text). Evidence ids keep 'answer'."""
    turns, sessions = [], []
    for sid, sess in zip(entry["haystack_session_ids"], entry["haystack_sessions"]):
        user_turns = [(i, t) for i, t in enumerate(sess) if t["role"] == "user"]
        is_answer_session = "answer" in sid
        for i, t in user_turns:
            doc_id = f"{sid}_{i + 1}"
            if is_answer_session and not t.get("has_answer"):
                doc_id = doc_id.replace("answer", "noans")
            turns.append((doc_id, t["content"]))
        session_id = sid
        if is_answer_session and not any(t.get("has_answer") for _, t in user_turns):
            session_id = sid.replace("answer", "noans")
        sessions.append((session_id, " ".join(t["content"] for _, t in user_turns)))
    return turns, sessions


def session_time(text: str) -> datetime:
    """LongMemEval dates look like '2023/05/23 (Tue) 13:01'; read as UTC (only their order matters here).
    A date without a time of day is read as midnight."""
    day = datetime.strptime(text[:10], "%Y/%m/%d").replace(tzinfo=timezone.utc)
    clock = text.strip()[-5:]
    if len(text.strip()) > 10 and clock[2:3] == ":":
        day = day.replace(hour=int(clock[:2]), minute=int(clock[3:]))
    return day


def corpus_dates(entry: dict) -> tuple[list, list]:
    """(turn dates, session dates), parallel to build_corpora's lists. A turn is dated by its session, plus one
    second per position, so later turns of a session count as newer than earlier ones."""
    turn_dates, session_dates = [], []
    for when, sess in zip(entry["haystack_dates"], entry["haystack_sessions"]):
        start = session_time(when)
        turn_dates += [start + timedelta(seconds=i) for i, t in enumerate(sess) if t["role"] == "user"]
        session_dates.append(start)
    return turn_dates, session_dates


def rerank_order(docs: list, query: str, ranking: list, reranker) -> list:
    """Re-order the top `reranker.candidates` of an embedding ranking; keep the rest in embedding order."""
    head, tail = ranking[: reranker.candidates], ranking[reranker.candidates:]
    if len(head) < 2:
        return list(ranking)
    texts = [docs[i][1][:MAX_TEXT_LENGTH] for i in head]
    scores = reranker.scores(query, texts)
    order = sorted(range(len(head)), key=lambda i: scores[i], reverse=True)
    return [head[i] for i in order] + tail


def rank_documents(docs: list, query: str, embedder, reranker=None) -> tuple:
    """Index docs in a private store. Returns (embedding ranking, reranked ranking or None, truncated, empty)."""
    rankings, truncated, empty = rank_arms(docs, query, embedder, reranker)
    return rankings["dense"], rankings.get("dense+rerank"), truncated, empty


def rank_arms(docs: list, query: str, embedder, reranker=None, hybrid: bool = False, dates: list | None = None,
              recency: bool = False) -> tuple:
    """Index docs once in a private store and rank them every way asked for.

    Returns ({arm: ranking}, truncated, empty), where a ranking lists document positions, best first. Arms:
    "dense" always, "sparse" and "hybrid" with `hybrid`, "<arm>+rerank" for dense (and hybrid) with a reranker,
    and "<arm>+recency" for dense (and hybrid) with `recency` (needs `dates`, one per document).
    """
    store = MemoryStore(embedder, retrieval=HYBRID if hybrid else DENSE)
    index_of: dict = {}
    truncated = empty = 0
    for i, (_, text) in enumerate(docs):
        if not text.strip():
            empty += 1
            continue
        if len(text) > MAX_TEXT_LENGTH:
            truncated += 1
            text = text[:MAX_TEXT_LENGTH]
        memory, _ = store.add(USER, text, key=f"d{i}", created_at=dates[i] if dates else None)
        index_of[memory.id] = i
    everything = max(len(index_of), 1)
    rankings = {}
    for mode in (DENSE, SPARSE, HYBRID) if hybrid else (DENSE,):
        found = store.search(USER, query, limit=everything, threshold=-1.0, mode=mode)
        rankings[mode] = [index_of[m.id] for m in found]
        if reranker and mode != SPARSE:
            rankings[f"{mode}+rerank"] = rerank_order(docs, query, rankings[mode], reranker)
        if recency and mode != SPARSE:
            rankings[f"{mode}+recency"] = [index_of[m.id] for m in recency_order(found)]
    return rankings, truncated, empty


def _metrics(out: dict, arm: str, turn_rank: list, session_rank: list, turn_ids: list, session_ids: list) -> None:
    correct_turns = [d for d in turn_ids if "answer" in d]
    correct_sessions = [d for d in session_ids if "answer" in d]
    for k in TURN_KS:
        a, b, c = evaluate_retrieval(turn_rank, correct_turns, turn_ids, k)
        out[f"{arm}turn_any@{k}"], out[f"{arm}turn_all@{k}"], out[f"{arm}turn_ndcg@{k}"] = a, b, c
    for k in SESSION_KS:
        a, b, c = evaluate_retrieval_turn2session(turn_rank, correct_turns, turn_ids, k)
        out[f"{arm}t2s_any@{k}"], out[f"{arm}t2s_all@{k}"], out[f"{arm}t2s_ndcg@{k}"] = a, b, c
        a, b, c = evaluate_retrieval(session_rank, correct_sessions, session_ids, k)
        out[f"{arm}session_any@{k}"], out[f"{arm}session_all@{k}"], out[f"{arm}session_ndcg@{k}"] = a, b, c


def score_question(entry: dict, embedder, reranker=None, hybrid: bool = False, recency: bool = False) -> dict:
    turns, sessions = build_corpora(entry)
    turn_ids = [d for d, _ in turns]
    session_ids = [d for d, _ in sessions]
    turn_dates, session_dates = corpus_dates(entry)
    turn_ranks, trunc, empty = rank_arms(turns, entry["question"], embedder, reranker, hybrid, turn_dates, recency)
    session_ranks, _, _ = rank_arms(sessions, entry["question"], embedder, reranker, hybrid, session_dates, recency)
    out = {"truncated_turns": trunc, "empty_turns": empty, "metrics": {}}
    for arm, ranking in turn_ranks.items():
        _metrics(out["metrics"], ARM_PREFIX[arm], ranking, session_ranks[arm], turn_ids, session_ids)
    return out


def load_checkpoint(path: Path, settings: dict) -> dict:
    """{question_id: saved result} from a checkpoint file; refuses one written with different settings."""
    if not path.exists() or path.stat().st_size == 0:
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    if header.get("settings") != settings:
        raise ValueError(f"checkpoint {path} was written with settings {header.get('settings')}, not {settings}; "
                         "use another file or delete it")
    done = {}
    for line in lines[1:]:
        try:
            saved = json.loads(line)
        except json.JSONDecodeError:  # a line cut short when the run was killed mid-write: score it again
            continue
        done[saved["question_id"]] = saved
    return done


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())  # on disk now, so a killed process loses at most the question in progress


def evaluate(entries: list, embedder, progress: bool = False, reranker=None, hybrid: bool = False,
             checkpoint: Path | None = None, settings: dict | None = None, recency: bool = False) -> dict:
    by_type = defaultdict(lambda: defaultdict(list))
    skipped = defaultdict(int)
    truncated = empty = scored = resumed = 0
    seconds = 0.0
    start = time.perf_counter()
    done = load_checkpoint(checkpoint, settings) if checkpoint else {}
    if checkpoint and not done:
        checkpoint.write_text(json.dumps({"settings": settings}) + "\n", encoding="utf-8")
    for n, entry in enumerate(entries, 1):
        ok, reason = is_scored(entry)
        if not ok:
            skipped[reason] += 1
            continue
        if entry["question_id"] in done:
            result = done[entry["question_id"]]
            resumed += 1
        else:
            began = time.perf_counter()
            result = score_question(entry, embedder, reranker, hybrid, recency)
            result["seconds"] = time.perf_counter() - began
            if checkpoint:
                _append(checkpoint, {"question_id": entry["question_id"], **result})
        seconds += result["seconds"]
        scored += 1
        truncated += result["truncated_turns"]
        empty += result["empty_turns"]
        for name, value in result["metrics"].items():
            by_type[entry["question_type"]][name].append(value)
            by_type["all"][name].append(value)
        if progress and n % 20 == 0:
            print(f"  {n}/{len(entries)} questions, {scored} scored ({resumed} from checkpoint), "
                  f"{time.perf_counter() - start:.0f}s", file=sys.stderr, flush=True)

    def mean(xs):
        return sum(xs) / len(xs)

    return {
        "scored": scored,
        "skipped": dict(skipped),
        "truncated_turns": truncated,
        "empty_turns": empty,
        "count": {t: len(v["turn_any@5"]) for t, v in by_type.items()},
        "metrics": {t: {m: mean(v) for m, v in ms.items()} for t, ms in by_type.items()},
        "seconds": seconds,
        "resumed": resumed,
    }


ARM_TITLE = {"rr_": " + cross-encoder reranker on the top 50", "sp_": ", keyword search only (BM25)",
             "hy_": ", hybrid (embedding + BM25, RRF)", "hyrr_": ", hybrid + cross-encoder reranker on the top 50",
             "rc_": " + recency-aware ranking", "hyrc_": ", hybrid + recency-aware ranking"}


def format_report(r: dict, embedder: str, arm: str = "") -> str:
    types = sorted(t for t in r["metrics"] if t != "all") + ["all"]

    def table(title: str, columns: list, prefix: str) -> list:
        lines = [f"### {title}", "", "| Question type | Questions | " + " | ".join(c[0] for c in columns) + " |",
                 "|---|---|" + "---|" * len(columns)]
        for t in types:
            cells = " | ".join(f"{r['metrics'][t][arm + prefix + c[1]]:.3f}" for c in columns)
            bold = "**" if t == "all" else ""
            lines.append(f"| {bold}{t}{bold} | {r['count'][t]} | {cells} |")
        return lines + [""]

    s_cols = [("any@5", "_any@5"), ("all@5", "_all@5"), ("any@10", "_any@10"), ("all@10", "_all@10"), ("nDCG@10", "_ndcg@10")]
    t_cols = [("any@5", "_any@5"), ("all@5", "_all@5"), ("any@10", "_any@10"), ("all@10", "_all@10"),
              ("any@50", "_any@50"), ("all@50", "_all@50")]
    lines = [f"LongMemEval-S retrieval, embedder: {embedder}" + ARM_TITLE.get(arm, ""), "",
             f"scored questions: {r['scored']} | skipped: {r['skipped']}",
             f"documents cut to {MAX_TEXT_LENGTH} chars: {r['truncated_turns']} turns | blank turns not indexed: {r['empty_turns']}",
             f"run time: {r['seconds']:.0f} s", ""]
    lines += table("Session-level (one document per session)", s_cols, "session")
    lines += table("Turn-level (one document per user turn)", t_cols, "turn")
    lines += table("Turn-level results scored per session (authors' turn2session)", s_cols, "t2s")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    parser.add_argument("--reranker", choices=["none", "minilm"], default="none",
                        help="also score the opt-in cross-encoder second stage (same embedding pass)")
    parser.add_argument("--hybrid", action="store_true",
                        help="also score keyword search (BM25) and hybrid search (same documents, same pass)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions (a quick trial)")
    parser.add_argument("--types", default="", help="comma-separated question types to include")
    parser.add_argument("--json", type=Path, default=None, help="also write the summary as JSON")
    parser.add_argument("--recency", action="store_true",
                        help="also score recency-aware ranking (docs/decisions/recency-ranking-rule.md), same pass")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="save each scored question here and skip the ones already saved (resume a long run)")
    args = parser.parse_args(argv)

    if not args.data.exists():
        print(f"dataset not found: {args.data}\nSee the download command at the top of this file.", file=sys.stderr)
        return 2
    entries = json.loads(args.data.read_text(encoding="utf-8"))
    if args.types:
        wanted = {t.strip() for t in args.types.split(",")}
        entries = [e for e in entries if e["question_type"] in wanted]
    if args.limit:
        entries = entries[: args.limit]
    reranker = reranker_from_name(args.reranker)
    settings = {"embedder": args.embedder, "reranker": args.reranker, "hybrid": args.hybrid, "recency": args.recency}
    result = evaluate(entries, embedder_from_name(args.embedder), progress=True, reranker=reranker, hybrid=args.hybrid,
                      checkpoint=args.checkpoint, settings=settings, recency=args.recency)
    print(format_report(result, args.embedder))
    present = {name.split("session")[0] for name in result["metrics"]["all"]}
    for arm in ("rr_", "sp_", "hy_", "hyrr_", "rc_", "hyrc_"):
        if arm in present:
            print("\n" + format_report(result, args.embedder, arm=arm))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

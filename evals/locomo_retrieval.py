"""Retrieval benchmark on LoCoMo (Maharana et al., ACL 2024): does recall() find the turn that holds the answer?

LoCoMo has 10 long two-person conversations (5,882 turns) and 1,986 questions. Each question lists the
dialogue turns that contain its answer (its "evidence", e.g. "D1:3" = session 1, turn 3). This script:

  1. stores every turn of every conversation in one MemoryStore, one user per conversation
     ("Caroline: Hey Mel! ..."; a shared photo's caption is appended), through the normal add() path,
     so near-duplicate turns are merged by the store's de-duplication exactly as in the app;
  2. asks each question with search(user_id=<that conversation>, limit=k);
  3. scores evidence recall@k: the fraction of a question's evidence turns found in the top k
     (the same measure as LoCoMo's own RAG evaluation), averaged over questions.

It measures the retrieval layer only: no language model reads the results or writes an answer, and turns
are stored raw, not as extracted facts. Category 5 (adversarial, no answer in the conversation) is left
out, as it has nothing to retrieve. It also counts cross-user leaks (a result from another conversation)
and times every search call.

The dataset is not in this repo (licence CC BY-NC 4.0). Download it once:

    curl -L -o .data/locomo/locomo10.json \\
        https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
    python evals/locomo_retrieval.py --embedder fastembed
    python evals/locomo_retrieval.py --embedder fastembed --reranker minilm   # second-stage reranking
    python evals/locomo_retrieval.py --embedder fastembed --retrieval hybrid  # embedding + BM25 keywords, RRF
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.embeddings import embedder_from_name  # noqa: E402
from app.memory import DENSE, HYBRID, RETRIEVAL_MODES, MemoryStore  # noqa: E402
from app.rerank import reranker_from_name  # noqa: E402

DEFAULT_DATA = ROOT / ".data" / "locomo" / "locomo10.json"
KS = (1, 5, 10)
ADVERSARIAL = 5
_SESSION = re.compile(r"session_\d+")
_ID = re.compile(r"D:?(\d+):0*(\d+)")


def turn_text(turn: dict) -> str:
    text = f"{turn['speaker']}: {turn['text']}"
    if turn.get("blip_caption"):
        text += f" [shares a photo: {turn['blip_caption']}]"
    return text


def evidence_ids(raw: list, known: set) -> tuple[set, int]:
    """Normalise evidence labels ("D:11:26" -> "D11:26", "D30:05" -> "D30:5"). Returns (ids, dropped)."""
    found, dropped = set(), 0
    for label in raw:
        for part in re.split(r"[;,\s]+", label):
            if not part:
                continue
            m = _ID.fullmatch(part)
            dia_id = f"D{m.group(1)}:{m.group(2)}" if m else None
            if dia_id in known:
                found.add(dia_id)
            else:
                dropped += 1
    return found, dropped


def session_time(text: str) -> datetime | None:
    """LoCoMo session dates look like '1:56 pm on 8 May, 2023'; read as UTC (only their order matters here)."""
    try:
        return datetime.strptime(text.strip(), "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
    except (AttributeError, ValueError):
        return None


def load_conversation(store: MemoryStore, sample: dict) -> dict:
    """Store every turn under user_id = sample_id, dated by its session (plus one second per position, so later
    turns count as newer). Returns {memory id: set of dia_ids it stands for}."""
    user = sample["sample_id"]
    owners = defaultdict(set)
    for key, turns in sample["conversation"].items():
        if _SESSION.fullmatch(key):
            start = session_time(sample["conversation"].get(f"{key}_date_time", ""))
            for i, turn in enumerate(turns):
                when = start + timedelta(seconds=i) if start else None
                memory, _ = store.add(user, turn_text(turn), created_at=when)  # a merged duplicate returns the existing memory
                owners[memory.id].add(turn["dia_id"])
    return owners


def evaluate(samples: list, store: MemoryStore, ks=KS, mode=None, recency=None) -> dict:
    owners = {}
    for sample in samples:
        owners.update(load_conversation(store, sample))

    recall = {k: defaultdict(list) for k in ks}
    hit = {k: defaultdict(list) for k in ks}
    times_ms, leaks, dropped, skipped = [], 0, 0, 0
    for sample in samples:
        user = sample["sample_id"]
        known = {t["dia_id"] for key, turns in sample["conversation"].items() if _SESSION.fullmatch(key) for t in turns}
        for qa in sample["qa"]:
            if qa.get("category") == ADVERSARIAL:
                continue
            wanted, bad = evidence_ids(qa.get("evidence", []), known)
            dropped += bad
            if not wanted:
                skipped += 1
                continue
            start = time.perf_counter()
            results = store.search(user, qa["question"], limit=max(ks), mode=mode, recency=recency)
            times_ms.append((time.perf_counter() - start) * 1000)
            leaks += sum(m.user_id != user for m in results)
            for k in ks:
                got = set().union(*(owners.get(m.id, set()) for m in results[:k]))
                share = len(wanted & got) / len(wanted)
                for bucket in (qa["category"], "all"):
                    recall[k][bucket].append(share)
                    hit[k][bucket].append(share > 0)

    def mean(xs):
        return sum(xs) / len(xs)

    times_ms.sort()
    return {
        "questions": len(recall[ks[0]]["all"]),
        "memories": len(owners),
        "turns": sum(len(v) for v in owners.values()),
        "recall": {k: {c: mean(v) for c, v in recall[k].items()} for k in ks},
        "hit": {k: {c: mean(v) for c, v in hit[k].items()} for k in ks},
        "count": {c: len(v) for c, v in recall[ks[0]].items()},
        "leaks": leaks,
        "dropped_evidence_labels": dropped,
        "skipped_questions": skipped,
        "search_ms_p50": statistics.median(times_ms) if times_ms else 0.0,
        "search_ms_p95": times_ms[int(0.95 * (len(times_ms) - 1))] if times_ms else 0.0,
    }


def format_report(r: dict, embedder: str, ks=KS) -> str:
    cats = sorted(c for c in r["count"] if c != "all")
    head = "| Category | Questions | " + " | ".join(f"recall@{k}" for k in ks) + " |"
    lines = [f"LoCoMo retrieval, embedder={embedder}: {r['questions']} questions, {r['turns']} turns stored as "
             f"{r['memories']} memories (duplicates merged)", "", head, "|" + "---|" * (len(ks) + 2)]
    for c in cats + ["all"]:
        label = {1: "1 (multi-hop)", "all": "**all (1-4)**"}.get(c, str(c))
        lines.append(f"| {label} | {r['count'][c]} | " + " | ".join(f"{r['recall'][k][c]:.3f}" for k in ks) + " |")
    lines += ["", "hit@k (at least one evidence turn in the top k): "
              + ", ".join(f"@{k} {r['hit'][k]['all']:.3f}" for k in ks),
              f"cross-user leaks: {r['leaks']}",
              f"search latency per question: p50 {r['search_ms_p50']:.1f} ms, p95 {r['search_ms_p95']:.1f} ms",
              f"evidence labels dropped as unparseable: {r['dropped_evidence_labels']}; "
              f"questions skipped for having none left: {r['skipped_questions']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    parser.add_argument("--reranker", choices=["none", "minilm"], default="none",
                        help="re-order the top 50 by embedding with a cross-encoder before taking the top k")
    parser.add_argument("--retrieval", choices=list(RETRIEVAL_MODES), default=DENSE,
                        help="dense (embedding), sparse (BM25 keywords only) or hybrid (both, fused by RRF)")
    parser.add_argument("--recency", action="store_true",
                        help="recency-aware ranking (docs/decisions/recency-ranking-rule.md)")
    parser.add_argument("--qdrant-url", default=None,
                        help="run against a Qdrant server instead of in-process Qdrant. Uses a new, uniquely named "
                             "collection and deletes it afterwards, so existing memories are never touched")
    args = parser.parse_args(argv)
    if not args.data.exists():
        print(f"{args.data} not found; see the download command at the top of this file.")
        return 1
    samples = json.loads(args.data.read_text(encoding="utf-8"))
    client, collection = None, "memories"
    if args.qdrant_url:
        from qdrant_client import QdrantClient

        client, collection = QdrantClient(url=args.qdrant_url), f"locomo_bench_{uuid.uuid4().hex[:8]}"
    store = MemoryStore(embedder_from_name(args.embedder), client=client, collection=collection,
                        reranker=reranker_from_name(args.reranker),
                        retrieval=DENSE if args.retrieval == DENSE else HYBRID)
    try:
        result = evaluate(samples, store, mode=args.retrieval, recency=args.recency)
    finally:
        if client is not None:
            client.delete_collection(collection)
    label = args.embedder if args.retrieval == DENSE else f"{args.embedder}, retrieval={args.retrieval}"
    if args.reranker != "none":
        label += f", reranker={args.reranker}"
    if args.recency:
        label += ", recency-aware ranking"
    if args.qdrant_url:
        label += ", Qdrant server"
    print(format_report(result, label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

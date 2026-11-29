"""Answer accuracy with and without memory, on samples of LoCoMo and LongMemEval-S, with a model as the judge.

For each sampled question the same model answers up to three times, and only what it is given changes:

  none      the question alone (no memory);
  memory    the question plus the top-k memories that MemoryStore.search() returns (bge-small embedder);
  rerank    the same, after the opt-in cross-encoder re-orders the top 50 (`--reranker minilm`).

A second call to the same model (the judge) compares each answer with the dataset's gold answer, writes one sentence
of reasoning and then a yes or no verdict, using the LongMemEval authors' rules (off-by-one day counts allowed for temporal questions, the updated value
for knowledge-update, a rubric for preference questions). The judge rules are rewritten here in my own words;
the authors' judge was GPT-4o, this one is the answering model itself. LoCoMo's own token F1 is also reported,
since it needs no model.

Retrieval is exactly the retrieval benchmarks' (evals/locomo_retrieval.py, evals/longmemeval_retrieval.py):
LoCoMo turns go into one store, one user per conversation; each LongMemEval question gets its own store of its
user turns. Each memory is shown to the model with the date of its session.

Spend guard: the number of calls is computed before anything starts and the run refuses to begin above
--max-calls; during the run every call checks the call count and the cost so far (computed from the token
counts the API returns) and stops at --max-usd. Needs LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY and
LLM_MODEL. ANTHROPIC_BASE_URL must be unset, so the call goes to the Anthropic API itself.

    python evals/answer_accuracy.py --locomo-per-category 1 --longmemeval-per-type 1 --max-calls 60   # dry run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from app.embeddings import embedder_from_name  # noqa: E402
from app.llm import AnthropicLLM, llm_from_env  # noqa: E402
from app.memory import MemoryStore  # noqa: E402
from app.rerank import reranker_from_name  # noqa: E402
from locomo_retrieval import ADVERSARIAL, _SESSION, evidence_ids, load_conversation, turn_text  # noqa: E402
from longmemeval_retrieval import build_corpora, is_scored, rank_documents  # noqa: E402

# Claude Haiku 5.5 list price, USD per million tokens, for prompts under 100K tokens (every prompt here is far smaller).
PRICE_IN, PRICE_OUT = 0.10, 0.50
CANDIDATES = 50  # what the reranker re-orders, as in the app

ANSWER_SYSTEM = (
    "You answer a question about a person's past chat conversations. Reply with the answer only, in one short "
    "phrase or sentence, without explanation. If you are not sure, give your best short guess."
)
# A bare yes/no judge marked a correct dry-run answer wrong 3 times out of 3 at effort low and 2 of 3 at medium (raw:
# results/answer_accuracy_haiku55_judge_diag.txt); with one sentence of reasoning first it said yes 3 times out of 3.
JUDGE_SYSTEM = ("You grade answers to questions. First write one short sentence comparing the response with the "
                "correct answer, then a last line that is exactly 'Verdict: yes' or 'Verdict: no'.")
JUDGE_RULES = {
    "default": "Answer yes if the response contains the correct answer, is equivalent to it, or contains all the "
               "steps needed to reach it. Answer no if it gives only part of the required information, a different "
               "answer, or no answer.",
    "temporal-reasoning": "Answer yes if the response contains the correct answer or is equivalent to it. Do not "
                          "penalise an off-by-one error in a count of days, weeks or months. Otherwise answer no.",
    "knowledge-update": "Answer yes if the response gives the updated answer. It may also mention earlier "
                        "information, as long as the updated answer is the one it gives. Otherwise answer no.",
    "single-session-preference": "The correct answer is a rubric for a personalised response. Answer yes if the "
                                 "response recalls and uses the user's personal information correctly and fits the "
                                 "rubric; it need not cover every point. Otherwise answer no.",
}


# --- sampling -------------------------------------------------------------------------------------------------

def stratified_sample(items: list, group_of, per_group: int, seed: int) -> list:
    """`per_group` items from each group (all of a smaller group), chosen with a fixed seed."""
    groups = defaultdict(list)
    for item in items:
        groups[group_of(item)].append(item)
    rng = random.Random(seed)
    picked = []
    for group in sorted(groups, key=str):
        members = groups[group]
        picked += members if len(members) <= per_group else rng.sample(members, per_group)
    return picked


def locomo_questions(samples: list) -> list:
    """The questions the LoCoMo retrieval run scored: categories 1-4 with at least one parseable evidence turn."""
    out = []
    for sample in samples:
        known = {t["dia_id"] for key, turns in sample["conversation"].items() if _SESSION.fullmatch(key) for t in turns}
        for n, qa in enumerate(sample["qa"]):
            if qa.get("category") == ADVERSARIAL:
                continue
            wanted, _ = evidence_ids(qa.get("evidence", []), known)
            if wanted:
                out.append({"id": f"{sample['sample_id']}:{n}", "dataset": "locomo", "user": sample["sample_id"],
                            "category": str(qa["category"]), "question": qa["question"], "gold": str(qa["answer"]),
                            "evidence": sorted(wanted), "date": None})
    return out


# --- retrieval: each question gets its top-k memories for the "memory" and "rerank" arms ------------------------

def retrieve_locomo(questions: list, samples: list, embedder, reranker, k: int) -> None:
    store = MemoryStore(embedder)
    owners, date_of = {}, {}
    for sample in samples:
        owners.update(load_conversation(store, sample))
        conv = sample["conversation"]
        for key, turns in conv.items():
            if _SESSION.fullmatch(key):
                for t in turns:
                    date_of[t["dia_id"]] = conv.get(f"{key}_date_time", "")
    for q in questions:
        top = store.search(q["user"], q["question"], limit=CANDIDATES if reranker else k)
        arms = {"memory": top[:k]}
        if reranker:
            scores = reranker.scores(q["question"], [m.text for m in top])
            arms["rerank"] = [top[i] for i in sorted(range(len(top)), key=lambda i: scores[i], reverse=True)][:k]
        q["context"], q["evidence_recall"] = {}, {}
        for arm, memories in arms.items():
            dia = [min(owners[m.id]) for m in memories]
            q["context"][arm] = [(date_of[d], m.text) for d, m in zip(dia, memories)]
            got = set().union(*(owners[m.id] for m in memories)) if memories else set()
            q["evidence_recall"][arm] = len(set(q["evidence"]) & got) / len(q["evidence"])


def longmemeval_question(entry: dict, embedder, reranker, k: int) -> dict:
    turns, _ = build_corpora(entry)
    date_of = dict(zip(entry["haystack_session_ids"], entry["haystack_dates"]))
    ranking, reranked, _, _ = rank_documents(turns, entry["question"], embedder, reranker)
    evidence = {i for i, (doc_id, _) in enumerate(turns) if "answer" in doc_id}
    q = {"id": entry["question_id"], "dataset": "longmemeval", "category": entry["question_type"],
         "question": entry["question"], "gold": str(entry["answer"]), "date": entry["question_date"],
         "context": {}, "evidence_recall": {}}
    for arm, order in (("memory", ranking), ("rerank", reranked)):
        if order is None:
            continue
        top = order[:k]
        q["context"][arm] = [(date_of["_".join(turns[i][0].split("_")[:-1]).replace("noans", "answer")],
                              "User: " + turns[i][1][:2000]) for i in top]
        q["evidence_recall"][arm] = len(evidence & set(top)) / len(evidence)
    return q


# --- prompts, judging and scoring --------------------------------------------------------------------------------

def answer_prompt(q: dict, arm: str) -> str:
    when = f"Today's date: {q['date']}\n" if q["date"] else ""
    if arm == "none":
        return f"{when}Question: {q['question']}"
    lines = "\n".join(f"- [{date}] {text}" for date, text in q["context"][arm])
    return f"Memories retrieved from the conversations, most relevant first:\n{lines}\n\n{when}Question: {q['question']}"


def judge_prompt(q: dict, response: str) -> str:
    rule = JUDGE_RULES.get(q["category"], JUDGE_RULES["default"])
    return (f"Question: {q['question']}\nCorrect answer: {q['gold']}\nModel response: {response}\n\n{rule}\n"
            "Is the model response correct? Give the reason, then the verdict.")


def parse_verdict(text: str):
    """True for yes, False for no, from the last 'Verdict:' line; None if there is none (counted wrong, reported)."""
    found = re.findall(r"verdict:\W*(yes|no)\b", text.lower())
    return found[-1] == "yes" if found else None


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD-style token F1, the metric LoCoMo's authors report (lower-case, no punctuation or articles)."""
    def tokens(s):
        s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
        return [w for w in s.split() if w not in ("a", "an", "the", "and")]

    p, g = tokens(prediction), tokens(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


# --- the spend guard ---------------------------------------------------------------------------------------------

class Spend:
    """Thread-safe: refuses a call once `max_calls` were made or the cost so far reached `max_usd`."""

    def __init__(self, models: list, max_calls: int, max_usd: float) -> None:
        self.models, self.max_calls, self.max_usd = models, max_calls, max_usd
        self.calls = 0
        self._lock = threading.Lock()

    def tokens(self) -> tuple:
        return (sum(m.input_tokens for m in self.models), sum(m.output_tokens for m in self.models))

    def usd(self) -> float:
        tin, tout = self.tokens()
        return tin * PRICE_IN / 1e6 + tout * PRICE_OUT / 1e6

    def call(self, model, system: str, user: str) -> str:
        with self._lock:
            if self.calls >= self.max_calls:
                raise RuntimeError(f"call cap of {self.max_calls} reached")
            if self.usd() >= self.max_usd:
                raise RuntimeError(f"spend cap of ${self.max_usd} reached")
            self.calls += 1
        return model.complete(system, user)


def run_arm(q: dict, arm: str, answerer, judge, spend: Spend) -> dict:
    out = {"answer": "", "verdict": None, "judge_raw": "", "f1": 0.0, "error": None}
    try:
        out["answer"] = spend.call(answerer, ANSWER_SYSTEM, answer_prompt(q, arm)).strip()
        out["judge_raw"] = spend.call(judge, JUDGE_SYSTEM, judge_prompt(q, out["answer"])).strip()
        out["verdict"] = parse_verdict(out["judge_raw"])
    except Exception as exc:  # a failed call is recorded and counted as wrong, never retried silently
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["f1"] = token_f1(out["answer"], q["gold"])
    return out


# --- report ------------------------------------------------------------------------------------------------------

def summarise(questions: list, arms: list) -> str:
    lines = []
    for dataset in ("locomo", "longmemeval"):
        qs = [q for q in questions if q["dataset"] == dataset]
        if not qs:
            continue
        cats = sorted({q["category"] for q in qs}) + ["all"]
        head = " | ".join(f"{a} acc" for a in arms)
        recall_head = " | ".join(f"{a} evidence recall@k" for a in arms if a != "none")
        lines += [f"## {dataset}", "", f"| Category | n | {head} | {recall_head} | memory hurt / helped |",
                  "|---|---|" + "---|" * (len(arms) + len(arms) - 1 + 1)]
        for c in cats:
            sub = [q for q in qs if c == "all" or q["category"] == c]
            accs = " | ".join(f"{sum(q['arms'][a]['verdict'] is True for q in sub) / len(sub):.3f}" for a in arms)
            recs = " | ".join(f"{sum(q['evidence_recall'][a] for q in sub) / len(sub):.3f}" for a in arms if a != "none")
            hurt = sum(q["arms"]["none"]["verdict"] is True and q["arms"]["memory"]["verdict"] is not True for q in sub)
            helped = sum(q["arms"]["none"]["verdict"] is not True and q["arms"]["memory"]["verdict"] is True for q in sub)
            bold = "**" if c == "all" else ""
            lines.append(f"| {bold}{c}{bold} | {len(sub)} | {accs} | {recs} | {hurt} / {helped} |")
        lines.append("")
        for a in arms:
            ok = sum(q["arms"][a]["verdict"] is True for q in qs)
            lo, hi = wilson(ok, len(qs))
            f1 = sum(q["arms"][a]["f1"] for q in qs) / len(qs)
            lines.append(f"{a}: {ok}/{len(qs)} judged correct (95% Wilson interval {lo:.3f}-{hi:.3f}), mean token F1 {f1:.3f}")
        lines.append("")
    unparsed = sum(q["arms"][a]["verdict"] is None and not q["arms"][a]["error"] for q in questions for a in arms)
    errors = sum(bool(q["arms"][a]["error"]) for q in questions for a in arms)
    lines.append(f"judge replies that were neither yes nor no (counted wrong): {unparsed}; failed calls (counted wrong): {errors}")
    lines.append("'memory hurt / helped' compares the memory arm with the no-memory arm: hurt = right without memory, "
                 "wrong with it; helped = the reverse.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--locomo", type=Path, default=ROOT / ".data" / "locomo" / "locomo10.json")
    parser.add_argument("--longmemeval", type=Path, default=ROOT / ".data" / "longmemeval" / "longmemeval_s_cleaned.json")
    parser.add_argument("--locomo-per-category", type=int, default=0)
    parser.add_argument("--longmemeval-per-type", type=int, default=0)
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="fastembed")
    parser.add_argument("--reranker", choices=["none", "minilm"], default="none")
    parser.add_argument("--k", type=int, default=10, help="memories given to the model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-calls", type=int, required=True, help="hard cap on model calls")
    parser.add_argument("--max-usd", type=float, default=1.0, help="stop once the computed cost reaches this")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="write the per-question raw output here (JSON lines)")
    args = parser.parse_args(argv)

    if os.getenv("ANTHROPIC_BASE_URL"):
        print("ANTHROPIC_BASE_URL is set; unset it so the calls go to the Anthropic API directly.")
        return 2
    arms = ["none", "memory"] + (["rerank"] if args.reranker != "none" else [])
    questions, entries = [], []
    if args.locomo_per_category:
        samples = json.loads(args.locomo.read_text(encoding="utf-8"))
        picked = stratified_sample(locomo_questions(samples), lambda q: q["category"], args.locomo_per_category, args.seed)
    else:
        samples, picked = [], []
    if args.longmemeval_per_type:
        scored = [e for e in json.loads(args.longmemeval.read_text(encoding="utf-8")) if is_scored(e)[0]]
        entries = stratified_sample(scored, lambda e: e["question_type"], args.longmemeval_per_type, args.seed)

    planned = (len(picked) + len(entries)) * len(arms) * 2  # one answer and one judge call per question and arm
    print(f"{len(picked)} LoCoMo + {len(entries)} LongMemEval questions, arms {arms}: {planned} model calls planned.")
    if planned > args.max_calls:
        print(f"Refusing to start: {planned} planned calls exceed --max-calls {args.max_calls}.")
        return 2
    answerer, judge = llm_from_env("REPLY"), llm_from_env("JUDGE")
    if not (isinstance(answerer, AnthropicLLM) and isinstance(judge, AnthropicLLM)):
        print("Set LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY and LLM_MODEL (see the README); stopping.")
        return 2
    print(f"answering model: {answerer.model}, judge: {judge.model}, effort: {answerer.effort}, k={args.k}, "
          f"embedder: {args.embedder}, reranker: {args.reranker}, seed {args.seed}")

    start = time.perf_counter()
    embedder, reranker = embedder_from_name(args.embedder), reranker_from_name(args.reranker)
    if picked:
        retrieve_locomo(picked, samples, embedder, reranker, args.k)
    questions = picked + [longmemeval_question(e, embedder, reranker, args.k) for e in entries]
    retrieval_s = time.perf_counter() - start

    spend = Spend([answerer, judge], args.max_calls, args.max_usd)
    jobs = [(q, a) for q in questions for a in arms]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: run_arm(job[0], job[1], answerer, judge, spend), jobs))
    for (q, a), r in zip(jobs, results):
        q.setdefault("arms", {})[a] = r

    print("\n" + summarise(questions, arms))
    tin, tout = spend.tokens()
    print(f"\nmodel calls: {spend.calls} (cap {args.max_calls}); tokens: {tin} input, {tout} output "
          f"(answers {answerer.input_tokens} in / {answerer.output_tokens} out, judge {judge.input_tokens} in / "
          f"{judge.output_tokens} out)")
    print(f"cost at list price (${PRICE_IN}/M in, ${PRICE_OUT}/M out): ${spend.usd():.4f}")
    print(f"retrieval {retrieval_s:.0f} s, total {time.perf_counter() - start:.0f} s")
    if args.out:
        with args.out.open("w", encoding="utf-8") as f:
            for q in questions:
                f.write(json.dumps({k: v for k, v in q.items() if k != "context"}, ensure_ascii=False) + "\n")
        print(f"raw output: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

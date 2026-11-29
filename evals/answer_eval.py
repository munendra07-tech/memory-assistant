"""End-to-end answer eval: does the reply the user reads contain the right fact, and never another user's?

For each case in evals/cases.jsonl (or --cases): the case's facts are stored with the rule-based extractor
(no model call), then its question is sent through the real POST /chat endpoint, which recalls memories and
asks the language model for the reply. One model call per case. The reply passes if, after lower-casing and
expanding contractions ("doesn't" -> "does not"), it contains every expected phrase and no forbidden one
(forbidden text is another user's data, so a hit is a privacy leak at the answer level).

String matching is strict: a correct answer worded differently ("avoids eggs" for "not eat eggs") fails.
Every failed reply is printed in full so it can be judged by hand; no score is adjusted silently.

    # spends money: set LLM_PROVIDER=anthropic, ANTHROPIC_API_KEY, LLM_MODEL (or REPLY_LLM_MODEL), LLM_EFFORT
    python evals/answer_eval.py --embedder fastembed --max-llm-calls 30
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402
from app.extract import extractor_from_name  # noqa: E402
from app.llm import BudgetedLLM, EchoLLM, llm_from_env  # noqa: E402
from app.main import create_app  # noqa: E402
from app.memory import MemoryStore  # noqa: E402

sys.path.insert(0, str(ROOT / "evals"))
from run_evals import load_cases  # noqa: E402


def normalise(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    return re.sub(r"\s+", " ", text)


def run_case(case: dict, llm, embedder) -> dict:
    store = MemoryStore(embedder)
    extractor = extractor_from_name("rules")
    for turn in case["turns"]:
        for fact in extractor.extract(turn["message"]):
            store.add(turn["user_id"], fact.text, key=fact.key)
    app = create_app(store=store, extractor=extractor, llm=llm, api_key="", rate_limit_per_minute=10_000)
    question = case["question"]
    response = TestClient(app).post("/chat", json={"user_id": question["user_id"], "message": question["text"]})
    if response.status_code != 200:
        return {"id": case["id"], "category": case["category"], "passed": False, "reply": "",
                "missing": case["expect"], "leaked": [], "error": f"HTTP {response.status_code}: {response.text[:200]}"}
    reply = response.json()["reply"]
    said = normalise(reply)
    missing = [e for e in case["expect"] if normalise(e) not in said]
    leaked = [f for f in case["forbid"] if normalise(f) in said]
    return {"id": case["id"], "category": case["category"], "passed": not missing and not leaked,
            "reply": reply, "missing": missing, "leaked": leaked, "error": None}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=ROOT / "evals" / "cases.jsonl")
    parser.add_argument("--embedder", choices=["hash", "fastembed"], default="hash")
    parser.add_argument("--max-llm-calls", type=int, default=30, help="hard cap on model calls (spend guard)")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    print(f"One model call per case: {len(cases)} calls planned.")
    if len(cases) > args.max_llm_calls:
        print(f"Refusing to start: {len(cases)} planned calls exceed --max-llm-calls {args.max_llm_calls}.")
        return 2
    inner = llm_from_env("REPLY")
    if isinstance(inner, EchoLLM):
        print("No language model is configured (see 'Use Claude as the language model' in the README); stopping.")
        return 2
    llm = BudgetedLLM(inner, args.max_llm_calls)
    model = getattr(inner, "model", "?")
    print(f"model: {model}, embedder: {args.embedder}, cases: {args.cases.name}\n")

    results = [run_case(c, llm, embedder_from_name(args.embedder)) for c in cases]
    for r in results:
        print(f"{r['id']:<24}{r['category']:<12}{'PASS' if r['passed'] else 'FAIL'}")
    leaks = sum(bool(r["leaked"]) for r in results)
    print(f"\noverall {sum(r['passed'] for r in results)}/{len(results)}, answers leaking another user's data: {leaks}")
    print(f"model calls: {llm.calls}")
    if hasattr(inner, "input_tokens"):
        print(f"tokens used: {inner.input_tokens} input, {inner.output_tokens} output")
    failed = [r for r in results if not r["passed"]]
    if failed:
        print("\nFailed replies, in full, for review by hand:")
        for r in failed:
            why = r["error"] or f"missing={r['missing']} leaked={r['leaked']}"
            print(f"\n[{r['id']}] {why}\n{r['reply']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import answer_accuracy as aa  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402

LOCOMO = [{
    "sample_id": "conv-1",
    "conversation": {
        "speaker_a": "Asha", "speaker_b": "Ravi",
        "session_1_date_time": "1:00 pm on 8 May, 2023",
        "session_1": [{"speaker": "Asha", "dia_id": "D1:1", "text": "I adopted a beagle called Bruno."},
                      {"speaker": "Ravi", "dia_id": "D1:2", "text": "I started learning the violin."}],
    },
    "qa": [{"question": "What is the name of Asha's dog?", "answer": "Bruno", "evidence": ["D1:1"], "category": 4},
           {"question": "Which instrument does Ravi play?", "answer": "violin", "evidence": ["D1:2"], "category": 1},
           {"question": "Adversarial", "adversarial_answer": "x", "evidence": ["D1:1"], "category": 5}],
}]


class FakeLLM:
    """Stands in for AnthropicLLM: the answerer repeats the first memory it was given, the judge checks the gold."""

    def __init__(self, role):
        self.role, self.input_tokens, self.output_tokens, self.prompts = role, 0, 0, []

    def complete(self, system, user):
        self.prompts.append(user)
        self.input_tokens += 100
        self.output_tokens += 10
        if self.role == "judge":
            gold = user.split("Correct answer: ")[1].split("\n")[0].lower()
            response = user.split("Model response: ")[1].split("\n")[0].lower()
            return "Compared.\nVerdict: " + ("yes" if gold in response else "no")
        if "Memories retrieved" in user:
            return user.split("\n")[1]
        return "I don't know."


def test_sampling_is_stratified_and_repeatable():
    items = [{"g": g, "n": n} for g in "ab" for n in range(10)] + [{"g": "c", "n": 0}]
    one = aa.stratified_sample(items, lambda x: x["g"], 3, seed=0)
    assert one == aa.stratified_sample(items, lambda x: x["g"], 3, seed=0)
    assert Counter(x["g"] for x in one) == {"a": 3, "b": 3, "c": 1}


def test_locomo_questions_skip_adversarial_and_keep_the_evidence():
    qs = aa.locomo_questions(LOCOMO)
    assert [q["category"] for q in qs] == ["4", "1"]
    assert qs[0]["evidence"] == ["D1:1"] and qs[0]["gold"] == "Bruno"


def test_verdicts_f1_and_interval():
    assert aa.parse_verdict("It matches.\nVerdict: yes") is True
    assert aa.parse_verdict("It says no to yes... **Verdict: No**") is False
    assert aa.parse_verdict("yes") is None and aa.parse_verdict("") is None
    assert aa.token_f1("The dog is Bruno", "Bruno") == pytest.approx(0.5)
    assert aa.token_f1("", "Bruno") == 0.0
    lo, hi = aa.wilson(5, 10)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1


def test_memory_arm_sees_dated_memories_and_the_no_memory_arm_sees_none():
    qs = aa.locomo_questions(LOCOMO)
    aa.retrieve_locomo(qs, LOCOMO, embedder_from_name("hash"), None, k=1)
    dog = qs[0]
    assert dog["evidence_recall"]["memory"] == 1.0
    assert "[1:00 pm on 8 May, 2023] Asha: I adopted a beagle" in aa.answer_prompt(dog, "memory")
    assert "Memories" not in aa.answer_prompt(dog, "none") and "beagle" not in aa.answer_prompt(dog, "none")


def test_judge_rules_follow_the_question_type():
    q = {"question": "q", "gold": "g", "category": "temporal-reasoning"}
    assert "off-by-one" in aa.judge_prompt(q, "r")
    q["category"] = "3"
    assert aa.JUDGE_RULES["default"] in aa.judge_prompt(q, "r")


def test_spend_guard_stops_at_the_call_cap_and_the_dollar_cap():
    model = FakeLLM("answer")
    spend = aa.Spend([model], max_calls=2, max_usd=10)
    spend.call(model, "s", "u")
    spend.call(model, "s", "u")
    with pytest.raises(RuntimeError, match="call cap"):
        spend.call(model, "s", "u")
    model.input_tokens = 20_000_000  # $2 at $0.10 per million
    with pytest.raises(RuntimeError, match="spend cap"):
        aa.Spend([model], max_calls=100, max_usd=1.0).call(model, "s", "u")


def test_a_failed_call_is_recorded_and_counted_wrong():
    class Broken(FakeLLM):
        def complete(self, system, user):
            raise RuntimeError("network down")

    q = {"question": "q", "gold": "g", "category": "1", "date": None, "context": {}}
    r = aa.run_arm(q, "none", Broken("answer"), FakeLLM("judge"), aa.Spend([], 10, 1))
    assert r["verdict"] is None and r["error"].startswith("RuntimeError")


def test_end_to_end_with_fake_models(tmp_path, monkeypatch, capsys):
    data = tmp_path / "locomo.json"
    data.write_text(json.dumps(LOCOMO))
    answerer, judge = FakeLLM("answer"), FakeLLM("judge")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr(aa, "AnthropicLLM", FakeLLM)
    monkeypatch.setattr(aa, "llm_from_env", lambda role: answerer if role == "REPLY" else judge)
    for model in (answerer, judge):
        model.model, model.effort = "fake", "low"
    out = tmp_path / "raw.jsonl"
    code = aa.main(["--locomo", str(data), "--locomo-per-category", "5", "--embedder", "hash", "--k", "1",
                    "--max-calls", "8", "--out", str(out)])
    text = capsys.readouterr().out
    assert code == 0 and "8 model calls planned" in text
    assert "none: 0/2 judged correct" in text and "memory: 2/2 judged correct" in text
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2 and "context" not in rows[0] and rows[0]["arms"]["memory"]["verdict"] is True


def test_refuses_over_the_cap_and_with_a_base_url(tmp_path, monkeypatch, capsys):
    data = tmp_path / "locomo.json"
    data.write_text(json.dumps(LOCOMO))
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert aa.main(["--locomo", str(data), "--locomo-per-category", "5", "--max-calls", "7"]) == 2
    assert "Refusing to start" in capsys.readouterr().out
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://proxy.invalid")
    assert aa.main(["--locomo", str(data), "--locomo-per-category", "5", "--max-calls", "100"]) == 2


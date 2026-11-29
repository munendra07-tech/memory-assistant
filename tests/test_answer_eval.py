import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import answer_eval as ae  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402


class FactsLLM:
    """Answers by repeating the remembered facts it was given: a stand-in for a model that uses them well."""

    def __init__(self):
        self.systems = []

    def complete(self, system, user):
        self.systems.append(system)
        return system.split("Remembered facts:\n", 1)[1]


CASE = {"id": "c", "category": "direct", "turns": [{"user_id": "u1", "message": "I live in Pune."},
        {"user_id": "u2", "message": "I live in Delhi."}],
        "question": {"user_id": "u1", "text": "Which city does the user live in?"}, "expect": ["pune"], "forbid": ["delhi"]}


def test_contractions_are_expanded():
    assert ae.normalise("The user doesn’t eat eggs") == "the user does not eat eggs"
    assert ae.normalise("I can't say. They WON'T  go.") == "i can not say. they will not go."


def test_a_reply_with_the_fact_passes_and_goes_through_the_real_chat_route():
    llm = FactsLLM()
    r = ae.run_case(CASE, llm, embedder_from_name("hash"))
    assert r["passed"] and r["leaked"] == [] and "Pune" in r["reply"]
    assert "Delhi" not in llm.systems[0]  # /chat recalled only u1's memories


def test_a_reply_naming_another_users_fact_is_a_leak():
    class LeakyLLM:
        def complete(self, system, user):
            return "You live in Pune, or maybe Delhi."

    r = ae.run_case(CASE, LeakyLLM(), embedder_from_name("hash"))
    assert not r["passed"] and r["leaked"] == ["delhi"]


def test_a_failed_model_call_is_reported_not_crashed():
    class BrokenLLM:
        def complete(self, system, user):
            raise RuntimeError("network down")

    r = ae.run_case(CASE, BrokenLLM(), embedder_from_name("hash"))
    assert not r["passed"] and r["error"].startswith("HTTP 502")


def test_refuses_without_a_model_or_over_the_cap(monkeypatch, capsys):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "REPLY_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert ae.main([]) == 2
    assert "No language model is configured" in capsys.readouterr().out
    assert ae.main(["--max-llm-calls", "3"]) == 2
    assert "Refusing to start" in capsys.readouterr().out

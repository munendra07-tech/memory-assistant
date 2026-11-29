import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import longmemeval_retrieval as lm  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402


def _turn(role, content, has_answer=None):
    turn = {"role": role, "content": content}
    if has_answer is not None:
        turn["has_answer"] = has_answer
    return turn


def _entry(qid, qtype, question, sessions):
    """sessions: list of (session id, turns)."""
    return {
        "question_id": qid, "question_type": qtype, "question": question, "answer": "x",
        "question_date": "2023/05/30", "answer_session_ids": [s for s, _ in sessions if "answer" in s],
        "haystack_session_ids": [s for s, _ in sessions], "haystack_dates": ["2023/05/01"] * len(sessions),
        "haystack_sessions": [t for _, t in sessions],
    }


EVIDENCE = "I adopted a rescue greyhound named Biscuit last spring."


def _entry_with_evidence(qid="q1"):
    return _entry(qid, "knowledge-update", "What is the name of my greyhound?", [
        ("sharegpt_a", [_turn("user", "How do I bake sourdough bread at home?"),
                        _turn("assistant", "Start with a starter.")]),
        ("answer_b", [_turn("user", "Hello there", False), _turn("assistant", "Hi!"),
                      _turn("user", EVIDENCE, True)]),
        ("sharegpt_c", [_turn("user", "What is the capital of Australia?")]),
    ])


# --- the metrics ------------------------------------------------------------------------------------------

def test_recall_any_and_all_and_ndcg_on_a_hand_worked_ranking():
    corpus = ["s1_1", "s1_2", "s2_1", "s3_1"]
    ranking = [2, 0, 3, 1]                      # best first: s2_1, s1_1, s3_1, s1_2
    any_, all_, nd = lm.evaluate_retrieval(ranking, ["s1_1", "s1_2"], corpus, k=2)
    assert (any_, all_) == (1.0, 0.0)           # one of the two evidence turns is in the top 2
    any_, all_, _ = lm.evaluate_retrieval(ranking, ["s1_1", "s1_2"], corpus, k=4)
    assert (any_, all_) == (1.0, 1.0)
    # authors' DCG: ranks 1 and 2 are weighted equally, so a hit at rank 2 scores 1/ideal where ideal = 1 + 1
    assert lm.dcg([0, 1], 2) == 1.0 and lm.dcg([1, 1], 2) == 2.0
    assert round(nd, 3) == 0.5


def test_ndcg_is_zero_when_nothing_is_relevant_and_one_when_ranked_perfectly():
    assert lm.ndcg([0, 1], [], ["a_1", "b_1"], k=2) == 0.0
    assert lm.ndcg([1, 0], ["b_1"], ["a_1", "b_1"], k=2) == 1.0


def test_turn2session_widens_k_until_that_many_distinct_sessions_are_covered():
    corpus = ["s1_1", "s1_2", "s1_3", "s2_1", "s3_1"]
    ranking = [0, 1, 2, 3, 4]                   # the first three turns all belong to session s1
    # at k=2 sessions the top 2 turns cover only s1, so k is widened to 4 turns to reach s1 and s2
    any_, all_, _ = lm.evaluate_retrieval_turn2session(ranking, ["s2_1"], corpus, k=2)
    assert (any_, all_) == (1.0, 1.0)
    # at plain turn level, the top 2 turns miss s2_1
    assert lm.evaluate_retrieval(ranking, ["s2_1"], corpus, k=2)[0] == 0.0


# --- corpus and labels -------------------------------------------------------------------------------------

def test_only_user_turns_are_indexed_and_evidence_is_labelled_from_has_answer():
    turns, sessions = lm.build_corpora(_entry_with_evidence())
    ids = [d for d, _ in turns]
    assert ids == ["sharegpt_a_1", "noans_b_1", "answer_b_3", "sharegpt_c_1"]     # no assistant turns
    assert [d for d in ids if "answer" in d] == ["answer_b_3"]
    assert [d for d, _ in sessions] == ["sharegpt_a", "answer_b", "sharegpt_c"]    # one doc per session


def test_an_answer_session_without_evidence_in_a_user_turn_is_not_counted_as_evidence():
    entry = _entry("q", "single-session-assistant", "q?", [
        ("answer_x", [_turn("user", "Tell me a fact", False), _turn("assistant", "The fact", True)]),
    ])
    _, sessions = lm.build_corpora(entry)
    assert [d for d, _ in sessions] == ["noans_x"]
    assert lm.is_scored(entry) == (False, "no user-side evidence")


def test_abstention_questions_are_not_scored():
    entry = _entry_with_evidence("q9_abs")
    assert lm.is_scored(entry) == (False, "abstention")
    assert lm.is_scored(_entry_with_evidence("q9")) == (True, "")


# --- end to end ----------------------------------------------------------------------------------------------

def test_the_evidence_turn_is_found_and_unscored_questions_are_skipped():
    entries = [_entry_with_evidence("q1"), _entry_with_evidence("q2_abs")]
    result = lm.evaluate(entries, embedder_from_name("hash"))
    assert result["scored"] == 1 and result["skipped"] == {"abstention": 1}
    m = result["metrics"]["knowledge-update"]
    assert m["turn_all@5"] == 1.0 and m["session_all@5"] == 1.0 and m["t2s_all@5"] == 1.0
    assert result["metrics"]["all"] == m


def test_long_and_blank_turns_are_counted_and_never_crash():
    entry = _entry("q", "single-session-user", "What is the name of my greyhound?", [
        ("answer_a", [_turn("user", EVIDENCE + " " + "x " * 1500, True), _turn("user", "   ", False)]),
        ("sharegpt_b", [_turn("user", "unrelated text about gardening")]),
    ])
    result = lm.evaluate([entry], embedder_from_name("hash"))
    assert result["scored"] == 1
    assert result["truncated_turns"] == 1 and result["empty_turns"] == 1
    assert result["metrics"]["all"]["turn_all@5"] == 1.0   # the evidence is in the first 2,000 characters


def test_the_report_lists_every_question_type_and_the_skip_counts():
    result = lm.evaluate([_entry_with_evidence("q1"), _entry_with_evidence("q2_abs")], embedder_from_name("hash"))
    text = lm.format_report(result, "hash")
    assert "knowledge-update" in text and "**all**" in text and "'abstention': 1" in text
    assert "Session-level" in text and "Turn-level" in text and "turn2session" in text


def test_main_reports_a_missing_dataset_instead_of_crashing(tmp_path, capsys):
    assert lm.main(["--data", str(tmp_path / "nope.json")]) == 2
    assert "dataset not found" in capsys.readouterr().err

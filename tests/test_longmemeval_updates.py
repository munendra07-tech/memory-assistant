"""The knowledge-update scorer: which evidence is new, which is old, and whether the new one comes first."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import longmemeval_retrieval as lm  # noqa: E402
import longmemeval_updates as lu  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402

OLD = "My 5K personal best is 27 minutes 12 seconds."
NEW = "I just ran my 5K in 25 minutes 50 seconds, a new personal best!"


def _update_entry(dates=("2023/05/01 (Mon) 10:00", "2023/05/02 (Tue) 10:00", "2023/06/01 (Thu) 10:00")):
    sessions = [
        ("answer_old", [{"role": "user", "content": OLD, "has_answer": True}]),
        ("sharegpt_x", [{"role": "user", "content": "How do I bake sourdough bread at home?"}]),
        ("answer_new", [{"role": "user", "content": NEW, "has_answer": True}]),
    ]
    return {
        "question_id": "ku1", "question_type": "knowledge-update", "question": "What is my 5K personal best?",
        "answer": "25:50", "question_date": "2023/06/10", "answer_session_ids": ["answer_old", "answer_new"],
        "haystack_session_ids": [s for s, _ in sessions], "haystack_dates": list(dates),
        "haystack_sessions": [t for _, t in sessions],
    }


def _turn_ids(entry):
    turns, _ = lm.build_corpora(entry)
    return [d for d, _ in turns]


def test_the_latest_evidence_session_is_new_and_earlier_ones_are_old():
    entry = _update_entry()
    ids = _turn_ids(entry)
    new, old = lu.split_evidence(entry, ids)
    assert [ids[i] for i in new] == [i for i in ids if i.startswith("answer_new")]
    assert [ids[i] for i in old] == [i for i in ids if i.startswith("answer_old")]


def test_evidence_all_on_one_date_has_no_old_side_and_is_not_scored():
    entry = _update_entry(dates=("2023/05/01 (Mon) 10:00",) * 3)
    assert lu.split_evidence(entry, _turn_ids(entry))[1] == set()
    assert lu.score_question(entry, embedder_from_name("hash")) is None


def test_score_ranking_on_hand_worked_rankings():
    # new evidence is doc 0, old is doc 1, doc 2 is a distractor
    new_first = lu.score_ranking([0, 2, 1], {0}, {1})
    assert new_first["new_first"] == 1.0 and new_first["new@1"] == 1.0 and new_first["old_only@1"] == 0.0
    old_first = lu.score_ranking([1, 2, 0], {0}, {1})
    assert old_first["new_first"] == 0.0
    assert old_first["old_only@1"] == 1.0 and old_first["new@5"] == 1.0 and old_first["old_only@5"] == 0.0
    neither = lu.score_ranking([2], {0}, {1})
    assert neither["new_first"] == 0.0 and neither["old_only@1"] == 0.0


def test_every_arm_is_scored_and_the_dates_give_recency_something_to_order():
    result = lu.score_question(_update_entry(), embedder_from_name("hash"))
    assert set(result) == set(lu.ARMS)
    assert result["hybrid+recency"]["new@5"] == 1.0


def test_session_time_accepts_dates_with_and_without_a_time_of_day():
    assert lm.session_time("2023/05/01 (Mon) 10:30").hour == 10
    assert lm.session_time("2023/05/01").tzinfo is not None

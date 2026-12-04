import sys
from pathlib import Path

import pytest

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


# --- the opt-in reranker ---------------------------------------------------------------------------------------

class _KeywordReranker:
    """A stand-in cross-encoder: texts containing the keyword score 1, others 0. No model needed."""

    def __init__(self, keyword, candidates=50):
        self.keyword, self.candidates, self.calls = keyword, candidates, []

    def scores(self, query, texts):
        self.calls.append(len(texts))
        return [1.0 if self.keyword in t else 0.0 for t in texts]


def test_rerank_order_reorders_only_the_top_candidates_and_keeps_ties_in_embedding_order():
    docs = [("d0", "plain"), ("d1", "has KEY"), ("d2", "plain too"), ("d3", "also KEY"), ("d4", "tail KEY")]
    ranking = [0, 1, 2, 3, 4]                       # embedding order
    out = lm.rerank_order(docs, "q", ranking, _KeywordReranker("KEY", candidates=4))
    assert out == [1, 3, 0, 2, 4]                   # KEY turns first (stable), d4 is below the cut and stays last
    assert lm.rerank_order(docs, "q", [0], _KeywordReranker("KEY")) == [0]   # fewer than 2 candidates: unchanged


def test_the_reranked_arm_is_scored_separately_and_the_embedding_arm_is_unchanged():
    entry = _entry_with_evidence("q1")
    plain = lm.evaluate([entry], embedder_from_name("hash"))
    reranker = _KeywordReranker("greyhound")
    both = lm.evaluate([entry], embedder_from_name("hash"), reranker=reranker)
    assert both["metrics"]["all"]["turn_any@5"] == plain["metrics"]["all"]["turn_any@5"]    # embedding arm identical
    assert both["metrics"]["all"]["rr_turn_all@5"] == 1.0 and "rr_session_any@10" in both["metrics"]["all"]
    assert reranker.calls                                        # the reranker was really used


def test_a_reranker_that_prefers_the_wrong_turn_lowers_the_reranked_arm_only():
    entry = _entry("q", "single-session-user", "What is the name of my greyhound?", [
        ("answer_a", [_turn("user", EVIDENCE, True)]),
        ("sharegpt_b", [_turn("user", "I love baking sourdough bread every weekend")]),
        ("sharegpt_c", [_turn("user", "My sourdough starter is called Doughy McDoughface")]),
        ("sharegpt_d", [_turn("user", "Tell me about the history of Rome in detail")]),
    ])
    result = lm.evaluate([entry], embedder_from_name("hash"), reranker=_KeywordReranker("sourdough"))
    m = result["metrics"]["all"]
    # two wrong turns pushed above the evidence put it at rank 3 (the authors' DCG weights ranks 1 and 2 equally)
    assert m["turn_ndcg@5"] == 1.0 and m["rr_turn_ndcg@5"] < 1.0


def test_the_report_labels_the_reranked_arm():
    result = lm.evaluate([_entry_with_evidence("q1")], embedder_from_name("hash"), reranker=_KeywordReranker("x"))
    assert "reranker" in lm.format_report(result, "hash", arm="rr_")
    assert "reranker" not in lm.format_report(result, "hash")


# --- keyword and hybrid arms (--hybrid) ------------------------------------------------------------------------

def test_hybrid_adds_keyword_and_hybrid_arms_and_leaves_the_dense_arm_unchanged():
    entry = _entry_with_evidence("q1")
    plain = lm.evaluate([entry], embedder_from_name("hash"))["metrics"]["all"]
    both = lm.evaluate([entry], embedder_from_name("hash"), hybrid=True)["metrics"]["all"]
    assert {k: v for k, v in both.items() if k in plain} == plain          # dense metrics identical
    assert both["sp_turn_any@5"] == 1.0 and both["hy_turn_any@5"] == 1.0    # "greyhound" is a shared keyword
    assert not any(k.startswith(("rr_", "hyrr_")) for k in both)           # no reranker, no reranked arms


def test_hybrid_with_a_reranker_scores_both_reranked_arms():
    result = lm.evaluate([_entry_with_evidence("q1")], embedder_from_name("hash"),
                         reranker=_KeywordReranker("greyhound"), hybrid=True)
    m = result["metrics"]["all"]
    assert m["rr_turn_all@5"] == 1.0 and m["hyrr_turn_all@5"] == 1.0
    assert "keyword search only" in lm.format_report(result, "hash", arm="sp_")
    assert "hybrid + cross-encoder" in lm.format_report(result, "hash", arm="hyrr_")


def test_rank_documents_keeps_its_original_return_shape():
    docs = [("d0", "bread"), ("d1", "greyhound Biscuit")]
    ranking, reranked, truncated, empty = lm.rank_documents(docs, "greyhound", embedder_from_name("hash"))
    assert ranking[0] == 1 and reranked is None and (truncated, empty) == (0, 0)


# --- resuming a long run from a checkpoint ---------------------------------------------------------------------

SETTINGS = {"embedder": "hash", "reranker": "none", "hybrid": True}


def _three():
    return [_entry_with_evidence("q1"), _entry_with_evidence("q2_abs"), _entry_with_evidence("q3")]


def test_a_resumed_run_reports_exactly_what_an_uninterrupted_run_reports(tmp_path):
    hash_embedder = embedder_from_name("hash")
    whole = lm.evaluate(_three(), hash_embedder, hybrid=True)
    ckpt = tmp_path / "run.jsonl"
    lm.evaluate(_three()[:2], hash_embedder, hybrid=True, checkpoint=ckpt, settings=SETTINGS)  # "killed" after q2
    resumed = lm.evaluate(_three(), hash_embedder, hybrid=True, checkpoint=ckpt, settings=SETTINGS)
    assert resumed["resumed"] == 1 and resumed["scored"] == 2
    assert resumed["metrics"] == whole["metrics"] and resumed["skipped"] == whole["skipped"]
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 3  # header + q1 + q3, nothing scored twice


def test_saved_questions_are_not_scored_again(tmp_path, monkeypatch):
    ckpt = tmp_path / "run.jsonl"
    lm.evaluate(_three(), embedder_from_name("hash"), hybrid=True, checkpoint=ckpt, settings=SETTINGS)
    monkeypatch.setattr(lm, "score_question", lambda *a, **k: pytest.fail("rescored a saved question"))
    assert lm.evaluate(_three(), embedder_from_name("hash"), hybrid=True, checkpoint=ckpt,
                       settings=SETTINGS)["resumed"] == 2


def test_a_line_cut_short_by_a_kill_is_scored_again(tmp_path):
    ckpt = tmp_path / "run.jsonl"
    lm.evaluate(_three()[:1], embedder_from_name("hash"), hybrid=True, checkpoint=ckpt, settings=SETTINGS)
    with ckpt.open("a", encoding="utf-8") as f:
        f.write('{"question_id": "q3", "metr')  # what a process killed mid-write leaves behind
    result = lm.evaluate(_three(), embedder_from_name("hash"), hybrid=True, checkpoint=ckpt, settings=SETTINGS)
    assert result["resumed"] == 1 and result["scored"] == 2


def test_a_checkpoint_from_other_settings_is_refused(tmp_path):
    ckpt = tmp_path / "run.jsonl"
    lm.evaluate(_three()[:1], embedder_from_name("hash"), hybrid=True, checkpoint=ckpt, settings=SETTINGS)
    with pytest.raises(ValueError, match="written with settings"):
        lm.evaluate(_three(), embedder_from_name("hash"), checkpoint=ckpt, settings={**SETTINGS, "hybrid": False})

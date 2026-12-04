import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import locomo_retrieval as lr  # noqa: E402

from app.embeddings import embedder_from_name  # noqa: E402
from app.memory import MemoryStore  # noqa: E402


def _sample(sample_id, turns, qa):
    return {"sample_id": sample_id, "conversation": {"speaker_a": "A", "speaker_b": "B",
            "session_1_date_time": "1 May 2023", "session_1": turns}, "qa": qa}


def _turn(dia_id, speaker, text, **extra):
    return {"dia_id": dia_id, "speaker": speaker, "text": text, **extra}


def test_evidence_labels_are_normalised_and_bad_ones_counted():
    known = {"D11:26", "D30:5", "D1:3"}
    assert lr.evidence_ids(["D:11:26"], known) == ({"D11:26"}, 0)
    assert lr.evidence_ids(["D30:05"], known) == ({"D30:5"}, 0)
    assert lr.evidence_ids(["D1:3; D9:9", "D"], known) == ({"D1:3"}, 2)


def test_photo_captions_are_kept_in_the_stored_text():
    turn = _turn("D1:1", "Mel", "Look at this!", blip_caption="a dog on a beach")
    assert lr.turn_text(turn) == "Mel: Look at this! [shares a photo: a dog on a beach]"


def test_recall_counts_the_share_of_evidence_found_and_skips_adversarial():
    samples = [_sample("conv-a", [
        _turn("D1:1", "Ann", "I adopted a cat called Miso."),
        _turn("D1:2", "Bob", "My sister plays the violin."),
        _turn("D1:3", "Ann", "Miso sleeps on the piano."),
    ], [
        {"question": "What is the name of Ann's cat Miso?", "evidence": ["D1:1"], "category": 4},
        {"question": "Where does Miso sleep, and what is the cat called?", "evidence": ["D1:1", "D1:3"], "category": 1},
        {"question": "Unanswerable", "evidence": [], "category": 5},
    ])]
    r = lr.evaluate(samples, MemoryStore(embedder_from_name("hash")), ks=(1, 3))
    assert r["questions"] == 2 and r["count"] == {4: 1, 1: 1, "all": 2}
    assert r["recall"][3]["all"] == 1.0  # with all 3 turns returned, every evidence turn is found
    assert r["recall"][1][1] == 0.5      # top-1 can hold only one of the two evidence turns
    assert r["leaks"] == 0 and r["skipped_questions"] == 0


def test_each_conversation_is_a_separate_user_and_nothing_leaks():
    shared = "I moved to Lisbon last spring."
    samples = [
        _sample("conv-a", [_turn("D1:1", "Ann", shared)], [{"question": "Where did Ann move?", "evidence": ["D1:1"], "category": 4}]),
        _sample("conv-b", [_turn("D1:1", "Ann", shared)], [{"question": "Where did Ann move?", "evidence": ["D1:1"], "category": 4}]),
    ]
    r = lr.evaluate(samples, MemoryStore(embedder_from_name("hash")), ks=(1, 5))
    assert r["memories"] == 2  # identical text in two conversations is not merged across users
    assert r["leaks"] == 0 and r["recall"][5]["all"] == 1.0


def test_a_merged_duplicate_turn_still_counts_for_both_turns():
    samples = [_sample("conv-a", [
        _turn("D1:1", "Ann", "Thanks so much!"),
        _turn("D1:2", "Ann", "Thanks so much!"),
    ], [{"question": "Thanks so much", "evidence": ["D1:2"], "category": 4}])]
    r = lr.evaluate(samples, MemoryStore(embedder_from_name("hash")), ks=(1,))
    assert r["memories"] == 1 and r["turns"] == 2
    assert r["recall"][1]["all"] == 1.0


def test_report_and_missing_file(tmp_path, capsys):
    samples = [_sample("conv-a", [_turn("D1:1", "Ann", "I adopted a cat.")],
                       [{"question": "Did Ann adopt a cat?", "evidence": ["D1:1"], "category": 1}])]
    report = lr.format_report(lr.evaluate(samples, MemoryStore(embedder_from_name("hash"))), "hash")
    assert "| 1 (multi-hop) | 1 |" in report and "cross-user leaks: 0" in report
    assert lr.main(["--data", str(tmp_path / "missing.json")]) == 1
    assert "not found" in capsys.readouterr().out


def test_qdrant_url_uses_a_throwaway_collection_and_deletes_it(tmp_path, monkeypatch, capsys):
    import json

    import qdrant_client

    made = []

    class RecordingClient(qdrant_client.QdrantClient):
        def __init__(self, url):  # stands in for a server: same API, in-process storage
            super().__init__(":memory:")
            made.append(self)
            self.deleted = []

        def delete_collection(self, name, **kw):
            self.deleted.append(name)
            return super().delete_collection(name, **kw)

    monkeypatch.setattr(qdrant_client, "QdrantClient", RecordingClient)
    data = tmp_path / "locomo.json"
    data.write_text(json.dumps([_sample("conv-a", [_turn("D1:1", "Ann", "I adopted a cat.")],
                                        [{"question": "Did Ann adopt a cat?", "evidence": ["D1:1"], "category": 4}])]))
    assert lr.main(["--data", str(data), "--qdrant-url", "http://example.invalid:6333"]) == 0
    client = made[0]
    assert len(client.deleted) == 1 and client.deleted[0].startswith("locomo_bench_")
    assert client.deleted[0] != "memories" and not client.collection_exists(client.deleted[0])
    assert "Qdrant server" in capsys.readouterr().out


def test_keyword_and_hybrid_modes_score_and_never_leak():
    samples = [
        _sample("conv-a", [_turn("D1:1", "Ann", "I adopted a cat called Miso."),
                           _turn("D1:2", "Bob", "My sister plays the violin.")],
                [{"question": "What is Ann's cat called, Miso?", "evidence": ["D1:1"], "category": 4}]),
        _sample("conv-b", [_turn("D1:1", "Cid", "My cat Miso is grey."),
                           _turn("D1:2", "Dee", "I bake bread.")],
                [{"question": "Who bakes bread?", "evidence": ["D1:2"], "category": 4}]),
    ]
    for mode in ("sparse", "hybrid"):
        r = lr.evaluate(samples, MemoryStore(embedder_from_name("hash"), retrieval="hybrid"), ks=(1,), mode=mode)
        assert r["leaks"] == 0 and r["recall"][1]["all"] == 1.0, mode

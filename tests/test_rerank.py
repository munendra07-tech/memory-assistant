import pytest

from app.embeddings import embedder_from_name
from app.memory import MemoryStore
from app.rerank import reranker_from_name


class FakeReranker:
    """Prefers texts containing a marker word, so the expected order is known without a model."""

    def __init__(self, marker, candidates=50):
        self.marker, self.candidates, self.calls = marker, candidates, []

    def scores(self, query, texts):
        self.calls.append(list(texts))
        return [1.0 if self.marker in t else 0.0 for t in texts]


def _store(reranker):
    store = MemoryStore(embedder_from_name("hash"), reranker=reranker)
    store.add("asha", "User lives in Pune and likes Pune food.")
    store.add("asha", "User rides a bicycle around Pune.")
    store.add("asha", "User works in Pune as a teacher.")
    store.add("ravi", "User owns a bicycle too.")
    return store


def test_reranker_reorders_candidates_and_keeps_the_limit():
    reranker = FakeReranker("bicycle")
    store = _store(reranker)
    results = store.search("asha", "Pune", limit=1)
    assert [m.text for m in results] == ["User rides a bicycle around Pune."]
    assert results[0].score == 1.0                  # the score is the reranker's, not a cosine
    assert len(reranker.calls[0]) == 3              # it saw all of asha's candidates, not just the top 1
    assert all("too" not in t for t in reranker.calls[0])  # and never another user's memory


def test_candidates_cap_how_many_are_fetched():
    reranker = FakeReranker("bicycle", candidates=2)
    _store(reranker).search("asha", "Pune", limit=1)
    assert len(reranker.calls[0]) == 2


def test_without_a_reranker_search_is_unchanged():
    store = _store(None)
    assert len(store.search("asha", "Pune", limit=2)) == 2
    assert "Pune" in store.search("asha", "Pune", limit=1)[0].text


def test_reranker_names():
    assert reranker_from_name(None) is None and reranker_from_name("none") is None
    with pytest.raises(ValueError, match="minilm"):
        reranker_from_name("bogus")


def test_the_app_store_reads_RERANKER(monkeypatch):
    import app.main as main

    seen = []
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    monkeypatch.setenv("EMBEDDER", "hash")
    monkeypatch.setattr(main, "reranker_from_name", lambda name: seen.append(name) or FakeReranker("x"))
    monkeypatch.setenv("RERANKER", "minilm")
    assert isinstance(main._default_store().reranker, FakeReranker) and seen == ["minilm"]
    monkeypatch.delenv("RERANKER")
    main._default_store()
    assert seen == ["minilm", None]

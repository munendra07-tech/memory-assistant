"""Hybrid retrieval: embedding and BM25 keyword lists, each filtered by user, fused by RRF."""

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.embeddings import HashEmbedder
from app.llm import EchoLLM
from app.main import _default_store, create_app
from app.mcp_server import recall_memories, remember_memory
from app.memory import MemoryStore

BICYCLE = "User owns a bicycle"
TEACHER = "User works as a teacher"
QUESTION = "How does the user get around, by bicycle?"


class TableEmbedder:
    """Fixed vectors, so the embedding ranking is known: the question is closest to the WRONG memory."""

    dim = 2
    table = {TEACHER: [1.0, 0.0], BICYCLE: [0.6, 0.8], QUESTION: [1.0, 0.0]}

    def embed(self, text):
        return self.table.get(text, [0.0, 1.0])


@pytest.fixture
def table_store():
    store = MemoryStore(TableEmbedder(), retrieval="hybrid")
    store.add("asha", TEACHER, key="works_as")
    store.add("asha", BICYCLE)
    return store


def _texts(memories):
    return [m.text for m in memories]


def test_dense_ranks_the_wrong_memory_first(table_store):
    assert _texts(table_store.search("asha", QUESTION, limit=2, mode="dense")) == [TEACHER, BICYCLE]


def test_keywords_alone_find_only_the_memory_sharing_a_word(table_store):
    assert _texts(table_store.search("asha", QUESTION, limit=2, mode="sparse")) == [BICYCLE]


def test_hybrid_fusion_puts_the_memory_that_is_high_in_both_lists_first(table_store):
    # bicycle: 2nd by embedding, 1st by keywords; teacher: 1st by embedding, absent from keywords -> bicycle wins
    assert _texts(table_store.search("asha", QUESTION, limit=2)) == [BICYCLE, TEACHER]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_every_mode_returns_only_the_users_own_memories(mode):
    store = MemoryStore(HashEmbedder(), retrieval="hybrid")
    store.add("asha", "I keep a bicycle in Pune.")
    store.add("ravi", "I keep a bicycle in Delhi.")
    for user in ("asha", "ravi"):
        found = store.search(user, "bicycle", limit=10, mode=mode)
        assert found and all(m.user_id == user for m in found)


def test_a_replaced_fact_is_found_by_its_new_words_only():
    store = MemoryStore(HashEmbedder(), retrieval="hybrid")
    store.add("asha", "User lives in Pune", key="lives_in")
    store.add("asha", "User lives in Delhi", key="lives_in")
    assert _texts(store.search("asha", "Delhi", mode="sparse")) == ["User lives in Delhi"]
    assert store.search("asha", "Pune", mode="sparse") == []


def test_hybrid_is_the_default_for_a_new_collection():
    store = MemoryStore(HashEmbedder())
    assert store.retrieval == "hybrid" and store.has_keywords
    store.add("asha", "I like tea.")
    assert _texts(store.search("asha", "tea", mode="sparse")) == ["I like tea."]


def test_dense_retrieval_creates_a_collection_without_keyword_vectors():
    store = MemoryStore(HashEmbedder(), retrieval="dense")
    assert store.retrieval == "dense" and not store.has_keywords
    store.add("asha", "I like tea.")
    with pytest.raises(ValueError, match="retrieval='hybrid'"):
        store.search("asha", "tea", mode="hybrid")


def test_the_default_keeps_an_existing_dense_collection_working_and_warns(caplog):
    client = QdrantClient(":memory:")
    old = MemoryStore(HashEmbedder(), client=client, retrieval="dense")  # a deployment from before hybrid
    old.add("asha", "I like tea.")
    with caplog.at_level("WARNING", logger="app.memory"):
        upgraded = MemoryStore(HashEmbedder(), client=client)
    assert upgraded.retrieval == "dense" and not upgraded.has_keywords
    assert "has no keyword vectors" in caplog.text
    assert _texts(upgraded.search("asha", "tea")) == ["I like tea."]  # old memories still found


def test_hybrid_refuses_an_existing_dense_collection_with_a_clear_message():
    client = QdrantClient(":memory:")
    MemoryStore(HashEmbedder(), client=client, retrieval="dense")  # a dense-only collection, like an old deployment
    with pytest.raises(ValueError, match="created for dense retrieval"):
        MemoryStore(HashEmbedder(), client=client, retrieval="hybrid")


def test_a_hybrid_collection_opened_in_dense_mode_still_stores_keywords():
    client = QdrantClient(":memory:")
    hybrid = MemoryStore(HashEmbedder(), client=client, retrieval="hybrid")
    MemoryStore(HashEmbedder(), client=client, retrieval="dense").add("asha", "I play the sitar.")  # same collection
    assert _texts(hybrid.search("asha", "sitar", mode="sparse")) == ["I play the sitar."]


@pytest.mark.parametrize("bad", [{"retrieval": "bm25"}, {"retrieval": "sparse"}, {"retrieval": ""}])
def test_unknown_retrieval_is_rejected(bad):
    with pytest.raises(ValueError, match="unknown retrieval"):
        MemoryStore(HashEmbedder(), **bad)


def test_unknown_search_mode_is_rejected(table_store):
    with pytest.raises(ValueError, match="unknown search mode"):
        table_store.search("asha", "x", mode="fuzzy")


def test_the_threshold_filters_the_embedding_list_but_not_keyword_matches(table_store):
    # A threshold of 0.99 drops BICYCLE (cosine 0.6) from the embedding list; it still comes back through keywords.
    assert set(_texts(table_store.search("asha", QUESTION, limit=5, threshold=0.99))) == {TEACHER, BICYCLE}
    assert _texts(table_store.search("asha", QUESTION, limit=5, threshold=0.99, mode="dense")) == [TEACHER]


class _KeywordReranker:
    candidates = 50

    def __init__(self, word):
        self.word = word

    def scores(self, query, texts):
        return [1.0 if self.word in t else 0.0 for t in texts]


def test_the_reranker_reorders_the_fused_candidates():
    store = MemoryStore(TableEmbedder(), retrieval="hybrid", reranker=_KeywordReranker("teacher"))
    store.add("asha", TEACHER, key="works_as")
    store.add("asha", BICYCLE)
    assert _texts(store.search("asha", QUESTION, limit=2)) == [TEACHER, BICYCLE]


def test_chat_with_hybrid_retrieval_does_not_leak_between_users():
    client = TestClient(create_app(store=MemoryStore(HashEmbedder(), retrieval="hybrid"), llm=EchoLLM()))
    client.post("/chat", json={"user_id": "u1", "message": "I live in Mumbai."})
    other = client.post("/chat", json={"user_id": "u2", "message": "Which city does the user live in, Mumbai?"}).json()
    assert other["memories_used"] == []
    mine = client.post("/chat", json={"user_id": "u1", "message": "Which city does the user live in?"}).json()
    assert [m["text"] for m in mine["memories_used"]] == ["User lives in Mumbai"]


def test_mcp_recall_with_hybrid_retrieval_stays_per_user():
    store = MemoryStore(HashEmbedder(), retrieval="hybrid")
    remember_memory(store, "asha", "I like mangoes.")
    remember_memory(store, "ravi", "I like mangoes too.")
    found = recall_memories(store, "asha", "mangoes")["memories"]
    assert [m["text"] for m in found] == ["I like mangoes."]


def test_the_retrieval_environment_variable_chooses_the_mode_and_defaults_to_hybrid(monkeypatch):
    for name in ("QDRANT_URL", "QDRANT_PATH", "RERANKER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RETRIEVAL", "dense")
    assert _default_store().retrieval == "dense"
    monkeypatch.delenv("RETRIEVAL")
    assert _default_store().retrieval == "hybrid"

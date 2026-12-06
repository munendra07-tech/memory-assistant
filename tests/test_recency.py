"""Recency-aware ranking (docs/decisions/recency-ranking-rule.md): newer memories move up a bounded amount."""

from datetime import datetime, timedelta, timezone

import pytest

from app.embeddings import HashEmbedder
from app.memory import RECENCY_PLACES, RECENCY_WINDOW, Memory, MemoryStore, recency_order

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def mem(name: str, days: int, updated_days=None) -> Memory:
    updated = (T0 + timedelta(days=updated_days)).isoformat() if updated_days is not None else None
    return Memory(id=name, user_id="u", text=name, created_at=(T0 + timedelta(days=days)).isoformat(),
                  updated_at=updated)


def names(memories) -> list:
    return [m.id for m in memories]


def test_the_parameters_are_the_ones_fixed_in_the_decision_rule():
    assert (RECENCY_WINDOW, RECENCY_PLACES) == (20, 3)


def test_a_newer_memory_moves_above_an_older_one_just_above_it():
    assert names(recency_order([mem("old", 0), mem("new", 10)])) == ["new", "old"]


def test_a_memory_moves_up_at_most_three_places():
    ranked = [mem(f"m{i}", 0) for i in range(5)] + [mem("newest", 10)]
    # "newest" is 6th (position 5) with freshness 1, so its sort value is 5 - 3 = 2. "m2" also has 2 and was
    # ranked higher, and ties keep the original order, so "newest" lands fourth: up two places, never more than three.
    assert names(recency_order(ranked))[:4] == ["m0", "m1", "m2", "newest"]


def test_equal_times_keep_the_original_order():
    ranked = [mem("a", 0), mem("b", 0), mem("c", 0)]
    assert names(recency_order(ranked)) == ["a", "b", "c"]


def test_results_below_the_window_never_move():
    ranked = [mem(f"m{i}", i) for i in range(25)]
    out = recency_order(ranked)
    assert names(out[20:]) == names(ranked[20:])
    assert set(names(out[:20])) == set(names(ranked[:20]))


def test_a_replaced_memory_counts_from_when_it_was_replaced():
    ranked = [mem("written-later", 5), mem("replaced-recently", 0, updated_days=9)]
    assert names(recency_order(ranked)) == ["replaced-recently", "written-later"]


def test_fewer_than_two_results_are_returned_as_they_are():
    assert recency_order([]) == []
    one = [mem("only", 0)]
    assert recency_order(one) == one


# ---- in the store ----

def test_add_keeps_a_given_creation_time_and_rejects_a_naive_one():
    store = MemoryStore(HashEmbedder())
    memory, _ = store.add("u1", "User likes tea", created_at=T0)
    assert memory.created_at == T0.isoformat()
    assert store.list("u1")[0].created_at == T0.isoformat()
    with pytest.raises(ValueError, match="timezone"):
        store.add("u1", "User likes coffee", created_at=datetime(2026, 1, 1))


@pytest.mark.parametrize("retrieval", ["dense", "hybrid"])
def test_search_with_recency_puts_the_newer_of_two_close_matches_first(retrieval):
    store = MemoryStore(HashEmbedder(), retrieval=retrieval)
    store.add("u1", "My 5K personal best is 27 minutes", created_at=T0)
    store.add("u1", "My 5K personal best is 25 minutes", created_at=T0 + timedelta(days=30))
    plain = store.search("u1", "What is my 5K personal best?", limit=2)
    fresh = store.search("u1", "What is my 5K personal best?", limit=2, recency=True)
    assert {m.text for m in plain} == {m.text for m in fresh}
    assert fresh[0].text == "My 5K personal best is 25 minutes"


def test_recency_is_off_unless_asked_for():
    store = MemoryStore(HashEmbedder())
    assert store.recency is False
    assert MemoryStore(HashEmbedder(), recency=True).recency is True


def test_recency_never_returns_another_users_memories():
    store = MemoryStore(HashEmbedder(), recency=True)
    store.add("u1", "User likes tea", created_at=T0)
    store.add("u2", "User likes tea a lot", created_at=T0 + timedelta(days=1))
    assert {m.user_id for m in store.search("u1", "tea", limit=5)} == {"u1"}


# ---- the RECENCY environment variable ----

def test_the_recency_environment_variable_is_off_by_default_and_can_turn_it_on(monkeypatch):
    from app.main import _default_store
    for name in ("QDRANT_URL", "QDRANT_PATH", "RERANKER", "RECENCY"):
        monkeypatch.delenv(name, raising=False)
    assert _default_store().recency is False
    for value in ("1", "true", "Yes", "on"):
        monkeypatch.setenv("RECENCY", value)
        assert _default_store().recency is True
    monkeypatch.setenv("RECENCY", "0")
    assert _default_store().recency is False


def test_a_misspelled_recency_value_stops_the_server_instead_of_being_ignored(monkeypatch):
    from app.main import _default_store
    for name in ("QDRANT_URL", "QDRANT_PATH", "RERANKER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RECENCY", "ture")
    with pytest.raises(ValueError, match="RECENCY"):
        _default_store()

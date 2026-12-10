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

def test_the_server_turns_recency_on_by_default_and_recency_0_turns_it_off(monkeypatch):
    # Default on since all four conditions of docs/decisions/recency-per-message-rule.md held.
    from app.main import _default_store
    for name in ("QDRANT_URL", "QDRANT_PATH", "RERANKER", "RECENCY"):
        monkeypatch.delenv(name, raising=False)
    assert _default_store().recency is True
    for value in ("0", "false", "No", "off"):
        monkeypatch.setenv("RECENCY", value)
        assert _default_store().recency is False
    monkeypatch.setenv("RECENCY", "1")
    assert _default_store().recency is True



# ---- one timestamp per message (docs/decisions/recency-per-message-rule.md) ----

def _chat_client(store):
    from fastapi.testclient import TestClient

    from app.llm import EchoLLM
    from app.main import create_app
    return TestClient(create_app(store=store, llm=EchoLLM(), api_key=""))


def test_facts_from_one_chat_message_share_one_time_and_a_later_message_is_never_older():
    store = MemoryStore(HashEmbedder())
    client = _chat_client(store)
    client.post("/chat", json={"user_id": "u1", "message": "I live in Jaipur. I like cricket. I have a parrot."})
    first = {m.created_at for m in store.list("u1")}
    assert len(store.list("u1")) == 3 and len(first) == 1
    client.post("/chat", json={"user_id": "u1", "message": "I like chess."})
    later = [m.created_at for m in store.list("u1") if "chess" in m.text]
    # ">=": two messages in one clock tick (about 1 ms or coarser on some systems) tie, and ties keep search order.
    assert later and later[0] >= next(iter(first))


def test_facts_said_together_are_not_reordered_by_recency():
    store = MemoryStore(HashEmbedder(), retrieval="hybrid")
    for text in ("User lives in Goa", "User works as a chef", "User enjoys swimming", "User has a laptop"):
        store.add("u1", text, created_at=T0)
    plain = [m.text for m in store.search("u1", "What exercise does the user like?", limit=4)]
    fresh = [m.text for m in store.search("u1", "What exercise does the user like?", limit=4, recency=True)]
    assert fresh == plain


def test_a_keyless_value_changed_inside_one_message_is_left_to_search_order():
    # The documented limit: both values tie, so recency does not pick the later one; search order decides.
    store = MemoryStore(HashEmbedder())
    store.add("u1", "My 5K personal best is 27 minutes", created_at=T0)
    store.add("u1", "My 5K personal best is 25 minutes", created_at=T0)
    plain = [m.text for m in store.search("u1", "What is my 5K personal best?", limit=2)]
    assert [m.text for m in store.search("u1", "What is my 5K personal best?", limit=2, recency=True)] == plain


def test_a_keyed_value_changed_inside_one_message_keeps_the_last_value():
    store = MemoryStore(HashEmbedder())
    client = _chat_client(store)
    client.post("/chat", json={"user_id": "u1", "message": "I live in Pune. I moved to Delhi."})
    homes = [m.text for m in store.list("u1") if "Delhi" in m.text or "Pune" in m.text]
    assert len(homes) == 1 and "Delhi" in homes[0]


# ---- review fixes (2026-12-11) ----

def test_a_creation_time_in_another_zone_is_stored_in_utc():
    from datetime import timezone as tz
    ist = tz(timedelta(hours=5, minutes=30))
    store = MemoryStore(HashEmbedder())
    memory, _ = store.add("u1", "User likes tea", created_at=datetime(2026, 1, 1, 5, 30, tzinfo=ist))
    assert memory.created_at == "2026-01-01T00:00:00+00:00"


def test_recency_orders_by_time_even_when_stored_offsets_differ():
    # 10:00+05:30 is 04:30 UTC, earlier than 05:00 UTC, although its text sorts later.
    early = Memory(id="early", user_id="u", text="early", created_at="2026-01-01T10:00:00+05:30")
    late = Memory(id="late", user_id="u", text="late", created_at="2026-01-01T05:00:00+00:00")
    assert names(recency_order([early, late])) == ["late", "early"]


def test_the_mcp_server_keeps_recency_off_unless_recency_is_set(monkeypatch):
    import app.mcp_server as mcp_server
    from app.main import _default_store
    for name in ("QDRANT_URL", "QDRANT_PATH", "RERANKER", "RECENCY"):
        monkeypatch.delenv(name, raising=False)
    built = []
    monkeypatch.setattr(mcp_server, "_default_store", lambda **kw: built.append(_default_store(**kw)) or built[-1])
    mcp_server.create_server()
    assert built[-1].recency is False
    monkeypatch.setenv("RECENCY", "1")
    mcp_server.create_server()
    assert built[-1].recency is True

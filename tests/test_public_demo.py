"""Demo mode (DEMO=1): the public page, retention, the size cap, and per-visitor rate limiting behind a proxy."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.embeddings import HashEmbedder
from app.llm import EchoLLM
from app.main import DEMO_PRUNE_EVERY_SECONDS, client_address, create_app
from app.memory import MemoryStore


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _demo(store=None, clock=None, **kw):
    store = store or MemoryStore(HashEmbedder())
    app = create_app(store=store, llm=EchoLLM(), api_key="", rate_limit_per_minute=0, demo=True,
                     clock=clock or FakeClock(), **kw)
    return TestClient(app), store


def _age(store, user, days):
    """Backdate every memory of `user` by `days`, as if it were written that long ago."""
    old = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    for m in store.list(user):
        store.client.set_payload(collection_name=store.collection, payload={"created_at": old}, points=[m.id])


# --- the page ---------------------------------------------------------------------------------------------------

def test_demo_mode_serves_the_page_with_the_privacy_banner():
    client, _ = _demo()
    page = client.get("/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "do not enter personal information" in page.text and "deleted after 24 hours" in page.text


def test_the_page_never_inserts_server_text_as_html():
    page = _demo()[0].get("/").text
    assert "innerHTML" not in page and "textContent" in page


def test_without_demo_mode_there_is_no_page():
    client = TestClient(create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key="", demo=False))
    assert client.get("/").status_code == 404


def test_demo_mode_refuses_to_start_with_an_api_key():
    with pytest.raises(RuntimeError, match="unset API_KEY"):
        create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key="secret", demo=True)


def test_demo_mode_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("DEMO", "1")
    monkeypatch.delenv("API_KEY", raising=False)
    client = TestClient(create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM()))
    assert client.get("/").status_code == 200


# --- the page's flow, and visitors kept apart ----------------------------------------------------------------------

def test_store_recall_and_forget_through_the_demo_and_visitors_stay_apart():
    client, _ = _demo()
    client.post("/chat", json={"user_id": "demo-a", "message": "I live in Pune."})
    assert [m["text"] for m in client.get("/memories/demo-a").json()] == ["User lives in Pune"]
    other = client.post("/chat", json={"user_id": "demo-b", "message": "Where does the user live, Pune?"}).json()
    assert other["memories_used"] == [] and client.get("/memories/demo-b").json() == []
    assert client.delete("/memories/demo-a").json() == {"deleted": 1}
    assert client.get("/memories/demo-a").json() == []


# --- retention ----------------------------------------------------------------------------------------------------

def test_memories_past_the_retention_time_are_deleted_on_the_next_message(monkeypatch):
    monkeypatch.setenv("DEMO_RETENTION_HOURS", "24")
    clock = FakeClock()
    client, store = _demo(clock=clock)
    client.post("/chat", json={"user_id": "demo-old", "message": "I live in Pune."})
    _age(store, "demo-old", days=2)
    clock.now += DEMO_PRUNE_EVERY_SECONDS
    client.post("/chat", json={"user_id": "demo-new", "message": "I work as a teacher."})
    assert store.list("demo-old") == []
    assert [m.text for m in store.list("demo-new")] == ["User works as a teacher"]


def test_clean_up_runs_at_most_every_few_minutes():
    clock = FakeClock()
    client, store = _demo(clock=clock)
    client.post("/chat", json={"user_id": "demo-a", "message": "I live in Pune."})  # first request cleans up
    _age(store, "demo-a", days=2)
    client.post("/chat", json={"user_id": "demo-b", "message": "I like tea."})
    assert store.list("demo-a")  # too soon for another clean-up
    clock.now += DEMO_PRUNE_EVERY_SECONDS
    client.post("/chat", json={"user_id": "demo-b", "message": "I like coffee."})
    assert store.list("demo-a") == []


def test_delete_older_than_keeps_recent_and_replaced_memories():
    store = MemoryStore(HashEmbedder())
    store.add("u", "User lives in Pune", key="lives_in")
    _age(store, "u", days=3)
    store.add("u", "User lives in Delhi", key="lives_in")  # replaced now, so last written now
    store.add("u", "User likes tea")
    assert store.delete_older_than(datetime.now(timezone.utc) - timedelta(days=1)) == 0
    assert sorted(m.text for m in store.list("u")) == ["User likes tea", "User lives in Delhi"]


def test_an_unreadable_timestamp_counts_as_old():
    store = MemoryStore(HashEmbedder())
    memory, _ = store.add("u", "User likes tea")
    store.client.set_payload(collection_name=store.collection, payload={"created_at": "garbage"}, points=[memory.id])
    assert store.delete_older_than(datetime.now(timezone.utc)) == 1


def test_delete_older_than_needs_a_timezone():
    with pytest.raises(ValueError, match="timezone-aware"):
        MemoryStore(HashEmbedder()).delete_older_than(datetime.now())


# --- the size cap -------------------------------------------------------------------------------------------------

def test_a_full_demo_refuses_new_messages(monkeypatch):
    monkeypatch.setenv("DEMO_MAX_MEMORIES", "1")
    client, store = _demo()
    assert client.post("/chat", json={"user_id": "demo-a", "message": "I live in Pune."}).status_code == 200
    full = client.post("/chat", json={"user_id": "demo-b", "message": "I like tea."})
    assert full.status_code == 503 and "full" in full.json()["detail"]
    assert store.count_all() == 1


def test_the_cap_does_not_apply_outside_demo_mode(monkeypatch):
    monkeypatch.setenv("DEMO_MAX_MEMORIES", "1")
    client = TestClient(create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key="", demo=False))
    for message in ("I live in Pune.", "I like tea."):
        assert client.post("/chat", json={"user_id": "u", "message": message}).status_code == 200


# --- rate limiting behind a proxy ---------------------------------------------------------------------------------

def _request(forwarded=None, host="10.0.0.1"):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    return Request({"type": "http", "headers": headers, "client": (host, 1234)})


def test_without_trusted_proxies_the_connection_address_is_used():
    assert client_address(_request("1.2.3.4"), 0) == "10.0.0.1"


def test_behind_one_proxy_the_address_it_appended_is_used_not_one_the_client_wrote():
    # A client sends a made-up "9.9.9.9"; the proxy appends the real address it saw, 1.2.3.4.
    assert client_address(_request("9.9.9.9, 1.2.3.4"), 1) == "1.2.3.4"
    assert client_address(_request("9.9.9.9, 1.2.3.4, 172.16.0.5"), 2) == "1.2.3.4"


def test_a_missing_or_short_header_falls_back_to_the_connection_address():
    assert client_address(_request(None), 1) == "10.0.0.1"
    assert client_address(_request("1.2.3.4"), 2) == "10.0.0.1"


def test_visitors_behind_the_same_proxy_get_separate_limits():
    app = create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key="", rate_limit_per_minute=1,
                     demo=True, trust_proxy_hops=1, clock=FakeClock())
    client = TestClient(app)
    send = lambda ip: client.post("/chat", json={"user_id": "demo-" + ip, "message": "I like tea."},  # noqa: E731
                                  headers={"X-Forwarded-For": ip}).status_code
    assert send("1.1.1.1") == 200 and send("2.2.2.2") == 200   # different visitors, same proxy
    assert send("1.1.1.1") == 429                              # the same visitor again


# --- the temporary client-address diagnostic -----------------------------------------------------------------------

def test_the_client_address_diagnostic_is_off_by_default():
    assert _demo()[0].get("/debug/client").status_code == 404


def test_the_client_address_diagnostic_shows_only_the_callers_own_request(monkeypatch):
    monkeypatch.setenv("SHOW_CLIENT_ADDRESS", "1")
    client, _ = _demo(trust_proxy_hops=1)
    body = client.get("/debug/client", headers={"X-Forwarded-For": "9.9.9.9, 1.2.3.4"}).json()
    assert body["headers"] == {"x-forwarded-for": "9.9.9.9, 1.2.3.4"}
    assert body["rate_limit_key"] == "1.2.3.4" and body["trust_proxy_hops"] == 1


def test_renders_measured_header_shape_gives_the_visitor_with_three_hops():
    # As seen on the live Render service: <made up by the client>, <client>, <Cloudflare edge>, <Render balancer>.
    forwarded = "203.0.113.7, 198.51.100.9,192.0.2.10, 172.68.146.173, 10.28.242.133"
    assert client_address(_request(forwarded, host="10.28.242.133"), 3) == "192.0.2.10"
    assert client_address(_request("192.0.2.10, 172.68.175.62, 10.26.240.184", host="10.26.240.184"), 3) == "192.0.2.10"

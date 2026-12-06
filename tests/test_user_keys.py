"""Per-user access keys (USER_KEYS): a key bound to one user can reach only that user's memories."""

import pytest
from fastapi.testclient import TestClient

from app.embeddings import HashEmbedder
from app.llm import EchoLLM
from app.main import create_app, parse_user_keys
from app.memory import MemoryStore

ADMIN = "admin-key-0123456789"
ASHA = "asha-key-0123456789ab"
RAVI = "ravi-key-0123456789ab"
USER_KEYS = {ASHA: "asha", RAVI: "ravi"}


def make_client(api_key=ADMIN, user_keys=None):
    app = create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key=api_key,
                     user_keys=USER_KEYS if user_keys is None else user_keys)
    return TestClient(app)


def chat(client, key, user_id, message="I live in Pune."):
    return client.post("/chat", json={"user_id": user_id, "message": message}, headers={"X-API-Key": key})


# ---- what a user key can and cannot do ----

def test_a_user_key_works_for_its_own_user_on_every_route():
    client = make_client()
    assert chat(client, ASHA, "asha").status_code == 200
    listed = client.get("/memories/asha", headers={"X-API-Key": ASHA})
    assert listed.status_code == 200 and len(listed.json()) == 1
    memory_id = listed.json()[0]["id"]
    assert client.delete(f"/memories/asha/{memory_id}", headers={"X-API-Key": ASHA}).status_code == 200
    assert client.delete("/memories/asha", headers={"X-API-Key": ASHA}).status_code == 200


def test_a_user_key_gets_403_for_another_user_on_every_route():
    client = make_client()
    chat(client, RAVI, "ravi")
    ravi_id = client.get("/memories/ravi", headers={"X-API-Key": RAVI}).json()[0]["id"]
    assert chat(client, ASHA, "ravi").status_code == 403
    assert client.get("/memories/ravi", headers={"X-API-Key": ASHA}).status_code == 403
    assert client.delete(f"/memories/ravi/{ravi_id}", headers={"X-API-Key": ASHA}).status_code == 403
    assert client.delete("/memories/ravi", headers={"X-API-Key": ASHA}).status_code == 403
    # and nothing of ravi's was read, changed or deleted
    assert [m["id"] for m in client.get("/memories/ravi", headers={"X-API-Key": RAVI}).json()] == [ravi_id]


def test_a_refused_chat_stores_nothing_for_either_user():
    client = make_client()
    chat(client, ASHA, "ravi", "I work as a pilot.")
    assert client.get("/memories/ravi", headers={"X-API-Key": ADMIN}).json() == []
    assert client.get("/memories/asha", headers={"X-API-Key": ADMIN}).json() == []


def test_the_single_api_key_still_reaches_every_user():
    client = make_client()
    assert chat(client, ADMIN, "asha").status_code == 200
    assert chat(client, ADMIN, "ravi").status_code == 200
    assert client.get("/memories/ravi", headers={"X-API-Key": ADMIN}).status_code == 200


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ASHA + "x"}, {"X-API-Key": ASHA[:-1]}])
def test_an_unknown_key_is_still_401(headers):
    client = make_client()
    assert client.get("/memories/asha", headers=headers).status_code == 401


def test_user_keys_alone_close_the_api_to_callers_without_a_key():
    client = make_client(api_key=None)
    assert client.post("/chat", json={"user_id": "asha", "message": "hi"}).status_code == 401
    assert chat(client, ASHA, "asha").status_code == 200
    assert client.get("/memories/ravi", headers={"X-API-Key": ASHA}).status_code == 403


def test_demo_mode_refuses_user_keys():
    with pytest.raises(RuntimeError, match="USER_KEYS"):
        create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key="", demo=True, user_keys=USER_KEYS)


# ---- reading USER_KEYS ----

def test_parse_reads_user_and_key_pairs():
    assert parse_user_keys(f"asha:{ASHA}, ravi:{RAVI}") == USER_KEYS
    assert parse_user_keys("") == {}
    assert parse_user_keys(None) == {}


@pytest.mark.parametrize("value, problem", [
    ("asha", "user_id:key"),
    (f"asha:{ASHA},", "user_id:key"),
    (f":{ASHA}", "user_id:key"),
    ("asha:short", "at least 16"),
    (f"asha:{ASHA},ravi:{ASHA}", "more than once"),
    (f"as ha:{ASHA}", "user_id"),
])
def test_a_malformed_user_keys_value_stops_the_server_with_a_reason(value, problem):
    with pytest.raises(ValueError, match=problem):
        parse_user_keys(value)


def test_a_user_key_equal_to_the_api_key_is_refused():
    with pytest.raises(ValueError, match="API_KEY"):
        create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM(), api_key=ASHA, user_keys=USER_KEYS)


def test_user_keys_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("USER_KEYS", f"asha:{ASHA}")
    monkeypatch.delenv("API_KEY", raising=False)
    client = TestClient(create_app(store=MemoryStore(HashEmbedder()), llm=EchoLLM()))
    assert chat(client, ASHA, "asha").status_code == 200
    assert chat(client, ASHA, "ravi").status_code == 403

"""FastAPI app: chat with per-user long-term memory.

Demo mode (DEMO=1) is for a public page: it serves a small client at /, refuses to start with an API_KEY (a public
page cannot keep a secret), deletes memories older than DEMO_RETENTION_HOURS (default 24), and refuses new chat
messages once DEMO_MAX_MEMORIES (default 5000) are stored. TRUST_PROXY_HOPS tells the rate limiter how many proxies
sit in front of the app, so it limits each visitor and not the proxy's single address.
"""

from __future__ import annotations

import os
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from app.demo_page import PAGE as DEMO_PAGE
from app.embeddings import embedder_from_name
from app.extract import FactExtractor, extractor_from_name
from app.llm import LLM, llm_from_env
from app.memory import CREATED, UPDATED, MemoryStore
from app.ratelimit import RateLimiter
from app.rerank import reranker_from_name

USER_ID_PATTERN = r"^\S+$"
RECALL_LIMIT = 5
RECALL_THRESHOLD = 0.1
DEMO_PRUNE_EVERY_SECONDS = 600  # in demo mode, old memories are deleted at most this often, on a request

SYSTEM_PROMPT = (
    "You are a helpful assistant with long-term memory of the user. "
    "Use the remembered facts below only when they are relevant. "
    "If the facts do not answer the question, say you do not know.\n\nRemembered facts:\n{facts}"
)


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128, pattern=USER_ID_PATTERN)
    message: str = Field(min_length=1, max_length=4000)


class MemoryOut(BaseModel):
    id: str
    text: str
    created_at: str
    score: Optional[float] = None
    previous_text: Optional[str] = None
    updated_at: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    memories_used: list[MemoryOut]
    memories_stored: list[MemoryOut]
    memories_updated: list[MemoryOut]


MIN_USER_KEY_LENGTH = 16


def parse_user_keys(value: Optional[str]) -> dict:
    """USER_KEYS, "user_id:key,user_id:key", as {key: user_id}. A malformed value is an error, never ignored:
    a typo must not silently leave a user without access or with a weak key."""
    keys = {}
    if not value or not value.strip():
        return keys
    for entry in value.split(","):
        user_id, sep, key = entry.strip().partition(":")
        if not sep or not user_id or not key:
            raise ValueError(f"USER_KEYS entries must look like user_id:key, got {entry.strip()!r}")
        if not re.fullmatch(USER_ID_PATTERN, user_id):
            raise ValueError(f"USER_KEYS has an invalid user_id {user_id!r}")
        if len(key) < MIN_USER_KEY_LENGTH:
            raise ValueError(f"USER_KEYS: the key for {user_id!r} must be at least {MIN_USER_KEY_LENGTH} characters")
        if key in keys:
            raise ValueError("USER_KEYS: the same key is given more than once")
        keys[key] = user_id
    return keys


def _matching_user(x_api_key: str, user_keys: dict) -> Optional[str]:
    """The user whose key this is, or None. Compares against every key in constant time per key, without stopping
    at the first match, so the time taken does not say which key (if any) was close."""
    found = None
    for key, user_id in user_keys.items():
        if secrets.compare_digest(x_api_key.encode(), key.encode()):
            found = user_id
    return found


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _recency_setting(default: bool) -> bool:
    """RECENCY: unset means `default`; 0/false/no/off turn it off; any other value turns it on."""
    value = os.getenv("RECENCY", "").strip().lower()
    if not value:
        return default
    return value not in ("0", "false", "no", "off")


def client_address(request: Request, trust_proxy_hops: int) -> str:
    """The address to rate-limit by. With no trusted proxy it is the connection's address. Behind N trusted proxies
    it is the Nth entry from the right of X-Forwarded-For: each proxy appends the address it received the request
    from, so entries further left were written by the client and could be made up to dodge the limit."""
    direct = request.client.host if request.client else "unknown"
    if trust_proxy_hops <= 0:
        return direct
    forwarded = [a.strip() for a in request.headers.get("x-forwarded-for", "").split(",") if a.strip()]
    if len(forwarded) < trust_proxy_hops:
        return direct
    return forwarded[-trust_proxy_hops]


class StorageInUse(RuntimeError):
    """The QDRANT_PATH folder is already open in another process."""


def _default_store(recency_default: bool = True) -> MemoryStore:
    """The store the server builds from the environment. Recency defaults to on for the REST API, where facts from
    one message share a timestamp; the MCP server passes False (see app/mcp_server.py)."""
    url = os.getenv("QDRANT_URL")
    path = os.getenv("QDRANT_PATH")
    if url:
        client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"))
    elif path:
        try:
            client = QdrantClient(path=path)  # on-disk and single-process: memory survives restarts, no server needed
        except RuntimeError as exc:
            if "already accessed" not in str(exc):
                raise
            raise StorageInUse(
                f"QDRANT_PATH folder {path} is already in use by another process, and only one process can "
                "use it at a time. Claude Desktop starts several copies of this server, so use a Qdrant "
                "server instead: set QDRANT_URL (for example http://localhost:6333) and remove QDRANT_PATH."
            ) from exc
    else:
        client = QdrantClient(":memory:")
    return MemoryStore(embedder_from_name(os.getenv("EMBEDDER", "hash")), client=client,
                       reranker=reranker_from_name(os.getenv("RERANKER")),
                       retrieval=os.getenv("RETRIEVAL", "auto"),
                       recency=_recency_setting(recency_default))


def create_app(
    store: Optional[MemoryStore] = None,
    extractor: Optional[FactExtractor] = None,
    llm: Optional[LLM] = None,
    api_key: Optional[str] = None,
    rate_limit_per_minute: Optional[int] = None,
    demo: Optional[bool] = None,
    trust_proxy_hops: Optional[int] = None,
    user_keys: Optional[dict] = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    store = store or _default_store()
    llm = llm or llm_from_env("REPLY")
    extractor_name = os.getenv("EXTRACTOR", "rules")
    if extractor is None:
        # The extractor may use a different (cheaper) model than the chat replies.
        extractor_llm = llm_from_env("EXTRACTOR") if extractor_name == "llm" else llm
        extractor = extractor_from_name(extractor_name, extractor_llm)
    api_key = api_key if api_key is not None else os.getenv("API_KEY")
    if rate_limit_per_minute is None:
        rate_limit_per_minute = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    limiter = RateLimiter(rate_limit_per_minute)
    demo = _flag("DEMO") if demo is None else demo
    if trust_proxy_hops is None:
        trust_proxy_hops = int(os.getenv("TRUST_PROXY_HOPS", "0"))
    if demo and api_key:
        raise RuntimeError("DEMO=1 serves a public page, which cannot keep an API key secret: unset API_KEY.")
    user_keys = user_keys if user_keys is not None else parse_user_keys(os.getenv("USER_KEYS"))
    if demo and user_keys:
        raise RuntimeError("DEMO=1 serves a public page, which cannot keep keys secret: unset USER_KEYS.")
    if api_key and api_key in user_keys:
        raise ValueError("A key in USER_KEYS is the same as API_KEY, which would give that user access to everyone.")
    retention = timedelta(hours=float(os.getenv("DEMO_RETENTION_HOURS", "24")))
    max_memories = int(os.getenv("DEMO_MAX_MEMORIES", "5000"))
    last_prune = [None]  # monotonic time of the last clean-up; a list so the nested function can update it

    def demo_limits() -> None:
        """Demo mode only: delete memories past the retention time (at most every few minutes), then refuse a
        new message if the store is full. Runs on requests, so a sleeping demo does no work."""
        if not demo:
            return
        now = clock()
        if last_prune[0] is None or now - last_prune[0] >= DEMO_PRUNE_EVERY_SECONDS:
            store.delete_older_than(datetime.now(timezone.utc) - retention)
            last_prune[0] = now
        if store.count_all() >= max_memories:
            raise HTTPException(status_code=503, detail="the demo is full; memories are cleared daily, try later")

    def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> Optional[str]:
        """If any key is configured, every memory and chat route needs a matching X-API-Key. Returns the one user
        the caller may act for (a USER_KEYS key), or None for any user (API_KEY, or no keys configured)."""
        if not api_key and not user_keys:
            return None  # no key configured: open access, fine for local development only
        if x_api_key is not None:
            if api_key and secrets.compare_digest(x_api_key.encode(), api_key.encode()):
                return None
            user = _matching_user(x_api_key, user_keys)
            if user is not None:
                return user
        raise HTTPException(status_code=401, detail="missing or invalid API key")

    def allow(caller: Optional[str], user_id: str) -> None:
        """403 if the caller's key belongs to another user. Checked before anything is read or written."""
        if caller is not None and caller != user_id:
            raise HTTPException(status_code=403, detail="this key cannot access that user")

    def rate_limited(request: Request) -> None:
        """Applied after authentication, so only callers with a valid key (or any caller, if no
        key is configured) are counted. Clients are told apart by network address."""
        client_id = client_address(request, trust_proxy_hops)
        wait = limiter.check(client_id)
        if wait is not None:
            raise HTTPException(
                status_code=429,
                detail="too many requests",
                headers={"Retry-After": str(int(wait) + 1)},
            )

    app = FastAPI(title="Memory Assistant")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    if demo:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def demo_page() -> str:
            return DEMO_PAGE

    if _flag("SHOW_CLIENT_ADDRESS"):
        # Temporary diagnostic for setting TRUST_PROXY_HOPS on a new host: shows a caller only what their own
        # request looked like when it reached the app. Off unless SHOW_CLIENT_ADDRESS=1.
        @app.get("/debug/client", include_in_schema=False)
        def debug_client(request: Request) -> dict:
            names = ("x-forwarded-for", "x-real-ip", "true-client-ip", "cf-connecting-ip", "x-envoy-external-address",
                     "forwarded")
            return {
                "connection": request.client.host if request.client else None,
                "headers": {n: request.headers.get(n) for n in names if request.headers.get(n) is not None},
                "trust_proxy_hops": trust_proxy_hops,
                "rate_limit_key": client_address(request, trust_proxy_hops),
            }

    @app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key), Depends(rate_limited), Depends(demo_limits)])
    def chat(req: ChatRequest, caller: Optional[str] = Depends(require_api_key)) -> ChatResponse:
        allow(caller, req.user_id)
        # Recall first, so the answer uses what was known before this message.
        recalled = store.search(req.user_id, req.message, limit=RECALL_LIMIT, threshold=RECALL_THRESHOLD)
        facts = "\n".join(f"- {m.text}" for m in recalled) or "(nothing yet)"
        try:
            reply = llm.complete(SYSTEM_PROMPT.format(facts=facts), req.message)
        except Exception as exc:  # network and provider errors must not look like a server bug
            raise HTTPException(status_code=502, detail=f"language model call failed: {exc}") from exc

        try:
            facts_found = extractor.extract(req.message)
        except Exception as exc:  # a failed extraction must not look like "nothing to remember"
            raise HTTPException(status_code=502, detail=f"fact extraction failed: {exc}") from exc
        stored, updated = [], []
        # One time per message: facts said together tie on freshness, so recency ranking cannot order them by their
        # position in the sentence (docs/decisions/recency-per-message-rule.md).
        said_at = datetime.now(timezone.utc)
        for fact in facts_found:
            memory, outcome = store.add(req.user_id, fact.text, key=fact.key, created_at=said_at)
            if outcome == CREATED:
                stored.append(memory)
            elif outcome == UPDATED:
                updated.append(memory)
        return ChatResponse(
            reply=reply,
            memories_used=[MemoryOut(**m.__dict__) for m in recalled],
            memories_stored=[MemoryOut(**m.__dict__) for m in stored],
            memories_updated=[MemoryOut(**m.__dict__) for m in updated],
        )

    @app.get("/memories/{user_id}", response_model=list[MemoryOut], dependencies=[Depends(require_api_key)])
    def list_memories(user_id: str, caller: Optional[str] = Depends(require_api_key)) -> list[MemoryOut]:
        allow(caller, user_id)
        try:
            return [MemoryOut(**m.__dict__) for m in store.list(user_id)]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/memories/{user_id}", dependencies=[Depends(require_api_key)])
    def delete_all_memories(user_id: str, caller: Optional[str] = Depends(require_api_key)) -> dict:
        """Erase everything remembered about one user."""
        allow(caller, user_id)
        try:
            return {"deleted": store.delete_all(user_id)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/memories/{user_id}/{memory_id}", dependencies=[Depends(require_api_key)])
    def delete_memory(user_id: str, memory_id: str, caller: Optional[str] = Depends(require_api_key)) -> dict:
        allow(caller, user_id)
        try:
            deleted = store.delete(user_id, memory_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="memory not found")
        return {"deleted": memory_id}

    return app


_app = None


def __getattr__(name):
    """`uvicorn app.main:app` looks `app` up here. It is built on first use, not at import time:
    building it opens the store, and the MCP server imports this module, so an import-time store
    would open an on-disk QDRANT_PATH folder twice in one process."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

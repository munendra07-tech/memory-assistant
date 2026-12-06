"""FastAPI app: chat with per-user long-term memory.

Demo mode (DEMO=1) is for a public page: it serves a small client at /, refuses to start with an API_KEY (a public
page cannot keep a secret), deletes memories older than DEMO_RETENTION_HOURS (default 24), and refuses new chat
messages once DEMO_MAX_MEMORIES (default 5000) are stored. TRUST_PROXY_HOPS tells the rate limiter how many proxies
sit in front of the app, so it limits each visitor and not the proxy's single address.
"""

from __future__ import annotations

import os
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


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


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


def _default_store() -> MemoryStore:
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
                       recency=_env_flag("RECENCY"))


def _env_flag(name: str) -> bool:
    """An on/off environment variable: 1/true/yes/on mean on, unset or 0/false/no/off mean off, anything else is an error."""
    value = os.getenv(name, "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{name} must be on or off (1/0, true/false, yes/no), not {value!r}")


def create_app(
    store: Optional[MemoryStore] = None,
    extractor: Optional[FactExtractor] = None,
    llm: Optional[LLM] = None,
    api_key: Optional[str] = None,
    rate_limit_per_minute: Optional[int] = None,
    demo: Optional[bool] = None,
    trust_proxy_hops: Optional[int] = None,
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

    def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        """If an API key is configured, every memory and chat route needs a matching X-API-Key."""
        if not api_key:
            return  # no key configured: open access, fine for local development only
        if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail="missing or invalid API key")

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
    def chat(req: ChatRequest) -> ChatResponse:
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
        for fact in facts_found:
            memory, outcome = store.add(req.user_id, fact.text, key=fact.key)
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
    def list_memories(user_id: str) -> list[MemoryOut]:
        try:
            return [MemoryOut(**m.__dict__) for m in store.list(user_id)]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/memories/{user_id}", dependencies=[Depends(require_api_key)])
    def delete_all_memories(user_id: str) -> dict:
        """Erase everything remembered about one user."""
        try:
            return {"deleted": store.delete_all(user_id)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/memories/{user_id}/{memory_id}", dependencies=[Depends(require_api_key)])
    def delete_memory(user_id: str, memory_id: str) -> dict:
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

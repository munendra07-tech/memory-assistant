"""Per-user long-term memory stored in Qdrant.

Every memory is one Qdrant point: the vector is the embedding of the text, and the payload
holds `user_id`, `text`, `created_at`, and optionally `key` and `previous_text`. Every read
and write is filtered by `user_id`, so one user can never see or delete another user's memories.

A memory added with a `key` is single-valued: adding another value for the same key replaces
the old one in place (same id, original `created_at` kept, old text kept as `previous_text`).

Retrieval is "hybrid" (the default for a new collection) or "dense" (embedding similarity only). A hybrid
collection also stores a BM25 keyword vector for every memory (app/sparse.py); search() then takes the best
HYBRID_CANDIDATES by embedding and by keywords, each filtered to the user, and merges the two lists with
reciprocal rank fusion (RRF). The default, "auto", creates new collections as hybrid and keeps a collection
created before hybrid existed (no keyword vectors) on dense, with a logged warning, so upgrading never breaks it.
Qdrant computes the keyword IDF over the whole collection, so other users' word counts shift a user's
keyword scores slightly; no other user's memory is ever returned. See docs/DESIGN.md.
"""

from __future__ import annotations

import logging
import uuid
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from qdrant_client import QdrantClient, models

from app import sparse
from app.embeddings import Embedder

logger = logging.getLogger(__name__)

MAX_TEXT_LENGTH = 2000
MAX_KEY_LENGTH = 64

DENSE, SPARSE, HYBRID = "dense", "sparse", "hybrid"  # search modes; SPARSE (keywords only) is for evaluation
RETRIEVAL_MODES = (DENSE, SPARSE, HYBRID)
AUTO = "auto"  # store default: hybrid for a new collection, dense for an existing one without keyword vectors
SPARSE_VECTOR = "bm25"  # name of the keyword vector in a hybrid collection
HYBRID_CANDIDATES = 50  # how many results each list contributes before fusion
# Recency-aware ranking (docs/decisions/recency-ranking-rule.md): within the top RECENCY_WINDOW results, a memory
# moves up at most RECENCY_PLACES places for being newer. Both values were fixed before measuring.
RECENCY_WINDOW = 20
RECENCY_PLACES = 3

# Outcomes of MemoryStore.add().
CREATED = "created"
UPDATED = "updated"
UNCHANGED = "unchanged"


@dataclass
class Memory:
    id: str
    user_id: str
    text: str
    created_at: str
    score: Optional[float] = None
    previous_text: Optional[str] = None
    updated_at: Optional[str] = None


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    user_id = user_id.strip()
    if any(c.isspace() for c in user_id):
        raise ValueError("user_id must not contain whitespace")
    return user_id


def _validate_key(key: Optional[str]) -> Optional[str]:
    if key is None:
        return None
    if not isinstance(key, str) or not key.strip():
        raise ValueError("key must be a non-empty string or None")
    key = key.strip().lower()
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError(f"key must be at most {MAX_KEY_LENGTH} characters")
    return key


def _field(name: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=name, match=models.MatchValue(value=value))


def _user_filter(user_id: str) -> models.Filter:
    return models.Filter(must=[_field("user_id", user_id)])


def recency_order(memories: list, window: int = RECENCY_WINDOW, places: int = RECENCY_PLACES) -> list:
    """Re-order the top `window` results so newer memories move up, by at most `places` places.

    Each memory in the window gets a freshness from 0 (its oldest) to 1 (its newest), by rank among the distinct
    write times (`updated_at` if it was replaced, else `created_at`), so no time scale is needed. The window is
    sorted by position - places * freshness; ties keep the original order. Results below the window stay put.
    """
    head, tail = list(memories[:window]), list(memories[window:])
    # Parsed, not compared as text: two strings with different UTC offsets do not sort in time order.
    written = [datetime.fromisoformat(m.updated_at or m.created_at) for m in head]
    times = sorted(set(written))
    if len(times) < 2:
        return head + tail
    step = {t: i / (len(times) - 1) for i, t in enumerate(times)}
    order = sorted(range(len(head)), key=lambda i: (i - places * step[written[i]], i))
    return [head[i] for i in order] + tail


class MemoryStore:
    def __init__(
        self,
        embedder: Embedder,
        client: Optional[QdrantClient] = None,
        collection: str = "memories",
        dedupe_threshold: float = 0.97,
        reranker=None,
        retrieval: str = AUTO,
        recency: bool = False,
    ) -> None:
        if retrieval not in (AUTO, DENSE, HYBRID):
            raise ValueError(f"unknown retrieval {retrieval!r}; choose 'auto', 'hybrid' or 'dense'")
        self.embedder = embedder
        self.reranker = reranker  # optional app.rerank.Reranker; None = embedding order only
        self.recency = recency  # re-order the top results so newer memories move up a little (recency_order)
        self.client = client or QdrantClient(":memory:")
        self.collection = collection
        self.dedupe_threshold = dedupe_threshold
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE),
                sparse_vectors_config=(
                    {SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)}
                    if retrieval != DENSE else None
                ),
            )
            # The indexes speed up the per-user and per-key filters on a real Qdrant server.
            # Local (in-memory) mode ignores them and warns, so the warning is silenced here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for field_name in ("user_id", "key"):
                    self.client.create_payload_index(
                        collection_name=collection,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
        # Whether this collection holds keyword vectors decides what add() writes, whatever `retrieval` says,
        # so a hybrid collection opened in dense mode keeps every memory searchable by keywords later.
        sparse_config = self.client.get_collection(collection).config.params.sparse_vectors or {}
        self.has_keywords = SPARSE_VECTOR in sparse_config
        if retrieval == HYBRID and not self.has_keywords:
            raise ValueError(
                f"collection {collection!r} was created for dense retrieval and has no keyword vectors, so "
                "hybrid retrieval cannot use it. Use a new collection for hybrid, or set RETRIEVAL=dense."
            )
        if retrieval == AUTO:
            retrieval = HYBRID if self.has_keywords else DENSE
            if not self.has_keywords:
                logger.warning(
                    "collection %r has no keyword vectors (it was created before hybrid retrieval), so it keeps "
                    "dense retrieval. To use hybrid, start a new collection; set RETRIEVAL=dense to hide this.",
                    collection,
                )
        self.retrieval = retrieval

    @staticmethod
    def _to_memory(point) -> Memory:
        payload = point.payload or {}
        return Memory(
            id=str(point.id),
            user_id=payload.get("user_id", ""),
            text=payload.get("text", ""),
            created_at=payload.get("created_at", ""),
            score=getattr(point, "score", None),
            previous_text=payload.get("previous_text"),
            updated_at=payload.get("updated_at"),
        )

    def _vector(self, text: str, dense: list[float]):
        """What to store for one memory: the embedding, plus the keyword vector in a hybrid collection."""
        if not self.has_keywords:
            return dense
        indices, values = sparse.encode_document(text)
        return {"": dense, SPARSE_VECTOR: models.SparseVector(indices=indices, values=values)}

    def _find_by_key(self, user_id: str, key: str):
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(must=[_field("user_id", user_id), _field("key", key)]),
            limit=1,
            with_payload=True,
        )
        return points[0] if points else None

    def add(self, user_id: str, text: str, key: Optional[str] = None,
            created_at: Optional[datetime] = None) -> tuple[Memory, str]:
        """Store a memory. Returns (memory, outcome) where outcome is CREATED, UPDATED or UNCHANGED.

        With a `key`, an existing memory of this user with the same key is replaced in place.
        Without one, a near-identical existing memory (cosine >= dedupe_threshold) is not stored twice.
        `created_at` (timezone-aware) records when the fact was said, for imports and benchmarks; default: now.
        """
        user_id = _validate_user_id(user_id)
        key = _validate_key(key)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        text = text.strip()
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"text must be at most {MAX_TEXT_LENGTH} characters")

        if created_at is not None and (created_at.tzinfo is None or created_at.utcoffset() is None):
            raise ValueError("created_at must be timezone-aware")
        vector = self.embedder.embed(text)
        # Stored in UTC, so stored times from different callers compare correctly.
        now = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()

        if key is not None:
            existing = self._find_by_key(user_id, key)
            if existing is not None:
                old = existing.payload or {}
                if old.get("text") == text:
                    return self._to_memory(existing), UNCHANGED
                payload = {
                    "user_id": user_id,
                    "key": key,
                    "text": text,
                    "created_at": old.get("created_at", now),
                    "updated_at": now,
                    "previous_text": old.get("text"),
                }
                self.client.upsert(
                    collection_name=self.collection,
                    points=[models.PointStruct(id=existing.id, vector=self._vector(text, vector), payload=payload)],
                )
                return Memory(id=str(existing.id), user_id=user_id, text=text, created_at=payload["created_at"],
                              previous_text=payload["previous_text"], updated_at=now), UPDATED
        else:
            nearest = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=_user_filter(user_id),
                limit=1,
                with_payload=True,
            ).points
            if nearest and nearest[0].score >= self.dedupe_threshold:
                return self._to_memory(nearest[0]), UNCHANGED

        memory_id = str(uuid.uuid4())
        payload = {"user_id": user_id, "text": text, "created_at": now}
        if key is not None:
            payload["key"] = key
        self.client.upsert(
            collection_name=self.collection,
            points=[models.PointStruct(id=memory_id, vector=self._vector(text, vector), payload=payload)],
        )
        return Memory(id=memory_id, user_id=user_id, text=text, created_at=now), CREATED

    def search(self, user_id: str, query: str, limit: int = 5, threshold: float = 0.0,
               mode: Optional[str] = None, recency: Optional[bool] = None) -> list[Memory]:
        """The user's memories that best match the query, best first.

        `threshold` applies to the embedding score only: in hybrid mode it filters the embedding list, while the
        keyword list holds only memories that share at least one word with the query. `mode` overrides the
        store's retrieval for this call (the benchmarks use it to score several modes on one index), and
        `recency` overrides the store's recency setting.
        """
        user_id = _validate_user_id(user_id)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        mode = mode or self.retrieval
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"unknown search mode {mode!r}; choose one of {', '.join(RETRIEVAL_MODES)}")
        if mode != DENSE and not self.has_keywords:
            raise ValueError(f"search mode {mode!r} needs a collection created with retrieval='hybrid'")
        recency = self.recency if recency is None else recency
        fetch = max(limit, self.reranker.candidates) if self.reranker else limit
        if recency:
            fetch = max(fetch, RECENCY_WINDOW)
        user = _user_filter(user_id)
        if mode == DENSE:
            request = dict(query=self.embedder.embed(query), query_filter=user, score_threshold=threshold)
        else:
            indices, values = sparse.encode_query(query)
            keywords = models.SparseVector(indices=indices, values=values)
            if mode == SPARSE:
                request = dict(query=keywords, using=SPARSE_VECTOR, query_filter=user)
            else:
                each = max(fetch, HYBRID_CANDIDATES)
                request = dict(
                    prefetch=[
                        # Both lists carry the user filter, so fusion only ever sees this user's memories.
                        models.Prefetch(query=self.embedder.embed(query), filter=user, limit=each,
                                        score_threshold=threshold),
                        models.Prefetch(query=keywords, using=SPARSE_VECTOR, filter=user, limit=each),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                )
        points = self.client.query_points(
            collection_name=self.collection, limit=fetch, with_payload=True, **request
        ).points
        memories = [self._to_memory(p) for p in points]
        if self.reranker and len(memories) > 1:
            scores = self.reranker.scores(query, [m.text for m in memories])
            order = sorted(range(len(memories)), key=lambda i: scores[i], reverse=True)
            memories = [memories[i] for i in order]
            for m, i in zip(memories, order):
                m.score = scores[i]
        if recency:
            memories = recency_order(memories)
        return memories[:limit]

    def list(self, user_id: str, limit: int = 100) -> list[Memory]:
        user_id = _validate_user_id(user_id)
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=_user_filter(user_id),
            limit=limit,
            with_payload=True,
        )
        return sorted((self._to_memory(p) for p in points), key=lambda m: m.created_at)

    def delete(self, user_id: str, memory_id: str) -> bool:
        """Delete one memory. Returns False if it does not exist or belongs to someone else."""
        user_id = _validate_user_id(user_id)
        try:
            uuid.UUID(memory_id)
        except (ValueError, AttributeError, TypeError):
            return False
        found = self.client.retrieve(collection_name=self.collection, ids=[memory_id], with_payload=True)
        if not found or (found[0].payload or {}).get("user_id") != user_id:
            return False
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=[memory_id]),
        )
        return True

    def count_all(self) -> int:
        """How many memories the collection holds, across all users (for a public demo's size cap)."""
        return self.client.count(collection_name=self.collection, exact=True).count

    def delete_older_than(self, cutoff: datetime) -> int:
        """Delete every memory, of any user, last written before `cutoff`. Returns how many were removed.

        For a public demo's retention limit; it is the one method not scoped to a user. "Last written" is
        `updated_at` if the memory was replaced, otherwise `created_at`. A timestamp that cannot be read is
        treated as old, so nothing stays forever by accident.
        """
        if cutoff.tzinfo is None:
            raise ValueError("cutoff must be timezone-aware")
        old_ids, offset = [], None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=["created_at", "updated_at"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                try:
                    written = datetime.fromisoformat(payload.get("updated_at") or payload.get("created_at") or "")
                except ValueError:
                    written = None
                if written is None or written < cutoff:
                    old_ids.append(point.id)
            if offset is None:
                break
        if old_ids:
            self.client.delete(collection_name=self.collection, points_selector=models.PointIdsList(points=old_ids))
        return len(old_ids)

    def delete_all(self, user_id: str) -> int:
        """Delete every memory of one user. Returns how many were removed."""
        user_id = _validate_user_id(user_id)
        flt = _user_filter(user_id)
        count = self.client.count(collection_name=self.collection, count_filter=flt, exact=True).count
        if count:
            self.client.delete(collection_name=self.collection, points_selector=models.FilterSelector(filter=flt))
        return count

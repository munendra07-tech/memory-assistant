"""Optional second-stage reranking for MemoryStore.search().

The embedding search compares the question with each memory separately. A cross-encoder reads the question
and one memory together, which is slower but better at telling which memory actually answers the question.
So search() first takes the top `candidates` by embedding, then the reranker re-orders them and the top
`limit` are returned. Off by default; turn it on with RERANKER=minilm (needs `pip install -e ".[local]"` and
a one-time ~80 MB model download).
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence

MINILM = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    candidates: int

    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A fastembed cross-encoder. Higher score = more relevant; scores are not cosine similarities."""

    def __init__(self, model_name: str = MINILM, candidates: int = 50) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # optional dependency, imported lazily

        if candidates < 1:
            raise ValueError("candidates must be a positive integer")
        self._model = TextCrossEncoder(model_name=model_name)
        self.candidates = candidates

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, list(texts))]


def reranker_from_name(name: Optional[str]) -> Optional[Reranker]:
    if not name or name == "none":
        return None
    if name == "minilm":
        return CrossEncoderReranker()
    raise ValueError(f"unknown reranker {name!r}; choose 'none' or 'minilm'")

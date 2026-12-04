"""BM25 keyword vectors for hybrid search.

BM25 scores a document for a query by adding, for every query word found in the document,

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))

where `tf` is how often the word occurs in the document and `doc_len` is the document's length in words.
This module computes the second factor (the term-frequency part) for each word of a stored memory and
returns it as a sparse vector. Qdrant multiplies in `idf(word)` itself, because the collection's sparse
vector is created with `Modifier.IDF`. A query word gets weight 1, so the dot product Qdrant computes is
exactly the BM25 sum above.

Words come from the same `tokenize()` as the hash embedder (lowercase, stop words removed, naive plural
strip) and are mapped to vector positions with the same md5 hashing, so nothing has to be downloaded.

`avg_len` is fixed at encode time, because a memory is encoded once, when it is stored. 16 is the median
length (after stop words) of the 5,882 LoCoMo turns, measured before any hybrid run; no answer labels were used.
"""

from __future__ import annotations

import hashlib
from collections import Counter

from app.embeddings import tokenize

K1 = 1.2  # how quickly repeating a word stops adding to the score (the usual BM25 default)
B = 0.75  # how much longer documents are penalised (the usual BM25 default)
AVG_LEN = 16
_INDEX_SPACE = 2**31 - 1  # Qdrant sparse indices are unsigned 32-bit; stay well inside that range


def word_index(word: str) -> int:
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % _INDEX_SPACE


def _sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(weights)
    return indices, [weights[i] for i in indices]


def encode_document(text: str, k1: float = K1, b: float = B, avg_len: float = AVG_LEN) -> tuple[list[int], list[float]]:
    """The BM25 term-frequency weight of every word in a stored text, as (indices, values)."""
    words = tokenize(text)
    norm = k1 * (1 - b + b * len(words) / avg_len)
    weights: dict[int, float] = {}
    for word, tf in Counter(words).items():
        # Two different words landing on the same index is possible but rare (2^31 slots); their weights add up.
        index = word_index(word)
        weights[index] = weights.get(index, 0.0) + tf * (k1 + 1) / (tf + norm)
    return _sparse(weights)


def encode_query(text: str) -> tuple[list[int], list[float]]:
    """Weight 1 for every distinct query word, so each matching word adds idf * its document weight."""
    return _sparse({word_index(word): 1.0 for word in set(tokenize(text))})

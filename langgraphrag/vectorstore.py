from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _l2norm(vecs: np.ndarray) -> np.ndarray:
    # Ensure vecs is at least 2D
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    denom = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    return vecs / denom


@dataclass
class SearchHit:
    score: float
    chunk: Dict[str, Any]


class InMemoryVectorStore:
    """A tiny vector store that uses numpy cosine similarity.

    Intended for:
      - Databricks Apps demos
      - "RAG on the go" for a single uploaded PDF

    Production replacement:
      - Mosaic AI Vector Search with Unity Catalog persistence
    """

    def __init__(self):
        self._chunks: List[Dict[str, Any]] = []
        self._mat: Optional[np.ndarray] = None  # normalized embedding matrix float32

    def add(self, chunks: List[Dict[str, Any]], vectors: List[List[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be same length")

        mat = np.array(vectors, dtype=np.float32)
        # Ensure mat is 2D
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        mat = _l2norm(mat)

        self._chunks = list(chunks)
        self._mat = mat

    def search(self, queryvec: List[float], k: int = 5) -> List[SearchHit]:
        if self._mat is None or not self._chunks:
            return []

        q = np.array(queryvec, dtype=np.float32).reshape(1, -1)
        q = _l2norm(q)
        scores = (self._mat @ q.T).reshape(-1)  # cosine similarity for normalized vectors

        # top-k
        k = min(k, len(self._chunks))
        idx = np.argpartition(-scores, kth=k-1)[:k]
        idx = idx[np.argsort(-scores[idx])]

        hits = []
        for i in idx:
            hits.append(SearchHit(score=float(scores[i]), chunk=self._chunks[int(i)]))
        return hits

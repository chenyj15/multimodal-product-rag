"""Okapi BM25 over product names, category paths, model numbers and features.

CLIP's text tower only reads 77 tokens and is weak at exact names and model numbers;
BM25 is the cheap complement. Small enough to rebuild in memory when the index loads.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from mpr.text import STOPWORDS, tokens


def _terms(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype="float32")
        for i, doc in enumerate(docs):
            terms = _terms(doc)
            lengths[i] = len(terms)
            for term, tf in Counter(terms).items():
                self.postings[term].append((i, tf))
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        self.lengths = lengths
        self.idf = {
            t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype="float32")
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avgdl, 1e-9))
        for term in set(_terms(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc, tf in self.postings[term]:
                out[doc] += idf * tf * (self.k1 + 1) / (tf + norm[doc])
        return out

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (doc indices, scores); documents with score 0 are not returned."""
        s = self.scores(query)
        nonzero = np.flatnonzero(s > 0)
        if nonzero.size == 0:
            return np.array([], dtype=int), np.array([], dtype="float32")
        top = nonzero[np.argsort(-s[nonzero], kind="stable")[:k]]
        return top, s[top]

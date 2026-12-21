"""Lexical retrieval (BM25) and rank fusion for hybrid search.

Dense embeddings capture meaning but miss exact identifiers: part numbers,
section labels, acronyms, standard numbers. A BM25 index over the same chunk
text catches those, and reciprocal rank fusion (RRF) combines both rankings
without having to calibrate their incomparable score scales.

Everything here is pure Python + numpy with no model downloads, so hybrid
search costs nothing to enable.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"\w+(?:[-.]\w+)*", re.UNICODE)
_SPLIT_RE = re.compile(r"[-.]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; compound identifiers are kept whole and split.

    ``"HPU-40-FLT-250"`` yields the whole token plus ``hpu``, ``40``, ``flt``,
    ``250`` so both an exact part-number query and a partial one can match.

    Args:
        text: Raw text.

    Returns:
        List of tokens (duplicates preserved, for term frequency).
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "-" in raw or "." in raw:
            parts = [p for p in _SPLIT_RE.split(raw) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of texts.

    Args:
        k1: Term-frequency saturation (typical 1.2-2.0).
        b: Length normalization strength (0 = none, 1 = full).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._doc_len: np.ndarray = np.zeros(0, dtype=np.float64)
        self._avgdl = 0.0
        self._n = 0

    @property
    def size(self) -> int:
        """Number of indexed texts."""
        return self._n

    def fit(self, texts: list[str]) -> BM25Index:
        """Index ``texts`` (replacing any previous index).

        Args:
            texts: Documents to index, in position order.

        Returns:
            This index, for chaining.
        """
        self._postings = {}
        self._n = len(texts)
        lengths = np.zeros(self._n, dtype=np.float64)
        for doc_idx, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths[doc_idx] = float(sum(counts.values()))
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((doc_idx, tf))
        self._doc_len = lengths
        self._avgdl = float(lengths.mean()) if self._n else 0.0
        self._idf = {
            term: math.log(1.0 + (self._n - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self._postings.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every indexed text against ``query``.

        Args:
            query: Query text.

        Returns:
            Array of shape ``(size,)``; zeros where no query term occurs.
        """
        scores = np.zeros(self._n, dtype=np.float64)
        if self._n == 0:
            return scores
        terms = {t for t in tokenize(query) if t in self._postings}
        if not terms:
            return scores
        avgdl = self._avgdl or 1.0
        for term in terms:
            idf = self._idf[term]
            for doc_idx, tf in self._postings[term]:
                norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[doc_idx] / avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        return scores


def reciprocal_rank_fusion(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Fuse several score arrays over the same items with reciprocal rank fusion.

    Each list contributes ``1 / (k + rank)`` for the items it ranks. Items a
    list scores at or below zero are treated as absent from that list, so a
    chunk sharing no query terms gets no lexical credit. Callers whose scores
    can legitimately be non-positive (cosine similarity) should shift them
    positive first; ranks are shift-invariant.

    The result is normalized so an item ranked first in every list scores
    exactly 1.0, keeping fused scores on the same 0-1 scale the UI expects.

    Args:
        score_lists: Score arrays, all of the same length.
        k: RRF constant; larger values flatten the rank curve.

    Returns:
        Fused scores in ``[0, 1]``, aligned with the input items.
    """
    if not score_lists:
        return np.zeros(0, dtype=np.float64)
    arrays = [np.asarray(s, dtype=np.float64).reshape(-1) for s in score_lists]
    n = arrays[0].shape[0]
    fused = np.zeros(n, dtype=np.float64)
    for scores in arrays:
        rank = 1
        for idx in np.argsort(-scores, kind="stable"):
            if scores[idx] <= 0:
                break
            fused[idx] += 1.0 / (k + rank)
            rank += 1
    max_possible = len(arrays) / (k + 1.0)
    return fused / max_possible

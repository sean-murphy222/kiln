"""Cross-encoder reranking for retrieval candidates.

A bi-encoder (the embedding model) scores query and chunk independently; a
cross-encoder reads them together and is markedly better at deciding whether a
chunk actually answers the query. It is too slow to run over a whole corpus,
so it rescores only the fused candidate pool the first stage produced.

Default model is IBM's ``granite-embedding-reranker-english-r2`` (Apache 2.0,
American origin, 149M params, 8k context), loaded lazily on first use. Any
failure to load or score disables reranking for the process instead of
breaking search.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_RERANK_MODEL = "ibm-granite/granite-embedding-reranker-english-r2"


class Reranker(Protocol):
    """Anything that can score (query, text) pairs."""

    model_name: str

    def score(self, query: str, texts: list[str]) -> np.ndarray | None:
        """Return one relevance score in ``[0, 1]`` per text, or ``None`` if unavailable."""
        ...


class CrossEncoderReranker:
    """Sentence-transformers ``CrossEncoder`` wrapper with graceful failure.

    Args:
        model_name: Hugging Face model id of a cross-encoder reranker.
        max_length: Token cap for each (query, text) pair.
        device: Torch device string, or ``None`` to let the library choose.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model: Any = None
        self._failed = False

    def _load(self) -> Any:
        """Instantiate the underlying cross-encoder (heavy import kept local)."""
        from sentence_transformers import CrossEncoder

        kwargs: dict[str, Any] = {"max_length": self.max_length}
        if self.device:
            kwargs["device"] = self.device
        return CrossEncoder(self.model_name, **kwargs)

    def score(self, query: str, texts: list[str]) -> np.ndarray | None:
        """Score each text's relevance to ``query``.

        Args:
            query: The user query.
            texts: Candidate chunk texts.

        Returns:
            Scores in ``[0, 1]`` aligned with ``texts``, or ``None`` when the
            model could not be loaded or scoring failed (callers then keep the
            first-stage order).
        """
        if not texts:
            return np.zeros(0, dtype=np.float64)
        if self._failed:
            return None
        if self._model is None:
            try:
                self._model = self._load()
            except Exception as exc:  # offline, missing weights, incompatible model
                self._failed = True
                logger.warning("Reranker %s unavailable; disabling: %s", self.model_name, exc)
                return None
        try:
            raw = self._model.predict([(query, text) for text in texts])
        except Exception as exc:
            logger.warning(
                "Reranker %s failed to score; keeping first-stage order: %s", self.model_name, exc
            )
            return None
        scores = np.asarray(raw, dtype=np.float64).reshape(-1)
        if scores.size and (scores.min() < 0.0 or scores.max() > 1.0):
            scores = 1.0 / (1.0 + np.exp(-scores))  # logits -> probabilities
        return scores

"""Tests for hybrid (BM25 + dense) search with optional cross-encoder reranking (T-062).

Late-2026 standard practice for document RAG is lexical + dense fusion followed
by a reranker. These tests pin the pieces: a self-contained BM25 index,
reciprocal rank fusion, the ``RetrievalTester`` search modes, score
normalization, and the server settings that select them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from chonk import server as srv
from chonk.core.document import ChonkDocument, Chunk
from chonk.testing import searcher as searcher_mod
from chonk.testing.lexical import BM25Index, reciprocal_rank_fusion, tokenize
from chonk.testing.reranker import CrossEncoderReranker
from chonk.testing.searcher import RetrievalTester
from fastapi.testclient import TestClient


class FakeEmbedder:
    """Deterministic embedder; identical texts embed identically, others randomly."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs: object) -> None:
        self.model_name = model_name

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return np.frombuffer(digest, dtype=np.uint8)[:16].astype(np.float32) + 1.0

    def embed(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_many(self, texts: list[str], **kwargs: object) -> np.ndarray:
        if not texts:
            return np.array([])
        return np.stack([self._vec(t) for t in texts])


class FakeReranker:
    """Reranker that scores by a keyword's presence and records its calls."""

    def __init__(self, keyword: str) -> None:
        self.keyword = keyword
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        self.calls.append((query, list(texts)))
        return np.array([0.9 if self.keyword in t else 0.1 for t in texts], dtype=np.float32)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(searcher_mod, "Embedder", FakeEmbedder)


def _chunk(cid: str, content: str) -> Chunk:
    return Chunk(id=cid, block_ids=[], content=content, token_count=len(content.split()))


def _doc(chunks: list[Chunk]) -> ChonkDocument:
    return ChonkDocument(
        id="d1", source_path=Path("m.md"), source_type="md", blocks=[], chunks=chunks
    )


CORPUS = [
    _chunk("c_filter", "Replace the return-line hydraulic filter element every 250 hours."),
    _chunk("c_part", "The replacement element is part number HPU-40-FLT-250."),
    _chunk("c_noise", "A whining pump usually indicates air in the suction line."),
    _chunk("c_heat", "Fluid temperature above 80 degrees indicates inadequate cooling."),
]


# ---------------------------------------------------------------------------
# Tokenizer + BM25
# ---------------------------------------------------------------------------


def test_tokenize_lowercases_and_keeps_part_numbers_whole_and_split() -> None:
    tokens = tokenize("Part HPU-40-FLT-250 per MIL-STD-40051E, see 3.2.")
    assert "hpu-40-flt-250" in tokens
    assert "250" in tokens and "flt" in tokens
    assert "mil-std-40051e" in tokens and "40051e" in tokens
    assert "3.2" in tokens
    assert all(t == t.lower() for t in tokens)


def test_bm25_ranks_exact_term_matches_highest() -> None:
    index = BM25Index()
    index.fit([c.content for c in CORPUS])
    scores = index.scores("HPU-40-FLT-250 part number")
    assert int(np.argmax(scores)) == 1
    assert scores[2] == 0.0  # no shared terms with the noise chunk


def test_bm25_rare_terms_outweigh_common_ones() -> None:
    index = BM25Index()
    index.fit(["the pump the pump the pump", "the cavitation", "the filter"])
    scores = index.scores("cavitation")
    assert np.argmax(scores) == 1
    assert scores[0] == 0.0


def test_bm25_empty_query_or_corpus_is_safe() -> None:
    index = BM25Index()
    assert index.scores("anything").size == 0
    index.fit(["alpha beta"])
    assert index.scores("").tolist() == [0.0]


# ---------------------------------------------------------------------------
# Reciprocal rank fusion
# ---------------------------------------------------------------------------


def test_rrf_item_first_in_both_lists_gets_score_one() -> None:
    dense = np.array([0.9, 0.5, 0.1])
    lexical = np.array([5.0, 2.0, 0.0])
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    assert fused[0] == pytest.approx(1.0)
    assert fused[0] > fused[1] > fused[2]


def test_rrf_zero_lexical_score_contributes_nothing() -> None:
    dense = np.array([0.2, 0.9])
    lexical = np.array([0.0, 0.0])
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    # Only the dense list contributes, so the best item scores exactly half.
    assert fused[1] == pytest.approx(0.5)
    assert fused[0] < fused[1]


def test_rrf_rewards_agreement_over_a_single_strong_list() -> None:
    dense = np.array([0.9, 0.8, 0.1])
    lexical = np.array([0.0, 3.0, 2.0])
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    # Item 1 is second in dense and first in lexical; it should beat item 0,
    # which is first in dense but absent from lexical.
    assert fused[1] > fused[0]


# ---------------------------------------------------------------------------
# RetrievalTester search modes
# ---------------------------------------------------------------------------


def test_dense_mode_is_the_previous_behavior(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense")
    tester.index_documents([_doc(CORPUS)])
    # Dense-only with a hash embedder: the query identical to a chunk wins.
    results = tester.search(CORPUS[2].content, top_k=1)
    assert results[0].chunk.id == "c_noise"
    assert results[0].score == pytest.approx(1.0)


def test_hybrid_mode_surfaces_exact_keyword_match_dense_misses(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="hybrid")
    tester.index_documents([_doc(CORPUS)])
    # The hash embedder gives no semantic signal, so only BM25 can find this.
    # Lexical rank 1 guarantees a top-2 fused position: at most one other chunk
    # (the dense rank 1) can outscore it.
    results = tester.search("HPU-40-FLT-250 part number", top_k=2)
    assert "c_part" in [r.chunk.id for r in results]
    assert all(0.0 < r.score <= 1.0 for r in results)

    # Dense-only over the same corpus has no way to prefer it reliably; the
    # hybrid result must at least never be worse than that.
    dense = RetrievalTester(search_mode="dense")
    dense.index_documents([_doc(CORPUS)])
    dense_ids = [r.chunk.id for r in dense.search("HPU-40-FLT-250 part number", top_k=1)]
    if dense_ids == ["c_part"]:
        assert results[0].chunk.id == "c_part"


def test_hybrid_mode_respects_document_filter(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="hybrid")
    other = ChonkDocument(
        id="d2",
        source_path=Path("o.md"),
        source_type="md",
        blocks=[],
        chunks=[_chunk("c_other", "HPU-40-FLT-250 is listed in the other manual.")],
    )
    tester.index_documents([_doc(CORPUS), other])
    results = tester.search("HPU-40-FLT-250", top_k=3, document_ids=["d2"])
    assert [r.chunk.id for r in results] == ["c_other"]


def test_rerank_orders_candidates_by_reranker_scores(fake_embedder: None) -> None:
    reranker = FakeReranker(keyword="cooling")
    tester = RetrievalTester(search_mode="hybrid", rerank=True, reranker=reranker)
    tester.index_documents([_doc(CORPUS)])

    results = tester.search("filter element hours", top_k=2)

    assert reranker.calls, "reranker should have been consulted"
    query, texts = reranker.calls[0]
    assert query == "filter element hours"
    assert len(texts) >= 2  # reranker sees a wider candidate pool than top_k
    assert results[0].chunk.id == "c_heat"
    assert results[0].score == pytest.approx(0.9)
    assert len(results) == 2


def test_rerank_is_skipped_when_reranker_unavailable(fake_embedder: None) -> None:
    class Unavailable:
        def score(self, query: str, texts: list[str]) -> np.ndarray | None:
            return None

    tester = RetrievalTester(search_mode="hybrid", rerank=True, reranker=Unavailable())
    tester.index_documents([_doc(CORPUS)])
    results = tester.search("HPU-40-FLT-250", top_k=2)
    # Falls back to the fused ordering, in which the lexical top hit is top-2.
    assert "c_part" in [r.chunk.id for r in results]
    assert len(results) == 2


def test_rerank_disabled_never_touches_reranker(fake_embedder: None) -> None:
    reranker = FakeReranker(keyword="x")
    tester = RetrievalTester(search_mode="hybrid", rerank=False, reranker=reranker)
    tester.index_documents([_doc(CORPUS)])
    tester.search("filter", top_k=2)
    assert reranker.calls == []


def test_unknown_search_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        RetrievalTester(search_mode="telepathic")


# ---------------------------------------------------------------------------
# CrossEncoderReranker (model never loaded in tests)
# ---------------------------------------------------------------------------


def test_cross_encoder_reranker_applies_sigmoid_to_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
            return np.array([4.0, -4.0], dtype=np.float32)

    reranker = CrossEncoderReranker(model_name="fake/model")
    monkeypatch.setattr(reranker, "_load", lambda: FakeModel())
    scores = reranker.score("q", ["a", "b"])
    assert scores is not None
    assert scores[0] > 0.95 and scores[1] < 0.05


def test_cross_encoder_reranker_returns_none_when_load_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> object:
        raise RuntimeError("offline")

    reranker = CrossEncoderReranker(model_name="fake/model")
    monkeypatch.setattr(reranker, "_load", boom)
    assert reranker.score("q", ["a"]) is None
    # Failure is remembered; no second load attempt.
    monkeypatch.setattr(reranker, "_load", lambda: pytest.fail("should not reload"))
    assert reranker.score("q", ["a"]) is None


def test_cross_encoder_reranker_default_is_american_granite() -> None:
    assert CrossEncoderReranker().model_name.startswith("ibm-granite/")


# ---------------------------------------------------------------------------
# Server settings route into the tester
# ---------------------------------------------------------------------------


@pytest.fixture
def server_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_embedder: None) -> None:
    monkeypatch.setattr(srv, "_AUTOSAVE_PATH", tmp_path / "autosave.chonk", raising=False)
    srv._state["project"] = None
    srv._state["tester"] = None
    original = dict(srv._state["settings"])
    try:
        yield
    finally:
        srv._state["project"] = None
        srv._state["tester"] = None
        srv._state["settings"].clear()
        srv._state["settings"].update(original)


def test_default_settings_select_hybrid_without_rerank(server_state: None) -> None:
    client = TestClient(srv.app)
    client.post("/api/project/new", json={"name": "P"})
    tester = srv._state["tester"]
    assert tester.search_mode == "hybrid"
    assert tester.rerank is False
    settings = client.get("/api/settings").json()
    assert settings["search_mode"] == "hybrid"
    assert settings["rerank_enabled"] is False
    assert settings["rerank_model"].startswith("ibm-granite/")


def test_changing_search_settings_rebuilds_tester(server_state: None) -> None:
    client = TestClient(srv.app)
    client.post("/api/project/new", json={"name": "P"})
    srv._state["project"].documents.append(_doc(CORPUS))
    srv._state["tester"].index_documents(srv._state["project"].documents)
    before = srv._state["tester"]

    resp = client.post(
        "/api/settings",
        json={"search_mode": "dense", "rerank_enabled": True, "rerank_model": "x/y"},
    )

    assert resp.status_code == 200
    tester = srv._state["tester"]
    assert tester is not before
    assert tester.search_mode == "dense"
    assert tester.rerank is True
    assert tester.reranker.model_name == "x/y"
    assert tester.is_indexed and tester.chunk_count == len(CORPUS)

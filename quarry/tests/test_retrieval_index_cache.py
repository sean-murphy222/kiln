"""Tests for T-060: wire existing retrieval plumbing into the live path.

Covers three previously-dormant pieces:

1. The index embeds heading-contextualized text (``system_metadata["embed_text"]``
   or ``hierarchy_path + content``) instead of the bare chunk body.
2. Embedding vectors are cached by text hash and persisted beside the autosave,
   so a restart or a merge/split re-embeds only what actually changed.
3. The ``embedding_model`` / ``embedding_batch_size`` settings reach the live
   ``RetrievalTester`` instead of being stored and ignored.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from chonk import server as srv
from chonk.core.document import ChonkDocument, ChonkProject, Chunk
from chonk.testing import searcher as searcher_mod
from chonk.testing.searcher import RetrievalTester, embedding_text
from fastapi.testclient import TestClient


class FakeEmbedder:
    """Deterministic embedder that records every batch it is asked to embed."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs: object) -> None:
        self.model_name = model_name
        self.calls: list[list[str]] = []
        self.batch_sizes: list[int | None] = []

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return np.frombuffer(digest, dtype=np.uint8)[:8].astype(np.float32) + 1.0

    def embed(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_many(
        self,
        texts: list[str],
        show_progress: bool = False,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.calls.append(list(texts))
        self.batch_sizes.append(batch_size)
        if not texts:
            return np.array([])
        return np.stack([self._vec(t) for t in texts])


@pytest.fixture
def fake_embedders(monkeypatch: pytest.MonkeyPatch) -> list[FakeEmbedder]:
    """Replace the real embedder; return the list of instances created."""
    created: list[FakeEmbedder] = []

    def factory(model_name: str = "all-MiniLM-L6-v2", **kwargs: object) -> FakeEmbedder:
        inst = FakeEmbedder(model_name, **kwargs)
        created.append(inst)
        return inst

    monkeypatch.setattr(searcher_mod, "Embedder", factory)
    return created


def _chunk(cid: str, content: str, hierarchy: str = "", embed_text: str | None = None) -> Chunk:
    meta: dict[str, object] = {"embed_text": embed_text} if embed_text is not None else {}
    return Chunk(
        id=cid,
        block_ids=[],
        content=content,
        token_count=3,
        hierarchy_path=hierarchy,
        system_metadata=meta,
    )


def _doc(chunks: list[Chunk], did: str = "d1") -> ChonkDocument:
    return ChonkDocument(
        id=did,
        source_path=Path("manual.md"),
        source_type="md",
        blocks=[],
        chunks=chunks,
    )


# ---------------------------------------------------------------------------
# embedding_text
# ---------------------------------------------------------------------------


def test_embedding_text_prefers_precomputed_embed_text() -> None:
    c = _chunk("c", "body", hierarchy="Ch 1 > Sec A", embed_text="Ch 1 > Sec A\nbody")
    assert embedding_text(c) == "Ch 1 > Sec A\nbody"


def test_embedding_text_falls_back_to_hierarchy_prefix() -> None:
    c = _chunk("c", "body", hierarchy="Ch 1 > Sec A")
    assert embedding_text(c) == "Ch 1 > Sec A\nbody"


def test_embedding_text_falls_back_to_content() -> None:
    assert embedding_text(_chunk("c", "body")) == "body"


def test_embedding_text_ignores_blank_embed_text() -> None:
    c = _chunk("c", "body", embed_text="   ")
    assert embedding_text(c) == "body"


# ---------------------------------------------------------------------------
# Index uses contextualized text and a hash-keyed vector cache
# ---------------------------------------------------------------------------


def test_index_embeds_contextualized_text(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester()
    tester.index_documents(
        [_doc([_chunk("c1", "replace every 250 hours", hierarchy="3.2 Filter")])]
    )
    assert fake_embedders[0].calls == [["3.2 Filter\nreplace every 250 hours"]]


def test_reindex_reuses_vectors_for_unchanged_chunks(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester()
    alpha, beta = _chunk("c1", "alpha"), _chunk("c2", "beta")
    tester.index_documents([_doc([alpha, beta])])
    tester.index_documents([_doc([alpha, _chunk("c3", "gamma")])])
    assert fake_embedders[0].calls == [["alpha", "beta"], ["gamma"]]
    assert tester.chunk_count == 2


def test_reindex_with_identical_chunks_embeds_nothing(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester()
    doc = _doc([_chunk("c1", "alpha"), _chunk("c2", "beta")])
    tester.index_documents([doc])
    tester.index_documents([doc])
    assert len(fake_embedders[0].calls) == 1
    assert tester.chunk_count == 2


def test_index_chunks_path_also_uses_cache(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester()
    chunks = [_chunk("c1", "alpha")]
    tester.index_chunks(chunks, doc_id="d1", doc_name="manual.md")
    tester.index_chunks(chunks, doc_id="d1", doc_name="manual.md")
    assert fake_embedders[0].calls == [["alpha"]]


def test_batch_size_setting_is_forwarded(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester(batch_size=8)
    tester.index_documents([_doc([_chunk("c1", "alpha")])])
    assert fake_embedders[0].batch_sizes == [8]


def test_search_still_works_from_cached_vectors(fake_embedders: list[FakeEmbedder]) -> None:
    tester = RetrievalTester()
    tester.index_documents([_doc([_chunk("c1", "alpha"), _chunk("c2", "beta")])])
    tester.index_documents([_doc([_chunk("c1", "alpha"), _chunk("c2", "beta")])])
    results = tester.search("alpha", top_k=1)
    assert [r.chunk.id for r in results] == ["c1"]
    assert results[0].score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Persistence of the vector cache
# ---------------------------------------------------------------------------


def test_save_and_load_index_roundtrip(fake_embedders: list[FakeEmbedder], tmp_path: Path) -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    first = RetrievalTester()
    first.index_documents([_doc(chunks)])
    path = first.save_index(tmp_path / "idx.npz")
    assert path.exists()

    second = RetrievalTester()
    assert second.load_index(path) == 2
    second.index_documents([_doc(chunks)])
    assert fake_embedders[1].calls == []
    assert [r.chunk.id for r in second.search("beta", top_k=1)] == ["c2"]


def test_load_index_rejects_other_model(fake_embedders: list[FakeEmbedder], tmp_path: Path) -> None:
    saved = RetrievalTester(model_name="model-a")
    saved.index_documents([_doc([_chunk("c1", "alpha")])])
    path = saved.save_index(tmp_path / "idx.npz")

    other = RetrievalTester(model_name="model-b")
    assert other.load_index(path) == 0
    other.index_documents([_doc([_chunk("c1", "alpha")])])
    assert fake_embedders[1].calls == [["alpha"]]


def test_load_index_missing_or_corrupt_is_noop(
    fake_embedders: list[FakeEmbedder], tmp_path: Path
) -> None:
    tester = RetrievalTester()
    assert tester.load_index(tmp_path / "missing.npz") == 0
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"definitely not an npz archive")
    assert tester.load_index(corrupt) == 0


def test_save_index_on_empty_tester_writes_nothing(
    fake_embedders: list[FakeEmbedder], tmp_path: Path
) -> None:
    tester = RetrievalTester()
    path = tester.save_index(tmp_path / "idx.npz")
    assert path is None
    assert not (tmp_path / "idx.npz").exists()


# ---------------------------------------------------------------------------
# Server wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def server_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_embedders: list[FakeEmbedder]
) -> Path:
    monkeypatch.setattr(srv, "_AUTOSAVE_PATH", tmp_path / "autosave.chonk", raising=False)
    srv._state["project"] = None
    srv._state["tester"] = None
    original = dict(srv._state["settings"])
    try:
        yield tmp_path
    finally:
        srv._state["project"] = None
        srv._state["tester"] = None
        srv._state["settings"].clear()
        srv._state["settings"].update(original)


def test_new_project_tester_uses_embedding_model_setting(
    server_state: Path, fake_embedders: list[FakeEmbedder]
) -> None:
    srv._state["settings"]["embedding_model"] = "custom-model"
    srv._state["settings"]["embedding_batch_size"] = 16
    client = TestClient(srv.app)
    assert client.post("/api/project/new", json={"name": "P"}).status_code == 200
    tester = srv._state["tester"]
    assert tester.embedder.model_name == "custom-model"
    assert tester.batch_size == 16


def test_autosave_writes_index_sidecar_and_autoload_reuses_it(
    server_state: Path, fake_embedders: list[FakeEmbedder]
) -> None:
    client = TestClient(srv.app)
    client.post("/api/project/new", json={"name": "P"})
    project: ChonkProject = srv._state["project"]
    project.documents.append(
        _doc(
            [_chunk("c1", "alpha", hierarchy="1 Intro"), _chunk("c2", "beta", embed_text="H\nbeta")]
        )
    )
    srv._state["tester"].index_documents(project.documents)
    srv._autosave_project()
    assert srv._index_sidecar_path().exists()

    # Simulate a server restart: in-memory state gone, autosave + sidecar remain.
    srv._state["project"] = None
    srv._state["tester"] = None
    restored = srv._get_project()
    assert restored.name == "P"
    assert srv._state["tester"].chunk_count == 2
    assert fake_embedders[-1].calls == []


def test_changing_embedding_model_setting_rebuilds_index(
    server_state: Path, fake_embedders: list[FakeEmbedder]
) -> None:
    client = TestClient(srv.app)
    client.post("/api/project/new", json={"name": "P"})
    srv._state["project"].documents.append(_doc([_chunk("c1", "alpha")]))
    srv._state["tester"].index_documents(srv._state["project"].documents)

    resp = client.post("/api/settings", json={"embedding_model": "other-model"})
    assert resp.status_code == 200
    tester = srv._state["tester"]
    assert tester.embedder.model_name == "other-model"
    assert tester.is_indexed
    assert tester.chunk_count == 1


def test_unchanged_embedding_model_setting_keeps_tester(
    server_state: Path, fake_embedders: list[FakeEmbedder]
) -> None:
    client = TestClient(srv.app)
    client.post("/api/project/new", json={"name": "P"})
    before = srv._state["tester"]
    resp = client.post("/api/settings", json={"theme": "dark"})
    assert resp.status_code == 200
    assert srv._state["tester"] is before

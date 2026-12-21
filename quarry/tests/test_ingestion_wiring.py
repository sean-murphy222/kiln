"""Tests for T-066: the dormant Quarry stages now run in the live path.

Covers the Tier 1 classifier service, query-derived metadata pre-filters,
Stage 1 filtering inside ``RetrievalTester.search``, the Docling TOC chunk
heuristic, and the server's upload/search wiring (QA filter, normalizer,
enrichment, filters endpoint).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import fitz  # PyMuPDF
import numpy as np
import pytest
from chonk import server as srv
from chonk.chunkers.docling_chunker import DoclingChunker
from chonk.core.document import ChonkDocument, Chunk
from chonk.enrichment.extractor import ENRICHMENT_FIELDS_KEY
from chonk.retrieval.filters import FilterCriteria, FilterOperator
from chonk.retrieval.query_filters import infer_filters
from chonk.testing import searcher as searcher_mod
from chonk.testing.searcher import RetrievalTester
from chonk.tier1 import service
from chonk.tier1.taxonomy import DocumentType
from fastapi.testclient import TestClient


class FakeEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", **kwargs: object) -> None:
        self.model_name = model_name

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return np.frombuffer(digest, dtype=np.uint8)[:16].astype(np.float32) + 1.0

    def embed(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_many(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.array([])


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(searcher_mod, "Embedder", FakeEmbedder)


@pytest.fixture
def tiny_classifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A fast, freshly trained classifier persisted under tmp_path."""
    monkeypatch.setattr(service, "model_path", lambda: tmp_path / "clf.joblib")
    service.reset_classifier()
    clf = service.get_classifier(samples_per_type=3, n_estimators=8, max_depth=2)
    try:
        yield clf
    finally:
        service.reset_classifier()


def _chunk(cid: str, content: str, fields: dict | None = None, doc_type: str = "unknown") -> Chunk:
    chunk = Chunk(id=cid, block_ids=[], content=content, token_count=len(content.split()))
    chunk.system_metadata["document_type"] = doc_type
    if fields:
        chunk.system_metadata[ENRICHMENT_FIELDS_KEY] = fields
    return chunk


def _doc(chunks: list[Chunk], did: str = "d1") -> ChonkDocument:
    return ChonkDocument(
        id=did, source_path=Path("m.pdf"), source_type="pdf", blocks=[], chunks=chunks
    )


# ---------------------------------------------------------------------------
# Tier 1 classifier service
# ---------------------------------------------------------------------------


def test_classifier_bootstraps_once_and_persists(tiny_classifier, tmp_path: Path) -> None:
    assert tiny_classifier.is_trained
    assert (tmp_path / "clf.joblib").exists()
    assert service.get_classifier() is tiny_classifier  # cached

    service.reset_classifier()
    reloaded = service.get_classifier()
    assert reloaded is not tiny_classifier
    assert reloaded.is_trained  # loaded from disk, not retrained


def test_classify_pdf_returns_a_result_for_a_real_pdf(tiny_classifier, tmp_path: Path) -> None:
    pdf = tmp_path / "tm.pdf"
    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((72, 72), f"TM 9-2320-272-20 Chapter {i + 1}", fontsize=16)
        page.insert_text((72, 110), "WARNING: Relieve pressure before servicing.", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    result = service.classify_pdf(pdf)

    assert result is not None
    assert isinstance(result.document_type, DocumentType)
    assert 0.0 <= result.confidence <= 1.0


def test_classify_pdf_failure_is_none_and_type_is_unknown(tiny_classifier, tmp_path: Path) -> None:
    assert service.classify_pdf(tmp_path / "missing.pdf") is None
    assert service.effective_document_type(None) is DocumentType.UNKNOWN
    low = SimpleNamespace(is_unknown=True, document_type=DocumentType.REGULATION)
    assert service.effective_document_type(low) is DocumentType.UNKNOWN


# ---------------------------------------------------------------------------
# Query-derived pre-filters
# ---------------------------------------------------------------------------


def test_infer_filters_picks_up_identifiers() -> None:
    criteria = infer_filters("What does TM 9-2320-272-20 say about NSN 2320-01-107-7155?")
    by_field = {c.field_name: c for c in criteria.conditions}
    assert by_field["tm_number"].value == "TM 9-2320-272-20"
    assert by_field["tm_number"].operator is FilterOperator.CONTAINS
    assert by_field["nsn"].value == "2320-01-107-7155"


def test_infer_filters_uses_exact_match_for_figure_and_table_refs() -> None:
    criteria = infer_filters("Which parts are shown in Figure 3 and Table 12?")
    by_field = {c.field_name: c for c in criteria.conditions}
    assert by_field["figure_ref"].operator is FilterOperator.EQ
    assert by_field["figure_ref"].value == "3"
    assert by_field["table_ref"].value == "12"


def test_infer_filters_ignores_generic_questions() -> None:
    assert infer_filters("How often should the hydraulic filter be replaced?").conditions == []
    assert infer_filters("").conditions == []


# ---------------------------------------------------------------------------
# Stage 1 inside RetrievalTester.search
# ---------------------------------------------------------------------------

CORPUS = [
    _chunk(
        "a1", "Brake adjustment procedure.", {"tm_number": "TM 9-2320-272-20"}, "technical_manual"
    ),
    _chunk("a2", "Brake bleeding steps.", {"tm_number": "TM 9-2320-272-20"}, "technical_manual"),
    _chunk("b1", "Generator inspection.", {"tm_number": "TM 5-6115-465-12"}, "technical_manual"),
    _chunk("c1", "General safety summary.", None, "regulation"),
]


def test_explicit_metadata_filter_is_strict(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense")
    tester.index_documents([_doc(CORPUS)])
    criteria = FilterCriteria().add("tm_number", FilterOperator.CONTAINS, "5-6115")

    results = tester.search("inspection", top_k=5, metadata_filters=criteria)
    assert [r.chunk.id for r in results] == ["b1"]

    nothing = FilterCriteria().add("tm_number", FilterOperator.EQ, "TM 0-0000")
    assert tester.search("inspection", top_k=5, metadata_filters=nothing) == []


def test_document_type_filter_restricts_results(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense")
    tester.index_documents([_doc(CORPUS)])
    results = tester.search(
        "safety", top_k=5, metadata_filters=FilterCriteria(document_type="regulation")
    )
    assert [r.chunk.id for r in results] == ["c1"]


def test_auto_filter_narrows_to_identifier_matches(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense", auto_filter=True)
    tester.index_documents([_doc(CORPUS)])
    results = tester.search("What does TM 9-2320-272-20 say about brakes?", top_k=5)
    assert {r.chunk.id for r in results} == {"a1", "a2"}


def test_auto_filter_falls_back_when_identifier_unknown(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense", auto_filter=True)
    tester.index_documents([_doc(CORPUS)])
    results = tester.search("What does TM 1-1111-111-11 say about brakes?", top_k=5)
    assert len(results) == 4  # no chunk carries that TM; search the whole corpus


def test_auto_filter_can_be_overridden_per_call(fake_embedder: None) -> None:
    tester = RetrievalTester(search_mode="dense", auto_filter=True)
    tester.index_documents([_doc(CORPUS)])
    results = tester.search(
        "What does TM 9-2320-272-20 say about brakes?", top_k=5, auto_filter=False
    )
    assert len(results) == 4


# ---------------------------------------------------------------------------
# Docling TOC chunk heuristic
# ---------------------------------------------------------------------------

TOC_TEXT = """TABLE OF CONTENTS
1 SCOPE ........................................ 1
1.1 Purpose .................................... 1
2 APPLICABLE DOCUMENTS ......................... 2
3 DEFINITIONS .................................. 3
Appendix A Safety Summary A-1
"""

PROCEDURE_TEXT = """Relieve system pressure and allow the unit to cool.
Remove the old filter element and discard it.
Install the new element with the gasket facing up.
Torque the housing cap to 35 and check for leaks.
"""


def test_toc_chunk_detected_and_dropped() -> None:
    assert DoclingChunker._is_toc_chunk(TOC_TEXT) is True
    chunker = DoclingChunker(consolidate=False)
    assert chunker._to_chunk(SimpleNamespace(text=TOC_TEXT, meta=None)) is None


def test_procedure_chunk_is_kept() -> None:
    assert DoclingChunker._is_toc_chunk(PROCEDURE_TEXT) is False
    chunker = DoclingChunker(consolidate=False)
    chunk = chunker._to_chunk(SimpleNamespace(text=PROCEDURE_TEXT, meta=None))
    assert chunk is not None and "Torque the housing cap" in chunk.content


def test_short_text_never_counts_as_toc() -> None:
    assert DoclingChunker._is_toc_chunk("Scope 1\nPurpose 1") is False


# ---------------------------------------------------------------------------
# Server wiring
# ---------------------------------------------------------------------------

MANUAL_MD = """# TM 9-2320-272-20 Operator Manual

## Table of Contents

Chapter 1 Introduction ........ 1
Chapter 2 Operation ........... 5
Chapter 3 Maintenance ......... 9

## Chapter 3 Maintenance

### WP 0005 00 Brake Adjustment

Adjust the brakes per TM 9-2320-272-20 at the organizational maintenance level.
Replace pad NSN 2530-01-234-5678 when worn below the limit shown in Figure 3.

### WP 0006 00 Generator Service

Inspect the generator per TM 5-6115-465-12 and record the readings in Table 2.
"""


@pytest.fixture
def server_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_embedder: None
) -> TestClient:
    monkeypatch.setattr(srv, "_AUTOSAVE_PATH", tmp_path / "autosave.chonk", raising=False)
    srv._state["project"] = None
    srv._state["tester"] = None
    original = dict(srv._state["settings"])
    client = TestClient(srv.app)
    assert client.post("/api/project/new", json={"name": "P"}).status_code == 200
    try:
        yield client
    finally:
        srv._state["project"] = None
        srv._state["tester"] = None
        srv._state["settings"].clear()
        srv._state["settings"].update(original)


def _upload_markdown(client: TestClient) -> dict:
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("manual.md", MANUAL_MD.encode("utf-8"), "text/markdown")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_upload_runs_qa_cleaning_and_enrichment(server_state: TestClient) -> None:
    body = _upload_markdown(server_state)

    assert body["document_type"] == "unknown"  # non-PDF: no fingerprint to classify
    assert body["enrichment"]["enriched_count"] >= 1
    doc = srv._state["project"].documents[0]
    assert "qa_filter" in doc.metadata.custom and "cleaning" in doc.metadata.custom
    assert all(c.system_metadata.get("document_type") == "unknown" for c in doc.chunks)
    fields = [c.system_metadata.get(ENRICHMENT_FIELDS_KEY, {}) for c in doc.chunks]
    tm_numbers = {f.get("tm_number") for f in fields if f.get("tm_number")}
    assert "TM 9-2320-272-20" in tm_numbers


def test_search_endpoint_applies_explicit_and_inferred_filters(server_state: TestClient) -> None:
    _upload_markdown(server_state)

    explicit = server_state.post(
        "/api/test/search",
        json={
            "query": "generator",
            "top_k": 5,
            "filters": [{"field": "tm_number", "op": "contains", "value": "5-6115"}],
        },
    )
    assert explicit.status_code == 200
    assert explicit.json()["filters_applied"] == 1
    for result in explicit.json()["results"]:
        assert "5-6115" in result["content_preview"] or "Generator" in result["content_preview"]

    inferred = server_state.post(
        "/api/test/search",
        json={"query": "What does TM 5-6115-465-12 require?", "top_k": 5},
    )
    assert inferred.status_code == 200
    previews = [r["content_preview"] for r in inferred.json()["results"]]
    assert previews and all("5-6115" in p for p in previews)


def test_search_endpoint_rejects_unknown_operator(server_state: TestClient) -> None:
    _upload_markdown(server_state)
    resp = server_state.post(
        "/api/test/search",
        json={"query": "x", "filters": [{"field": "tm_number", "op": "fuzzy", "value": "1"}]},
    )
    assert resp.status_code == 400


def test_rechunk_re_enriches(server_state: TestClient) -> None:
    body = _upload_markdown(server_state)
    resp = server_state.post(
        f"/api/documents/{body['document_id']}/rechunk",
        json={"chunker": "fixed", "target_tokens": 60, "max_tokens": 120, "min_tokens": 10},
    )
    assert resp.status_code == 200, resp.text
    doc = srv._state["project"].documents[0]
    assert doc.chunks
    assert all(c.system_metadata.get("document_type") == "unknown" for c in doc.chunks)
    assert any(ENRICHMENT_FIELDS_KEY in c.system_metadata for c in doc.chunks)


def test_pdf_upload_is_classified(
    server_state: TestClient, tiny_classifier, tmp_path: Path
) -> None:
    pdf = tmp_path / "tm.pdf"
    doc = fitz.open()
    for i in range(2):
        page = doc.new_page()
        page.insert_text((72, 72), f"TM 9-2320-272-20 Chapter {i + 1}", fontsize=16)
        page.insert_text((72, 110), "Adjust the brakes per WP 0005 00.", fontsize=10)
    doc.save(str(pdf))
    doc.close()

    resp = server_state.post(
        "/api/documents/upload?extraction_tier=fast",
        files={"file": ("tm.pdf", pdf.read_bytes(), "application/pdf")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["classification"] is not None
    assert body["document_type"] in {t.value for t in DocumentType}
    stored = srv._state["project"].documents[0]
    assert stored.metadata.custom["document_type"] == body["document_type"]

"""Integration tests: Hearth's document browser reads Quarry's live project (T-061).

Before this, ``kiln_server`` constructed an empty ``DocumentBrowser`` so the
Hearth document endpoints always reported nothing regardless of what Quarry had
indexed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from chonk import server as srv
from chonk.core.document import ChonkDocument, ChonkProject, Chunk, DocumentMetadata
from fastapi.testclient import TestClient

from hearth.src.inference import InferenceError
from kiln_retrieval import LiveQuarryDocumentBrowser


def _chunk(cid: str, content: str, section: str, page: int) -> Chunk:
    return Chunk(
        id=cid,
        block_ids=[],
        content=content,
        token_count=4,
        hierarchy_path=section,
        system_metadata={"start_page": page, "end_page": page},
    )


@pytest.fixture
def quarry_project(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ChonkProject:
    monkeypatch.setattr(srv, "_AUTOSAVE_PATH", tmp_path / "autosave.chonk", raising=False)
    project = ChonkProject(id="p1", name="P")
    manual = ChonkDocument(
        id="doc_tm",
        source_path=Path("TM-9-2320.pdf"),
        source_type="pdf",
        blocks=[],
        chunks=[
            _chunk("c1", "Replace the filter every 250 hours.", "3.2 Filter", 12),
            _chunk("c2", "Drain the fluid annually.", "3.3 Fluid", 13),
        ],
        metadata=DocumentMetadata(title="Hydraulic Power Unit Manual", page_count=40),
    )
    notes = ChonkDocument(
        id="doc_notes",
        source_path=Path("field-notes.md"),
        source_type="md",
        blocks=[],
        chunks=[_chunk("c3", "Observed leak at fitting.", "", 1)],
    )
    project.documents.extend([manual, notes])
    srv._state["project"] = project
    srv._state["tester"] = None
    try:
        yield project
    finally:
        srv._state["project"] = None
        srv._state["tester"] = None


def test_list_documents_reflects_quarry_project(quarry_project: ChonkProject) -> None:
    docs = LiveQuarryDocumentBrowser().list_documents()

    by_id = {d.document_id: d for d in docs}
    assert set(by_id) == {"doc_tm", "doc_notes"}
    assert by_id["doc_tm"].title == "Hydraulic Power Unit Manual"
    assert by_id["doc_tm"].chunk_count == 2
    assert by_id["doc_tm"].page_count == 40
    # Falls back to the filename when the loader found no title.
    assert by_id["doc_notes"].title == "field-notes.md"
    assert by_id["doc_notes"].page_count is None


def test_get_document_exposes_chunks_with_section_and_page(quarry_project: ChonkProject) -> None:
    detail = LiveQuarryDocumentBrowser().get_document("doc_tm")

    assert detail.document_type == "pdf"
    assert [c["chunk_id"] for c in detail.chunks] == ["c1", "c2"]
    assert detail.chunks[0]["section"] == "3.2 Filter"
    assert detail.chunks[0]["page"] == 12
    assert detail.chunks[0]["text"].startswith("Replace the filter")
    assert detail.metadata["chunk_count"] == 2


def test_get_unknown_document_raises(quarry_project: ChonkProject) -> None:
    with pytest.raises(InferenceError):
        LiveQuarryDocumentBrowser().get_document("nope")


def test_search_documents_matches_title_case_insensitively(quarry_project: ChonkProject) -> None:
    browser = LiveQuarryDocumentBrowser()
    assert [d.document_id for d in browser.search_documents("hydraulic")] == ["doc_tm"]
    assert [d.document_id for d in browser.search_documents("NOTES")] == ["doc_notes"]
    assert browser.search_documents("zzz") == []


def test_browser_is_empty_without_a_project(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(srv, "_AUTOSAVE_PATH", tmp_path / "none.chonk", raising=False)
    srv._state["project"] = None
    try:
        assert LiveQuarryDocumentBrowser().list_documents() == []
        assert LiveQuarryDocumentBrowser().search_documents("x") == []
    finally:
        srv._state["project"] = None


def test_hearth_documents_endpoint_serves_quarry_documents(quarry_project: ChonkProject) -> None:
    from kiln_server import app

    client = TestClient(app)
    listing = client.get("/api/hearth/documents")
    assert listing.status_code == 200
    ids = {d["document_id"] for d in listing.json()["documents"]}
    assert ids == {"doc_tm", "doc_notes"}

    detail = client.get("/api/hearth/documents/doc_tm")
    assert detail.status_code == 200
    assert detail.json()["title"] == "Hydraulic Power Unit Manual"
    assert len(detail.json()["chunks"]) == 2


def test_default_pipeline_reports_mock_model_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KILN_INFERENCE_BACKEND", raising=False)
    from kiln_server import _create_default_rag_pipeline

    pipeline = _create_default_rag_pipeline()
    assert pipeline._model_name == "mock"

"""Tests for the page-anchored retrieval metrics and the MIL-STD golden set (T-063)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chonk.core.document import ChonkDocument, Chunk
from chonk.testing import searcher as searcher_mod
from chonk.testing.metrics import (
    GoldenQuery,
    GoldenSet,
    RetrievalReport,
    evaluate_retrieval,
    format_comparison,
    is_hit,
    result_pages,
)
from chonk.testing.searcher import RetrievalTester

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = REPO_ROOT / "quarry" / "eval" / "milstd_golden.json"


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


def _chunk(cid: str, content: str, start: int, end: int | None = None) -> Chunk:
    return Chunk(
        id=cid,
        block_ids=[],
        content=content,
        token_count=4,
        system_metadata={"start_page": start, "end_page": end if end is not None else start},
    )


# ---------------------------------------------------------------------------
# Hits and pages
# ---------------------------------------------------------------------------


def test_result_pages_expands_page_range() -> None:
    assert result_pages(_chunk("c", "x", 12, 14)) == {12, 13, 14}
    assert result_pages(_chunk("c", "x", 7)) == {7}


def test_result_pages_empty_without_provenance() -> None:
    bare = Chunk(id="c", block_ids=[], content="x", token_count=1)
    assert result_pages(bare) == set()


def test_is_hit_respects_tolerance() -> None:
    assert is_hit({10}, [10]) is True
    assert is_hit({11}, [10]) is False
    assert is_hit({11}, [10], tolerance=1) is True
    assert is_hit(set(), [10], tolerance=5) is False


# ---------------------------------------------------------------------------
# Golden set loading
# ---------------------------------------------------------------------------


def test_golden_set_loads_and_validates(tmp_path: Path) -> None:
    path = tmp_path / "g.json"
    path.write_text(
        json.dumps(
            {
                "document": "d.pdf",
                "page_tolerance": 1,
                "queries": [
                    {"id": "a", "question": "Q?", "expected_pages": [3], "section": "1.1"},
                ],
            }
        ),
        encoding="utf-8",
    )
    golden = GoldenSet.load(path)
    assert golden.document == "d.pdf"
    assert golden.page_tolerance == 1
    assert golden.queries[0] == GoldenQuery(
        id="a", question="Q?", expected_pages=[3], section="1.1"
    )


@pytest.mark.parametrize(
    "queries",
    [
        [
            {"id": "a", "question": "Q?", "expected_pages": [1]},
            {"id": "a", "question": "R?", "expected_pages": [2]},
        ],
        [{"id": "b", "question": "", "expected_pages": [1]}],
        [{"id": "c", "question": "Q?", "expected_pages": []}],
        [{"id": "d", "question": "Q?", "expected_pages": [0]}],
    ],
)
def test_golden_set_rejects_invalid_entries(tmp_path: Path, queries: list[dict]) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"document": "d.pdf", "queries": queries}), encoding="utf-8")
    with pytest.raises(ValueError):
        GoldenSet.load(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_evaluate_retrieval_scores_hits_and_misses(fake_embedder: None) -> None:
    chunks = [
        _chunk("c1", "filter interval is 250 hours", 12),
        _chunk("c2", "relief valve set to 2500 psi", 30),
        _chunk("c3", "parking the vehicle safely", 44),
    ]
    doc = ChonkDocument(
        id="d", source_path=Path("m.pdf"), source_type="pdf", blocks=[], chunks=chunks
    )
    tester = RetrievalTester(search_mode="dense")
    tester.index_documents([doc])
    golden = GoldenSet(
        document="m.pdf",
        queries=[
            # Identical text -> cosine 1.0 -> rank 1 with the hash embedder.
            GoldenQuery(id="q1", question="filter interval is 250 hours", expected_pages=[12]),
            GoldenQuery(id="q2", question="relief valve set to 2500 psi", expected_pages=[30]),
            # No chunk lives on page 999 -> guaranteed miss.
            GoldenQuery(id="q3", question="anything at all", expected_pages=[999]),
        ],
    )

    report = evaluate_retrieval(tester, golden, top_k=2, label="dense")

    assert report.n == 3
    assert report.hit_at_1 == pytest.approx(2 / 3)
    assert report.hit_at_k == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(2 / 3)
    assert [o.query_id for o in report.misses()] == ["q3"]
    first = report.outcomes[0]
    assert first.first_hit_rank == 1
    assert first.retrieved[0]["hit"] is True and first.retrieved[0]["pages"] == [12]


def test_report_serializes_and_formats() -> None:
    report = RetrievalReport(label="hybrid", top_k=5, outcomes=[], elapsed_ms=0.0)
    assert report.summary()["hit_at_k"] == 0.0
    table = format_comparison([report])
    assert "hybrid" in table and "hit@1" in table
    assert report.to_dict()["outcomes"] == []


# ---------------------------------------------------------------------------
# The shipped MIL-STD golden set
# ---------------------------------------------------------------------------


def test_milstd_golden_set_is_well_formed() -> None:
    golden = GoldenSet.load(GOLDEN_PATH)
    assert golden.document == "MIL-STD-40051-2D Change 1.pdf"
    assert len(golden.queries) >= 100
    ids = [q.id for q in golden.queries]
    assert len(ids) == len(set(ids))
    for q in golden.queries:
        assert q.question.endswith("?"), q.id
        assert all(1 <= p <= 555 for p in q.expected_pages), q.id
        assert q.answer_hint, q.id


def test_eval_script_helpers() -> None:
    from scripts.eval_retrieval import cache_paths, parse_mode

    assert parse_mode("dense") == ("dense", False)
    assert parse_mode("hybrid+rerank") == ("hybrid", True)
    with pytest.raises(ValueError):
        parse_mode("telepathic")
    chunks, vectors = cache_paths(Path("My Doc.pdf"), Path("/c"), "enhanced", "org/model")
    assert chunks.name == "My_Doc.enhanced.chunks.json"
    assert vectors.name == "My_Doc.enhanced.org_model.index.npz"

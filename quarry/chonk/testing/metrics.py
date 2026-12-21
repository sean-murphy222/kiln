"""Retrieval-quality metrics against a page-anchored golden question set.

Chunk IDs change every time a document is re-chunked, so a durable golden set
anchors each question to the physical page(s) where its answer lives. A
retrieved chunk is a hit when its page range overlaps the expected pages
(within an optional tolerance). From that we report:

- hit@1: fraction of questions whose top result is a hit
- hit@k: fraction with at least one hit in the top k (recall@k for a
  single relevant passage)
- MRR: mean reciprocal rank of the first hit (0 when none)

These are retrieval metrics only; answer quality is Foundry's job.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class GoldenQuery:
    """One question with the page(s) that contain its answer."""

    id: str
    question: str
    expected_pages: list[int]
    section: str = ""
    answer_hint: str = ""


@dataclass
class GoldenSet:
    """A page-anchored question set for one document."""

    document: str
    queries: list[GoldenQuery]
    page_tolerance: int = 0
    notes: str = ""

    @classmethod
    def load(cls, path: Path | str) -> GoldenSet:
        """Load and validate a golden set from JSON.

        Args:
            path: JSON file with ``document``, ``queries`` and optional
                ``page_tolerance`` / ``notes``.

        Returns:
            The parsed set.

        Raises:
            ValueError: On duplicate ids, empty questions, or invalid pages.
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        queries: list[GoldenQuery] = []
        seen: set[str] = set()
        for raw in data.get("queries", []):
            qid = str(raw.get("id", "")).strip()
            question = str(raw.get("question", "")).strip()
            pages = raw.get("expected_pages", [])
            if not qid or qid in seen:
                raise ValueError(f"golden query id missing or duplicated: {qid!r}")
            if not question:
                raise ValueError(f"golden query {qid} has an empty question")
            if not pages or not all(isinstance(p, int) and p >= 1 for p in pages):
                raise ValueError(f"golden query {qid} needs expected_pages of ints >= 1")
            seen.add(qid)
            queries.append(
                GoldenQuery(
                    id=qid,
                    question=question,
                    expected_pages=list(pages),
                    section=str(raw.get("section", "")),
                    answer_hint=str(raw.get("answer_hint", "")),
                )
            )
        return cls(
            document=str(data.get("document", "")),
            queries=queries,
            page_tolerance=int(data.get("page_tolerance", 0)),
            notes=str(data.get("notes", "")),
        )


def result_pages(result: Any) -> set[int]:
    """Physical pages covered by a search result (or chunk).

    Args:
        result: A ``SearchResult`` or a ``Chunk``.

    Returns:
        Set of 1-based page numbers; empty when the chunk has no provenance.
    """
    chunk = getattr(result, "chunk", result)
    page_range = getattr(chunk, "page_range", None)
    if isinstance(page_range, (tuple, list)) and len(page_range) == 2:
        start, end = int(page_range[0]), int(page_range[1])
        return set(range(min(start, end), max(start, end) + 1))
    meta = getattr(chunk, "system_metadata", None) or {}
    start = meta.get("start_page")
    end = meta.get("end_page", start)
    if isinstance(start, int):
        end = end if isinstance(end, int) else start
        return set(range(min(start, end), max(start, end) + 1))
    return set()


def is_hit(pages: set[int], expected_pages: list[int], tolerance: int = 0) -> bool:
    """Whether any retrieved page falls within ``tolerance`` of an expected page."""
    if not pages:
        return False
    for expected in expected_pages:
        for page in pages:
            if abs(page - expected) <= tolerance:
                return True
    return False


@dataclass
class QueryOutcome:
    """Per-question result of an evaluation run."""

    query_id: str
    question: str
    expected_pages: list[int]
    first_hit_rank: int | None
    retrieved: list[dict[str, Any]] = field(default_factory=list)

    @property
    def hit(self) -> bool:
        """True when any top-k result was a hit."""
        return self.first_hit_rank is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for reports."""
        return {
            "query_id": self.query_id,
            "question": self.question,
            "expected_pages": self.expected_pages,
            "first_hit_rank": self.first_hit_rank,
            "retrieved": self.retrieved,
        }


@dataclass
class RetrievalReport:
    """Aggregate metrics for one configuration."""

    label: str
    top_k: int
    outcomes: list[QueryOutcome]
    elapsed_ms: float = 0.0

    @property
    def n(self) -> int:
        """Number of questions evaluated."""
        return len(self.outcomes)

    @property
    def hit_at_1(self) -> float:
        """Fraction whose first result is a hit."""
        if not self.outcomes:
            return 0.0
        return sum(1 for o in self.outcomes if o.first_hit_rank == 1) / self.n

    @property
    def hit_at_k(self) -> float:
        """Fraction with a hit anywhere in the top k."""
        if not self.outcomes:
            return 0.0
        return sum(1 for o in self.outcomes if o.hit) / self.n

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank of the first hit (0 for misses)."""
        if not self.outcomes:
            return 0.0
        return sum(1.0 / o.first_hit_rank for o in self.outcomes if o.first_hit_rank) / self.n

    @property
    def ms_per_query(self) -> float:
        """Average wall-clock milliseconds per query."""
        return self.elapsed_ms / self.n if self.n else 0.0

    def misses(self) -> list[QueryOutcome]:
        """Questions with no hit in the top k."""
        return [o for o in self.outcomes if not o.hit]

    def summary(self) -> dict[str, Any]:
        """Headline numbers."""
        return {
            "label": self.label,
            "top_k": self.top_k,
            "n": self.n,
            "hit_at_1": round(self.hit_at_1, 4),
            "hit_at_k": round(self.hit_at_k, 4),
            "mrr": round(self.mrr, 4),
            "ms_per_query": round(self.ms_per_query, 1),
        }

    def to_dict(self) -> dict[str, Any]:
        """Full serialization including per-question outcomes."""
        return {**self.summary(), "outcomes": [o.to_dict() for o in self.outcomes]}


def evaluate_retrieval(
    tester: Any,
    golden: GoldenSet,
    top_k: int = 5,
    label: str = "",
    page_tolerance: int | None = None,
) -> RetrievalReport:
    """Run every golden question through ``tester.search`` and score the hits.

    Args:
        tester: An indexed ``RetrievalTester`` (or anything with ``search``).
        golden: The question set.
        top_k: Results to request per question.
        label: Name for this configuration in reports.
        page_tolerance: Override the set's page tolerance.

    Returns:
        A ``RetrievalReport`` with aggregate metrics and per-question detail.
    """
    tolerance = golden.page_tolerance if page_tolerance is None else page_tolerance
    outcomes: list[QueryOutcome] = []
    start = time.perf_counter()
    for query in golden.queries:
        results = tester.search(query.question, top_k=top_k)
        first_hit: int | None = None
        retrieved: list[dict[str, Any]] = []
        for rank, result in enumerate(results, start=1):
            pages = result_pages(result)
            hit = is_hit(pages, query.expected_pages, tolerance)
            if hit and first_hit is None:
                first_hit = rank
            retrieved.append(
                {
                    "rank": rank,
                    "chunk_id": getattr(getattr(result, "chunk", None), "id", None),
                    "pages": sorted(pages),
                    "score": round(float(getattr(result, "score", 0.0)), 4),
                    "hit": hit,
                }
            )
        outcomes.append(
            QueryOutcome(
                query_id=query.id,
                question=query.question,
                expected_pages=list(query.expected_pages),
                first_hit_rank=first_hit,
                retrieved=retrieved,
            )
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    return RetrievalReport(label=label, top_k=top_k, outcomes=outcomes, elapsed_ms=elapsed_ms)


def format_comparison(reports: list[RetrievalReport]) -> str:
    """Render reports as a fixed-width comparison table."""
    header = f"{'mode':<16}{'n':>5}{'hit@1':>9}{'hit@k':>9}{'MRR':>8}{'ms/q':>9}"
    lines = [header, "-" * len(header)]
    for report in reports:
        s = report.summary()
        lines.append(
            f"{s['label']:<16}{s['n']:>5}{s['hit_at_1']:>9.3f}{s['hit_at_k']:>9.3f}"
            f"{s['mrr']:>8.3f}{s['ms_per_query']:>9.1f}"
        )
    return "\n".join(lines)

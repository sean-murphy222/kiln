"""Bridge Quarry's live retrieval index into the Foundry/Hearth RAG layer.

``RealQuarryRetrievalAdapter`` implements Foundry's ``RetrievalAdapter`` Protocol
(``retrieve(query, filters) -> list[dict]``) by wrapping Quarry's in-memory
``RetrievalTester`` — the same index the Quarry server populates on document
upload. In the unified ``kiln_server`` both Quarry and Hearth run in one process,
so the adapter reads the live index directly.

The tester is looked up **lazily at retrieve() time** (via
``chonk.server.get_active_tester``), so the adapter always sees the current corpus
and degrades gracefully (returns no chunks) when nothing has been indexed yet
rather than raising. ``chonk`` is imported lazily inside ``retrieve`` to keep this
module import-light and avoid import-order coupling.
"""

from __future__ import annotations

from typing import Any

from hearth.src.inference import (
    DocumentBrowser,
    DocumentDetail,
    DocumentSummary,
    InferenceError,
)

DEFAULT_TOP_K = 5


class RealQuarryRetrievalAdapter:
    """Retrieval adapter backed by Quarry's live ``RetrievalTester``.

    Implements the Foundry ``RetrievalAdapter`` Protocol consumed by
    ``RAGPipeline``.

    Args:
        top_k: Maximum number of chunks to return per query.
    """

    def __init__(self, top_k: int = DEFAULT_TOP_K) -> None:
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant chunks from the live Quarry index.

        Args:
            query: The search query text.
            filters: Optional filters; an optional ``document_ids`` list restricts
                the search to specific documents.
            top_k: Per-request result limit; ``None`` uses the adapter default.

        Returns:
            A list of chunk dicts (``text``/``score``/``metadata``), or an empty
            list when no corpus has been indexed yet.
        """
        from chonk.server import get_active_tester

        tester = get_active_tester()
        if tester is None or not getattr(tester, "is_indexed", False):
            return []

        document_ids = filters.get("document_ids") if filters else None
        limit = top_k if top_k and top_k > 0 else self.top_k
        kwargs: dict[str, Any] = {"top_k": limit, "document_ids": document_ids}
        metadata = _metadata_criteria(filters)
        if metadata is not None:
            kwargs["metadata_filters"] = metadata
        results = tester.search(query, **kwargs)
        return [self._to_chunk_dict(result) for result in results]

    @staticmethod
    def _to_chunk_dict(result: Any) -> dict[str, Any]:
        """Map a Quarry ``SearchResult`` to a Foundry RAG chunk dict.

        Args:
            result: A ``SearchResult`` from ``RetrievalTester.search``.

        Returns:
            Dict with ``text``, ``score``, and ``metadata`` (``chunk_id``,
            ``document_title``, ``section``, ``page``) — the keys
            ``ContextBuilder`` uses to build context and citations.
        """
        chunk = result.chunk
        return {
            "text": chunk.content,
            "score": float(result.score),
            "metadata": {
                "chunk_id": chunk.id,
                "document_title": getattr(result, "document_name", None) or "Unknown Document",
                "section": _section_of(chunk),
                "page": _first_page(chunk),
            },
        }


class LiveQuarryDocumentBrowser(DocumentBrowser):
    """Hearth document browser backed by Quarry's live project.

    Reads the project on every call (restoring the autosave after a restart),
    so Hearth's document endpoints always reflect what Quarry has ingested
    instead of the empty list the MVP shipped with.
    """

    def __init__(self) -> None:
        super().__init__(documents=None)

    @staticmethod
    def _quarry_documents() -> list[Any]:
        """Return Quarry's current documents (empty when no project is loaded)."""
        from chonk.server import get_active_project

        project = get_active_project()
        return list(project.documents) if project is not None else []

    def list_documents(self) -> list[DocumentSummary]:
        """Return a summary for every document in the live Quarry project."""
        return [_summary_of(doc) for doc in self._quarry_documents()]

    def get_document(self, document_id: str) -> DocumentDetail:
        """Return a document with its chunks, sections, and pages.

        Raises:
            InferenceError: If no such document exists in the live project.
        """
        doc = next((d for d in self._quarry_documents() if d.id == document_id), None)
        if doc is None:
            raise InferenceError(f"Document '{document_id}' not found")
        chunks = [
            {
                "chunk_id": chunk.id,
                "text": chunk.content,
                "section": _section_of(chunk),
                "page": _first_page(chunk),
                "token_count": getattr(chunk, "token_count", None),
            }
            for chunk in doc.chunks
        ]
        return DocumentDetail(
            document_id=doc.id,
            title=_title_of(doc),
            document_type=doc.source_type,
            chunks=chunks,
            metadata={
                "chunk_count": len(doc.chunks),
                "page_count": _page_count_of(doc),
                "source_path": str(doc.source_path),
            },
        )

    def search_documents(self, query: str, limit: int = 10) -> list[DocumentSummary]:
        """Case-insensitive title substring search over the live project."""
        needle = query.lower()
        matches = [s for s in self.list_documents() if needle in s.title.lower()]
        return matches[:limit]


def _metadata_criteria(filters: dict[str, Any] | None) -> Any:
    """Translate a ``filters["metadata"]`` list into Quarry ``FilterCriteria``.

    Each entry is ``{"field": name, "op": "contains"|"eq"|..., "value": v}``.
    Returns ``None`` when no metadata filters were supplied.
    """
    specs = (filters or {}).get("metadata")
    if not specs:
        return None
    from chonk.retrieval.filters import FilterCriteria, FilterOperator

    criteria = FilterCriteria()
    for spec in specs:
        field_name = str(spec.get("field", "")).strip()
        if not field_name:
            continue
        operator = FilterOperator(str(spec.get("op", "contains")).lower())
        criteria.add(field_name, operator, spec.get("value"))
    return criteria if criteria.conditions else None


def _title_of(doc: Any) -> str:
    """Document title from metadata, else the source filename."""
    meta = getattr(doc, "metadata", None)
    title = getattr(meta, "title", None)
    if isinstance(title, str) and title.strip():
        return title.strip()
    source = getattr(doc, "source_path", None)
    name = getattr(source, "name", None)
    return name or str(source or doc.id)


def _page_count_of(doc: Any) -> int | None:
    """Page count from metadata, or None when unknown/zero."""
    meta = getattr(doc, "metadata", None)
    count = getattr(meta, "page_count", 0) or 0
    return int(count) if count > 0 else None


def _summary_of(doc: Any) -> DocumentSummary:
    """Build a Hearth ``DocumentSummary`` from a Quarry document."""
    return DocumentSummary(
        document_id=doc.id,
        title=_title_of(doc),
        document_type=doc.source_type,
        chunk_count=len(doc.chunks),
        page_count=_page_count_of(doc),
    )


def _section_of(chunk: Any) -> str:
    """Return a human-readable section string from a chunk's hierarchy path."""
    path = getattr(chunk, "hierarchy_path", None)
    if isinstance(path, (list, tuple)):
        return " > ".join(str(part) for part in path)
    if isinstance(path, str):
        return path
    return ""


def _first_page(chunk: Any) -> int | None:
    """Return the chunk's starting page number, or None if unknown."""
    page_range = getattr(chunk, "page_range", None)
    if isinstance(page_range, (list, tuple)) and page_range:
        try:
            return int(page_range[0])
        except (TypeError, ValueError):
            return None
    if isinstance(page_range, int):
        return page_range
    return None

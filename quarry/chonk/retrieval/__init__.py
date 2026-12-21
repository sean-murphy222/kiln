"""Metadata-filtered retrieval (Stage 1 of Quarry search).

Stage 1 — deterministic pre-filter on enrichment metadata, either explicit
(``FilterCriteria``) or inferred from identifiers in the query
(``infer_filters``). Stage 2 (BM25 + dense fusion) and Stage 3 (cross-encoder
rerank) live in ``chonk.testing.searcher``; this package feeds them.

The earlier standalone ``RetrievalPipeline``/``KeywordSearch``/
``ResultValidator`` were never wired into the server and were superseded by
the hybrid searcher (BM25 replaces the TF-IDF provider, the reranker replaces
pattern validation). They were retired in T-066.
"""

from chonk.retrieval.filters import (
    FilterCondition,
    FilterCriteria,
    FilterOperator,
    FilterResult,
    MetadataFilter,
)
from chonk.retrieval.query_filters import IDENTIFIER_FIELDS, identifier_rules, infer_filters

__all__ = [
    "IDENTIFIER_FIELDS",
    "FilterCondition",
    "FilterCriteria",
    "FilterOperator",
    "FilterResult",
    "MetadataFilter",
    "identifier_rules",
    "infer_filters",
]

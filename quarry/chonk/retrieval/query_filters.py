"""Infer deterministic metadata pre-filters from identifiers in a query.

When a question names a specific identifier (a TM number, an NSN, a work
package, a regulation), the chunks that carry that identifier in their
enrichment metadata are the only sensible candidates. Restricting search to
them before semantic scoring is Quarry's Stage 1 pre-filter; this module
derives the criteria from the query itself using the same regexes the
enrichment profiles use to stamp chunks, so query and index agree by
construction.

The caller applies the result *softly*: if no indexed chunk matches an
inferred filter (identifier typo, document not enriched) search falls back to
the full corpus instead of returning nothing.
"""

from __future__ import annotations

from chonk.enrichment.profiles import MetadataProfileRegistry
from chonk.enrichment.rules import ExtractionRule
from chonk.retrieval.filters import FilterCriteria, FilterOperator
from chonk.tier1.taxonomy import DocumentType

# Fields whose values are specific enough that a mention in the query is a
# strong constraint. Generic fields (maintenance_level, equipment_system) are
# deliberately excluded: "what is field maintenance" should not filter.
IDENTIFIER_FIELDS: tuple[str, ...] = (
    "tm_number",
    "nsn",
    "work_package",
    "lin",
    "smr_code",
    "regulation_number",
    "figure_ref",
    "table_ref",
)

# Numeric reference fields match exactly; a "Figure 1" query must not pass
# every chunk whose figure number merely contains a 1.
_EXACT_FIELDS: frozenset[str] = frozenset({"figure_ref", "table_ref"})

_rules_cache: dict[str, ExtractionRule] | None = None


def identifier_rules(registry: MetadataProfileRegistry | None = None) -> dict[str, ExtractionRule]:
    """Collect one extraction rule per identifier field across all profiles.

    Args:
        registry: Profile registry; defaults to the built-in one.

    Returns:
        Mapping of field name to the rule that extracts it.
    """
    global _rules_cache
    if registry is None and _rules_cache is not None:
        return _rules_cache
    reg = registry or MetadataProfileRegistry()
    rules: dict[str, ExtractionRule] = {}
    for doc_type in DocumentType:
        for rule in reg.get(doc_type).rules:
            if rule.field_name in IDENTIFIER_FIELDS and rule.field_name not in rules:
                rules[rule.field_name] = rule
    if registry is None:
        _rules_cache = rules
    return rules


def infer_filters(query: str, registry: MetadataProfileRegistry | None = None) -> FilterCriteria:
    """Build pre-filter criteria from identifiers found in ``query``.

    Args:
        query: The user's question.
        registry: Optional profile registry override.

    Returns:
        ``FilterCriteria`` with one condition per identifier found (possibly
        empty).
    """
    criteria = FilterCriteria()
    if not query or not query.strip():
        return criteria
    for field_name, rule in identifier_rules(registry).items():
        match = rule.pattern.search(query)
        if not match:
            continue
        value = (match.group(1) if match.groups() else match.group(0)).strip()
        if not value:
            continue
        operator = FilterOperator.EQ if field_name in _EXACT_FIELDS else FilterOperator.CONTAINS
        criteria.add(field_name, operator, value)
    return criteria

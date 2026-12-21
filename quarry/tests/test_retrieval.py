"""Tests for the Stage 1 metadata pre-filter.

The standalone KeywordSearch / ResultValidator / RetrievalPipeline this file
also covered were retired in T-066 (superseded by the hybrid searcher); their
tests went with them.
"""

from __future__ import annotations

from chonk.core.document import Chunk
from chonk.enrichment.extractor import ENRICHMENT_FIELDS_KEY
from chonk.retrieval.filters import (
    FilterCriteria,
    FilterOperator,
    MetadataFilter,
)

# --- Helpers ---


def _chunk(
    content: str,
    chunk_id: str | None = None,
    hierarchy_path: str = "",
    enrichment_fields: dict | None = None,
    document_type: str | None = None,
) -> Chunk:
    """Create a test chunk with optional enrichment metadata."""
    c = Chunk(
        id=chunk_id or Chunk.generate_id(),
        block_ids=["block_1"],
        content=content,
        token_count=len(content.split()),
        hierarchy_path=hierarchy_path,
    )
    if enrichment_fields:
        c.system_metadata[ENRICHMENT_FIELDS_KEY] = enrichment_fields
    if document_type:
        c.system_metadata["document_type"] = document_type
    return c


def _make_corpus() -> list[Chunk]:
    """Create a realistic test corpus of enriched chunks."""
    return [
        _chunk(
            "Remove air filter element per TM 9-2320-272-20. "
            "Inspect for damage and replace as needed.",
            chunk_id="c1",
            hierarchy_path="TM 9-2320-272-20 > Chapter 3 > Air Filter",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "maintenance_level": "organizational",
                "section_number": "3.2",
                "figure_ref": "3-12",
            },
            document_type="technical_manual",
        ),
        _chunk(
            "Torque the bolts to 45 ft-lbs. Verify alignment "
            "with the engine block mounting surface.",
            chunk_id="c2",
            hierarchy_path="TM 9-2320-272-20 > Chapter 4 > Engine Mount",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "maintenance_level": "direct support",
                "section_number": "4.1",
            },
            document_type="technical_manual",
        ),
        _chunk(
            "NSN 2940-01-234-5678 Air Filter Assembly. " "Qty per vehicle: 1. Unit price: $23.50.",
            chunk_id="c3",
            hierarchy_path="Parts List > Section III > Filters",
            enrichment_fields={
                "nsn": "2940-01-234-5678",
                "part_number": "AF-12345",
                "tm_number": "TM 9-2320-272-24P",
            },
            document_type="parts_catalog",
        ),
        _chunk(
            "Safety requirements for all maintenance operations. " "PPE must be worn at all times.",
            chunk_id="c4",
            hierarchy_path="TM 9-2320-272-20 > Chapter 1 > Safety",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "section_number": "1.1",
            },
            document_type="technical_manual",
        ),
        _chunk(
            "AR 750-1 requires all units to maintain readiness " "levels above 90 percent.",
            chunk_id="c5",
            hierarchy_path="AR 750-1 > Chapter 3",
            enrichment_fields={
                "regulation_number": "AR 750-1",
            },
            document_type="regulation",
        ),
        _chunk(
            "Transmission fluid level check procedure. "
            "Remove dipstick and verify level is within range.",
            chunk_id="c6",
            hierarchy_path="TM 9-2320-272-20 > Chapter 5 > Transmission",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "maintenance_level": "organizational",
                "section_number": "5.3",
            },
            document_type="technical_manual",
        ),
        _chunk(
            "Distribution statement A: Approved for public release.",
            chunk_id="c7",
            document_type="technical_manual",
        ),
        _chunk(
            "Table of Contents",
            chunk_id="c8",
            document_type="technical_manual",
        ),
        _chunk(
            "Replace the air filter element. Ensure new filter "
            "is seated properly in the housing.",
            chunk_id="c9",
            hierarchy_path="Maintenance Procedure > Step 3",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "maintenance_level": "organizational",
                "work_package": "WP 0023 00",
            },
            document_type="maintenance_procedure",
        ),
        _chunk(
            "Engine oil specifications require MIL-PRF-2104 "
            "compliant lubricant for all operating conditions.",
            chunk_id="c10",
            hierarchy_path="TM 9-2320-272-20 > Chapter 6 > Lubrication",
            enrichment_fields={
                "tm_number": "TM 9-2320-272-20",
                "maintenance_level": "organizational",
                "section_number": "6.1",
            },
            document_type="technical_manual",
        ),
    ]


# --- FilterOperator Tests ---


class TestFilterOperator:
    """Tests for FilterOperator enum."""

    def test_all_operators(self) -> None:
        """Test all operators exist."""
        assert FilterOperator.EQ.value == "eq"
        assert FilterOperator.CONTAINS.value == "contains"
        assert FilterOperator.REGEX.value == "regex"
        assert FilterOperator.EXISTS.value == "exists"
        assert FilterOperator.NOT_EXISTS.value == "not_exists"
        assert FilterOperator.GT.value == "gt"
        assert FilterOperator.LT.value == "lt"


# --- FilterCriteria Tests ---


class TestFilterCriteria:
    """Tests for FilterCriteria."""

    def test_empty_criteria(self) -> None:
        """Test empty criteria has no conditions."""
        criteria = FilterCriteria()
        assert criteria.conditions == []
        assert criteria.document_type is None

    def test_add_chaining(self) -> None:
        """Test add returns self for chaining."""
        criteria = FilterCriteria()
        result = criteria.add("tm_number", FilterOperator.EQ, "TM 1-1")
        assert result is criteria
        assert len(criteria.conditions) == 1

    def test_multiple_conditions(self) -> None:
        """Test adding multiple conditions."""
        criteria = FilterCriteria()
        criteria.add("tm_number", FilterOperator.CONTAINS, "9-2320")
        criteria.add("maintenance_level", FilterOperator.EQ, "organizational")
        assert len(criteria.conditions) == 2


# --- MetadataFilter Stage 1 Tests ---


class TestMetadataFilter:
    """Tests for Stage 1 metadata pre-filter."""

    def test_no_criteria_passes_all(self) -> None:
        """Test empty criteria passes all chunks."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        result = mf.filter(chunks, FilterCriteria())
        assert len(result.passed) == len(chunks)
        assert result.reduction_ratio == 0.0

    def test_eq_filter(self) -> None:
        """Test exact match filter."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria()
        criteria.add("maintenance_level", FilterOperator.EQ, "organizational")
        result = mf.filter(chunks, criteria)
        for c in result.passed:
            fields = c.system_metadata.get(ENRICHMENT_FIELDS_KEY, {})
            assert fields.get("maintenance_level", "").lower() == "organizational"

    def test_contains_filter(self) -> None:
        """Test substring match filter."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria()
        criteria.add("tm_number", FilterOperator.CONTAINS, "9-2320")
        result = mf.filter(chunks, criteria)
        assert len(result.passed) > 0
        for c in result.passed:
            fields = c.system_metadata.get(ENRICHMENT_FIELDS_KEY, {})
            assert "9-2320" in fields.get("tm_number", "")

    def test_exists_filter(self) -> None:
        """Test field existence filter."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria()
        criteria.add("nsn", FilterOperator.EXISTS)
        result = mf.filter(chunks, criteria)
        assert len(result.passed) == 1
        assert result.passed[0].id == "c3"

    def test_not_exists_filter(self) -> None:
        """Test field non-existence filter."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria()
        criteria.add("nsn", FilterOperator.NOT_EXISTS)
        result = mf.filter(chunks, criteria)
        assert len(result.passed) == len(chunks) - 1

    def test_regex_filter(self) -> None:
        """Test regex pattern filter."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria()
        criteria.add("section_number", FilterOperator.REGEX, r"^\d+\.\d+$")
        result = mf.filter(chunks, criteria)
        assert len(result.passed) > 0

    def test_document_type_filter(self) -> None:
        """Test document type filtering."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria(document_type="technical_manual")
        result = mf.filter(chunks, criteria)
        for c in result.passed:
            assert c.system_metadata.get("document_type") == "technical_manual"

    def test_combined_filters(self) -> None:
        """Test multiple conditions with AND logic."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria(document_type="technical_manual")
        criteria.add("maintenance_level", FilterOperator.EQ, "organizational")
        criteria.add("tm_number", FilterOperator.CONTAINS, "9-2320-272-20")
        result = mf.filter(chunks, criteria)
        # Should match c1, c6, c10
        assert len(result.passed) == 3

    def test_reduction_ratio(self) -> None:
        """Test reduction ratio calculation."""
        mf = MetadataFilter()
        chunks = _make_corpus()
        criteria = FilterCriteria(document_type="regulation")
        result = mf.filter(chunks, criteria)
        assert result.total_input == 10
        assert result.reduction_ratio > 0.5

    def test_empty_chunks(self) -> None:
        """Test filtering empty chunk list."""
        mf = MetadataFilter()
        criteria = FilterCriteria()
        criteria.add("tm_number", FilterOperator.EXISTS)
        result = mf.filter([], criteria)
        assert result.passed == []
        assert result.total_input == 0

    def test_case_insensitive_eq(self) -> None:
        """Test EQ filter is case insensitive."""
        mf = MetadataFilter()
        chunk = _chunk(
            "test",
            enrichment_fields={"maintenance_level": "Organizational"},
        )
        criteria = FilterCriteria()
        criteria.add("maintenance_level", FilterOperator.EQ, "organizational")
        result = mf.filter([chunk], criteria)
        assert len(result.passed) == 1


# --- KeywordSearch Stage 2 Tests ---

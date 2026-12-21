"""Hearth's retrieval adapter forwards metadata pre-filters to Quarry (T-066)."""

from __future__ import annotations

from typing import Any

import pytest
from chonk import server as srv
from chonk.retrieval.filters import FilterCriteria, FilterOperator

from kiln_retrieval import RealQuarryRetrievalAdapter, _metadata_criteria


class _RecordingTester:
    is_indexed = True

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, **kwargs: Any) -> list[Any]:
        self.calls.append({"query": query, **kwargs})
        return []


@pytest.fixture
def recording_tester(monkeypatch: pytest.MonkeyPatch) -> _RecordingTester:
    tester = _RecordingTester()
    monkeypatch.setattr(srv, "get_active_tester", lambda: tester)
    return tester


def test_metadata_criteria_translates_specs() -> None:
    criteria = _metadata_criteria(
        {
            "metadata": [
                {"field": "tm_number", "op": "contains", "value": "9-2320"},
                {"field": "nsn"},
            ]
        }
    )
    assert isinstance(criteria, FilterCriteria)
    assert [(c.field_name, c.operator, c.value) for c in criteria.conditions] == [
        ("tm_number", FilterOperator.CONTAINS, "9-2320"),
        ("nsn", FilterOperator.CONTAINS, None),
    ]
    assert _metadata_criteria(None) is None
    assert _metadata_criteria({"document_ids": ["d1"]}) is None
    assert _metadata_criteria({"metadata": []}) is None


def test_adapter_forwards_metadata_filters_and_top_k(recording_tester: _RecordingTester) -> None:
    adapter = RealQuarryRetrievalAdapter()
    adapter.retrieve(
        "brakes",
        filters={
            "document_ids": ["d1"],
            "metadata": [{"field": "tm_number", "op": "eq", "value": "TM 9-2320-272-20"}],
        },
        top_k=3,
    )
    call = recording_tester.calls[0]
    assert call["query"] == "brakes"
    assert call["top_k"] == 3
    assert call["document_ids"] == ["d1"]
    criteria = call["metadata_filters"]
    assert criteria.conditions[0].operator is FilterOperator.EQ
    assert criteria.conditions[0].value == "TM 9-2320-272-20"


def test_adapter_omits_metadata_filters_when_absent(recording_tester: _RecordingTester) -> None:
    RealQuarryRetrievalAdapter(top_k=7).retrieve("brakes")
    call = recording_tester.calls[0]
    assert call["top_k"] == 7
    assert "metadata_filters" not in call

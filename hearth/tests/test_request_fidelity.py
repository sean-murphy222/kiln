"""Tests for HearthEngine request fidelity (T-061).

Hearth accepted ``max_context_chunks`` and recorded conversation turns but
never used either; and ``model_used`` was a static placeholder. These tests
pin the corrected behavior.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from foundry.src.rag_integration import RAGPipeline
from hearth.src.inference import HearthEngine, ModelManager, QueryRequest


class RecordingModel:
    """ModelInference that records prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        self.prompts.append(prompt)
        return "ok"


class RecordingAdapter:
    """Retrieval adapter honoring ``top_k``."""

    def __init__(self, available: int = 6) -> None:
        self.available = available

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        n = min(top_k or self.available, self.available)
        return [
            {
                "text": f"chunk {i}",
                "score": 0.9 - i * 0.1,
                "metadata": {
                    "chunk_id": f"c{i}",
                    "document_title": "TM",
                    "section": f"S{i}",
                    "page": i + 1,
                },
            }
            for i in range(n)
        ]


def _engine() -> tuple[HearthEngine, RecordingModel, ModelManager]:
    model = RecordingModel()
    pipeline = RAGPipeline(model=model, retrieval=RecordingAdapter(), model_name="test-model")
    manager = ModelManager()
    manager.register_slot(slot_id="slot_1", display_name="Test", base_model_family="phi")
    manager.load_model("slot_1")
    return HearthEngine(model_manager=manager, rag_pipeline=pipeline), model, manager


def test_query_honors_max_context_chunks() -> None:
    engine, _, _ = _engine()

    response = engine.query(QueryRequest(query="q", slot_id="slot_1", max_context_chunks=2))

    assert response.chunk_count == 2
    assert len(response.citations) == 2


def test_default_max_context_chunks_is_five() -> None:
    engine, _, _ = _engine()
    response = engine.query(QueryRequest(query="q", slot_id="slot_1"))
    assert response.chunk_count == 5


def test_follow_up_query_includes_prior_turns_in_prompt() -> None:
    engine, model, _ = _engine()

    first = engine.query(QueryRequest(query="What is the filter interval?", slot_id="slot_1"))
    engine.query(
        QueryRequest(
            query="And the part number?",
            slot_id="slot_1",
            conversation_id=first.conversation_id,
        )
    )

    assert "Conversation so far" not in model.prompts[0]
    follow_up = model.prompts[1]
    assert "User: What is the filter interval?" in follow_up
    assert "Assistant: ok" in follow_up
    assert follow_up.rstrip().endswith("Question: And the part number?")


def test_unknown_conversation_id_starts_fresh_without_history() -> None:
    engine, model, _ = _engine()

    response = engine.query(
        QueryRequest(query="q", slot_id="slot_1", conversation_id="conv_does_not_exist")
    )

    assert response.conversation_id != "conv_does_not_exist"
    assert "Conversation so far" not in model.prompts[0]


def test_model_used_falls_back_to_pipeline_name_for_mock_slot() -> None:
    engine, _, _ = _engine()
    response = engine.query(QueryRequest(query="q", slot_id="slot_1"))
    assert response.model_used == "test-model"


def test_model_used_reports_real_backend_base_model() -> None:
    engine, _, manager = _engine()
    manager._backends["slot_1"] = SimpleNamespace(
        base_model="microsoft/Phi-3.5-mini-instruct",
        adapter_path=None,
        generate=lambda prompt, max_tokens=512: "real answer",
    )

    response = engine.query(QueryRequest(query="q", slot_id="slot_1"))

    assert response.answer == "real answer"
    assert response.model_used == "microsoft/Phi-3.5-mini-instruct"


def test_model_used_includes_adapter_name_when_loaded() -> None:
    engine, _, manager = _engine()
    manager._backends["slot_1"] = SimpleNamespace(
        base_model="microsoft/Phi-3.5-mini-instruct",
        adapter_path="C:/adapters/maint-v1",
        generate=lambda prompt, max_tokens=512: "real answer",
    )

    response = engine.query(QueryRequest(query="q", slot_id="slot_1"))

    assert response.model_used == "microsoft/Phi-3.5-mini-instruct + maint-v1"

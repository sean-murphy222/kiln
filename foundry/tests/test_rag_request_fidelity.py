"""Tests for RAGPipeline request fidelity (T-061).

The pipeline must honor a per-request chunk limit (forwarding it to retrieval
and applying it to context + citations) and include recent conversation turns
in the prompt so follow-up questions have their referents.
"""

from __future__ import annotations

from typing import Any

from foundry.src.rag_integration import ContextBuilder, RAGConfig, RAGPipeline


class RecordingModel:
    """ModelInference that records every prompt it receives."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        self.prompts.append(prompt)
        return "ok"


def _chunks(n: int) -> list[dict[str, Any]]:
    return [
        {
            "text": f"chunk {i}",
            "score": round(1.0 - i * 0.1, 2),
            "metadata": {
                "chunk_id": f"c{i}",
                "document_title": "Doc",
                "section": f"S{i}",
                "page": i + 1,
            },
        }
        for i in range(n)
    ]


class RecordingAdapter:
    """Retrieval adapter that accepts ``top_k`` and records what it was asked for."""

    def __init__(self, available: int = 6) -> None:
        self.available = available
        self.top_ks: list[int | None] = []

    def retrieve(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        self.top_ks.append(top_k)
        return _chunks(min(top_k or self.available, self.available))


class LegacyAdapter:
    """Retrieval adapter predating the ``top_k`` parameter."""

    def retrieve(self, query: str, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return _chunks(6)


# ---------------------------------------------------------------------------
# max_context_chunks
# ---------------------------------------------------------------------------


def test_max_context_chunks_is_forwarded_to_retrieval_and_context() -> None:
    adapter = RecordingAdapter()
    pipeline = RAGPipeline(model=RecordingModel(), retrieval=adapter)

    response = pipeline.query("q", max_context_chunks=2)

    assert adapter.top_ks == [2]
    assert len(response.context_used) == 2
    assert len(response.citations) == 2


def test_default_query_uses_config_limit() -> None:
    adapter = RecordingAdapter()
    pipeline = RAGPipeline(model=RecordingModel(), retrieval=adapter)

    response = pipeline.query("q")

    assert adapter.top_ks == [5]
    assert len(response.context_used) == 5


def test_legacy_adapter_without_top_k_still_works() -> None:
    pipeline = RAGPipeline(model=RecordingModel(), retrieval=LegacyAdapter())

    response = pipeline.query("q", max_context_chunks=2)

    assert len(response.context_used) == 2
    assert len(response.citations) == 2


def test_non_positive_limit_is_clamped_to_one() -> None:
    adapter = RecordingAdapter()
    pipeline = RAGPipeline(model=RecordingModel(), retrieval=adapter)

    response = pipeline.query("q", max_context_chunks=0)

    assert adapter.top_ks == [1]
    assert len(response.context_used) == 1


# ---------------------------------------------------------------------------
# Conversation history in the prompt
# ---------------------------------------------------------------------------


def test_history_appears_in_prompt_in_order() -> None:
    model = RecordingModel()
    pipeline = RAGPipeline(model=model, retrieval=RecordingAdapter(2))

    pipeline.query("Second?", history=[("First?", "First answer.")])

    prompt = model.prompts[0]
    assert "Conversation so far:" in prompt
    assert (
        prompt.index("User: First?")
        < prompt.index("Assistant: First answer.")
        < prompt.index("Question: Second?")
    )


def test_no_history_leaves_prompt_without_history_block() -> None:
    model = RecordingModel()
    pipeline = RAGPipeline(model=model, retrieval=RecordingAdapter(2))

    pipeline.query("Only question")

    assert "Conversation so far" not in model.prompts[0]
    assert "Question: Only question" in model.prompts[0]


def test_history_limited_to_max_history_turns() -> None:
    model = RecordingModel()
    config = RAGConfig(max_history_turns=2)
    pipeline = RAGPipeline(model=model, retrieval=RecordingAdapter(2), config=config)
    history = [(f"Q{i}", f"A{i}") for i in range(4)]

    pipeline.query("Now?", history=history)

    prompt = model.prompts[0]
    assert "User: Q0" not in prompt
    assert "User: Q1" not in prompt
    assert "User: Q2" in prompt
    assert "User: Q3" in prompt


def test_long_answers_in_history_are_truncated() -> None:
    builder = ContextBuilder()
    block = builder.format_history([("Q", "x" * 1000)], max_turns=3)

    assert block.endswith("...\n\n")
    assert len(block) < 600


def test_format_history_empty_returns_empty_string() -> None:
    builder = ContextBuilder()
    assert builder.format_history([], max_turns=3) == ""
    assert builder.format_history([("Q", "A")], max_turns=0) == ""


def test_custom_template_without_history_placeholder_still_formats() -> None:
    model = RecordingModel()
    config = RAGConfig(system_prompt_template="Ctx:\n{context}\n\nQ: {query}")
    pipeline = RAGPipeline(model=model, retrieval=RecordingAdapter(1), config=config)

    pipeline.query("Hello", history=[("a", "b")])

    assert model.prompts[0].startswith("Ctx:")
    assert model.prompts[0].endswith("Q: Hello")


def test_config_roundtrip_includes_max_history_turns() -> None:
    config = RAGConfig(max_history_turns=7)
    restored = RAGConfig.from_dict(config.to_dict())
    assert restored.max_history_turns == 7
    assert RAGConfig.from_dict({}).max_history_turns == 3

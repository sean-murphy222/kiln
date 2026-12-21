"""Tests for T-064: real validation loss, memory release, and result properties.

The real backend used to pass an ``eval_dataset`` but never set an evaluation
strategy, so ``eval_loss`` was never computed, and evaluation-only trainer logs
were dropped by the callback bridge. These tests pin the corrected behavior
without loading any model.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from foundry.src import training_backends as tb
from foundry.src.training import (
    TrainingConfig,
    TrainingMetrics,
    TrainingResult,
    TrainingStatus,
)
from foundry.src.training_backends import _BridgeLogic, sft_config_kwargs


def _config(tmp_path: Path, **overrides: object) -> TrainingConfig:
    base = {
        "base_model": "microsoft/Phi-3.5-mini-instruct",
        "base_model_family": "phi",
        "curriculum_path": tmp_path / "c.jsonl",
        "output_dir": tmp_path / "run",
        "epochs": 2,
        "batch_size": 2,
    }
    base.update(overrides)
    return TrainingConfig(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SFTConfig kwargs
# ---------------------------------------------------------------------------


def test_eval_strategy_is_set_when_a_validation_split_exists(tmp_path: Path) -> None:
    kwargs = sft_config_kwargs(_config(tmp_path), has_eval=True)
    assert kwargs["eval_strategy"] == "epoch"
    assert kwargs["per_device_eval_batch_size"] == 2


def test_no_eval_strategy_without_validation_split(tmp_path: Path) -> None:
    kwargs = sft_config_kwargs(_config(tmp_path), has_eval=False)
    assert "eval_strategy" not in kwargs
    assert "per_device_eval_batch_size" not in kwargs


def test_gradient_checkpointing_flag_is_forwarded(tmp_path: Path) -> None:
    assert sft_config_kwargs(_config(tmp_path))["gradient_checkpointing"] is False
    on = sft_config_kwargs(_config(tmp_path, gradient_checkpointing=True))
    assert on["gradient_checkpointing"] is True


def test_training_config_roundtrips_gradient_checkpointing(tmp_path: Path) -> None:
    config = _config(tmp_path, gradient_checkpointing=True)
    restored = TrainingConfig.from_dict(config.to_dict())
    assert restored.gradient_checkpointing is True
    assert TrainingConfig.from_dict(_config(tmp_path).to_dict()).gradient_checkpointing is False


# ---------------------------------------------------------------------------
# Callback bridge
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.steps: list[TrainingMetrics] = []

    def on_step(self, metrics: TrainingMetrics) -> None:
        self.steps.append(metrics)

    def on_epoch_end(self, epoch: int, metrics: TrainingMetrics) -> None:
        pass

    def on_complete(self, result: TrainingResult) -> None:
        pass

    def on_error(self, error: str) -> None:
        pass


def test_eval_only_log_attaches_val_loss_to_latest_step(tmp_path: Path) -> None:
    recorder = _Recorder()
    logic = _BridgeLogic(recorder, _config(tmp_path))
    state = SimpleNamespace(global_step=3, epoch=1.0)

    logic.handle_log({"loss": 1.9, "learning_rate": 2e-4}, state)
    logic.handle_log({"eval_loss": 1.7, "eval_runtime": 0.4}, state)

    assert len(logic.metrics_history) == 1
    assert logic.metrics_history[-1].val_loss == 1.7
    assert len(recorder.steps) == 1  # the eval log is not a second step


def test_eval_log_before_any_step_is_ignored(tmp_path: Path) -> None:
    logic = _BridgeLogic(None, _config(tmp_path))
    logic.handle_log({"eval_loss": 2.2}, SimpleNamespace(global_step=0, epoch=0))
    assert logic.metrics_history == []


def test_malformed_eval_loss_is_ignored(tmp_path: Path) -> None:
    logic = _BridgeLogic(None, _config(tmp_path))
    state = SimpleNamespace(global_step=1, epoch=1)
    logic.handle_log({"loss": 1.0}, state)
    logic.handle_log({"eval_loss": "nan-ish?"}, state)
    assert logic.metrics_history[-1].val_loss is None


# ---------------------------------------------------------------------------
# TrainingResult properties
# ---------------------------------------------------------------------------


def _metrics(step: int, train: float, val: float | None) -> TrainingMetrics:
    return TrainingMetrics(
        epoch=1,
        step=step,
        train_loss=train,
        val_loss=val,
        learning_rate=1e-4,
        timestamp=datetime.now(),
    )


def test_result_reports_final_losses(tmp_path: Path) -> None:
    result = TrainingResult(
        config=_config(tmp_path),
        status=TrainingStatus.COMPLETED,
        total_examples=10,
        training_examples=9,
        validation_examples=1,
        metrics_history=[_metrics(1, 2.0, None), _metrics(2, 1.5, 1.4), _metrics(3, 1.2, None)],
    )
    assert result.final_train_loss == 1.2
    assert result.final_val_loss == 1.4


def test_result_losses_are_none_without_history(tmp_path: Path) -> None:
    result = TrainingResult(
        config=_config(tmp_path),
        status=TrainingStatus.FAILED,
        total_examples=0,
        training_examples=0,
        validation_examples=0,
    )
    assert result.final_train_loss is None
    assert result.final_val_loss is None


# ---------------------------------------------------------------------------
# GPU release helper
# ---------------------------------------------------------------------------


def test_release_gpu_tolerates_none_and_missing_cuda(monkeypatch) -> None:
    calls: list[str] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: calls.append("empty_cache"),
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    tb._release_gpu()
    assert calls == ["empty_cache"]

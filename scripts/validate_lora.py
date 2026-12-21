"""Validate real LoRA fine-tuning end to end on this machine's GPU (T-064).

Until this existed, "training works" rested on a one-off smoke run that only
checked adapter files appeared. This script produces a measured claim:

1. Generate a synthetic *style* curriculum whose answers follow a strict,
   unusual format (TASK / LEVEL / STEPS / REFERENCE) that the base model does
   not produce on its own. Factual content is irrelevant; the point is to show
   LoRA teaches discipline conventions, which is exactly Kiln's thesis.
2. Train a LoRA adapter with ``RealLoRABackend`` on the current default model
   (Phi-3.5-mini without a Hugging Face token, Llama-3.2 with one), recording
   real train and validation loss.
3. Compare base vs adapter on held-out prompts: format adherence, embedding
   similarity to the reference answer, and Foundry's competency scoring.
4. Write a JSON report under ``foundry/eval/results`` and append a summary to
   ``docs/TRAINING_VALIDATION.md``.

Example::

    python scripts/validate_lora.py --examples 96 --epochs 2

Requires CUDA and the ``[inference,training]`` extras. Takes a few minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foundry.src import backend_config as bc  # noqa: E402
from foundry.src.evaluation import (  # noqa: E402
    EmbeddingSimilarityScorer,
    EvaluationRunner,
    TestCase,
)
from foundry.src.training import TrainingConfig, TrainingPipeline, TrainingStatus  # noqa: E402
from foundry.src.training_backends import RealLoRABackend  # noqa: E402

logger = logging.getLogger("validate_lora")

COMPONENTS = [
    "hydraulic pump",
    "return-line filter",
    "relief valve",
    "suction strainer",
    "cooling fan",
    "heat exchanger",
    "pressure gauge",
    "reservoir sight glass",
    "drive coupling",
    "control solenoid",
    "accumulator",
    "pressure switch",
    "oil cooler",
    "bypass indicator",
    "level sensor",
    "temperature sensor",
]
ACTIONS = ["inspect", "replace", "adjust", "test", "clean", "lubricate", "remove", "install"]
FIELD_ACTIONS = {"inspect", "replace", "clean", "lubricate", "remove", "install"}
QUESTION_TEMPLATES = [
    "How do I {action} the {component} on the HPU-40?",
    "What is the procedure to {action} the {component}?",
    "Describe how to {action} the HPU-40 {component}.",
    "Give me the steps to {action} the {component}.",
]
STEP_LIBRARY = {
    "inspect": [
        "Visually check the {c} for leaks, cracks, and loose fittings.",
        "Compare the {c} condition against the serviceability criteria.",
    ],
    "replace": [
        "Remove the old {c} and discard it per local procedures.",
        "Install the new {c} and torque fasteners to specification.",
    ],
    "adjust": [
        "Loosen the lock nut on the {c}.",
        "Set the {c} to the specified value and retighten the lock nut.",
    ],
    "test": [
        "Operate the unit and observe the {c} response.",
        "Record the {c} readings and compare them with the limits.",
    ],
    "clean": [
        "Remove debris from the {c} with an approved solvent.",
        "Dry the {c} and reinstall any covers.",
    ],
    "lubricate": [
        "Apply the specified lubricant to the {c} fittings.",
        "Wipe away excess lubricant from the {c}.",
    ],
    "remove": [
        "Tag and disconnect lines attached to the {c}.",
        "Remove the {c} mounting hardware and lift the {c} clear.",
    ],
    "install": [
        "Position the {c} and start all fasteners by hand.",
        "Torque the {c} hardware and reconnect the lines.",
    ],
}
FORMAT_MARKERS = ("TASK:", "LEVEL:", "STEPS:", "REFERENCE: WP")
STEP_RE = re.compile(r"^\d\. .+", re.MULTILINE)


def wp_number(component: str, action: str) -> str:
    """Deterministic four-digit work package number for a task."""
    digest = hashlib.sha1(f"{component}|{action}".encode()).hexdigest()
    return f"{int(digest[:6], 16) % 9000 + 1000:04d}"


def make_answer(component: str, action: str) -> str:
    """Render the strict reference answer format for a task."""
    level = "Field" if action in FIELD_ACTIONS else "Sustainment"
    steps = ["Relieve system pressure and allow the unit to cool."]
    steps.extend(s.format(c=component) for s in STEP_LIBRARY[action])
    steps.append("Verify operation and record the action on the equipment log.")
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1))
    return (
        f"TASK: {action.capitalize()} the {component}\n"
        f"LEVEL: {level}\n"
        f"STEPS:\n{numbered}\n"
        f"REFERENCE: WP {wp_number(component, action)} 00"
    )


def build_curriculum(n_train: int, n_test: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Create disjoint train and held-out example sets.

    Returns:
        ``(train_records, test_records)`` in Alpaca format with Forge-style
        metadata; held-out component/action pairs never appear in training.
    """
    rng = random.Random(seed)
    pairs = [(c, a) for c in COMPONENTS for a in ACTIONS]
    rng.shuffle(pairs)
    if n_train + n_test > len(pairs):
        raise ValueError(f"only {len(pairs)} unique tasks available")
    test_pairs, train_pairs = pairs[:n_test], pairs[n_test : n_test + n_train]

    def record(component: str, action: str, idx: int) -> dict[str, Any]:
        template = QUESTION_TEMPLATES[idx % len(QUESTION_TEMPLATES)]
        return {
            "instruction": template.format(action=action, component=component),
            "input": "",
            "output": make_answer(component, action),
            "metadata": {
                "example_id": f"style{idx:03d}",
                "discipline_id": "hpu_maintenance",
                "competency_id": "procedure_format",
                "review_status": "approved",
            },
        }

    train = [record(c, a, i) for i, (c, a) in enumerate(train_pairs)]
    test = [record(c, a, 1000 + i) for i, (c, a) in enumerate(test_pairs)]
    return train, test


def format_adherence(text: str) -> bool:
    """True when an answer carries every section marker and 3+ numbered steps."""
    return all(marker in text for marker in FORMAT_MARKERS) and len(STEP_RE.findall(text)) >= 3


def generate_all(model: Any, prompts: list[str], max_tokens: int) -> list[str]:
    """Generate one answer per prompt."""
    return [model.generate(p, max_tokens=max_tokens) for p in prompts]


def score_outputs(
    outputs: list[str], test_records: list[dict], scorer: EmbeddingSimilarityScorer
) -> dict[str, Any]:
    """Format adherence rate and mean embedding similarity to the references."""
    fmt = [format_adherence(o) for o in outputs]
    sims = [scorer.score(o, r["output"]) for o, r in zip(outputs, test_records)]
    return {
        "format_adherence": sum(fmt) / len(fmt) if fmt else 0.0,
        "mean_similarity": sum(sims) / len(sims) if sims else 0.0,
        "per_example": [{"format_ok": f, "similarity": round(s, 4)} for f, s in zip(fmt, sims)],
    }


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    """Append a dated run summary to the validation doc (creating it if needed)."""
    if not path.exists():
        path.write_text(
            "# Training Validation\n\n"
            "Measured results of real LoRA fine-tuning runs produced by\n"
            "`scripts/validate_lora.py`. Each run trains an adapter on a synthetic\n"
            "*style* curriculum (strict TASK/LEVEL/STEPS/REFERENCE answer format) and\n"
            "compares the base model against the adapter on held-out prompts. The\n"
            "metric that matters is format adherence: it isolates whether LoRA taught\n"
            "the convention, independent of factual content.\n\n",
            encoding="utf-8",
        )
    t = summary["training"]
    base, adapter = summary["base"], summary["adapter"]
    block = (
        f"## {summary['generated_at']} — {summary['model']}\n\n"
        f"| | base | adapter |\n|---|---|---|\n"
        f"| format adherence (held-out, n={summary['n_test']}) | "
        f"{base['format_adherence']:.0%} | {adapter['format_adherence']:.0%} |\n"
        f"| mean embedding similarity to reference | "
        f"{base['mean_similarity']:.3f} | {adapter['mean_similarity']:.3f} |\n"
        f"| Foundry competency score (correct / total) | "
        f"{base['foundry_correct']}/{summary['n_test']} | "
        f"{adapter['foundry_correct']}/{summary['n_test']} |\n\n"
        f"Training: {t['examples_train']} train / {t['examples_val']} val examples, "
        f"{t['epochs']} epochs, lr {t.get('learning_rate', '?')}, "
        f"batch {t.get('batch_size', '?')} x {t.get('grad_accum', '?')} accumulation, "
        f"LoRA r={t['lora_rank']} on {t['target_modules']}, "
        f"{t['steps']} logged steps, {t['seconds']:.0f}s. "
        f"Train loss {t['first_train_loss']:.3f} → {t['final_train_loss']:.3f}; "
        f"validation loss {t['val_losses']}. "
        f"Peak GPU memory {t['peak_gpu_gb']:.1f} GB.\n\n"
    )
    with path.open("a", encoding="utf-8") as fh:
        fh.write(block)


def build_parser() -> argparse.ArgumentParser:
    """CLI definition."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default=None, help="Base model id (default: backend_config)")
    parser.add_argument("--examples", type=int, default=96, help="Training examples to synthesize")
    parser.add_argument("--held-out", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-seq", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "foundry" / "eval" / ".runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "foundry" / "eval" / "results")
    parser.add_argument("--doc", type=Path, default=REPO_ROOT / "docs" / "TRAINING_VALIDATION.md")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    import torch

    if not torch.cuda.is_available():
        logger.error("CUDA is required for the real LoRA validation run")
        return 2

    model_id = args.model or bc.get_validation_model()
    family = bc.model_family_for(model_id)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.work_dir / f"lora-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train, test = build_curriculum(args.examples, args.held_out, args.seed)
    curriculum = run_dir / "curriculum.jsonl"
    curriculum.write_text("\n".join(json.dumps(r) for r in train), encoding="utf-8")
    logger.info("synthesized %d train / %d held-out examples", len(train), len(test))

    config = TrainingConfig(
        base_model=model_id,
        base_model_family=family,
        curriculum_path=curriculum,
        output_dir=run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.grad_accum,
        max_seq_length=args.max_seq,
        gradient_checkpointing=True,
        seed=args.seed,
    )
    config.lora.rank = args.rank
    config.lora.alpha = args.rank * 2

    torch.cuda.reset_peak_memory_stats()
    pipeline = TrainingPipeline(config=config, backend=RealLoRABackend())
    pipeline.prepare()
    started = time.perf_counter()
    result = pipeline.run()
    train_seconds = time.perf_counter() - started
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    pipeline.save_result(result)
    if result.status != TrainingStatus.COMPLETED or result.adapter_path is None:
        logger.error("training failed: %s", result.error_message)
        return 1
    val_losses = [round(m.val_loss, 4) for m in result.metrics_history if m.val_loss is not None]
    logger.info(
        "trained in %.0fs: loss %.3f -> %.3f, val %s, peak %.1f GB",
        train_seconds,
        result.metrics_history[0].train_loss,
        result.final_train_loss or 0.0,
        val_losses,
        peak_gb,
    )

    from foundry.src.inference_backends import TransformersInference
    from foundry.src.training_backends import lora_config_kwargs

    prompts = [r["instruction"] for r in test]
    cases = [
        TestCase(
            example_id=r["metadata"]["example_id"],
            question=r["instruction"],
            expected_answer=r["output"],
            competency_id="procedure_format",
            discipline_id="hpu_maintenance",
        )
        for r in test
    ]
    scorer = EmbeddingSimilarityScorer()
    runner = EvaluationRunner()
    names = {"procedure_format": "Procedure format"}

    def evaluate(label: str, adapter: str | None) -> dict[str, Any]:
        model = TransformersInference(
            model_id, adapter_path=adapter, max_new_tokens=args.max_new_tokens
        )
        try:
            t0 = time.perf_counter()
            outputs = generate_all(model, prompts, args.max_new_tokens)
            gen_seconds = time.perf_counter() - t0
            report = runner.run_evaluation(
                model, cases, names, label, "hpu_maintenance", scorer=scorer
            )
        finally:
            model.close()
        scored = score_outputs(outputs, test, scorer)
        scored.update(
            {
                "foundry_correct": report.overall_correct,
                "foundry_total": report.total_cases,
                "generation_seconds": round(gen_seconds, 1),
                "sample_output": outputs[0],
            }
        )
        return scored

    base = evaluate("base", None)
    logger.info(
        "base: format %.0f%%, sim %.3f", base["format_adherence"] * 100, base["mean_similarity"]
    )
    adapter = evaluate("adapter", str(result.adapter_path))
    logger.info(
        "adapter: format %.0f%%, sim %.3f",
        adapter["format_adherence"] * 100,
        adapter["mean_similarity"],
    )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_id,
        "n_train": len(train),
        "n_test": len(test),
        "training": {
            "examples_train": result.training_examples,
            "examples_val": result.validation_examples,
            "epochs": config.epochs,
            "lora_rank": config.lora.rank,
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "grad_accum": config.gradient_accumulation_steps,
            "target_modules": lora_config_kwargs(config)["target_modules"],
            "steps": len(result.metrics_history),
            "seconds": round(train_seconds, 1),
            "first_train_loss": result.metrics_history[0].train_loss,
            "final_train_loss": result.final_train_loss,
            "val_losses": val_losses,
            "peak_gpu_gb": round(peak_gb, 2),
            "adapter_path": str(result.adapter_path),
        },
        "base": base,
        "adapter": adapter,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / f"lora-validation-{stamp}.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, args.doc)

    print()
    print(
        f"{model_id}: base format {base['format_adherence']:.0%} -> "
        f"adapter {adapter['format_adherence']:.0%}; "
        f"similarity {base['mean_similarity']:.3f} -> {adapter['mean_similarity']:.3f}; "
        f"val loss {val_losses}"
    )
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

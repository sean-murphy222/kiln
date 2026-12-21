# Training Validation

Measured results of real LoRA fine-tuning runs produced by
`scripts/validate_lora.py`. Each run trains an adapter on a synthetic
*style* curriculum (strict TASK/LEVEL/STEPS/REFERENCE answer format) and
compares the base model against the adapter on held-out prompts. The
metric that matters is format adherence: it isolates whether LoRA taught
the convention, independent of factual content.

## 2026-12-21T14:54:50 — microsoft/Phi-3.5-mini-instruct

| | base | adapter |
|---|---|---|
| format adherence (held-out, n=16) | 0% | 0% |
| mean embedding similarity to reference | 0.640 | 0.677 |
| Foundry competency score (correct / total) | 2/16 | 5/16 |

Training: 87 train / 9 val examples, 2 epochs, LoRA r=16 on ['qkv_proj', 'o_proj'], 22 logged steps, 23s. Train loss 3.500 → 1.133; validation loss [1.636, 1.0791]. Peak GPU memory 8.0 GB.

## 2026-12-21T15:04:30 — microsoft/Phi-3.5-mini-instruct

| | base | adapter |
|---|---|---|
| format adherence (held-out, n=16) | 0% | 100% |
| mean embedding similarity to reference | 0.640 | 0.990 |
| Foundry competency score (correct / total) | 2/16 | 16/16 |

Training: 87 train / 9 val examples, 5 epochs, LoRA r=16 on ['qkv_proj', 'o_proj'], 55 logged steps, 42s. Train loss 3.500 → 0.183; validation loss [1.5259, 0.6037, 0.2807, 0.2058, 0.1922]. Peak GPU memory 8.0 GB.

## What the first two runs show (2026-12-21)

- **Real LoRA training works end to end on the current default model** on a
  16 GB consumer GPU: Phi-3.5-mini in bf16 with gradient checkpointing peaks at
  8.0 GB, and the adapter loads back through `TransformersInference` and
  changes behavior.
- **Validation loss is now measured, not simulated**, and it tracks the
  outcome: the 2-epoch run stalled at 1.08 and produced an adapter that had
  learned the *tone* (terse steps, a closing "Reference:" line) but none of
  the exact section headers; the 5-epoch run reached 0.19 and reproduced the
  full format on every held-out task, including the correct LEVEL for actions
  it had never seen paired with that component.
- **Discipline conventions are learnable from under 100 examples**, which is
  Kiln's thesis, but 22 optimizer steps at lr 2e-4 are not enough; 55 are.
  `HyperparameterAutoConfig` already prescribes 5 epochs for small curricula;
  whether its lower learning rate (1e-4) and larger batch (4 × 4 accumulation,
  about 30 steps) reach the same result is checked in the run below.
- Factual content is **not** learned and should not be: the adapter invents
  a work-package number for unseen tasks (`WP 6293 00`). Facts come from
  Quarry retrieval at inference time; the adapter supplies the form.
- The held-out set shares the answer *template* with training, so 100% is a
  ceiling test of format learning, not a claim about real curricula.
  Measuring a human-authored Forge curriculum (T-020) remains the next step.

Sample held-out answer (5-epoch adapter) for "How do I test the cooling fan on
the HPU-40?":

```
TASK: Test the cooling fan
LEVEL: Sustainment
STEPS:
1. Relieve system pressure and allow the unit to cool.
2. Operate the unit and observe the cooling fan response.
3. Record the cooling fan readings and compare them with the limits.
4. Verify operation and record the action on the equipment log.
REFERENCE: WP 6293 00
```

Re-run with `python scripts/validate_lora.py --epochs 5` after any change to
the training backend, the default model, or the HF/PEFT/TRL stack.

## 2026-12-21T15:18:45 — microsoft/Phi-3.5-mini-instruct

| | base | adapter |
|---|---|---|
| format adherence (held-out, n=16) | 0% | 0% |
| mean embedding similarity to reference | 0.640 | 0.666 |
| Foundry competency score (correct / total) | 2/16 | 4/16 |

Training: 87 train / 9 val examples, 5 epochs, lr 0.0001, batch 4 x 4 accumulation, LoRA r=16 on ['qkv_proj', 'o_proj'], 30 logged steps, 38s. Train loss 3.591 → 1.427; validation loss [2.631, 1.9766, 1.7117, 1.5213, 1.4375]. Peak GPU memory 8.2 GB.

This third run used the recipe `HyperparameterAutoConfig` previously
prescribed for curricula under 100 examples (lr 1e-4, batch 4 × 4
accumulation). It underfit: 30 optimizer steps at half the learning rate left
validation loss at 1.44 and the adapter never produced the format. The
auto-config was changed to the validated recipe (lr 2e-4, batch 2, 5 epochs)
in the same change set; the first "lower LR for small data" rule was a
guess, and the measurement says the opposite at this scale.

## 2026-12-21T16:00:31 — microsoft/Phi-3.5-mini-instruct (upgraded stack: transformers 5.27, trl 1.20, peft 0.22)

Same recipe as the 15:04 run, re-executed after the T-065 dependency upgrade
to prove the training path still works: identical convergence and the same
100% held-out format adherence. Required `use_kernels=False` (Hub kernels need
triton, absent on Windows) and the `warmup_ratio` → `warmup_steps` mapping.

| | base | adapter |
|---|---|---|
| format adherence (held-out, n=16) | 0% | 100% |
| mean embedding similarity to reference | 0.640 | 0.986 |
| Foundry competency score (correct / total) | 2/16 | 16/16 |

Training: 87 train / 9 val examples, 5 epochs, lr 0.0002, batch 2 x 4 accumulation, LoRA r=16 on ['qkv_proj', 'o_proj'], 55 logged steps, 48s. Train loss 3.529 → 0.179; validation loss [1.5244, 0.6012, 0.2805, 0.2075, 0.1929]. Peak GPU memory 8.3 GB.


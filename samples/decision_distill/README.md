# decision_distill (Issue #183, bounded research companion)

Standalone 100% standard Fortran 2018 experiment extending a private reference
of the capped linear softmax decision head (`src/dd_head.f90`) to accept
normalized soft-target class distributions from a demonstration-conditioned
teacher on student-originated examples.

**Core isolation guarantee:** The core `fortransformer` library (`src/`), CLI
(`app/`), and root `fpm.toml` stay strictly inference-only and untouched. This
companion depends only on `fortransformer = { path = "../.." }` with zero
external packages and zero network access.

## Scope and non-claims

- Evaluates only a small linear softmax decision head on frozen features. It
  makes **no claims about full transformer weight learning**, and base GGUF
  weights are verified unchanged before and after every run via SHA-256.
- LoRA adapter evaluation and adapter receipts remain deferred pending
  independent qualification: as documented in `docs/receipts.md`, `run --receipt`
  refuses adapters and tensor-shape equality cannot prove a matching base model.
  This companion verifies only in-memory decision-head snapshot binding and
  atomic rollback against a base digest.

## Experiment design

Four semantic classes (`mean`, `rms`, `peak`, `decline`) are frozen across
disjoint task families and locked by SHA-256 before any fitting:

- **Family A** (`24` train / `24` eval): base signal operations.
- **Family B** (`24` train / `24` eval): disjoint telemetry/sensor domain.
- **Family T** (`32` eval): untouched held-out transfer split.
- **Family C** (`32` student-originated / `24` eval): intentionally conflicting
  sequential family whose secondary cues overlap with Family A/B prototypes.

Teacher distributions are emitted in reversed class order (`decline`, `peak`,
`rms`, `mean`) and explicitly aligned by class name via `dd_align_soft_targets`.
Every update runs in binary64 with max-shifted log-sum-exp, zero-safe forward KL
(`0 * log(p) = 0`), L2 penalty `0.001`, fixed Stage-0 centroid, and identical
selective abstention thresholds (`min_prob = 0.60`, `min_margin = 0.15`):

1. `no_change`: frozen Stage-0 head fitted on Families A and B.
2. `hard_labels`: sequential update on Family C with one-hot hard labels.
3. `soft_targets`: sequential update on Family C with aligned teacher soft
   targets (forward KL).
4. `mixed_retention`: sequential update with Family C teacher soft targets plus
   a 16-example retention buffer from Families A and B.
5. `teacher_drift` (planted negative control): sequential update with a
   deliberately drifted, overconfident teacher to verify that the harness catches
   degradation rather than assuming universal continual learning.

## Measured offline reference run (GCC 16.2.0, `--profile strict`)

- **Frozen synthetic suite (`seed=1832026`, `D=32`):**
  - Central finite-difference gradient check (`36` parameters):
    `max_abs = 1.025E-09`, `max_rel = 1.025E-09` (`< 1e-6` bound).
  - Double-run reproducibility: bit-identical SHA-256 digests across all five
    arms (`reproducible = T`), snapshot rollback verified (`rollback = T`),
    and planted teacher drift detected (`drift_detected = T`).

| Arm | First-attempt | Past (Stage 0 -> After) | Past regression | Conflict C | Transfer T (Brier) | Abstain | Wrong calls | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_change` | `0.740` | `1.000 -> 1.000` | `0.000` | `0.000` | `0.906` (`0.159`) | `0.173` | `0.163` | `16448` |
| `hard_labels` | `0.798` | `1.000 -> 0.750` | `0.250` | `1.000` | `0.719` (`0.324`) | `0.212` | `0.087` | `11840` |
| `soft_targets` | `0.875` | `1.000 -> 0.854` | `0.146` | `1.000` | `0.812` (`0.282`) | `0.279` | `0.010` | `11840` |
| `mixed_retention` | `0.894` | `1.000 -> 0.896` | `0.104` | `1.000` | `0.812` (`0.261`) | `0.317` | `0.000` | `16448` |
| `teacher_drift` (control) | `0.750` | `1.000 -> 0.979` | `0.021` | `0.000` | `0.969` (`0.165`) | `0.125` | `0.212` | `11840` |

**Verdict (`PARTIAL_GAIN_STILL_FORGETS`):** Soft targets reduce past-task
forgetting relative to one-hot updates (`0.146` vs `0.250`), improve held-out
transfer (`0.812` vs `0.719`), and cut wrong accepted calls (`0.010` vs
`0.087`). Adding a small retention buffer lowers forgetting further (`0.104`)
and eliminates wrong calls (`0.000`). However, forgetting still exceeds the
`0.050` cap under a directly conflicting family, and a drifted teacher fails to
adapt while increasing wrong calls to `0.212`. Keep this experiment in
`samples/` and do not promote soft-target fitting into core `src/` without live
local GGUF qualification.

## Numerical checks

Run `fpm test test_distill_domains --profile strict` from this directory.
This test uses arrays only and needs no model. It exercises two disjoint grids.

| Synthetic inputs | Cases | Independent check |
|---|---:|---|
| Ties and one leading class, 2 to 64 classes | 1,547 | Probability mass, top probability and selection at 99% confidence |
| Five distinct, equally spaced logits | 810 | Geometric series, cross-entropy, forward KL, both gradients and selection at 90% confidence |

At a common offset of `2^54`, adding the log normalizer to the largest
score can round the normalizer away. Two equal scores then each receive
probability one. The head now subtracts the maximum first, accumulates
the exponential terms with compensation and keeps the log probabilities
in shifted coordinates. A tiny positive target still contributes to the
loss if its predicted probability underflows to zero.

A strict local GCC 16.2.0 comparison against `1cacd2a` found 618 mass
errors above 32 binary64 epsilons and 50 incorrect decisions on the first
grid. The second had 210 numerical failures and 15 incorrect decisions.
The revised head had zero failures on both grids. These constructed cases
measure numerical behavior. They do not estimate error rates on real inputs.
All five frozen arms retained their aggregate decision counts. The rounding
change affects head digests, so compare replay hashes within a revision.

Fitting and finite differences use the same column normalization. A column
with total mass `s` gives the raw derivative `s*p - q`. Normalizing accepted
columns before both calculations makes `p - q` the gradient of the checked
objective. The low-level `dd_loss_and_grad` expects normalized targets.

Training reserves room for the sum of squared regularized gradients.
The magnitude bound is `B = (huge(binary64) / DD_MAX_WORK)^(1/4) / 4`.
It applies to training parameters, learning rates, penalties, gradient
check features and active anchors. The check accepts differences from
`1/B` to `B` and rejects perturbations that do not change a parameter.
Prediction checks weight bounds and tests the logit span before shifting.
An invalid warm start, inconsistent snapshot or out-of-range update cannot
publish a ready head. These checks are confined to this sample.

## Build and run

```sh
cd samples/decision_distill
fpm test --profile strict
fpm run --profile strict -- --benchmark
fpm run --profile strict -- --json
fpm run --profile strict -- --fixture-model
fpm run --profile release -- --model /path/to/qwen3.gguf
```

`--fixture-model` generates a temporary untrained synthetic Qwen2 GGUF, verifies
end-to-end frozen feature extraction (`ft_prefill_features`), demonstration
teacher alignment (`ft_decision_tokens`), and SHA-256 weight invariance, then
deletes the temporary file. It validates plumbing only and does not measure
trained model accuracy.

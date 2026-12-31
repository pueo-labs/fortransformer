# Local decisions on a frozen transformer

Use this when the caller needs one of a few known outcomes. For a
signal request the caller can accept a class such as `rms`, explicitly
decline, or defer for more information. A prediction never calls a tool.

```sh
fpm run --example decision_model -- model.gguf "Find the largest magnitude."
fpm run --example decision_model -- model.gguf --stdin --head-only
fpm run --example decision_model -- model.gguf --eval
```

Use a compatible Qwen3 ChatML GGUF with distinct single-token codes A,
B, C and D, at least 512 positions and hidden width at most 16,384.
The [example](../example/decision_model.f90) fits once in memory per
process. With `--stdin` send one request per line and read one JSON
object per line after the setup record. Blank requests and lines over
1024 bytes stop the process. The 512-token limit includes instructions.
Keep one process per trust boundary. It reuses the longest matching
token prefix of consecutive requests, always evaluating the last token.

## Reading a decision

The first record names the classes in probability order and reports
feature extraction and fit time. Each subsequent record contains
`head` for the learned classifier and `tokens` for the vocabulary
control. `expected` is a one-based test key, zero on live requests.
Both results refer to the same model pass. With `--head-only`, the `tokens` field is omitted.

- Check the status and read **label**. Empty means defer. An explicit
  `decline` is a learned outcome. Neither authorizes work.
- **winner** is the top candidate before deferral and can still be
  wrong. **p** is in semantic order even when the letter mapping changes.
  **confidence** is the largest probability. **margin** is its lead.
- **menu_mass** is the probability of the allowed codes under the full
  vocabulary distribution. The learned head has exactly the supplied
  classes, so this value is one. A token outside the menu tied for or
  above the maximum blocks the token-based choice.
- Enforce permissions and validate data scope, units, required arguments
  and supported operations in application code. Model outputs are not
  proof that a request is well formed.

## Fortran API

The [public module](../src/fortransformer.f90) exports the head, result
and three operations. A caller can use its own classes and training
observations, independent of the example's four operations.

```fortran
use fortransformer, only: ft_decision_head_t, ft_decision_result_t, ft_status_t, &
  ft_decision_fit, ft_decision_predict, ft_is_ok, real32, real64
implicit none
type(ft_decision_head_t) :: head
type(ft_decision_result_t) :: result
type(ft_status_t) :: status
real(real32) :: x(2,4)
x = reshape([-1.,0.,-2.,0.,1.,0.,2.,0.],shape(x))
call ft_decision_fit(head,x,[1,1,2,2],[character(5)::"left","right"],status)
if (.not.ft_is_ok(status)) error stop status%message
call ft_decision_predict(head,[1.,0.],result,status,min_prob=0.8_real64)
if (.not.ft_is_ok(status)) error stop status%message
if (result%selected>0) print '(a)',trim(result%label)
end
```

The feature matrix is binary32 with one observation per column. Use
the same model, prompt format and representation for inference.
The example uses the final normalized state `ws%xb` immediately after
a successful prefill. Fitting a new head replaces the previous one.
Failure leaves it unavailable. The fit accepts 2 to 64 unique class
identifiers of up to 64 visible ASCII characters without spaces.
Each class must occur. The input is capped at 4096 observations,
16,384 features and 8,388,608 feature-observation-class combinations.

For the control, call `ft_decision_tokens(logits,ids,names,result,status)`
with one distinct zero-based token ID per class. Both routines accept
`min_prob` and `min_margin`. The token route also accepts `min_mass`.
All thresholds are in [0,1]. Results use one-based classes with
`selected=0` on deferral. Equal leading scores always defer.
For multi-token text choices use the existing teacher-forced
`ft_generate_choices_constrained` routine instead.

## Measured tradeoff

We [froze the protocol](https://github.com/pueo-labs/fortransformer/commit/ed9e6ae)
before running either method. The [24 training and 18 evaluation
requests](decision-protocol.md) each appeared in two letter orders.
The model never received evaluation keys. See the [36 raw decisions
and setup record](decision-results.jsonl). The examples are constructed
and paired, with related vocabulary across training and evaluation.
Results on other requests or models can differ substantially.

| Rule | Correct /36 | Wrong calls | Missed calls | Correct declines /18 | Deferred | Changes /18 pairs |
|---|---:|---:|---:|---:|---:|---:|
| Token winner | 25 | 10 | 1 | 8 | 0 | 4 |
| Learned winner | 30 | 6 | 0 | 14 | 0 | 0 |
| Token with deferral | 23 | 9 | 3 | 8 | 4 | 4 |
| Learned with deferral | 26 | 1 | 6 | 14 | 9 | 3 |

A wrong call proposes an incorrect operation. A miss declines or defers
a supported request. Deferring an unsupported request earns no credit.
The learned policy answered 27 of 36 requests, 26 correctly. On
"Compute RMS after removing the bias" it deferred once but selected
ordinary RMS with probability 0.859 under the other letter order.
The requested preprocessing is unavailable. This is why confidence
alone must never grant permission.

The four-class Brier score was 0.236 learned and 0.527 for the
conditional token distribution, lower being better. Each score averages
the sum of four squared probability errors on all 36 observations.
This small test does not establish probability calibration. The
[protocol](decision-protocol.md) gives the preprocessing, regularized
softmax loss, optimization and thresholds. The [implementation](../src/engine/ft_decision.f90)
uses binary64 arithmetic for centering, normalization, max-shifted
softmax and gradient accumulation. Transformer weights stay fixed.

### Time on Gorgon Halo

Use the [same model and machine](runtime-trial.md#reproduction)
with the native 16-thread amdflang flags, substituting
`decision_model` and appending `--eval`. On 14 December 2026 the
48 training prompts took 3261 ms and fitting took 28 ms after model
load. Across the evaluation requests median prompt processing was
66.20 ms, learned scoring 0.014 ms and vocabulary scoring 0.732 ms.
The prompt clock includes tokenization, prefix comparison and the
ordinary vocabulary projection used for the control. Scoring times
alone exclude that shared work. No text is decoded. The main latency
cost is processing the transformer prompt. Both runs agreed on every reported probability and label.

## Feature-only prefill

Add `--head-only` after the request, `--stdin` or `--eval` to omit
both the vocabulary projection and the token control. This avoids
scanning the output weights for every decision. The GGUF loader and
workspace still reserve the usual weights and vocabulary buffer.
The example is built from source and is separate from the standalone CLI.

In library code call
`ft_prefill_features(model,kv,ws,ids,status,use_par=.true.)` and
on success pass `ws%xb` to `ft_decision_predict`. This returns the
normalized final feature and clears `ws%logits` to prevent stale scores.
Use ordinary prefill if you need valid generation scores. For suffixes,
set `start_pos0` to the exact count of shared IDs in the same session.
The caller must verify those IDs. Positions past the current cache end
are rejected. A successful rewind discards any stale logical suffix.

On the same host, alternate the two modes, discard the first pair,
and time the original protocol. Times are milliseconds. The evaluation
column sums the 36 forward calls, excluding final classification.

| Mode | Training features | Evaluation prompts |
|---|---|---|
| Both | 3375, 3359, 3310 | 2705, 2731, 2704 |
| Head only | 3233, 3296, 3231 | 2647, 2628, 2631 |

Median prompt time across the 36 requests in each pass was 67.07,
67.69 and 67.32 ms with both, and 65.71, 65.00 and 64.62 ms with
the learned head alone. The small difference is specific to this
backbone and prompt set. All decisions and printed probabilities
matched. For an untimed check, append `ws%xb` after every successful
prefill to an unformatted stream. The 84 x 2048 little-endian
binary32 features agreed byte for byte. Both SHA-256 digests were
`157f2a21b225edeef1bb0d0a6ddd1b5fdf9235aa6550ce1b82a33815660c4675`.

### Related systems

[TypeSafe Jev](https://docs.typesafe.ai/models) motivates typed
decisions with an application policy. [Transformers JEV](https://huggingface.co/docs/transformers/main/model_doc/jev)
documents dedicated decision heads with checkpoint-specific conventions.
[AnyJev](https://github.com/nokia-applied-research/AnyJev) explores
training-free decisions. This project implements its own local
classifier and control in standard Fortran. It does not load Jev
weights, use a hosted service or claim a benchmark against Jev.
For bounded experiments with soft-target teacher distributions and
continual retention on a private reference of the decision head, see
[samples/decision_distill](../samples/decision_distill/README.md).

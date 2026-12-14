# What the 1.0 experiments establish

A model run can produce a plausible continuation with an incorrect cache,
an incorrect distribution or a stale source. The most informative comparisons
in this release keep one of those objects fixed and perturb the others.

## Conditional sampling

For one prefix, the proposal and target laws overlap by
`1 - TV(p,q)`. This predicts accepted mass. It also gives a failure test
for an implementation that floors small proposal probabilities. On rejection
the missing mass must be routed to the positive part of the difference.
The [derivation and finite-grid bound](math/04-decoding.md#speculative-verification-and-the-sampling-grid)
separate this identity from uniform generator resolution. The second-token
rejection test compares both next-logit vectors to replay. A first-token test
would miss an incorrect rollback of the already accepted prefix.

For a speculative block of length K the expected number of tokens committed
with a bonus is `1 + sum_i Pr(first i proposals accepted)`, away from end
tokens and length limits. Replacing the joint probabilities with powers of
one average acceptance rate assumes conditional independence and stationarity.
Measure the survival curve by position before selecting a draft length. Compare
time per committed token, including the draft and cache repair, at the same
prompt and decoding law. See [Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html).

## Range and memory movement

Shifting the softmax by its maximum controls the exponent but does not ensure
an accurate denominator for a very long row. [Blanchard et al.](https://arxiv.org/abs/1909.03469)
analyze the rounding tradeoffs. A separate [activation failure](math/01-numbers.md#binary32-exponential-saturation-on-the-activation-path)
occurred on real Qwen3 input. Trap-enabled execution located an overflowing
intermediate even though the final saturated value looked reasonable.

In an attention row, two nonempty blocks with maxima m1 and m2 can be merged
using `m=max(m1,m2)`. Rescale each denominator and its weighted value sum by
`exp(mi-m)`, add them, then divide once at the end. This identity underlies
[IO-aware attention](https://arxiv.org/abs/2205.14135). It is associative in
real arithmetic. Finite precision makes block order observable. An empty
masked block must be an identity, avoiding subtraction of two infinities.
A future implementation should compare per-head output, near ties, fully
masked rows and the complete active cache at block boundaries before timing.

The [actual prefill experiment](prefill-study.md) varied prompt tiles, a
different operation. All 48 runs matched the full active KV and final logits.
Sizing the principal buffers to the short prompt saved 4,323,952 bytes. The
winning width changed between quantizations. Two warm observations cannot
justify changing the default. A useful device replication would randomize
tile order, pair timings on identical IDs, report median and uncertainty,
and separate transfers from kernel execution. Keep compilation and model
loading outside steady-state measurements.

## Retrieval and review

The [methods corpus](../samples/handoff_investigator/README.md#numerical-methods-retrieval-experiment)
uses a compiled derivative and a failure caused by rounding the two abscissas
to the same number. The question is which source supports a claim at a given
time. Typed links helped on the nine designed probes, with more reads and
evidence bytes. A larger blinded set should stratify by hop count, date,
missing evidence and contradictory revisions. Rotate supporting passages
through the beginning, middle and end of a fixed token budget to test
[position sensitivity](https://arxiv.org/abs/2307.03172).

Neutral routing yielded one correct case out of three with the local model
and three with the rules baseline. The [workbench control](../samples/chat_workbench/README.md#what-the-control-establishes)
records the cost of an independent challenge to a wrong draft. Both policies
share the same synthetic corpus and submission code. Independent rereading
does not remove common-mode errors in that code. Research on
[multi-agent debate](https://arxiv.org/abs/2305.14325) motivates testing
the design. A broader claim would require blinded draft corruption, matched
compute, paired cases, and counts of both corrected errors and newly introduced
errors. Preserve the simpler baseline until such a comparison supports a change.

## Independent checks

Sign and verify can agree on the same implementation error. The
[offline vector test](../test/test_slh_acvp.f90) checks externally supplied
NIST ACVP results for the implemented parameter set. This is regression
evidence, with no certification or side-channel claim. See
[FIPS 205](https://csrc.nist.gov/pubs/fips/205/final).

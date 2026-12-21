# Causal trace lab

The logit lens and the attention report show what a model computed. The trace
lab changes one intermediate value, runs the model again, and shows what moved.

```sh
fpm run --example trace_lab
fpm run --profile release --example trace_lab -- /path/to/model.gguf
fpm run --profile release --example trace_lab -- model.gguf "Clean prompt" "Corrupt prompt" Target Foil
fpm test test_trace_lab --profile strict
```

With no path, the example generates a small random model, loads it, deletes the
file, and traces two prompt pairs. It never downloads anything.

## The experiment

1. Take two prompts of equal length that differ by replacing a token, such as
   "The capital of France is" and "The capital of Italy is".
2. Run the clean prompt and record the residual stream at one site.
3. Run the corrupt prompt.
4. Run the corrupt prompt again with the clean value written at that site.
5. Compare the target logit minus the foil logit at the last position.

A site is a layer (counted from 1) and a token position (counted from 0). The
value is the residual stream after that layer's feed-forward block, which
`--dump-ops` calls `l_out`. One whole residual vector is replaced.

```
recovery = (patched margin - corrupt margin) / (clean margin - corrupt margin)
```

| Result | Meaning |
|---|---|
| no effect | The margin did not change at all |
| partial | Recovery is between 0 and 1 |
| full | Recovery is within 1e-4 of 1 |
| overshoot | Recovery is above 1 |
| contradictory | Recovery is below 0: the margin moved away from the clean run |
| undefined | The clean and corrupt margins differ by less than 1e-4, so there is no ratio |

A small margin gap makes recovery large and unstable even when it is defined.
Read the margins as well as the ratio.

## Why the replay can be trusted

The replay in `src/verify/ft_trace_lab.f90` calls the public reference kernels
one token at a time. Before tracing, it must match `ft_prefill_ref` on every
logit within 1e-5. The example prints the largest difference and whether every
bit matched, along with the compiler version. Bit equality on one build does
not promise it on another.

Every run gets a new KV cache and workspace. The controls for each site are:

- Writing the corrupt value back into the corrupt run changes no logit bit.
- An unpatched run after the patched run matches the first one bit for bit.
- A position before the changed token holds the same value in both runs, so
  patching it changes nothing.

The test also checks sites whose answer is known in advance. In the last layer,
patching the last position gives exactly the clean margin, and patching an
earlier position does nothing because no later step reads it. If only the last
token differs, patching the last position recovers the clean logits at every
layer.

## A small trained model

`stories260K` is a five-layer story model from the
[fixture list](parity.md). The SHA-256 of the local file matched that list.
Both pairs swap "girl" for "boy" and compare "she" with "he" as the next word.
The unpatched replay matched every logit bit and all controls passed
(GCC 16.2.0, strict profile).

| Site | "The girl was very happy because" | "Once there was a girl. One day" |
|---|---:|---:|
| Clean / corrupt margin | 2.990 / -3.188 | 4.257 / -1.981 |
| Layer 1, changed token | 0.059 | -0.113 |
| Layer 1, last token | -0.006 | -0.002 |
| Layer 3, changed token | 0.014 | -0.021 |
| Layer 3, last token | 0.033 | 0.015 |
| Layer 5, changed token | 0 | 0 |
| Layer 5, last token | 1 | 1 |

The swap flips the pronoun in both pairs, yet no single site in layers 1 or 3
recovers more than 6% of the gap. Layer 5 is exact by construction and explains
nothing. The swap changes three tokens in each prompt and only the first was
patched, so these runs do not show where the model carries gender.

SentencePiece models add their own leading space. Pass `she`, not `" she"`, or
both words start with the same token and the lab refuses the pair.

## Limits

- The default generated model has random weights. Its results test the tool and say
  nothing about how trained models work.
- A result applies to one pair, one site and one metric.
  [Zhang and Nanda, ICLR 2024](https://arxiv.org/abs/2309.16042) show that the
  choice of metric and corruption can change which sites look important.
- The replay supports dense llama, qwen2 and smollm3 blocks. It refuses mixture
  of experts, QK-norm, post-norm and YaRN models.
- It uses the scalar reference path and runs the prompt five times per site, so
  large models are slow.
- For a local model, the example uses the first token of each answer as target
  and foil. It stops with an error if the two prompts tokenize to different
  lengths.

The lab is a development tool. The `fortransformer` module does not export it,
and the normal forward path has no patching hook.

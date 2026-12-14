# 5. Cost: parameters, operations, bytes, roofline

Worked accounting on real files, the roofline that bounds generation speed, a cost model for the parallel plans, how the tolerance classes are set, and the benchmark metrics. Notation: [index](../math.md#notation).

The worked examples use the three parity fixtures. Hyperparameters and tensor tables were read from the files with `gguf-py` from the llama.cpp checkout at the pin; every total below was recomputed from the tensor table, and **the file-size identity holds for all three**: data offset plus the sum of tensor bytes equals the file size.

| | stories260K (F32) | stories15M (Q8_0) | stories15M (Q4_0) |
|---|---|---|---|
| $`L`$, $`d`$, $`H`$, $`H_{kv}`$, $`d_h`$ | 5, 64, 8, 4, 8 | 6, 288, 6, 6, 48 | same |
| $`d_{ff}`$, $`V`$, context | 172, 512, 2048 | 768, 32000, 128 | same |
| Output matrix | separate `output.weight` | separate, Q8_0 | separate, Q8_0 (embedding Q4_0) |
| Data offset + tensor bytes | $`14{,}176 + 1{,}171{,}200`$ | $`727{,}136 + 25{,}944{,}192`$ | $`727{,}136 + 18{,}350{,}208`$ |
| File size (bytes) | 1,185,376 | 26,671,328 | 19,077,344 |

## 5.1 Parameters

For a Llama-style layer, with $`H d_h`$ the query width and $`H_{kv}d_h`$ the key/value width,

```math
P_{\mathrm{layer}} = \underbrace{d\,Hd_h}_{W_q}+\underbrace{d\,H_{kv}d_h}_{W_k}+\underbrace{d\,H_{kv}d_h}_{W_v}+\underbrace{Hd_h\,d}_{W_o}+\underbrace{3\,d\,d_{ff}}_{W_{\mathrm{gate}},W_{\mathrm{up}},W_{\mathrm{down}}}+\underbrace{2d}_{\text{norm gains}},
\qquad
P = L\,P_{\mathrm{layer}} + V d\,(1+[\text{untied}]) + d .
```

Worked, stories260K: $`P_{\mathrm{layer}} = 4096+2048+2048+4096+33{,}024+128 = 45{,}440`$; $`5\times45{,}440=227{,}200`$; embedding $`32{,}768`$ and output $`32{,}768`$ (untied); final norm $`64`$. Total $`292{,}800`$. Worked, stories15M: $`P_{\mathrm{layer}}=331{,}776+663{,}552+576=995{,}904`$; $`6\times995{,}904=5{,}975{,}424`$; $`9{,}216{,}000\times2`$; $`288`$; total $`24{,}407{,}712`$. Both equal the element counts of the tensor tables (verified). Counting the output matrix once would give $`24{,}407{,}712-9{,}216{,}000=15{,}191{,}712`$, which matches the name "15M"; this file stores the output matrix separately, so it has 24.4 M elements, and the embedding and output matrices are 76% of them: **a small-model's cost is dominated by the vocabulary, not the layers.** Whether a file is tied is read from the tensor table (no `output.weight`), never assumed.

## 5.2 Operations per token

Each matrix-vector weight costs one multiply-add (two FLOPs). The embedding is a gather, so the matvec elements are $`M = L(P_{\mathrm{layer}}-2d) + Vd`$ (the output matrix), and attention at a context of $`t`$ positions adds $`2d_h t`$ for scores and $`2d_ht`$ for the mix per head per layer:

```math
F(t) = 2M + 4\,L\,H\,d_h\,t .
```

| | $`M`$ | $`2M`$ | $`4LHd_h`$ | crossover $`t^\ast = 2M/(4LHd_h)`$ |
|---|---|---|---|---|
| stories260K | 259,328 | 518,656 | 1,280 | 405 |
| stories15M | 15,187,968 | 30,375,936 | 6,912 | 4,394 |

Attention exceeds the weight work once $`t>t^\ast`$: for stories260K at its full context of 2048 attention is 83% of the FLOPs ($`2{,}621{,}440`$ of $`3{,}140{,}096`$), while stories15M, whose context is 128, never gets there. This crossover moves with width: it scales as $`P/(2Ld)`$, so a small model at a long context is an attention (KV cache) problem, and a large model a weights problem.

Exponentials: $`LHt`$ per token in the attention softmax and $`d_{ff}L`$ in SiLU; their cost is not a FLOP count but a library or polynomial call each, and is measured, not estimated.

## 5.3 Bytes per token

Generation reads every matvec weight and the norm gains once, one embedding row, and the KV cache of all attended positions, and writes one position:

```math
B(t) = \underbrace{\textstyle\sum_{\text{tensors}\ne\text{embedding}}\!\!\mathrm{bytes}}_{\text{weights read}} + \mathrm{bytes}(\text{one embedding row}) + 2LH_{kv}d_h\,b_{kv}\,(t+1),
```

with $`b_{kv}`$ the bytes per cache element (4 for F32, 2 for F16). For Q8_0 KV, replace $`d_h b_{kv}`$ with $`d_h + 2 \lceil d_h / 32 \rceil`$ bytes per head and position. Each partial block also needs a binary16 scale. For a tied model the embedding table *is* the output matrix and is read in full once. Block formats cost $`b/B`$ bytes per element: F32 4, Q8_0 $`34/32=1.0625`$, Q4_0 $`18/32=0.5625`$, Q4_K $`144/256=0.5625`$, Q5_K $`0.6875`$, Q6_K $`210/256=0.8203`$.

| Fixture | weights read (B) | KV bytes per position (F32) | $`t`$ | $`F(t)`$ | $`B(t)`$ (F32 cache) | intensity $`F/B`$ (FLOP/B) | tokens/s per GB/s of bandwidth |
|---|---|---|---|---|---|---|---|
| stories260K F32 | 1,040,384 | 1,280 | 128 | 682,496 | 1,205,504 | 0.57 | 830 |
| stories260K F32 | 1,040,384 | 1,280 | 2048 | 3,140,096 | 3,663,104 | 0.86 | 273 |
| stories15M Q8_0 | 16,152,498 | 13,824 | 128 | 31,260,672 | 17,935,794 | 1.74 | 55.8 |
| stories15M Q4_0 | 13,166,370 | 13,824 | 128 | 31,260,672 | 14,949,666 | 2.09 | 66.9 |

For stories260K at 2048 positions the KV read (2,622,720 B, 72% of the total) is larger than all of the weights (1,040,384 B); that makes cache quantization (llama.cpp supports quantized caches) a first-order lever for small models at long context, not an afterthought.

## 5.4 Roofline

The attainable rate of a kernel is bounded by

```math
P \;\le\; \min\bigl(P_{\mathrm{peak}},\; I\cdot B_{\mathrm{mem}}\bigr),\qquad I=\frac{\text{FLOP}}{\text{bytes moved}},
```

with $`B_{\mathrm{mem}}`$ the sustained memory bandwidth and the ridge point $`P_{\mathrm{peak}}/B_{\mathrm{mem}}`$ separating bandwidth-bound from compute-bound kernels (Williams, Waterman and Patterson, "Roofline", *Commun. ACM* 52(4), 2009).

**Generation is bandwidth-bound.** A matvec with $`\beta`$ bytes per weight has $`I=2/\beta`$: 0.5 for F32, 1.88 for Q8_0, 3.56 for Q4_0 and Q4_K, 2.44 for Q6_K. These are expected to sit far below the ridge point of current CPUs; **the ridge point is measured** per machine with the Fortran probes of [section 5.7](#57-benchmark-metrics-k18), not assumed. Then

```math
\text{tokens/s} \;\le\; \frac{B_{\mathrm{mem}}}{B(t)} ,
```

and the engine's quality is the **achieved bandwidth fraction** $`\mathrm{tg}\cdot B(t)/B_{\mathrm{mem}}`$, reported next to every speed number. The last column of the table above is this bound per GB/s of bandwidth.

**Prompt processing is compute-bound.** A prompt of $`T`$ tokens multiplies each weight matrix by $`T`$ vectors at once: $`I\approx 2T/\beta`$ (the weights are reused $`T`$ times), so past a modest $`T`$ the limit is arithmetic throughput and the technique is blocking for cache and registers so a loaded weight is reused across tokens (Wave 8). For Q4_0 and $`T=64`$ the intensity is about 228 FLOP/B.

**Small-model overheads.** A token needs $`7L+1`$ matvecs (36 for stories260K, 43 for stories15M). If each parallel region costs $`t_f`$ of fork and synchronization, the per-token overhead is $`(7L+1)\,t_f`$, which stops being negligible when a token takes only milliseconds; this is the quantity the Wave 9 spike measures for `do concurrent` per compiler.

## 5.5 Tolerance classes and how they are set

Every class is derived from [chapter 1](01-numbers.md) or fixed by a stated measurement rule; none is a number picked by eye.

| Class | Gate | Source |
|---|---|---|
| **T0** | bit-identical to llama.cpp's reference build, every element | integer and exactly rounded operations; confirmed per kernel against the Linux x86-64 R2 build ([#7](https://github.com/pueo-labs/fortransformer/issues/7), [docs/parity.md](../parity.md) section 7) |
| **T1** | bit-identical when both link the same libm; otherwise within $`\epsilon_1+\epsilon_2`$ ulp, where $`\epsilon_i`$ are the two implementations' maximum errors. Libm `expf` against ggml's vector `expf`: $`0.5+1.95=2.5`$ ulp ([section 1.6](01-numbers.md#16-exp)). On x86-64 R2, `silu`, `swiglu` and `softmax` run non-FMA SSE2 `ggml_v_expf` on blocks of 4 and libm `expf` on the tail, so the Fortran reference path implements that SSE2 polynomial in standard Fortran to stay T0 on blocks of 4 and T1 (bitwise with same libm) on the tail | exp, sin, cos, pow; softmax and SiLU bounds in sections 3.5 and 3.7 |
| **T2** | optimized path against reference path, per output element: $`\lvert\hat y_\omega-\hat y_{\mathrm{ref}}\rvert\le(\gamma_{m_\omega}+2u+\gamma^{(64)}_n)\,S`$ (section 1.2); quantized dots with $`n`$ replaced by the block count (section 2.4). A violation is a bug. A separate **regression threshold** at a stated multiple of the first observed ratio catches slow drift | dot-product theorem |
| **T3** | end to end: $`\lVert z^{\mathrm{ours}}_t-z^{\mathrm{ref}}_t\rVert_\infty\le\varepsilon_{T3}`$ at every position under teacher forcing, with $`\varepsilon_{T3}`$ the largest value observed between the reference path and the optimized path on the fixture corpus, times a factor stated before the run (default 2). Greedy agreement then follows by the flip lemma ([section 4.1](04-decoding.md#41-logits-softmax-and-greedy-decoding)); top-1 and KL are reported | measurement rule; GPU limits are a stated multiple of the measured CPU $`\varepsilon_{T3}`$ |

The measurement rule for $`\varepsilon_{T3}`$ is circular only if the reference path is itself wrong, which is why the reference path is held to T0 against llama.cpp's generic x86-64 R2 build first. With the reference path reproducing the non-FMA SSE2 `ggml_v_expf` block-of-4 + 4-lane softmax reduction and matching libm on RoPE and scalar tails, the full F32 forward pass on x86-64 R2 has no operation outside T0 and T1 and can reach $`\varepsilon_{T3}=0`$, where every greedy disagreement is a bug.

## 5.6 Cost model for the parallel plans

**`do concurrent` over outputs.** Each output element is computed by exactly one iteration in a fixed order, so **the result is identical for every thread count**: determinism is a property of the decomposition, not of the runtime. The per-matvec work is $`W=2n_{\mathrm{in}}n_{\mathrm{out}}`$ FLOP, or $`\beta n_{\mathrm{in}}n_{\mathrm{out}}`$ bytes; with $`P`$ workers and a region overhead $`t_f`$,

```math
T(P) \approx \frac{T_1}{P} + t_f,\qquad \text{profitable iff } T_1\left(1-\tfrac1P\right) > t_f ,
```

so a 288-output matvec of a small model may be slower in parallel than serially. The remedy is to widen the region (all of $`W_q,W_k,W_v`$ as one index space) rather than to assume a fork is free; $`t_f`$ is measured per compiler. Fortran 2023's `reduce` locality specifier is avoided for any sum that must be deterministic, because the combination order is unspecified; partial sums go into an array indexed by a fixed block number and are combined afterwards in a fixed order.

**Coarray tensor parallelism** (Megatron-style, Shoeybi et al., [arXiv:1909.08053](https://arxiv.org/abs/1909.08053)): split $`W_q,W_k,W_v,W_{\mathrm{gate}},W_{\mathrm{up}}`$ by output rows (no communication), $`W_o`$ and $`W_{\mathrm{down}}`$ by input columns, and combine the partial sums with one all-reduce after attention and one after the feed-forward block. That is $`2L`$ all-reduces of $`d`$ numbers per token (10 for stories260K, 12 for stories15M). With an all-reduce latency $`\alpha`$ and volume term $`\beta_c`$,

```math
t_{\mathrm{comm}} \approx 2L\,\bigl(\alpha + \beta_c\,4d\bigr),
```

so for small models the latency term dominates and coarrays are expected to lose to `do concurrent` on one machine, while for large models per-token compute grows as $`d^2`$ and the fixed latency does not. The standard does not specify the combination order of `co_sum`, so the deterministic variant gathers the partial sums into a coarray buffer and adds them in image order on every image. Both claims are hypotheses to be measured in the Wave 9 spike ([#9](https://github.com/pueo-labs/fortransformer/issues/9)).

## 5.7 Benchmark metrics (K18)

**Definitions**, the same as `llama-bench`: `pp<N>` is prompt processing of $`N`$ tokens and `tg<M>` is generation of $`M`$ tokens, in tokens per second. For each repetition the rate is $`10^9\,n_{\mathrm{tokens}}/t_{\mathrm{ns}}`$, and the report is the mean of the repetition rates and their *sample* standard deviation (divisor $`n-1`$): `tools/llama-bench/llama-bench.cpp:1543-1545` for the rates, `:110-117` for the deviation, defaults `pp512`, `tg128` and 5 repetitions at `:387-388`, `:417`, and the `mean ± stdev` print at `:2058-2070`. The mean of rates is not total tokens over total time; both are reported only if labeled.

**Added by this project:** cold load time and peak resident memory separately; the share of llama.cpp's rate on the same machine and file; **achieved bytes per second** $`=\mathrm{tg}\cdot B(t)`$ and its **fraction of measured bandwidth**; arithmetic intensity $`F(t)/B(t)`$; and the parity status of the row.

**Measuring bandwidth in Fortran.** A copy loop and a triad loop $`a=b+\alpha c`$ over arrays several times the last-level cache, best of several repetitions, with the byte count $`2\cdot8`$ or $`3\cdot8`$ per element for `real64` arrays; the probe is hand-written. As a sanity check, no engine's measured $`\mathrm{tg}\cdot B(t)`$ may exceed the probe's rate by more than the probe's own spread.

**Clock.** `system_clock` with `count_rate` as `int64`; a zero or negative difference aborts the row; warm-up passes are excluded and counted; timer resolution is recorded; rows with fewer than 5 repetitions are not published. A row without a parity status is rejected by the table writer.

**GPU rows** additionally record the memory mode (`managed`, `unified`, `separate`, `HSA_XNACK`), whether weights were resident, and whether the first call included a copy; `pp` and `tg` exclude the load.

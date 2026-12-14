# Prefill tile width on a single CPU thread

Keep the default ceiling of 64. At 67 tokens, 32 gave the fastest mean for Q8_0
and 8 for Q4_K_M, but neither consistently improved latency across both lengths
and models. The clearest win is memory. For 11 tokens the principal temporary
arrays use 905,168 bytes instead of 5,229,120 bytes.
The implementation now allocates only min(width, prompt length) columns.

## Protocol

[Source](../example/prefill_sweep.f90), revision `c500751`, Windows x86_64 on a
Ryzen 9 5950X, gfortran 16.2.0, fpm 0.14, reference flags (-O2, no contraction),
one CPU thread with `use_par=.true.`, F32 KV, same model instance and token IDs
(modulo the vocabulary, 17i+3 starting at i=1). The 67-token prompt extends
the 11-token prompt. Model SHA-256 values match the [parity registry](parity.md).

```sh
fpm run --example prefill_sweep --profile reference -- Qwen3-0.6B-Q8_0.gguf
fpm run --example prefill_sweep --profile reference -- Qwen3-0.6B-Q4_K_M.gguf
```

Width 1 forces sequential forward with a single final projection. Other widths
use the same batched path with a bounded tile argument. All 48 runs matched
the width-64 control bit for bit on the full last logit vector and both complete
active KV tensors. This is CPU path parity. It establishes neither GPU parity
nor a new oracle comparison. The test suite also compares optimized and
parallel composition with sequential forward on the small offline models.

First is the first call per shape, after loading, with reset KV. The following
two warm calls also start with empty KV. No cache flush, cold disk timing or
thread pinning. Times are milliseconds inside the process from IDs to logits.
First token includes the greedy scan, averaged across the two warm calls.
Rates use mean warm prefill time. Other jobs shared the host during portions
of the sweep. Two repeats cannot resolve small effects.

| Model | Tokens | Width | Modeled GB | Scratch B | Packing B | First | Warm pair | First token | tok/s | ID |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 11 | 64 | 0.633 | 905168 | 80784 | 571.7 | 570.2, 598.2 | 584.3 | 18.83 | 198 |
| Q8_0 | 11 | 1 | 5.313 | 0 | 0 | 1108.9 | 1056.8, 1050.9 | 1054.0 | 10.44 | 198 |
| Q8_0 | 11 | 8 | 1.101 | 658304 | 58752 | 590.1 | 614.1, 722.7 | 668.5 | 16.46 | 198 |
| Q8_0 | 11 | 32 | 0.633 | 905168 | 80784 | 619.0 | 612.7, 615.9 | 614.4 | 17.91 | 198 |
| Q8_0 | 67 | 64 | 1.101 | 5495808 | 470016 | 3635.8 | 3537.4, 3536.7 | 3537.2 | 18.94 | 198 |
| Q8_0 | 67 | 1 | 31.516 | 0 | 0 | 6505.0 | 6392.7, 5650.2 | 6021.5 | 11.13 | 198 |
| Q8_0 | 67 | 8 | 4.377 | 686976 | 58752 | 3030.3 | 3563.1, 3582.8 | 3573.0 | 18.75 | 198 |
| Q8_0 | 67 | 32 | 1.569 | 2747904 | 235008 | 3439.2 | 3359.2, 3516.0 | 3437.7 | 19.49 | 198 |
| Q4_K_M | 11 | 64 | 0.390 | 905168 | 80784 | 1401.9 | 1186.9, 1346.8 | 1266.9 | 8.68 | 220 |
| Q4_K_M | 11 | 1 | 3.019 | 0 | 0 | 1766.1 | 1946.9, 1983.3 | 1965.1 | 5.60 | 220 |
| Q4_K_M | 11 | 8 | 0.653 | 658304 | 58752 | 1486.3 | 1460.3, 1508.6 | 1484.5 | 7.41 | 220 |
| Q4_K_M | 11 | 32 | 0.390 | 905168 | 80784 | 1470.4 | 1401.3, 1483.3 | 1442.4 | 7.63 | 220 |
| Q4_K_M | 67 | 64 | 0.653 | 5495808 | 470016 | 8042.1 | 8105.5, 8214.2 | 8160.0 | 8.21 | 198 |
| Q4_K_M | 67 | 1 | 17.740 | 0 | 0 | 12824.6 | 11305.9, 11425.8 | 11365.9 | 5.89 | 198 |
| Q4_K_M | 67 | 8 | 2.493 | 686976 | 58752 | 8605.7 | 8195.5, 7242.2 | 7718.9 | 8.68 | 198 |
| Q4_K_M | 67 | 32 | 0.916 | 2747904 | 235008 | 8264.1 | 8534.3, 8458.4 | 8496.4 | 7.89 | 198 |

## What the byte model measures

Count one logical visit per chunk to the seven packed projection arrays per
layer, plus one final head. Q8_0 uses 467,927,040 and 165,306,368 bytes
respectively. Q4_K_M uses 262,864,896 and 127,626,240. This is an algorithmic
estimate. It excludes embedding gathers, normalization, KV traffic, caching,
writeback, allocator overhead and thread-private arrays. Scratch counts the
additional batched buffers including attention work and both activation packs.
Packing is a subset. The scalar path reuses the persistent workspace. No DRAM
counters were sampled. The [IO-aware attention analysis](https://arxiv.org/abs/2205.14135)
motivates measuring movement separately from arithmetic. Its GPU bounds do
not predict these CPU times.

For the first query projection, 11 activation columns and 20 repeats, time
including packing versus reusing the same packed input was 2.4243 vs 2.3503 ms
(Q8_0) and 6.5089 vs 4.4065 ms (Q4_K). Consumed outputs matched. The fixed
order and cache effects preclude attributing the entire difference to packing.

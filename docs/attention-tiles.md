# Attention over longer contexts

On Gorgon Halo the largest gain came from changing the order of
memory access. With 512 input tokens and an F32 cache the native
CPU build processed the prompt twice as fast. With F16 it gained
24%. Four-token prompt rates changed little.

## Why it works

For one query head and channel i the output is a sum over key
positions t of attention probability p(t) times V(i,h,t). Fortran
stores the first index contiguously. The old loop finished one
channel before starting the next. On MCP Dispatch, advancing one
position at a time for a single channel crosses 128 channels and
8 KV heads, a stride of 4096 bytes for F32. The revised parallel
kernels accumulate 32 neighboring channels together as they visit
each position. Q8 shares one scale across exactly these 32 channels.
Each concurrent head or head/query pair owns 256 bytes of binary64
accumulators. The final group can be short.

Each term is still a binary32 product, converted to binary64 for
addition in ascending position order. Each lane rounds to binary32
once at the end. Neither the causal mask nor the sliding window,
score reduction, softmax, cache format or reference kernel changed.
The cache remains request-local. No new allocation grows with context.

A temporary build timed the batched attention calls with
`system_clock`, accumulating across layers and tiles. At 512 tokens
with F16 KV, median attention dropped from 1058 to 581 ms. Gate and
up projections together took 713 ms in the original build and 705 ms
in the revised one. Down projection including activation conversion
took about 315 and 311 ms. This redirects further work to projections.
These stage clocks were removed for the full comparison below.

## Before and after

Same [host flags and CPU affinity](inference-comparison.md#reproduction)
on the Ryzen AI Max+ PRO 495, MCP Dispatch 1.7B Q4_K_M,
16 threads pinned to logical CPUs 0 through 15, context 1024.
Before is `7226e31`. After uses the 1.2.0 parallel attention kernels.
Each cell gives tokens/s from the median of three elapsed times after
a discarded warmup. [All 54 timings](attention-tiles.csv) are in run
order. Build order alternated by row. The host was shared and the
shortest measurements are sensitive to scheduling.

| KV | Input | Prompt before | Prompt after | Decode before | Decode after |
|---|---:|---:|---:|---:|---:|
| F32 | 512 | 134.23 | 270.62 | 32.13 | 64.19 |
| F32 | 64 | 283.79 | 309.59 | 75.45 | 80.41 |
| F32 | 4 | 215.05 | 215.26 | 80.71 | 83.62 |
| F16 | 512 | 185.65 | 229.95 | 53.30 | 64.57 |
| F16 | 64 | 273.75 | 288.67 | 77.41 | 79.83 |
| F16 | 4 | 207.50 | 211.55 | 81.17 | 82.79 |
| Q8 | 512 | 199.48 | 253.75 | 63.08 | 68.94 |
| Q8 | 64 | 272.31 | 291.95 | 79.55 | 81.29 |
| Q8 | 4 | 204.57 | 205.26 | 81.93 | 83.44 |

For each pair the warmup recorded all 151,936 binary32 logits and
one int32 ID after prefill and after each of 128 subsequent steps.
All **176,397,696 logits and 1,161 IDs** matched byte for byte
within their respective cache types. The three timed runs checked
all generated IDs against warmup. Different KV precisions can produce
different answers. This result does not establish a GPU speedup.

The [original service trial](runtime-trial.md) used the earlier build.
Replaying its 36 requests on this revision with F16 KV gave 443.47 ms
median fresh and 76.15 ms with prefix reuse (previously 483.77 and
83.84 ms). All 72 decisions stayed unchanged, including ten wrong
calls and two misses per pass. The earlier llama.cpp and Ollama
prefix medians were still much faster at about 36 ms each.

## One-token decode with grouped queries

With grouped-query attention several query heads share one K and V head. The
F16 decode path used to convert the same cached rows once for each query head.
It now handles up to four of those heads together and converts each row once.
Every head keeps its own sums in the original order, so results are
bit-identical.

The new path runs only for an F16 cache when at least eight tasks remain to
share between threads. On shapes with 16 query and 8 KV heads, and with 32 and
8, it was between 1.1x and 4.0x faster in every run at 1, 8 and 16 threads on
a Ryzen 9 5950X. F32 and Q8 versions gained up to about 4x on one thread but
fell to 0.44x at 16 threads, because fewer and larger tasks balance poorly.
They were not kept. GPU speed was not measured. In a
[whole-model run](inference-comparison.md#whole-models-before-and-after-140)
after 512 tokens, four-thread F16 decode rose from 11.7 to 14.8 tokens/s, while
F32 decode, which keeps the old attention kernel, stayed at about 12.

## Reproduction and boundary checks

Use [measure_routing](../example/measure_routing.f90) from the new
revision with each library. Use the same [model and native build
command](runtime-trial.md#reproduction). Append `--long --prefix 512`,
then replace 512 with 64 and 4. Use `--kv-f32` for F32, omit the KV
flag for F16, or use `--kv-q8` for Q8. Each group of four prompt IDs
encodes a space and a three-digit number, starting at 100. The driver
checks the input count. The first ID is sampled from prefill, leaving
128 additional forward passes. Decode time includes finiteness checks
and greedy selection. To repeat the byte comparison, open a fresh
unformatted stream and add `if (rep==0) write(unit) ws%logits,generated(m)`
immediately after greedy selection in the continuation loop. Compare
the resulting 78,399,492 bytes per configuration.

The scalar reference tests cover head widths 1, 16, 31, 32, 33, 63,
64, 65, 128 and 129, including distinct Q8 scales per block, partial
tiles, a nonzero prompt offset and a five-position sliding window.
The [mandatory Radeon build](gorgon-halo.md#110-release-check) passed
the same ten selected test programs on the revised kernels, including
the expanded bit comparisons in `test_par_dc`. This covers the generated
device build. Some tests execute only host code.
The offline driver also checks the minimum context for the short Q8
continuation and rejects conflicting cache choices.

Run `fpm run --profile reference --example measure_projection` for a
separate synthetic Q4_K and Q6_K test. It now times Q8_K activation
packing and projection separately at widths 1, 3, 4, 7, 15, 16, 31,
63, 64 and 65. The last uses a 64-column tile and a one-column tail.
Every row and column must match a separate matrix-vector product bit
for bit on every repetition. The Windows gfortran reference build
and native 16-thread amdflang build passed. Median times at 64 columns
on the AMD machine were 0.077 ms packing and 1.572 ms projection for
Q4_K, and 0.235 ms packing and 0.750 ms projection for Q6_K.
The two projections use different input widths. Use these as separate
baselines for [further CPU work](https://github.com/pueo-labs/fortransformer/issues/95).

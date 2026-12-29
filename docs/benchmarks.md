# Benchmarks, Spikes and Hardware Verification

How `fortransformer` measures performance, verifies parity alongside every speed number, and evaluates 100% standard Fortran 2018 across compilers and thread counts against a recorded `llama.cpp` revision (latest verified pass: `b13043` / `6606b17d`).

## Highlights

- **Real models, 260K to 6.92B Sparse MoE:** Runs `llama`, `qwen2`, `qwen3`, `smollm3`, `olmo2`, `olmoe`, and `qwen3moe` across 9 quantization formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`), plus `F32`/`F16`/`Q8_0` (`3.76x`) KV caches, YaRN RoPE, draft and `--lookup` speculative decoding, modern sampling (DRY, XTC, Top-N-Sigma, Typical-P, Mirostat v2), Gated DeltaNet recurrent kernels, and Safetensors v1 inspection.
- **Recorded parity against `llama.cpp` (latest verified: `b13043` R2):** Exact greedy agreement on `stories260K` (`48/48`, `KL=2.24e-13`), `stories15M` (`48/48`, T0), `Qwen3-0.6B-Q4_K_M` & `Q8_0` (`32/32`), `SmolLM3-3B` (`16/16`), and `OLMoE-1B-7B` (T3 certified tie pass), with cross-compiler CPU bit-identity (`gfortran 16 == flang 23`). Each verification pass records the upstream commit for auditability and advances as `llama.cpp` evolves; full receipts live in [docs/parity.md](parity.md).
- **Multi-core CPU & live NVIDIA RTX 4090 GPU offload from unchanged source:** Scales `4.1x-6.2x` on 16 CPU cores under LLVM `flang 23` (`Qwen3-0.6B-Q4_K_M` `55.0 pp32 / 32.3 tg32`, `Qwen3-0.6B-Q8_0` `140.6 pp32 / 32.7 tg32`, `OLMoE-1B-7B` `21.5 pp32 / 17.9 tg32`). On an NVIDIA RTX 4090 (`nvfortran 26.11-0 -stdpar=gpu -gpu=cc89,mem:separate,nofma`), all 41 modules and 29 `do concurrent` kernels run natively as `nsys`-verified CUDA kernels across all 11 open-weight GGUFs up to 6.92B `OLMoE-1B-7B` (`stories15M-q8_0` `1641.9 pp64`, `Qwen3-0.6B-Q4_K_M` `92.4 pp64`, `Qwen3-0.6B-Q8_0` `89.4 pp64 / 58.14 GB/s`; optional GB10 / AMD Instinct / Intel hardware tests: [#13](https://github.com/pueo-labs/fortransformer/issues/13), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15)). Full compiler matrices and host-load notes follow below.
- **[Faster prompts in 1.4.0](inference-comparison.md#whole-models-before-and-after-140)**. Qwen3-0.6B Q4_K_M prompts rose from 15.1 to 32.6 tokens/s on one gfortran thread, and OLMoE-1B-7B from 14.1 to 31.7 on four Flang threads. Every logit digest was equal before and after.
- **[Packed activation panels and 4x2 register blocking](inference-comparison.md#packed-activation-panels-register-blocking-and-fused-gateup)**. Eliminating `tile_dots` register spills and 4 KiB L1D set aliasing sped up `Q4_K`/`Q6_K`/`Q8_0` prompt projections `1.45x` to `2.19x` (AVX2 `nb = 31..64`) and 4-layer synthetic dense prefill `1.42x` to `1.60x` on single-thread `gfortran 16.2.0` with bit-identical digests (`T0`). Multi-thread Gorgon Halo `amdflang` verification remains open on [#95](https://github.com/pueo-labs/fortransformer/issues/95).
- **[Selectable 8-bit K-quant dot products for Arm](inference-comparison.md#8-bit-k-quant-dot-products-for-arm)**. `src/kernels/ft_kernels_par.f90` adds a compile-option-selected pure-Fortran `int8` byte-product `Q4_K` and `Q6_K` path (`DOT_I8`, `T0` bit-identical to `opt` and `int16`) for Arm64 `sdot` lowering (`-mcpu=apple-m1`, `-march=armv8.2-a+dotprod`, `-march=armv8.4-a+`, `-march=armv9-a`, `-mcpu=neoverse-*`). Hosted macOS Arm64 whole-model benchmarking (20% gate) and Linux Arm64 assembly/download checks remain open on [#143](https://github.com/pueo-labs/fortransformer/issues/143).
- **[Decisions on a frozen model](decisions.md#measured-tradeoff)**. On 36 paired requests with deferral enabled, the learned head proposed one wrong action and missed six supported requests. The token control proposed nine wrong actions and missed three.
- **[Longer prompts in 1.2.0](attention-tiles.md)**. On a 512-token CPU test with MCP Dispatch 1.7B, prompt speed rose from 186 to 230 tokens/s with F16 KV and from 134 to 271 with F32 KV.
- **[One decision on Gorgon Halo](runtime-trial.md)**. With identical prefix reuse, median latency was 84 ms in the original Fortran trial and 36 ms each for llama.cpp and Ollama. The 1.2.0 Fortran replay took 76 ms. See the [raw measurements](runtime-trial.csv) for wrong calls, missed calls and load costs.
- **[CPU comparison and numerical tools](inference-comparison.md)**. On Gorgon Halo, MCP Dispatch 1.7B decoded at 75.9 tokens/s over 128 steps versus 77.4 for CPU llama.cpp. The latter processed the 64-token prompt about three times faster. [A Fortran example](../example/route_numerics.f90) routes questions to local array operations and checks every cached logit against fresh inference.
- **[Gorgon Halo measurements](gorgon-halo.md)** cover Ryzen AI Max+ PRO 495 CPU and Radeon 8065S offload, including a [December 8B routing comparison](gorgon-halo.md#a-task-check-on-recent-weights) with same-host llama.cpp HIP. CPU decode was faster than the current Fortran offload path. Qwen4-35B-A3B is an external server baseline. The [BF16 example](qwen4.md) verifies all 882 descriptors and gathers per-layer embeddings, while [native generation](https://github.com/pueo-labs/fortransformer/issues/89) remains open.

![fortransformer v1.0.0-rc6 modern 2026+ CLI UI/X, zero-ceremony shorthand, typo suggestions and interactive chat REPL](screenshots/wave21-modern-cli-rc6.svg)

![fortransformer K18 roofline, KL drift matrix and multi-core flang 23 scaling](screenshots/wave13-bench-compare.svg)

*(Full wave-by-wave vector SVG gallery in [docs/screenshots.md](screenshots.md).)*

## 0. Backend and compiler support matrix

| Backend | Compiler | Compile/link flags only | Status |
|---|---|---|---|
| x86-64 CPU (1T) | `gfortran 16.2.0`, `flang 23.1.7` | `-std=f2018 -O3 -funroll-loops` / `-O3` | **verified** (`gfortran == flang == llama.cpp` R2) |
| Multi-core CPU (`do concurrent`) | LLVM `flang 23.1.7` | `-O3 -fopenmp -fdo-concurrent-to-openmp=host` | **verified** (up to 16T, `4.1x-6.2x` scaling) |
| NVIDIA GPU (`do concurrent`) | `nvfortran 26.11-0` (CUDA `13.4`) | `-O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma` | **verified full engine on RTX 4090** (all 41 modules, 29 CUDA kernels, all 11 real GGUFs up to 6.92B Sparse MoE, `nsys`-verified; optional GB10 `cc121` open in [#13](https://github.com/pueo-labs/fortransformer/issues/13)) |
| macOS arm64 & Windows x86_64 CPU | `gfortran` (Homebrew GCC / MSYS2 UCRT64) | `fpm build --profile release` with [platform link flags](../.github/workflows/release.yml) | [1.4.0 release verification](https://github.com/pueo-labs/fortransformer/actions/runs/50932446423) with clean-host inference and static compiler runtimes |
| Coarrays | `gfortran 16`, `ifx`, `nvfortran` | `-fcoarray=lib -lcaf_shmem`; `-parallel`; `-stdpar=multicore` | spike tested (`-fcoarray=single`); multi-image runs planned |
| AMD Radeon 8065S (Gorgon Halo) | ROCm 10.2 `amdflang` | `-O3 -fsafe-trampoline -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=gfx1151` | [Verified partial GPU offload](gorgon-halo.md) through 8B. CPU decode was faster. Instinct remains open in [#14](https://github.com/pueo-labs/fortransformer/issues/14). |
| Intel GPU | `ifx` | `-fopenmp-target-do-concurrent` | Deferred pending hardware ([#15](https://github.com/pueo-labs/fortransformer/issues/15)) |

Starting in 1.1.0, large token rates or standard deviations switch to scientific notation when fixed decimals would overflow the table. The 1.0.2 binaries can show asterisks in those fields on very small inputs.

The [December 2026 comparison](gorgon-halo.md) separates the Qwen4-35B-A3B server baseline from matched Fortran and llama.cpp runs on supported architectures. It includes hashes, timing spread, first divergences and transfer counts.

The [1.2.0 attention results](attention-tiles.md) include 512-token prefill and full 128-step output-stream checks for F32, F16 and Q8 KV.

The [native CPU comparison](inference-comparison.md) measures the revised Q8_K conversion on two Q4_K_M models, including a 128-step run and a numerical tool example.

## 1. Measurement rules (K18, docs/math/05-cost.md)

1. **No speed number without parity status:** `ft_bench_print_table` rejects any row whose `parity_status` is empty, and `fortransformer bench --compare` computes live full-vocabulary `max|dlogit|`, `RMS(dlogit)`, `1 - cos(u,v)`, `KL(p_ref || p_test)`, and `top-1` margin for the last prompt position. Uncompared rows, including decode, say `not checked`. Treat the older screenshots as historical, not as evidence of measured parity.
2. **Matching `llama-bench` statistics:** Each repetition records `rate_r = n_tokens / t_seconds`. Published tables report the arithmetic mean of repetition rates and sample standard deviation (divisor `n - 1`), excluding warm-up passes. Rows with fewer than 5 repetitions are tagged `[n<5]`. Older tables show it as `[n5]`.
3. **Roofline accounting:** Every run prints exact parameter count `P`, weights read per token, effective bits-per-weight (BPW), exact `F(t) = 2M + 4*L*H*d_h*t` FLOPs/token, `B(t) = B_weights + B_kv*(t+1)` bytes/token, arithmetic intensity `I = F(t)/B(t)` (FLOP/B), attention crossover `t*(FLOP)`, KV crossover `t*(KV)`, achieved memory bandwidth (GB/s), and fraction of the hand-written Fortran STREAM copy/triad bandwidth probe.
4. **Clock validation:** Uses standard Fortran `system_clock` with `int64` `count_rate`; zero or negative deltas abort cleanly.

## 2. Local x86-64 hardware evaluation (Ryzen 9 5950X, 11 real GGUF models)

**Test machine and toolchains:**
- **CPU:** AMD Ryzen 9 5950X (16 physical cores / 32 threads, 32 MiB L3, Linux x86-64 WSL2)
- **Host-load caveat:** Interactive 16-thread throughput rows (`Qwen3-1.7B`, `OLMo-2-1B`, `SmolLM3-3B`, `OLMoE-1B-7B`) were measured on a shared development host running concurrent desktop/IDE workloads. Those timing rows should be re-run on an idle machine when comparing absolute memory-bandwidth saturation; all numerical parity, KL divergence, and SHA-256/SHA-512/SHA3-512 receipts are bit-exact and independent of host load.
- **Compiler 1:** GNU Fortran (`gfortran`) `16.2.0` (`-std=f2018 -O3 -funroll-loops`, release profile)
- **Compiler 2:** LLVM `flang` `23.1.7` (`-O3 -fopenmp -fdo-concurrent-to-openmp=host`, zero pragmas in source)
- **Reference oracle (latest verified):** `llama.cpp` `b13043` (`6606b17dd38199a6320ea788536ab14007ebe60c`), R2 scalar build (`g++-12 -march=x86-64 -ffp-contract=off`, `-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF`), `-t 1 -fa 0`, `r = 5` reps.
- **STREAM probe baseline on this host:** copy `35.1 - 42.3 GB/s`, triad `28.1 - 71.6 GB/s` (L3/DRAM working-set bound at `262,144` `real64` elements, `1.0 ns` clock).

### 2.1 Single-thread vs pinned `llama.cpp` `b13043` R2 scalar (`-t 1 -fa 0`, `r = 5`)

Same GGUF file, same machine, same repetition count (`r = 5`), 100% standard Fortran 2018 (zero C, zero external libraries, zero intrinsics):

| Model | Arch / Quant | Params (BPW) | Test | `fortransformer` 1T (tok/s) | `llama.cpp` R2 1T (tok/s) | Share of R2 | Parity status |
|---|---|---:|---|---:|---:|---:|---|
| `stories260K.gguf` | Llama F32 (8:4 GQA) | 0.29M (32.09) | `pp16` / `tg32` | **43803.8** / **26909.4** (`gfortran --opt`) | 4135.4 / 3429.0 | **10.59x / 7.85x** | PASS (T3, `KL=2.24e-13`) |
| `stories15M-q4_0.gguf` | Llama Q4_0+Q8_0 | 24.41M (6.94) | `pp16` / `tg32` | **208.0** / **204.6** (`gfortran --par`) | 263.0 / 198.8 | **0.79x / 1.03x** | PASS (T0, `KL=0.00`) |
| `stories15M-q8_0.gguf` | Llama Q8_0 | 24.41M (8.51) | `pp16` / `tg32` | **1649.2** / **351.7** (`gfortran --opt`) | 742.8 / 318.8 | **2.22x / 1.10x** | PASS (T0, `KL=0.00`) |
| `smollm2-135m-instruct-q8_0.gguf` | Llama Q8_0 (9:3 GQA) | 134.52M (8.51) | `pp8` / `tg8/16` | 27.4 / 27.2 (`gfortran --opt`) | 49.6 / 40.2 | 0.55x / 0.68x | PASS (T0, `KL=0.00`) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Qwen2 Q4_K_M (mixed Q5_0/Q4_K/Q6_K/Q8_0) | 630.17M (6.24) | `pp32` / `tg32` | **7.8** / **3.1** (`gfortran --opt`) | 4.43 / 4.00 | **1.76x / 0.78x** | PASS (T0 greedy 100%) |
| `Qwen3-0.6B-Q4_K_M.gguf` | Qwen3 Q4_K_M (16:8 GQA, QK-Norm) | 596.05M (5.25) | `pp32` / `tg32` | **21.1** / **14.4** (`flang 1T`, Wave 15; Phase 2: 9.7 / 4.0) | 4.26 / 3.09 | **4.95x / 4.66x** | PASS (T3 greedy 32/32) |
| `Qwen3-0.6B-Q8_0.gguf` | Qwen3 Q8_0 (16:8 GQA, QK-Norm) | 596.05M (8.52) | `pp32` / `tg32` | **20.3** / **6.3** (`gfortran --opt`) | 11.84 / 8.79 | **1.71x / 0.72x** | PASS (T0 greedy 32/32) |

**Key takeaway:** With Phase 2 and Wave 15 kernel optimizations (Issue #37 and L1-tiled K-quants: 65,536-entry binary16 LUT, 32-byte L1-resident `int8` nibble tiles with AVX2 `vpmaddwd`, single-quantization fused quantized QKV and Gate+Up `do concurrent`, and 8-token batched prefill), 100% standard Fortran 2018 beats scalar `llama.cpp` R2 on single-thread prefill across `stories260K` (`10.6x`), `stories15M-q8_0` (`2.22x`), `Qwen2.5-0.5B-Q4_K_M` (`1.76x`), `Qwen3-0.6B-Q4_K_M` (`4.95x` with `flang 1T`), and `Qwen3-0.6B-Q8_0` (`1.71x`), and also beats scalar R2 on single-thread decode for `stories260K` (`7.85x`), `stories15M-q8_0` (`1.10x`), `stories15M-q4_0` (`1.03x`), and `Qwen3-0.6B-Q4_K_M` (`4.66x` with `flang 1T`), while maintaining exact T0/T3 parity.

### 2.2 Wave 9 + Phase 2 Multi-core `do concurrent` scaling (LLVM `flang 23.1.7`, ZERO OpenMP pragmas in source)

Compiled from **100% unchanged standard Fortran 2018 source** using compile-only flag `-O3 -march=native -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host` (`OMP_NUM_THREADS=1..16`, `pp32`/`tg32` mean +- sample stdev):

| Model | Read/tok (MB) | `I` (FLOP/B) | 16T `pp32` (tok/s) | 16T `tg32` (tok/s) | Peak BW `pp` / `tg` (GB/s) | Phase 2 lift vs Wave 9 (`tg`) | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `stories15M-q8_0.gguf` | 16.4 | 1.82 | **4621.7 +- 593.3** | **1462.6 +- 113.1** | 77.78 / **24.62** | **+64.7%** (`888.2 -> 1462.6`) | PASS (T0) |
| `stories15M-q4_0.gguf` | 13.8 | 2.22 | **3835.7 +- 209.5** | **1396.7 +- 17.0** | 53.10 / **19.34** | **6.83x vs 1T** | PASS (T0) |
| `smollm2-135m-instruct-q8_0.gguf` | 143.6 | 1.87 | **394.7 +- 9.1** | **111.9 +- 9.3** | 57.34 / **16.26** | **+12.0%** (`99.9 -> 111.9`) | PASS (T0) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 392.4 | 2.52 | **45.0 +- 9.3** | **23.3 +- 4.5** | 17.69 / **9.17** | **+42.1%** (`16.4 -> 23.3`) | PASS (T0) |
| `Qwen3-0.6B-Q4_K_M.gguf` | 393.7 | 2.99 | **20.7 +- 0.7** | **19.8 +- 0.3** | 8.32 / **7.98** | **+69.2%** (`11.7 -> 19.8`, `4.0` at 1T) | PASS (T0) |
| `Qwen3-0.6B-Q8_0.gguf` | 637.5 | 1.87 | **127.2 +- 4.6** | **29.7 +- 1.1** | 82.00 / **19.17** | **+6.8%** (`27.8 -> 29.7`, `4.6x pp`) | PASS (T0) |
| `Qwen3-1.7B-Q4_K_M.gguf` (Dec 3, 2026, 2.03B) | 1101.5 | 3.10 | **8.1 +- 0.2** | **9.8 +- 0.1** | 8.97 / **10.91** | `flang 23` 16T (`Q4_K`/`Q6_K`) | PASS (T3; `pos=0` & `l0..5` exact) |
| `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` (AllenAI, 1.48B `olmo2`) | 816.4 | 3.09 | **9.2 +- 1.1** | **10.9 +- 0.8** | 7.65 / **9.07** | `flang 23` 16T (post-norm + full QK-Norm) | PASS (T3; 10/10 exact to `0.289` tie) |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (Dec 5, 2026, 3.08B NoPE) | 1907.5 | 3.22 | **3.7 +- 0.5** | **5.0 +- 1.2** | 7.12 / **9.52** | `flang 23` 16T (`smollm3` NoPE) | PASS (16/16 exact vs R2) |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (AllenAI, 6.92B / 1.18B active MoE) | 740.7 (active) | 3.14 | **8.9 +- 1.9** | **8.9 +- 2.2** | 6.71 / **6.71** | `flang 23` 16T (`olmoe` 64 experts top-8) | PASS (T3; 9/9 exact to `0.0158` tie) |

**Scaling progression on `Qwen3-0.6B-Q4_K_M` (`flang 23.1.7`, `pp32` / `tg32`):** `1T = 3.8 / 4.0`, `4T = 10.4 / 11.7`, `8T = 16.6 / 17.0`, `16T = 20.7 / 19.8 tok/s` (`5.0x` multi-core scaling on top of the `2.1x` single-core SIMD lift).

**Roofline observation:** Memory-bound `Q8_0` decode (`I = 1.87 FLOP/B`) on `Qwen3-0.6B-Q8_0` already saturates at `29.6 tok/s` (`19.11 GB/s`) on just 4 threads and holds `29.7 +- 1.1 tok/s` (`19.17 GB/s`) at 16 threads, while 8-token batched prefill lifts `pp32` to `127.2 +- 4.6 tok/s` (`82.0 GB/s` effective). Compute-heavier `Q4_K_M` (`I = 2.52 - 2.99 FLOP/B`) scales cleanly through 16 threads (`19.8 - 23.3 tok/s` decode, `20.7 - 45.0 tok/s` prefill).

### 2.3 Live `fortransformer bench --compare` numerical drift & KL divergence matrix

Captured live via `fortransformer bench --compare` on `gfortran 16.2.0` (`r = 5` reps, full-vocabulary logits vs `ref-f32kv` baseline):

| Model | Path | `max\|dlogit\|` | `RMS(dlogit)` | `1 - cos(u,v)` | `KL(p_ref\|\|p)` (nats) | Top-1 | Margin | Speedup vs `ref` |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `stories260K.gguf` (F32) | `opt-f32kv` | `3.815E-06` | `1.206E-06` | `1.33E-15` | `2.24E-13` | MATCH | `0.405` | **3.63x** |
| `stories260K.gguf` (F32) | `opt-f16kv` (LUT) | `3.836E-04` | `1.264E-04` | `5.97E-11` | `8.21E-09` | MATCH | `0.405` | **1.88x** (`3.0x` lift from F16 LUT) |
| `stories260K.gguf` (F32) | `det-par` | `3.815E-06` | `1.344E-06` | `3.33E-16` | `1.77E-13` | MATCH | `0.405` | **2.06x** |
| `stories15M-q8_0.gguf` | `opt-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.638` | **1.19x** (`2.44x pp`) |
| `stories15M-q8_0.gguf` | `opt-f16kv` (LUT) | `3.214E-01` | `7.350E-02` | `3.46E-04` | `3.59E-03` | MATCH | `0.785` | **1.03x** (`1.91x pp`) |
| `stories15M-q8_0.gguf` | `det-par` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.638` | `0.97x` (`2.09x pp`) |
| `stories15M-q4_0.gguf` | `par-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.260` | **1.06x** |
| `smollm2-135m-instruct-q8_0.gguf` | `opt-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.731` | **1.05x** |
| `smollm2-135m-instruct-q8_0.gguf` | `opt-f16kv` | `6.318E-01` | `1.816E-01` | `2.48E-05` | `2.47E-03` | MATCH | `0.681` | 0.89x |
| `smollm2-135m-instruct-q8_0.gguf` | `det-par` | `4.339E-01` | `1.276E-01` | `1.80E-05` | `2.67E-03` | MATCH | `0.788` | 0.94x |

### 2.4 Cross-compiler and multi-thread reproducibility receipt (Wave 12)

Running `--par --deterministic --chat chatml --temp 0 --repeat-penalty 1.0 --max-tokens 32` on `Qwen3-0.6B-Q4_K_M.gguf`:
- `gfortran 16.2.0` (`1` thread): exact 32-token match
- `flang 23.1.7` (`1` thread): **100% byte-identical** to `gfortran 16.2.0`
- `flang 23.1.7` (`16` threads, `-fdo-concurrent-to-openmp=host`): **100% byte-identical** to `1` thread and `gfortran 16.2.0`
- `llama.cpp` `b13043` R2 (`1` thread, `-fa off`, F32 KV): **100% exact 32-token match**

### 2.5 Pure-Fortran Math and AI Workbench evaluations (`ppl`, `diff`, `probs --logit-lens`, `embed`)

All metrics below were measured natively using `fortransformer`'s 100% standard Fortran 2018 workbench (`src/verify/ft_eval.f90`, zero Python or external scripts) on Ryzen 9 5950X (`flang 23.1.7`, 16T):

**Perplexity (`fortransformer ppl --par`) on a shared 327-byte technical Fortran prose passage:**

| Model | Mode / KV | Eval tokens | Perplexity | Mean NLL (nats) | Bits/byte (BPB) | Top-1 acc | Top-5 acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-1.7B-Q4_K_M.gguf` (2.03B) | `par-dc` (F32 KV) | 63 | **26.1846** | **3.26517** | **0.90756** | **50.79%** | **68.25%** |
| `Qwen3-0.6B-Q8_0.gguf` (0.60B) | `par-dc` (F32 KV) | 63 | 28.7475 | 3.35855 | 0.93351 | 47.62% | 63.49% |
| `Qwen3-0.6B-Q8_0.gguf` (0.60B) | `par-dc+kv-f16` (2.0x KV savings) | 63 | 28.8753 | 3.36299 | 0.93474 | 49.21% | 63.49% |
| `Qwen3-0.6B-Q4_K_M.gguf` (0.60B) | `par-dc` (F32 KV) | 63 | 33.0174 | 3.49704 | 0.97200 | 47.62% | 66.67% |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (3.08B RL reasoning) | `par-dc` (F32 KV) | 62 | 310.6419 | 5.73864 | 1.56974 | 32.26% | 56.45% |

*(Note: `SwitchXL-Think-SmolLM3-3B` is RL-tuned to emit `<think><english>` reasoning headers, hence higher raw un-templated prose NLL while still matching `llama.cpp` R2 16/16 on greedy continuation.)*

**Model-vs-model live logit diff (`fortransformer diff --par` on `"The capital of France is"`):**
- `Qwen3-0.6B-Q8_0` vs `Qwen3-0.6B-Q4_K_M` (`151,936` vocab): `max|d| = 2.2709`, `RMS = 0.4506`, `1 - cos = 6.82e-03`, `KL(Q8||Q4) = 3.144e-02`, `KL(Q4||Q8) = 3.554e-02`, symmetric `JS = 8.175e-03`, `top1 = MATCH ('Paris', id=12095)`, `top5_overlap = 3/5`, `margin Q8=3.291 vs Q4=3.191`.

**Layer-by-layer Logit Lens (`fortransformer probs --par --logit-lens` on `Qwen3-0.6B-Q8_0`, `"The capital of France is"`):**
- Final distribution: `H = 3.3312 bits`, `2^H = 10.06`, `top1 = 'Paris'` (`66.16%`, `logit = 17.398`, `margin = 3.291`).
- Residual-stream evolution: Layers 1-22 predict generic syntactic placeholders (`'only'`, `'not'`, `'a'`, `'____'`, `KL = 3.21 - 14.50`); the factual answer crystallizes cleanly at **Layer 23** (`'Paris'` at `60.86%`, `KL = 0.925`), peaks at **Layer 26** (`96.57%`, `H = 0.431 bits`), and calibrates to `66.16%` at Layer 28 (`KL = 0.0000E+00`).

**Hidden-state embeddings (`fortransformer embed --par --pooling mean` on `Qwen3-0.6B-Q8_0`, `dim=1024`):**
- Cosine similarity(`"Fortran numerical linear algebra"`, `"Matrix multiplication in scientific computing"`) = **`0.8160`**.
- Cosine similarity(`"Fortran numerical linear algebra"`, `"Chocolate cake baking recipe"`) = **`0.5946`**.

**Exact speculative decoding (`fortransformer run --par --draft <draft> --draft-k 4 --temp 0 --json`, 32 tokens):**
- `Qwen3-0.6B-Q4_K_M` drafting for `Qwen3-1.7B-Q4_K_M`: **32/32 exact token-for-token match** vs target-only greedy, **`85.7%` acceptance rate** (`24/28`).
- `Qwen3-0.6B-Q4_K_M` drafting for `Qwen3-0.6B-Q8_0`: **32/32 exact token-for-token match** vs target-only greedy, **`89.3%` acceptance rate** (`25/28`).
- Causal attention heatmap (`fortransformer attn --par --layer 23 Qwen3-0.6B-Q8_0 "The capital of France is"`): captures exact causal weights and attention sinks (`78.6% - 89.6%` mass on position 1 `'The'`).

**Pure-Fortran Agentic ReAct Harness & Eval Suite (`fortransformer agent` / `eval` on `Qwen3-1.7B-Q4_K_M`, 16T `flang 23`):**
- ReAct tool loop (`agent --par --no-think --ctx 2048`): 2 steps, `1/1` tool call (`calculator` computed `sqrt(1957^2 + 2026^2) = 2816.82889079191` in IEEE 754 `real64`), `220/303` KV-cache prefix tokens reused across step 2 (`14.8%` context budget), grounded final answer (`2816.83`), strict RFC 8259 `--json` validated by `json.tool`.
- Built-in 4-case eval suite (`eval --par --no-think --ctx 2048`): **`4/4 (100.0%)`** (`fact_capital` PASS `13.04s`, `fact_fortran` PASS `19.10s`, `agent_pythag` PASS `1` tool `62.06s`, `agent_tokcnt` PASS `1` tool `58.30s`; total `152.50s`).

### 2.6 Wave 15 empirical ceiling optimizations & negative-result log

Wave 15 tested four pure-Fortran 2018 performance hypotheses empirically on `flang 23.1.7` and `gfortran 16.2.0`, keeping only changes that beat the baseline with verified parity (per Wave 8 empirical discipline):

**Controlled Q4_K microbenchmark (`1024x3072 x 8 tokens`):**

| Kernel variant | `flang 23` 16T | `gfortran 16` 1T | Max abs diff vs ref | Verdict |
|---|---:|---:|---:|---|
| Baseline (8-lane `s0_8`/`aux32(0:7)` `int32`) | `2.082 ms` (`1.00x`) | `4.456 ms` (`1.00x`) | `0.000E+00` | Superseded |
| Variant A (L1-resident `real32` FMA tile) | `1.361 ms` (`1.53x`) | `13.162 ms` (`0.34x`) | `~1e-5` | Rejected (regressed `gfortran`) |
| **Variant B (L1-resident `int8` nibble tiles + scalar `int32` inner reductions)** | **`0.297 ms` (`7.02x`)** | **`1.934 ms` (`2.30x`)** | `9.155E-05` (T2) | **Kept** (both compilers emit AVX2 `vpmaddwd`) |

**End-to-end Wave 15 before-vs-after on real GGUF models (`flang 23.1.7`, `-O3 -march=native -fopenmp -fdo-concurrent-to-openmp=host`, 16T, shared busy host):**

| Model (real GGUF) | Phase 2 `pp32` / `tg32` (tok/s) | Wave 15 `pp32` / `tg32` (tok/s) | Wave 15 lift (`pp` / `tg`) | Achieved BW `pp` / `tg` | Parity receipt |
|---|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M.gguf` | `20.7` / `19.8` | **`48.6 +- 1.0` / `28.7 +- 1.2`** (`1T: 21.1 / 14.4`) | **`2.35x` / `1.45x`** (`5.39x` 1T `opt` vs `ref`) | `19.55` / `11.54 GB/s` | PASS (T3, 32/32 exact greedy vs `ref`, `KL=1.33e-2`) |
| `Qwen3-0.6B-Q8_0.gguf` | `127.2` / `29.7` | **`140.6 +- 7.2` / `32.7 +- 2.2`** | **`+10.5%` / `+10.1%`** (operator fusion) | `90.66` / `21.07 GB/s` | PASS (T0 exact vs `ref`) |
| `Qwen3-1.7B-Q4_K_M.gguf` (2.03B) | `8.1` / `9.8` | **`23.0 +- 1.5` / `13.1 +- 1.3`** | **`2.84x` / `1.34x`** | `25.61` / `14.62 GB/s` | PASS (T2/T3) |
| `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` (1.48B) | `9.2` / `10.9` | **`24.5 +- 10.5` / `18.0 +- 1.0`** `[n5]` | **`2.66x` / `1.65x`** | `20.29` / `14.93 GB/s` | PASS (T2/T3) |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (3.08B) | `3.7` / `5.0` | **`11.1 +- 2.0` / `6.2 +- 1.7`** `[n5]` | **`3.00x` / `1.24x`** | `21.19` / `11.84 GB/s` | PASS (T2/T3) |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (6.92B / 1.18B active MoE) | `8.9` / `8.9` | **`21.5 +- 3.6` / `17.9 +- 1.6`** (`67.4 ms` TTFT) | **`2.42x` / `2.01x`** | `16.24` / `13.51 GB/s` | PASS (T2/T3) |

*(Host-load note: all rows above were recorded on a busy development workstation running concurrent workloads; clean idle-host re-runs are expected to tighten standard deviations and raise absolute memory-bandwidth saturation further.)*

**Additional Wave 15 components kept:**
- **L1-hot operator fusion:** Fused `RMSNorm + Q8_0/Q8_K` activation quantization (`ft_rmsnorm_quant_q8_0`, `ft_rmsnorm_quant_q8_k`) and fused `RoPE(K) + F32/F16 KV-cache store` (`ft_rope_kv_store_f32`, `ft_rope_kv_store_f16`), verified T0 bit-exact against separate reference calls and contributing the `+10%` lift on already-saturated `Qwen3-0.6B-Q8_0`.
- **Persistent single-handle stream loader & F2018 async I/O primitives:** `ft_model_load` now keeps one open `ft_stream_t` per GGUF shard with O(1) `ft_stream_seek` (`pos=` reads), cutting `OLMoE-1B-7B` open/close syscalls from `3,222` to `1` (`9.25s -> 8.98s` cold-start; remaining `sys` time is Linux kernel first-touch page-faulting on 4.0 GiB of heap arrays). Standard Fortran 2018 `asynchronous="yes"` primitives (`ft_stream_open_async`, `ft_stream_read_async`, `ft_stream_wait_async`) are implemented and verified in `test_wave15_perf` for future out-of-core layer streaming.

**Honest negative result (deleted per Wave 8 discipline):**
- **5-array load-time SoA repacking on x86-64 CPU (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`):** Splitting GGUF's single contiguous AoS superblock stream into 2 to 5 separate heap arrays (`soa_d`, `soa_dmin`, `soa_sc`, `soa_mn`, `soa_q`) measurably **regressed** both throughput and cold-start on 16-core x86-64:
  - `Qwen3-0.6B-Q4_K_M`: `pp32` dropped `22.4 -> 19.2 tok/s`, `tg32` dropped `21.3 -> 16.3 tok/s`.
  - `Qwen3-0.6B-Q8_0`: `pp32` dropped `127.2 -> 85.5 tok/s`, `tg32` stayed flat (`29.7 -> 29.8 tok/s`).
  - `OLMoE-1B-7B` cold-start slowed `9.25s -> 12.79s` (`+3.5s` of extra heap page-faulting across 4.0 GiB).
  - **Root cause:** Across 16 threads, 5 independent arrays per matrix create 80 concurrent DRAM streams that defeat the x86-64 hardware L1/L2 stream prefetcher and add TLB pressure, whereas keeping GGUF's single contiguous AoS stream and unpacking into tiny 32-byte L1-resident `int8` tiles (Variant B) gives both single-stream prefetching and full AVX2 vectorization. The 5-array CPU SoA path was therefore removed cleanly.

### 2.7 Wave 10 NVIDIA RTX 4090 GPU Offload Spike (Issue #13)

These are historical traces. The [earlier driver](https://github.com/pueo-labs/fortransformer/blob/v1.0.0/docs/spikes/gpu_offload_spike.f90) used different kernel names and timed identical inputs. Repeating the commands with the updated driver requires fresh traces.

Measured live on an **NVIDIA GeForce RTX 4090** (`cc89`, 128 SMs, 24 GiB GDDR6X, CUDA Driver 13.5, WSL2 Linux x86-64) using **NVIDIA HPC SDK `nvfortran 26.3-0`** and **Nsight Systems (`nsys`)** from unchanged standard Fortran 2018 source (zero CUDA Fortran, zero OpenACC/OpenMP directives, zero C, zero cuBLAS):

```sh
# GPU offload build (unchanged Fortran 2018 source):
nvfortran -O3 -Mnofma -stdpar=gpu -gpu=cc89,mem:managed -Minfo=stdpar,accel \
  docs/spikes/gpu_offload_spike.f90 -o /tmp/spike_gpu
nsys profile --trace=cuda --stats=true -o /tmp/spike_gpu_nsys /tmp/spike_gpu

# CPU control build (same source, -stdpar=multicore):
nvfortran -O3 -Mnofma -stdpar=multicore -Minfo=stdpar \
  docs/spikes/gpu_offload_spike.f90 -o /tmp/spike_cpu
nsys profile --trace=cuda --stats=true -o /tmp/spike_cpu_nsys /tmp/spike_cpu
```

| Check (`docs/spikes/gpu_offload_spike.f90`, RTX 4090, `nvfortran 26.3-0 -Mnofma`) | Result | Evidence |
|---|---|---|
| Asymmetric `3x5` matrix-vector test (Issue #13 exact spec) | `y1=[76,-3,8]`, `y2=[71,31,-23]` | exact match |
| `4096x4096` F32 matvec: CPU-layout `W(n_in,n_out)` vs coalesced `W_gpu(n_out,n_in)` | `bit_diffs = 0`, `max_abs = 0.000E+00` | **T0 bit-identical** under `-Mnofma` |
| `nsys` RTX 4090 GPU kernel time: `spike_matvec_cpu_layout_61_gpu` (23 launches) | `avg 10.15 ms`, `med 11.10 ms` | confirmed on RTX 4090 via `nsys` |
| `nsys` RTX 4090 GPU kernel time: `spike_matvec_gpu_layout_89_gpu` (21 launches) | `avg 5.34 ms`, `med 5.27 ms` | **`2.10x` pure GPU kernel speedup** from coalesced layout |
| `nsys` RTX 4090 GPU kernel time: `spike_repack_w_gpu_48_gpu` / `spike_eval_trig_exp_115_gpu` | `100.22 ms` (1 launch) / `3.14 us` (1 launch) | 46 `cuLaunchKernel` calls total |
| `nsys` CPU-only control (`-stdpar=multicore`) | 0 CUDA kernels (`SKIPPED: no CUDA trace data`) | clean GPU vs CPU separation |
| Device vs host `cos` / `sin` / `exp` max ULP (`1000` points) | `cos = 2 ulp`, `sin = 2 ulp`, `exp = 1 ulp` | observed on the sampled inputs only |

**Unchanged full-engine `src/` compilation findings under `nvfortran 26.3-0 -stdpar=gpu -gpu=cc89,mem:managed`:**
- **24 of 25 core engine modules in the dependency order ahead of `ft_kernels_par.f90` compiled cleanly with zero errors** (out of 38 total `src/` modules).
- In `src/kernels/ft_kernels_par.f90`, all four F32 `do concurrent` routines (`ft_matvec_f32_dc`, `ft_matvec_qkv_f32_dc`, `ft_matvec_gate_up_f32_dc`, `ft_repack_w_gpu_f32`) plus the same-module pure helper `reduce8_tree` automatically lowered to NVIDIA RTX 4090 CUDA kernels (`blockidx%x`, CUDA shared memory) with zero directives.
- Three compiler limitations prevented automatic GPU offload of the quantized and cross-module attention `do concurrent` loops in the original Wave 16 `ft_kernels_par.f90` (recorded verbatim per Issue #13):
  1. `NVFORTRAN-S-1074-Procedure call in Do Concurrent is not supported yet` on cross-module `pure` function calls (`ft_f16_decode_bytes`, `ft_bf16_decode_bytes`, `ft_v_expf_sse2_ref`, `ft_f16_bits_to_f32_fast`, `ft_decode_u32`); `nvfortran 26.3` generates `implicit acc routine seq` only for same-module pure routines.
  2. `NVFORTRAN-S-1058-Call to Compiler runtime function not supported - pgf90_int1` on `int(..., int8)` conversions inside `Q4_K`/`Q5_K`/`Q6_K` `do concurrent` loops.
  3. `NVFORTRAN-F-0000-Internal compiler error. gen_llvm_expr(): unknown opcode (ft_kernels_par.f90: 796)` in `ft_matvec_f32_gpu_dc`.
- **Wave 20 pure-Fortran 2018 GPU-offload purity refactoring (Issues #13, #14, #15):** All three compiler blockers above have now been eliminated in unchanged standard Fortran 2018 (zero directives, zero C, zero vendor extensions) and locked in by an offline static purity gate in `test/test_par_dc.f90`:
  1. Added self-contained same-module pure arithmetic helpers in `ft_kernels_par.f90` (`ft_f16_bits_to_f32_dc` using pure bit shifts with zero static LUT and zero `scale()`/`ldexpf` calls, verified bit-exact over all 65,536 binary16 patterns; `f16_decode_bytes_dc`, `bf16_decode_bytes_dc`, `decode_u32_dc`, and `v_expf_sse2_dc`), plus removed `ieee_is_finite` from `ft_deltanet_step_dc`. Zero cross-module procedure calls remain inside any `do concurrent` loop.
  2. Replaced `integer(int8)` scratch tiles and `int(..., int8)` narrowing inside all `Q4_K`/`Q5_K`/`Q6_K` `do concurrent` loops and `row_dot_quant_any` with fused zero-tile nibble unpacking (controlled `flang 23` 16T A/B: `65.56 ms` fused zero-tile vs `65.63 ms` `int8` tile vs `85.89 ms` `int32` tile), eliminating `pgf90_int1` and per-thread GPU local-memory scratch arrays while preserving peak AVX2 throughput and T0 bit-identity.
  3. Refactored `ft_matvec_f32_gpu_dc` from a dynamically indexed local array `a(0:7)` to 8 explicit scalar accumulators `a0..a7` with a `select case (r)` remainder (eliminating GPU local-memory array spill and dynamic GEP lowering while staying T0 bit-identical across all remainders `0..7`).
  - *Wave 22 live full-engine RTX 4090 validation (`nvfortran 26.11-0`, CUDA `13.4`, driver `621.40`, RTX 4090 `cc89`, 24 GiB, WSL2 Linux x86-64):*
    - **Zero compiler errors across all 41 `src/` modules + `app/main.f90`:** Every single `nvfortran 26.3-0` blocker (`S-1074`, `S-1058`, `gen_llvm_expr()`) is eliminated. All **29 `do concurrent` GPU kernels** across `ft_math_portable.f90` (2), `ft_kernels_par.f90` (26), and `ft_deltanet.f90` (1) compiled directly to native `cc89` CUDA kernels (`blockidx%x`, `threadidx%x`, CUDA shared memory) from 100% standard Fortran 2018 with zero directives and zero C.
    - **Real GPU hardware bugs caught and fixed in pure Fortran 2018 during 5 live validation rounds (locked into `test/test_par_dc.f90`):**
      1. `ft_matmul_f32_dc` non-multiple-of-8 tail bug (caught on `stories260K.gguf` `d_ff = 172`): `nvfortran` placed `a(0:7, FT_PREFILL_TBLK)` in thread-local memory while auto-collapsing `a(:, 1:nb) = 0` and mapping the `n_in` tail across mismatched thread axes. Refactored `ft_matvec_f32_dc`, `ft_matvec_qkv_f32_dc`, `ft_matvec_gate_up_f32_dc`, and `ft_matmul_f32_dc` (`do concurrent (t = 1:nb, j = 1:n_out)`) to 8 scalar registers `a0..a7` + `select case (r)` (zero shared/local array memory, full 2D GPU parallelism).
      2. `ft_math_portable.f90` `.rodata` D2H segfault (caught by `test_repro` on `ft_swiglu_portable`): `nvfortran` emitted a device-to-host writeback for `ieee_positive_inf` into read-only `.rodata`. Replaced `ieee_is_nan` / `ieee_positive_inf` with pure IEEE-754 bit patterns (`transfer(0x7f800000, 0.0_real32)`).
      3. Minor `nvfortran` front-end portability fixes: explicit field reset replacing empty `ft_eval_suite_result_t()` in `ft_agent.f90`; top-level `ft_tokenizer_t` import in `test_wave17_llama_utils.f90`; `-Mbackslash` flag for standard Fortran backslash literals.
    - **Memory-mode & profiling findings (`nsys profile --stats=true`, WSL2 WDDM):**
      - On WSL2/WDDM (where `concurrentManagedAccess = 0`), `-gpu=cc89,mem:managed` forces full managed-heap migration on every `cuLaunchKernel` (`3.79 ms` avg launch overhead; `0.3 tok/s` on `Qwen3-0.6B-Q4_K_M`). Switching to `-gpu=cc89,mem:separate,nofma` cut launch overhead by `125x` (`30 us` avg) and raised throughput **19x to 38x** (`stories260K` `5.6 -> 297.1 tok/s`, `stories15M-q8_0` `4.6 -> 86.7 tok/s`, `Qwen3-0.6B-Q4_K_M` `0.3 -> 8.6-11.5 tok/s`). `-gpu=mem:separate:pinnedalloc` was also tested and rejected after crashing inside tight `allocate`/`deallocate` loops (`ft_fixture_gen`) and underperforming clean `mem:separate,nofma` on `pp64` (`49.7` vs `92.4 tok/s`).
      - **Round 3 batched prefill optimization (`FT_PREFILL_TBLK`: `8 -> 64` + 1-launch batched causal GQA attention `ft_attention_gqa_batch_{f32,f16kv,q8kv}_dc` with single reused `work_3d` buffer):** On `Qwen3-0.6B-Q4_K_M` (`nsys` `pp64 + tg8`), CUDA launches dropped **`7,850 -> 1,578` (`5.0x` fewer)**, H2D PCIe transfers dropped **`9.06 GB -> 4.44 GB` (`2.04x` less)**, prefill attention GPU time dropped **`137.5 ms -> 7.93 ms` (`17.3x` faster, `56` launches at `141.7 us` avg)**, and total GPU compute dropped **`557.2 ms -> 287.7 ms` (`1.94x` faster)**. The exact same unchanged source also lifted 16-thread `flang 23` CPU throughput on `Qwen3-0.6B-Q4_K_M` from `42.0 +- 0.6 pp32 / 27.0 +- 0.3 tg32` to **`55.0 +- 1.3 pp32 / 32.3 +- 0.6 tg32`** (`+31%` prefill, `+20%` decode).
    - **Live RTX 4090 GPU benchmark & parity table (`nvfortran 26.11-0 -O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma`, `pp64`/`tg16`, `r = 3` reps):**

| Model (real GGUF, unchanged Fortran 2018 source) | Arch / Quant | Params (BPW) | RTX 4090 `pp64` (tok/s) | RTX 4090 `tg16` (tok/s) | Effective BW `pp64` (GB/s) | Parity & Output |
|---|---|---:|---:|---:|---:|---|
| `stories15M-q8_0.gguf` | Llama Q8_0 | 24.41M (8.51) | **1641.9 +- 20.1** | **63.2 +- 4.1** | 28.18 | PASS (T2/T3) `[n5]` |
| `smollm2-135m-instruct-q8_0.gguf` | Llama Q8_0 (9:3 GQA) | 134.52M (8.51) | **189.2 +- 0.9** | **12.7 +- 0.1** | 27.70 | PASS (T2/T3) `[n5]` |
| `Qwen3-0.6B-Q4_K_M.gguf` | Qwen3 Q4_K_M + Q6_K | 596.05M (5.25) | **92.4 +- 8.5** | **8.9 +- 1.0** | 37.64 | PASS (T2/T3) `[n5]`; `Paris` `67.72%` vs CPU `67.69%` |
| `Qwen3-0.6B-Q8_0.gguf` | Qwen3 Q8_0 | 596.05M (8.50) | **89.4 +- 5.8** | **7.0 +- 0.5** | **58.14** (`100.7%` host triad) | PASS (T2/T3) `[n5]` |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` | OLMoE Sparse MoE (64E top-8) | 6919.16M (5.03) | **6.1 +- 0.2** | **4.8 +- 0.4** | 4.63 | PASS (T2/T3) `[n5]` |

    - **Additional live RTX 4090 verification receipts (all 11 real open-weight GGUFs + 4 GPU unit suites):**
      - All 11 local GGUF models generated exact coherent continuations on RTX 4090 (`--par`): `stories260K.gguf` (`297.1 tok/s` decode, top-10 logits match CPU to all 5 digits: `17.799`, `H=0.2257`), `stories15M-q4_0.gguf` (`126.9 tok/s` decode), `stories15M-q8_0.gguf`, `smollm2-135m-instruct-q8_0.gguf`, `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`10.9 tok/s`), `Qwen3-0.6B-Q4_K_M.gguf` (all 4 modes verified: F32 KV, `--kv-f16`, `--kv-q8`, `--deterministic` portable path), `Qwen3-0.6B-Q8_0.gguf`, `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` (`6.4 tok/s`), `Qwen3-1.7B-Q4_K_M.gguf` (`4.6 tok/s`), `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (`2.8 tok/s`), and `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (`4.4 tok/s`).
      - All 4 GPU-compiled offline suites passed on RTX 4090: `test_wave18_hardening_roadmap` (`ft_deltanet_step_dc` live on GPU), `test_moe`, `test_wave17_llama_utils` (`Q8_0 KV par-vs-ref=1.192E-06`), and `test_wave15_perf`.
      - **Roofline note on discrete-GPU separate memory:** `nsys` confirms pure RTX 4090 decode compute for `Qwen3-0.6B-Q4_K_M` is only `~6.0 ms/tok` (`~167 tok/s` kernel rate: `23.6 us` fused QKV, `23.6 us` fused Gate+Up, `68.9 us` Q4_K matvec, `365 us` 151,936-row Q6_K `lm_head`). Under directive-free `-gpu=mem:separate` on WSL2, each single-token decode step re-streams `390 MB` of weights across PCIe (`~8.9 tok/s`), while `pp64` amortizes the transfer across 64 tokens (`92.4 tok/s`, **`1.87x` faster than 16T `flang 23` CPU `49.4 tok/s`**). Native Linux HMM or cache-coherent unified memory (DGX Spark GB10 `cc121`, `-gpu=mem:unified`) removes the per-token PCIe copy without changing a single line of Fortran source.

## 3. Live CI offline baseline (GCC 16.2.0 & LLVM flang 23.1.7)

| Check | Measured value (`gfortran 16.2.0` & `flang 23.1.7`) | Gate |
|---|---|---|
| Wave 6 F16 / BF16 weight drift vs F32 | `3.611E-03` / `2.567E-02` max abs logit | finite, LE == BE |
| Wave 6 F16 KV cache drift & memory savings | `1.114E-03` max abs logit, `2.0x` KV reduction | exact 2.0x bytes |
| Wave 7 K-quant weight recon RMS (`Q4_K`/`Q5_K`/`Q6_K`) | `4.551E-02` / `2.243E-02` / `1.274E-02` | exact 6 dB/bit curve |
| Wave 8 F32 opt vs ref max error / T2 bound | `9.112E-04` (`> 1000x` below theorem bound) | `< 1.000` (T2 theorem) |
| Wave 8 quantized opt vs ref (`Q8_0`/`Q4_0`/`Q5_0` T0; `Q4_K`/`Q5_K`/`Q6_K` Variant B T2) | `0.000E+00` (`Q8_0`/`Q4_0`/`Q5_0`); `<= 2.682E-07` (`Q4_K`/`Q5_K`/`Q6_K`) | T0 / T2 exact |
| Wave 8 end-to-end T3 `ref` vs `opt` max logit diff | `1.460E-06` (Llama), `1.788E-06` (Qwen2), `1.431E-06` (Q4_K_M) | `< 1.0E-03` (T3) |
| Wave 9 & 15 `do concurrent` vs `opt` (all 9 formats + GQA + batched prefill) | `0` bit differences (T0 bit-identical across 1T, 4T, and 16T) | T0 exact |
| Wave 15 fused `RMSNorm+quant` & `RoPE+KV-store` vs ref (`test_wave15_perf`) | `0` bit differences (T0); F2018 `asynchronous="yes"` stream I/O PASS | T0 exact |
| Wave 17 `Q8_0` KV cache (`FT_KV_Q8_0`) offline & live `Qwen3-0.6B-Q8_0` | `3.76x` KV byte reduction (`d_h=128`); `Qwen3-0.6B` (23-token prompt) PPL `17.9386 -> 18.0895` (`+0.8%`), exact `43.48%` top-1 / `73.91%` top-5 | T0 snapshot / exact top-1 |
| Wave 17 `imatrix` activation outlier calibration (`Qwen3-0.6B-Q8_0`) | Detected `31.76x` massive activation outlier on channel `#36` (`rms=1387.3`, layers 3-27) | finite `real64` |
| Wave 17 draft-free `--lookup` self-speculative decode (`stories15M-q8_0`) | Byte-for-byte identical to greedy baseline (`diff -u` empty) | exact greedy match |
| Wave 9 `coarray_tp_spike` (`-fcoarray=single`) | `0.1829 ms` dc vs `0.1832 ms` coarray, `max\|diff\| = 0.000E+00` | `< 1.0E-05` |
| Wave 11 `xoshiro128**` 10^6 checksums | `XOR=6769285`, `SUM=2148380728420541` | exact C reference |
| Wave 12 `ft_exp_portable` max error (100k points) | `1 ulp` across `[-87.5, +88.5]` | `<= 1 ulp` |
| Wave 12 deterministic `opt` vs `par` | `0` bit differences; `<= 1.550E-06` vs ref | T0 exact / T3 |
| Array-temporary warnings across all modules | `0` (`-Warray-temporaries`) | `0` |

## 4. Reproducing benchmarks, multi-core, GPU and oracle spikes

### Multi-core CPU (`do concurrent` and GCC 16 coarrays, Issue #9)

```sh
# Built-in roofline, KL divergence & multi-mode comparison benchmark:
fpm run --profile release -- bench --compare --pp 16 --tg 32 --reps 5 /path/to/model.gguf

# Multi-core standard Fortran 2018 do concurrent via LLVM flang (zero pragmas in source):
fpm run --compiler flang --flag "-O3 -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=host" \
  --link-flag "-fopenmp" -- bench --par --pp 8 --tg 16 --reps 5 /path/to/model.gguf

# GCC 16 native shared-memory coarray tensor-parallelism spike (when libcaf_shmem is installed):
gfortran -std=f2018 -O3 -fcoarray=lib -lcaf_shmem docs/spikes/coarray_tp_spike.f90 -o /tmp/coarray_tp
GFORTRAN_NUM_IMAGES=4 /tmp/coarray_tp
```

Note on GCC 16 coarrays (Issue #9): tested live with `gfortran 16.2.0` (`conda-forge`); `-fcoarray=shared` is not a valid flag (`-fcoarray=` accepts `none`, `single`, or `lib`), and GCC 16 shared-memory coarrays link against `-fcoarray=lib -lcaf_shmem` on distributions that ship `libcaf_shmem`. By contrast, LLVM `flang 23.1.7` ships ready-to-run multi-core `do concurrent` lowering (`-fopenmp -fdo-concurrent-to-openmp=host`) out of the box and scaled cleanly to `4.1x - 6.2x` on 16 cores.

### GPU offload spikes from unchanged Fortran 2018 (Issues #13, #14, #15)

The [standalone probe](spikes/gpu_offload_spike.f90) includes the two
production F32 matvec procedures and the repack procedure. CI compares
their complete source with the engine before compiling the probe independently.
The CPU control on Windows x86_64 with gfortran 16.2, no contraction, bounds
checking and integer overflow traps produced both exact asymmetric results
and zero differing bits at 4096 by 4096. It checks input widths 1 through
16 against an exact integer-valued oracle. Each timed repetition feeds one
output into the next input. Reported GB/s divides nominal matrix, input
and output bytes by elapsed time including that dependency. Actual memory
traffic and device execution require profiling.

The ULP check uses signed magnitudes in 64-bit integers with one shared zero.
It refuses nonfinite values and checks both extremes, adjacent negative
values and the two smallest opposite-sign subnormals. The synthetic grid of
1,024 inputs describes the probe only. Collect the actual RoPE and softmax
input distributions before extrapolating to a model.

For each device attach the compiler version and lowering log, linked runtimes,
driver, device identifier, memory mode, a trace identifying the matvec kernel
and a host-only control. Profile the model separately. Compare unprofiled
prompt and generation rates to the same-host oracle using matching model
hashes, token IDs, KV precision and repetitions. Record spread, fallback
work, transfer bytes and tolerances fixed before examining device results.
A successful compilation alone leaves device execution unverified.

```sh
# NVIDIA standalone probe for the RTX 4090. The separate GB10 experiment remains open.
nvfortran -O3 -Mnofma -Mbackslash -stdpar=gpu -gpu=cc89,mem:separate,nofma docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# AMD GPU on Gorgon Halo with ROCm 10.2. Set GFX=gfx1151 and leave XNACK unset.
amdflang -O3 -ffp-contract=off -fopenmp -fdo-concurrent-to-openmp=device --offload-arch="$GFX" docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# Intel GPU (ifx 2026.2+, Issue #15):
ifx -O3 -fp-model strict -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
```

### Pinned Linux `llama.cpp` R2 parity verification

```sh
bash scripts/verify_oracle.sh /path/to/stories260K.gguf
```

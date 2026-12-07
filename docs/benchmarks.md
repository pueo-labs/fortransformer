# Benchmarks, Spikes and Hardware Verification

How `fortransformer` measures performance, verifies parity alongside every speed number, and evaluates 100% standard Fortran 2018 across compilers and thread counts against pinned `llama.cpp` `b13043` (`6606b17d`).

## 1. Measurement rules (K18, docs/math/05-cost.md)

1. **No speed number without parity status:** `ft_bench_print_table` rejects any row whose `parity_status` is empty, and `fortransformer bench --compare` computes live full-vocabulary `max|dlogit|`, `RMS(dlogit)`, `1 - cos(u,v)`, `KL(p_ref || p_test)`, and `top-1` margin alongside every throughput row.
2. **Matching `llama-bench` statistics:** Each repetition records `rate_r = n_tokens / t_seconds`. Published tables report the arithmetic mean of repetition rates and sample standard deviation (divisor `n - 1`), excluding warm-up passes. Rows with fewer than 5 repetitions are tagged `[n5]`.
3. **Roofline accounting:** Every run prints exact parameter count `P`, weights read per token, effective bits-per-weight (BPW), exact `F(t) = 2M + 4*L*H*d_h*t` FLOPs/token, `B(t) = B_weights + B_kv*(t+1)` bytes/token, arithmetic intensity `I = F(t)/B(t)` (FLOP/B), attention crossover `t*(FLOP)`, KV crossover `t*(KV)`, achieved memory bandwidth (GB/s), and fraction of the hand-written Fortran STREAM copy/triad bandwidth probe.
4. **Clock validation:** Uses standard Fortran `system_clock` with `int64` `count_rate`; zero or negative deltas abort cleanly.

## 2. Local x86-64 hardware evaluation (Ryzen 9 5950X, 7 real GGUF models)

**Test machine and toolchains:**
- **CPU:** AMD Ryzen 9 5950X (16 physical cores / 32 threads, 32 MiB L3, Linux x86-64 WSL2)
- **Compiler 1:** GNU Fortran (`gfortran`) `16.2.0` (`-std=f2018 -O3 -funroll-loops`, release profile)
- **Compiler 2:** LLVM `flang` `23.1.7` (`-O3 -fopenmp -fdo-concurrent-to-openmp=host`, zero pragmas in source)
- **Pinned oracle:** `llama.cpp` `b13043` (`6606b17dd38199a6320ea788536ab14007ebe60c`), R2 scalar build (`g++-12 -march=x86-64 -ffp-contract=off`, `-DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF`), `-t 1 -fa 0`, `r = 5` reps.
- **STREAM probe baseline on this host:** copy `35.1 - 42.3 GB/s`, triad `28.1 - 71.6 GB/s` (L3/DRAM working-set bound at `262,144` `real64` elements, `1.0 ns` clock).

### 2.1 Single-thread vs pinned `llama.cpp` `b13043` R2 scalar (`-t 1 -fa 0`, `r = 5`)

Same GGUF file, same machine, same repetition count (`r = 5`), 100% standard Fortran 2018 (zero C, zero external libraries, zero intrinsics):

| Model | Arch / Quant | Params (BPW) | Test | `fortransformer` 1T (tok/s) | `llama.cpp` R2 1T (tok/s) | Share of R2 | Parity status |
|---|---|---:|---|---:|---:|---:|---|
| `stories260K.gguf` | Llama F32 (8:4 GQA) | 0.29M (32.09) | `pp16` / `tg32` | **16544.3** / **13781.8** (`gfortran --opt`) | 4135.4 / 3429.0 | **4.00x / 4.02x** | PASS (T3, `KL=2.24e-13`) |
| `stories15M-q4_0.gguf` | Llama Q4_0+Q8_0 | 24.41M (6.94) | `pp16` / `tg32` | **208.0** / **204.6** (`gfortran --par`) | 263.0 / 198.8 | **0.79x / 1.03x** | PASS (T0, `KL=0.00`) |
| `stories15M-q8_0.gguf` | Llama Q8_0 | 24.41M (8.51) | `pp16` / `tg32` | 220.9 / 226.2 (`gfortran --par`) | 742.8 / 318.8 | 0.30x / 0.71x | PASS (T0, `KL=0.00`) |
| `smollm2-135m-instruct-q8_0.gguf` | Llama Q8_0 (9:3 GQA) | 134.52M (8.51) | `pp8` / `tg8/16` | 27.4 / 27.2 (`gfortran --opt`) | 49.6 / 40.2 | 0.55x / 0.68x | PASS (T0, `KL=0.00`) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | Qwen2 Q4_K_M (mixed Q5_0/Q4_K/Q6_K/Q8_0) | 630.17M (6.24) | `pp8` / `tg16` | 3.1 / 3.2 (`flang 1T`) | 4.43 / 4.00 | 0.70x / 0.80x | PASS (T0 greedy 100%) |
| `Qwen3-0.6B-Q4_K_M.gguf` | Qwen3 Q4_K_M (16:8 GQA, QK-Norm) | 596.05M (5.25) | `pp8` / `tg16` | 1.7 / 1.9 (`flang 1T`) | 4.26 / 3.09 | 0.40x / 0.61x | PASS (T0 greedy 32/32) |
| `Qwen3-0.6B-Q8_0.gguf` | Qwen3 Q8_0 (16:8 GQA, QK-Norm) | 596.05M (8.52) | `pp8` / `tg16` | 5.9 / 5.9 (`flang 1T`) | 11.84 / 8.79 | 0.50x / 0.67x | PASS (T3, see `docs/parity.md`) |

**Key takeaway:** On `F32` (`stories260K`), the hand-written 4-row blocked 8-lane balanced-tree Fortran kernel reaches `16,544 pp / 13,782 tg tok/s` (`17.9 GB/s`, `4.0x` faster than scalar `llama.cpp` R2 on one core). On `Q4_0` (`stories15M`), clean stride-1 Fortran loops beat scalar `llama.cpp` R2 decode (`204.6` vs `198.8 tok/s`) with `0.000E+00` T0 bit-exact parity. On larger quantized models, single-thread standard Fortran reaches `61% - 80%` of scalar C++ decode throughput while keeping exact reference float-step order.

### 2.2 Wave 9 Multi-core `do concurrent` scaling (LLVM `flang 23.1.7`, ZERO OpenMP pragmas in source)

Compiled from **100% unchanged standard Fortran 2018 source** using compile-only flag `-O3 -fopenmp -fdo-concurrent-to-openmp=host` (`OMP_NUM_THREADS=1,2,4,8,16`, `r = 5` reps, `tg16` mean +- sample stdev):

| Model | Read/tok (MB) | `I` (FLOP/B) | 1T (tok/s) | 2T (tok/s) | 4T (tok/s) | 8T (tok/s) | 16T (tok/s) | Peak scale | Peak BW (GB/s) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stories15M-q8_0.gguf` | 16.4 | 1.86 | 213.9 +- 7.2 | 412.9 +- 22.4 | 722.2 +- 49.7 | 779.8 +- 201.9 | **888.2 +- 36.2** | **4.15x** | 14.56 | PASS (T0) |
| `smollm2-135m-instruct-q8_0.gguf` | 143.6 | 1.88 | 25.6 +- 0.5 | 38.9 +- 7.5 | 72.1 +- 5.2 | **104.8 +- 19.3** | 99.9 +- 2.6 | **4.09x** | 15.07 | PASS (T0) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | 392.4 | 2.52 | 3.2 +- 0.3 | 5.6 +- 1.0 | 11.0 +- 0.6 | 15.7 +- 1.5 | **16.4 +- 3.9** (`18.6 pp`) | **5.81x** | 7.29 | PASS (T0) |
| `Qwen3-0.6B-Q4_K_M.gguf` | 393.7 | 3.03 | 1.9 +- 0.0 | 3.7 +- 0.1 | 6.2 +- 0.7 | 9.3 +- 0.9 | **11.7 +- 0.3** | **6.16x** | 4.61 | PASS (T0) |
| `Qwen3-0.6B-Q8_0.gguf` | 637.5 | 1.88 | 5.9 +- 0.2 | 11.2 +- 0.5 | 18.6 +- 2.2 | **27.8 +- 2.7** | **27.8 +- 2.1** | **4.71x** | **17.74** | PASS (T3) |

**Roofline observation:** Memory-bound `Q8_0` decode (`I = 1.88 FLOP/B`) on `SmolLM2-135M` and `Qwen3-0.6B-Q8_0` scales linearly through 4 to 8 cores and plateaus cleanly at `15.1 - 17.7 GB/s` (`43.6%` of STREAM triad on this dual-channel DDR4 desktop host inside WSL2), whereas compute-heavier `Q4_K_M` (`I = 2.52 - 3.03 FLOP/B`) continues scaling all the way to 16 threads (`5.81x - 6.16x`).

### 2.3 Live `fortransformer bench --compare` numerical drift & KL divergence matrix

Captured live via `fortransformer bench --compare` on `gfortran 16.2.0` (full-vocabulary logits vs `ref-f32kv` baseline):

| Model | Path | `max\|dlogit\|` | `RMS(dlogit)` | `1 - cos(u,v)` | `KL(p_ref\|\|p)` (nats) | Top-1 | Margin | Speedup vs `ref` |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `stories260K.gguf` (F32) | `opt-f32kv` | `3.815E-06` | `1.206E-06` | `1.33E-15` | `2.24E-13` | MATCH | `0.405` | **3.08x** |
| `stories260K.gguf` (F32) | `opt-f16kv` | `3.836E-04` | `1.264E-04` | `5.97E-11` | `8.21E-09` | MATCH | `0.405` | 0.62x |
| `stories260K.gguf` (F32) | `det-par` | `3.815E-06` | `1.344E-06` | `3.33E-16` | `1.77E-13` | MATCH | `0.405` | 1.58x |
| `stories15M-q8_0.gguf` | `par-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.638` | **1.55x** |
| `stories15M-q8_0.gguf` | `opt-f16kv` | `3.214E-01` | `7.350E-02` | `3.46E-04` | `3.59E-03` | MATCH | `0.785` | 1.34x |
| `stories15M-q8_0.gguf` | `det-par` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.638` | **1.55x** |
| `stories15M-q4_0.gguf` | `par-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.260` | **1.06x** |
| `stories15M-q4_0.gguf` | `opt-f16kv` | `2.791E-01` | `1.018E-01` | `3.58E-05` | `1.76E-03` | MATCH | `0.244` | 0.94x |
| `smollm2-135m-instruct-q8_0.gguf` | `opt-f32kv` | `0.000E+00` | `0.000E+00` | `0.00E+00` | `0.00E+00` | MATCH | `0.731` | **1.05x** |
| `smollm2-135m-instruct-q8_0.gguf` | `opt-f16kv` | `6.318E-01` | `1.816E-01` | `2.48E-05` | `2.47E-03` | MATCH | `0.681` | 0.89x |
| `smollm2-135m-instruct-q8_0.gguf` | `det-par` | `4.339E-01` | `1.276E-01` | `1.80E-05` | `2.67E-03` | MATCH | `0.788` | 0.94x |

### 2.4 Cross-compiler and multi-thread reproducibility receipt (Wave 12)

Running `--par --deterministic --chat chatml --temp 0 --repeat-penalty 1.0 --max-tokens 32` on `Qwen3-0.6B-Q4_K_M.gguf`:
- `gfortran 16.2.0` (`1` thread): exact 32-token match
- `flang 23.1.7` (`1` thread): **100% byte-identical** to `gfortran 16.2.0`
- `flang 23.1.7` (`16` threads, `-fdo-concurrent-to-openmp=host`): **100% byte-identical** to `1` thread and `gfortran 16.2.0`
- `llama.cpp` `b13043` R2 (`1` thread, `-fa off`, F32 KV): **100% exact 32-token match**

## 3. Live CI offline baseline (GCC 16.2.0 & LLVM flang 23.1.7)

| Check | Measured value (`gfortran 16.2.0` & `flang 23.1.7`) | Gate |
|---|---|---|
| Wave 6 F16 / BF16 weight drift vs F32 | `3.611E-03` / `2.567E-02` max abs logit | finite, LE == BE |
| Wave 6 F16 KV cache drift & memory savings | `1.114E-03` max abs logit, `2.0x` KV reduction | exact 2.0x bytes |
| Wave 7 K-quant weight recon RMS (`Q4_K`/`Q5_K`/`Q6_K`) | `4.551E-02` / `2.243E-02` / `1.274E-02` | exact 6 dB/bit curve |
| Wave 8 F32 opt vs ref max error / T2 bound | `9.112E-04` (`> 1000x` below theorem bound) | `< 1.000` (T2 theorem) |
| Wave 8 quantized opt vs ref (`Q8_0`/`Q4_0`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K`) | `0.000E+00` (T0 bit-identical) | T0 exact |
| Wave 8 end-to-end T3 `ref` vs `opt` max logit diff | `1.460E-06` (Llama), `1.788E-06` (Qwen2), `0.000E+00` (Q4_K_M) | `< 1.0E-03` (T3) |
| Wave 9 `do concurrent` vs `opt` (all 9 formats + GQA) | `0` bit differences (T0 bit-identical across 1T and 4T) | T0 exact |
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
fpm run --compiler flang --flag "-O3 -fopenmp -fdo-concurrent-to-openmp=host" \
  --link-flag "-fopenmp" -- bench --par --pp 8 --tg 16 --reps 5 /path/to/model.gguf

# GCC 16 native shared-memory coarray tensor-parallelism spike (when libcaf_shmem is installed):
gfortran -std=f2018 -O3 -fcoarray=lib -lcaf_shmem docs/spikes/coarray_tp_spike.f90 -o /tmp/coarray_tp
GFORTRAN_NUM_IMAGES=4 /tmp/coarray_tp
```

Note on GCC 16 coarrays (Issue #9): tested live with `gfortran 16.2.0` (`conda-forge`); `-fcoarray=shared` is not a valid flag (`-fcoarray=` accepts `none`, `single`, or `lib`), and GCC 16 shared-memory coarrays link against `-fcoarray=lib -lcaf_shmem` on distributions that ship `libcaf_shmem`. By contrast, LLVM `flang 23.1.7` ships ready-to-run multi-core `do concurrent` lowering (`-fopenmp -fdo-concurrent-to-openmp=host`) out of the box and scaled cleanly to `4.1x - 6.2x` on 16 cores.

### GPU offload spikes from unchanged Fortran 2018 (Issues #13, #14, #15)

```sh
# NVIDIA GPU (nvfortran, Issue #13):
nvfortran -stdpar=gpu -gpu=mem:managed -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# AMD GPU (amdflang, Issue #14):
amdflang -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=<gfx> -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# Intel GPU (ifx, Issue #15):
ifx -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
```

### Pinned Linux `llama.cpp` R2 parity verification

```sh
bash scripts/verify_oracle.sh /path/to/stories260K.gguf
```

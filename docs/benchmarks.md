# Benchmarks, Spikes and Hardware Verification

How `fortransformer` measures performance, verifies parity alongside every speed number, and runs compiler and hardware spikes from one unchanged standard Fortran 2018 codebase.

## Measurement rules (K18, docs/math/05-cost.md)

1. **No speed number without parity status:** `ft_bench_print_table` rejects any row whose `parity_status` is empty.
2. **Matching `llama-bench` statistics:** Each repetition records `rate_r = n_tokens / t_seconds`. Published tables report the arithmetic mean of repetition rates and the sample standard deviation (divisor `n - 1`), excluding warm-up passes. Rows with fewer than 5 repetitions are tagged `[n5]`.
3. **Roofline accounting:** Every row prints achieved memory throughput `tg * B(t)` in GB/s, fraction of the hand-written Fortran STREAM copy/triad bandwidth probe, and arithmetic intensity `F(t) / B(t)`.
4. **Clock validation:** Uses standard Fortran `system_clock` with `int64` `count_rate`; zero or negative deltas abort the row.

## Live CI baseline (GCC 16.2.0, Linux x86-64 container)

Captured from CI runs on `gcc:latest` (GCC 16.2.0) and `fpm 0.14.0`:

| Check | Measured value | Gate |
|---|---|---|
| Wave 6 F16 / BF16 weight drift vs F32 | `3.611E-03` / `2.567E-02` max abs logit | finite, LE == BE |
| Wave 6 F16 KV cache drift & memory savings | `1.114E-03` max abs logit, `2.0x` KV reduction | exact 2.0x bytes |
| Wave 7 K-quant weight recon RMS (`Q4_K`/`Q5_K`/`Q6_K`) | `4.551E-02` / `2.243E-02` / `1.274E-02` | exact 6 dB/bit curve |
| Wave 8 F32 opt vs ref max error / T2 bound | `9.112E-04` (`> 1000x` below theorem bound) | `< 1.000` (T2 theorem) |
| Wave 8 end-to-end T3 `ref` vs `opt` max logit diff | `1.460E-06` (Llama), `1.788E-06` (Qwen2), `1.431E-06` (Q4_K_M) | `< 1.0E-03` (T3) |
| Wave 8 Fortran STREAM probe (CI runner) | `20.99 GB/s` copy, `21.56 GB/s` triad (`1.0 ns` clock) | `> 0` finite |
| Wave 9 `do concurrent` vs `opt` (all 8 formats + GQA) | `0` bit differences (T0 bit-identical) | T0 exact |
| Wave 9 `coarray_tp_spike` (`-fcoarray=single`) | `0.1829 ms` dc vs `0.1832 ms` coarray, `max|diff| = 0.000E+00` | `< 1.0E-05` |
| Wave 11 `xoshiro128**` 10^6 checksums | `XOR=6769285`, `SUM=2148380728420541` | exact C reference |
| Wave 12 `ft_exp_portable` max error (100k points) | `1 ulp` across `[-87.5, +88.5]` | `<= 1 ulp` |
| Wave 12 deterministic `opt` vs `par` | `0` bit differences; `<= 1.550E-06` vs ref | T0 exact / T3 |
| Array-temporary warnings across all modules | `0` (`-Warray-temporaries`) | `0` |

## Running the multi-core, GPU and oracle verification spikes on hardware

### 1. Multi-core CPU (`do concurrent` and native GCC 16 coarrays, Issue #9)

```sh
# Standard single-binary benchmark on a local GGUF model:
fpm run --profile release -- bench --pp 64 --tg 64 --reps 5 --par /path/to/model.gguf

# Native GCC 16 shared-memory coarray tensor-parallelism spike (4 images):
gfortran -std=f2018 -O3 -fcoarray=shared docs/spikes/coarray_tp_spike.f90 -o /tmp/coarray_tp
GFORTRAN_NUM_IMAGES=4 /tmp/coarray_tp
```

### 2. GPU offload spikes from unchanged Fortran 2018 (Issues #13, #14, #15)

```sh
# NVIDIA GPU (nvfortran, Issue #13):
nvfortran -stdpar=gpu -gpu=mem:managed -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# AMD GPU (amdflang, Issue #14):
amdflang -fopenmp -fdo-concurrent-to-openmp=device --offload-arch=<gfx> -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike

# Intel GPU (ifx, Issue #15):
ifx -fiopenmp -fopenmp-targets=spir64 -fopenmp-target-do-concurrent -O3 docs/spikes/gpu_offload_spike.f90 -o gpu_offload_spike
```

### 3. Pinned Linux `llama.cpp` R2 parity verification (Issues #5, #6, #7, #8, #11)

```sh
bash scripts/verify_oracle.sh /path/to/stories260K.gguf
```

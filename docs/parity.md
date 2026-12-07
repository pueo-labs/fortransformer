# Parity protocol, reference oracle and fixture registry

This document defines how `fortransformer` proves numerical and behavioral correctness from Wave 1 through Wave 13 (Issue [#7](https://github.com/pueo-labs/fortransformer/issues/7)). No speed number is published without its parity status measured under this protocol.

`llama.cpp` is a **development-time reference oracle only**. It is never a dependency, never linked, never invoked by the shipped program, and never required to build or run `fpm test`.

## 1. Pinned reference oracle

- **Repository:** <https://github.com/ggml-org/llama.cpp>
- **Pinned commit:** `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`, 7 December 2026)
- **Tools used during development:**
  - `gguf-py/gguf/scripts/gguf_dump.py` (Wave 1 GGUF inspection)
  - `llama-tokenize` and `models/ggml-vocab-*.gguf` + `.inp`/`.out` conformance pairs (Waves 2 and 5)
  - `llama-eval-callback` (per-op tensor dumps for Ladder Step 2)
  - `llama-perplexity` with `--kl-divergence-base` and `--kl-divergence` (summary KL for Ladder Step 3)

### Reference build configuration (Decision R2, x86-64 only, to be confirmed in Issue #7)

To establish a clean bit-exact baseline for the slow Fortran reference path (`ft_kernels_ref`) on x86-64, llama.cpp's post-SSE2 SIMD, BMI2, llamafile, repack and BLAS fast paths are switched off and the compiler target is pinned to `-march=x86-64` so its CPU backend runs the sequential `ggml_float` (binary64) F32 dot product and generic integer quantized dots ([docs/math.md](math.md)):

```sh
cmake -B build-ref \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=OFF \
  -DGGML_AVX=OFF \
  -DGGML_AVX2=OFF \
  -DGGML_FMA=OFF \
  -DGGML_F16C=OFF \
  -DGGML_BMI2=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DGGML_CPU_REPACK=OFF \
  -DGGML_BLAS=OFF \
  -DGGML_OPENMP=OFF \
  -DCMAKE_C_FLAGS="-march=x86-64 -ffp-contract=off" \
  -DCMAKE_CXX_FLAGS="-march=x86-64 -ffp-contract=off"
cmake --build build-ref --target llama-eval-callback llama-tokenize llama-perplexity llama-cli llama-bench
```

**Architecture scope and SSE2 behavior:** Decision R2 is defined for **x86-64 only**; on ARM/AArch64, NEON and `vcvtnq_s32_f32` are enabled by default and the bit-exact claim does not apply (consistent with [ROADMAP.md](../ROADMAP.md), "Bit-exact parity is only defined per CPU instruction set"). Because `__SSE2__` is part of the x86-64 baseline, even this generic R2 build takes the non-FMA SSE2 `ggml_v_expf` branch on blocks of 4 in `silu`, `swiglu` and `softmax` (with 4-lane binary32 reduction before the `double` add in softmax, and libm `expf` on the `n mod 4` tail); `ft_kernels_ref` implements that non-FMA SSE2 `ggml_v_expf` in standard Fortran so those ops stay T0 against R2.

**Status: unverified until executed on the Linux x86-64 measurement machine in Issue #7.** When Issue #7 runs this build, record the exact CMake configure output, C/C++ compiler version, predefined compiler macros (`echo | gcc -march=x86-64 -dM -E -`, confirming `__SSE2__` is set and `__SSE3__`/`__FMA__` are absent), `libm` version, and CPU ISA in the golden manifest.

### Reference runtime flags

- **Parity reference configuration (Waves 3 and 4):**
  `-t 1 -fa off --cache-type-k f32 --cache-type-v f32` (single thread, flash attention disabled, F32 KV cache, CPU backend only).
- **Default-KV configuration (Wave 6+):**
  `-t 1 -fa off --cache-type-k f16 --cache-type-v f16` (introduced after F16 KV cache lands).

## 2. Fixture registry

Model weights are **never committed** to this repository. Oracle verification fetches fixtures outside the repository and verifies SHA-256 digests before use. Default `fpm test` runs 100% offline on Fortran-generated synthetic fixtures and small permitted text/numeric goldens.

| Fixture | Role | Dimensions (`L, d, H, H_kv, d_h, d_ff, V`) | Declared Context | Size (bytes) | Source & License Status |
|---|---|---|---|---|---|
| `stories260K` (F32 + BE) | Wave 1 GGUF, Wave 3 first-light & 8:4 GQA parity | `5, 64, 8, 4, 8, 172, 512` | **2048** | 1,185,376 (F32) | `ggml-org/models-moved` (`tinyllamas/`); HF card license field empty, derived from MIT `llama2.c`; verify SHA-256 on fetch |
| `stories15M` (F32, Q8_0, Q4_0, BE, 3-part split) | Wave 1 split/BE, Wave 3 F32, Wave 4 Q8_0/Q4_0, Wave 8-10 spikes | `6, 288, 6, 6, 48, 768, 32000` | **128** | 98,357,920 (F32), 26,671,328 (Q8_0), 19,077,344 (Q4_0) | Same directory; declared context is 128 (never run 256-token decode without checking context) |
| `ggml-vocab-llama-spm.gguf` + `.inp`/`.out` | Wave 2 SentencePiece conformance | vocab-only | n/a | pinned in llama.cpp | Ships in pinned llama.cpp `models/` (MIT) |
| `ggml-vocab-gpt-2.gguf`, `ggml-vocab-llama-bpe.gguf` | Wave 5 byte-level BPE conformance | vocab-only | n/a | pinned in llama.cpp | Ships in pinned llama.cpp `models/` (MIT) |
| `SmolLM2-135M` | Wave 5 BPE + GQA fixture | read from GGUF | read from GGUF | verify on fetch | Hugging Face metadata: Apache-2.0 |
| `SmolLM2-360M-Instruct` (`Q8_0`, candidate) | Issue #12 useful offline workload reference candidate (preflight first) | `H=15, H_kv=5` (inspect GGUF before scoping) | read from GGUF | ~386 MB | `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` rev `593b5a2e...`, Apache-2.0, publisher SHA-256 `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201` (verify locally) |

**Context-budget rule:** every prompt plus generated continuation must fit strictly within the fixture's declared context (`prompt_len + max_new_tokens <= context_length`). Silent context shifting is forbidden; exceeding declared context returns `FT_ERR_LIMIT`.

## 3. The four-step parity ladder

Every engine change from Wave 3 onward is checked up the ladder in order. Stop and diagnose at the first failing rung:

1. **Step 1: Tokenizer parity (exact, T0).**
   - 100% token-ID match on `ggml-vocab-*.inp/.out`, edge-case prompts (empty string, leading/trailing/repeated spaces, multi-byte UTF-8, invalid UTF-8 byte fallback, special tokens), and a 10,000-string fuzz run against `llama-tokenize`.
   - Detokenized output bytes match pinned oracle bytes (with original-text round-trip required on the oracle's round-trippable subset).
2. **Step 2: Per-op tensor parity (T0 / T1 / T2).**
   - Run `fortransformer` with `--dump-ops` on a short fixed prompt and compare layer-by-layer against `llama-eval-callback` (plus full tensor goldens on tiny synthetic models, since callback summaries alone do not verify every element).
   - Automatically report the **first drifting operation** (layer, op name, max abs diff, relative L2, index of worst element).
3. **Step 3: Teacher-forced final logits and distribution metrics (T3).**
   - Evaluate both engines on the exact same token prefixes (teacher forcing) so a single early argmax tie does not cascade into unrelated prefixes.
   - Measure full binary32 `result_output` logits per position:
     - `max_abs_diff = max_i |z_ours(i) - z_ref(i)|`
     - `rel_l2 = ||z_ours - z_ref||_2 / ||z_ref||_2`
     - `top1_agree` fraction
     - `KL(p_ref || p_ours)` accumulated in `real64` via log-sum-exp.
   - **KL base-file resolution floor and `-16` truncation:** `llama-perplexity --kl-divergence-base` writes `uint16`-quantized offsets clipped at `max - 16` (`perplexity.cpp:79-105`), and its reader (`perplexity.cpp:191-238`) reconstructs `p_log_base` and **drops** every token with `p_log_base <= -16.f` from the KL sum rather than clamping it (so per-position values sum over a subset of support and can be negative). For kept terms, `uint16` quantization gives a resolution floor around `2.5e-9` (at most `7.5e-9`) ([docs/math/04-decoding.md](math/04-decoding.md)). Always compute and label the truncated (`p_log_base > -16`) summary KL separately from the full-vocabulary binary32 `result_output` KL, and never claim a base-file KL below the quantization floor.
4. **Step 4: Greedy decoding with the flip-lemma tie rule.**
   - Run free-running greedy decoding over the fixed prompt corpus within declared context.
   - At the first differing position `t`, record the reference top-two logit margin `m_t = z_ref(1) - z_ref(2)`.
   - By the flip lemma ([docs/math/04-decoding.md](math/04-decoding.md#41-logits-softmax-and-greedy-decoding)): if `argmax(z_ours) /= argmax(z_ref)`, then `m_t <= 2 * ||z_ours - z_ref||_inf`.
   - **Classification:**
     - If the Step 3 logit gate holds (`||z_ours - z_ref||_inf <= eps_T3`) AND `m_t <= 2 * eps_T3`, the disagreement is classified as a **certified numerical tie** and published in the report.
     - Any disagreement with `m_t > 2 * eps_T3` (or with a failing Step 3 logit gate) is a **parity failure (bug)**.
     - On a bit-identical reference build (`eps_T3 = 0`), every disagreement is a bug.
   - After any first free-running mismatch, continue comparing logits on the shared teacher-forced prefix so later layers/positions are still audited.

## 4. Tolerance classes (T0 to T3)

Summary of the derived classes from [docs/math/05-cost.md](math/05-cost.md#55-tolerance-classes-and-how-they-are-set):

| Class | Meaning | Where Used |
|---|---|---|
| **T0** | Bit-identical (exact integer or exact IEEE 754 bits) | GGUF parse (K0), binary16 decode (K1), quantized integer block sums (K6), tokenizer IDs (K16), `xoshiro128**` RNG (K15), reference F32 ops without `libm` divergence |
| **T1** | Transcendental `libm` bound (`0` ulp if same `libm`; otherwise `<= 2.5` ulp against ggml vector `exp` = `0.5 + 1.95` ulp) | `exp`, `cos`, `sin`, `pow` in RoPE (K8), softmax (K9) and SiLU (K11) |
| **T2** | Analytical rounding bound vs. `ft_kernels_ref`: `|y_opt - y_ref| <= (gamma_m + 2u + gamma64_n) * S` (using block count `n_b` for quantized dots) | Every optimized CPU kernel (Wave 8), `do concurrent` / coarray variants (Wave 9), GPU per-op checks (Wave 10) |
| **T3** | End-to-end teacher-forced logit gate `||z_ours - z_ref||_inf <= eps_T3`, where `eps_T3` is calibrated from the first measured run times a pre-declared factor (default 2) | Full forward pass on `stories260K`, `stories15M`, BPE/K-quant models, and GPU backends (fixed multiple of measured CPU `eps_T3`) |

## 5. Standard parity report format

Implemented as a reusable Fortran module (`src/verify/ft_parity.f90`) in Wave 1-3 prep so every verification run and every benchmark row prints a uniform, 80-column plain-text receipt:

```text
FORTRANSFORMER PARITY REPORT
  model          stories260K.gguf    sha256 <64-hex>
  reference      llama.cpp 6606b17d (b13043)    config -t 1 -fa off kv=f32
  build          gfortran 16.2    flags -std=f2018 -O2 -ffp-contract=off
  mode           reference | fast-cpu | gpu-nvidia | gpu-amd | gpu-intel
  step 1 tok     PASS    (cases=NNN, mismatches=0)
  step 2 ops     PASS    (ops=NNN, max_abs=0.00e+00, first_drift=none)
  step 3 logits  PASS    (pos=NNN, max_abs=0.00e+00, rel_l2=0.00e+00, kl=0.00e+00)
  step 4 greedy  PASS    (prompts=NN, tokens=NNN, ties=0, failures=0)
  verdict        PASS    (ladder step 4)
```

## 6. Offline CI vs. oracle runs

- **Default `fpm test` (every commit in CI):** 100% offline, zero downloads, zero llama.cpp. Runs unit tests, Fortran synthetic fixture round-trips, analytical numerical checks, language-rule static checks, and small checked-in golden comparisons.
- **Oracle parity workflow (developer / opt-in CI):** fetches fixtures by SHA-256 outside the repo, invokes the pinned llama.cpp build to produce or verify golden files, runs `fortransformer` against those goldens, and emits the parity report above.

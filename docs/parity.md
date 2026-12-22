# Parity protocol, reference oracle and fixture registry

This document defines how `fortransformer` proves numerical and behavioral correctness across every wave (Issue [#7](https://github.com/pueo-labs/fortransformer/issues/7)). No speed number is published without its parity status measured under this protocol.

`llama.cpp` is a **development-time reference oracle only**. It is never a dependency, never linked, never invoked by the shipped program, and never required to build or run `fpm test`.

## 1. Rolling reference oracle (recorded per verification pass)

`fortransformer` tracks current upstream `llama.cpp` so numerical and feature parity stay up to date rather than freezing behind upstream. Every verification pass records the exact commit and tag it ran against for auditability, and bumps the recorded reference as `llama.cpp` advances:

- **Repository:** <https://github.com/ggml-org/llama.cpp>
- **Latest verified commit:** `6606b17dd38199a6320ea788536ab14007ebe60c` (tag `b13043`, 7 December 2026)
- **Tools used during development:**
  - `gguf-py/gguf/scripts/gguf_dump.py` (Wave 1 GGUF inspection)
  - `llama-tokenize` and `models/ggml-vocab-*.gguf` + `.inp`/`.out` conformance pairs (Waves 2 and 5)
  - `llama-eval-callback` (per-op tensor dumps for Ladder Step 2)
  - `llama-perplexity` with `--kl-divergence-base` and `--kl-divergence` (summary KL for Ladder Step 3)

### Reference build configuration (Decision R2, x86-64 only, verified in section 7)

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

**Status: verified on Linux x86-64 (see section 7 below).** `llama.cpp` `b13043` (`6606b17d`) was built with the exact R2 flags above (`g++-12 -march=x86-64 -ffp-contract=off`, confirming `__SSE2__` set and `__SSE3__`/`__AVX__`/`__FMA__` absent) and used to validate tokenizer conformance, per-op dumps, logits, KL divergence, and greedy continuations across real GGUF fixtures.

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
     - Compute each log probability as `(x - max(x)) - log(sum(exp(x - max(x))))`.
       Adding the maximum back before subtraction can erase the log normalizer.
       Two uniform vectors of length four, one zero and one constant near
       `1e30`, both give `-log(4)` per token and zero KL. The raw logit
       error remains large. Nonfinite inputs or invalid tolerances fail closed.
       The tie test compares half the binary64 margin to the tolerance before
       narrowing the reported margin to a finite binary32 value.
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

### How much noise a quantized model has

A logit gap needs a scale. `example/measure_noise.f90` moves the
attention, feed-forward and output normalization weights by one unit in the last place, up or down at random, and
compares the final prompt logits with those of the unchanged file. Two correct
engines that add in a different order can easily differ by that much inside a
layer.

| Qwen2.5-1.5B-Instruct, 24 tokens, 3 trials | Largest logit change | KL divergence | Top token changed |
|---|---:|---:|---:|
| Q4_K_M | 1.04 to 1.08 | 0.023 to 0.036 | 2 of 3 |
| Q8_0 | 0.30 to 0.42 | 0.0013 to 0.0042 | 0 of 3 |

Activations are rounded to 8 bits in every layer, so a change in the last bit
can move a value to the next step, and later layers amplify it. A
logit gap of about 1 to another engine on a Q4_K_M file is therefore no evidence
of a wrong kernel. Use the per-operation checks in step 2 for that. They compare
integer sums exactly. Three trials on one prompt do not give a general rate of
changed tokens.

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

## 7. Verified local oracle receipts (`llama.cpp` `b13043` R2)

Executed locally on AMD Ryzen 9 5950X (Linux x86-64 WSL2) against `llama.cpp` commit `6606b17dd38199a6320ea788536ab14007ebe60c` (`b13043`), built with `g++-12 12.5.0` and `-march=x86-64 -ffp-contract=off -DGGML_NATIVE=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF`.

### Compiler ISA macro receipt (Issue #18)

`echo | g++-12 -march=x86-64 -dM -E - | grep -E 'SSE|AVX|FMA|F16C|BMI'` defines `__SSE2__ 1` only (`__SSE3__`, `__AVX__`, `__AVX2__`, `__FMA__`, `__F16C__`, `__BMI2__` all absent), confirming exact scalar R2 code paths.

### Verified fixture SHA-256 manifest (never committed to repo)

| File | Bytes | SHA-256 | GGUF `info` | Tokenizer vs `llama-tokenize` | Greedy vs `llama-completion` R2 |
|---|---:|---|---|---|---|
| `stories260K.gguf` | `1,185,376` | `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` | PASS (`19` KVs, `48` tensors, `exact=YES`) | PASS (100%) | **48/48 EXACT MATCH** (`result_norm`/`result_output` match `llama-eval-callback` to 4 sig figs) |
| `stories15M-q8_0.gguf` | `26,671,328` | `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6` | PASS (`20` KVs, `57` tensors, `exact=YES`) | PASS (**29/29** multilingual + **45/45** official `ggml-vocab-llama-spm.gguf.inp`) | **48/48 EXACT MATCH** |
| `stories15M-q4_0.gguf` | `19,077,344` | `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739` | PASS (`20` KVs, `57` tensors, `exact=YES`) | PASS (SPM 32k) | **48/48 EXACT MATCH** |
| `smollm2-135m-instruct-q8_0.gguf` | `144,811,360` | Hugging Face `SmolLM2-135M-Instruct-Q8_0` | PASS (`37` KVs, `272` tensors, `exact=YES`) | PASS (**29/29** multilingual BPE 49k) | **32/32 EXACT MATCH** (ChatML) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `491,400,032` | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` | PASS (`26` KVs, `291` tensors, `exact=YES`) | PASS (**29/29** multilingual BPE 151k) | **EXACT MATCH** (`ref == opt == par == R2`, ChatML, mixed `F32/Q5_0/Q4_K/Q6_K/Q8_0`) |
| `Qwen3-0.6B-Q4_K_M.gguf` | `396,705,472` | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` | PASS (`28` KVs, `310` tensors, `exact=YES`) | PASS (**29/29** multilingual BPE 151k) | **32/32 EXACT MATCH** (`gfortran 1T == flang 1T == flang 16T == R2`, QK-Norm, `d_head=128`) |
| `Qwen3-0.6B-Q8_0.gguf` | `639,446,688` | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` | PASS (`28` KVs, `310` tensors, `exact=YES`) | PASS (BPE 151k) | **32/32 EXACT MATCH** under Decision R2 (`-fa off -ctk f32 -ctv f32`; `ref == opt == par == R2`) |
| `Qwen3-1.7B-Q4_K_M.gguf` (Dec 3, 2026, 2.03B) | `1,282,439,744` | `62e3ca12d2711c083acc70ba387031b7acd8054defdb72f9cf144982fc3cc5a2` | PASS (`43` KVs, `311` tensors, `exact=YES`, SHA-256 64/64) | PASS (6/6 exact BPE 151k) | **T3 PASS**: `pos=0` `result_norm` & `result_output` match R2 to 4/4 sig figs; `pos=2` `l_out-0..5` match to 4/4 sig figs; `blk.6` `kqv` matches to `1e-4` before a discrete `Q8_K` int8 boundary flips a `0.087`-margin tie (`'has'` vs `'is'`) |
| `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf` (AllenAI, 1.48B `olmo2`) | `935,515,296` | `abd8187934a438fbf7cfff0a1de5b9d2793ce913f158794df1951dcba6c93cc6` | PASS (`42` KVs, `179` tensors, `exact=YES`, SHA-256 64/64) | PASS (6/6 exact BPE 100k) | **T3 PASS** (`arch=olmo2` post-norm + full QK-Norm + NeoX RoPE): 10/10 exact greedy match to R2 (`" that was developed by IBM in the 1960s"`) up to a `0.289`-margin `'and'` vs `'.'` tie |
| `SwitchXL-Think-SmolLM3-3B.Q4_K_M.gguf` (Dec 5, 2026, 3.08B NoPE) | `1,915,306,848` | `e15fa5b1278d8409a42b7d0ab69b30cc94b1ba0ffe4c9cdb6f9804bbcef9364a` | PASS (`45` KVs, `326` tensors, `exact=YES`, SHA-256 64/64) | PASS (6/6 exact BPE 128k) | **16/16 EXACT MATCH** (`arch=smollm3` 36-layer NoPE vs R2 `-no-cnv -fa off -ctk f32 -ctv f32`) |
| `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (AllenAI, 6.92B / 1.18B active `olmoe`) | `4,213,512,192` | `4ddc0e53159ed512b8dd67914a66e27bc618f694672ba43a9a0454eabd9c684f` | PASS (`28` KVs, `195` tensors, `64` experts `used=8`, `exact=YES`, SHA-256 64/64) | PASS (3/3 exact BPE 50k) | **T3 CERTIFIED TIE PASS** (`arch=olmoe` 64-expert Sparse MoE + full QK-Norm + NeoX RoPE): first 9/9 tokens exact vs R2 up to a `0.0158`-margin certified tie at token 10 (`' most'` `48.92%` vs `' world'` `48.15%`) |

### Position, tokenizer and pooling checks of 1.6.1 (22 December 2026)

Run on hosted x86-64 machines against `llama.cpp` `b13043` with its default build, so these are not R2 runs. Token IDs compare plain text in several scripts, with numbers, line breaks and code. The last column is the largest difference in log probability over the shared top 6 tokens, for the next token after 8 prompts of 5 to 340 tokens.

| Model | Equal token lists, 1.6.1 | Largest difference per prompt, 1.6.0 | Same, 1.6.1 |
|---|---|---|---|
| Llama-3.2-1B-Instruct | 21 of 21 | 0.10 to 1.43 | 0.02 to 0.09 |
| DeepSeek-R1-Distill-Qwen-1.5B | in the 30 below | up to 0.77 | 0.07 to 0.30 |
| MiniCPM5-1B | in the 30 below | not kept | 0.08 to 0.32 |
| SmolLM3-3B | 21 of 21 | not compared | not compared |
| Qwen1.5-0.5B-Chat, which names no rule | 21 of 21 | not compared | not compared |

An earlier set of 30 texts over the affected model families gave 6 of 30 equal token lists in 1.6.0 and 30 of 30 in 1.6.1. The likeliest token was the same for all 8 prompts with Llama and DeepSeek. With MiniCPM5 it differed for 4 prompts, each time between two tokens closer than the difference above, so those 4 show nothing in either direction. The first six values of a Qwen3-Embedding-0.6B vector agree within 0.0034. In 1.6.0 they differed by 0.03 to 0.05.

### Linear attention models against `llama.cpp` (22 December 2026)

Same method and texts as above, on hosted machines with four virtual CPUs. The prompts have 3 to 673 tokens. Greedy text is 48 new tokens after three prompts, compared character by character.

| Model | Token lists | Largest difference, all 10 prompts | Likeliest token | Greedy text |
|---|---|---|---|---|
| Qwen3.5-0.8B Q8_0 | 21 of 21 | 0.10 | 10 of 10 | 3 of 3 equal |
| Qwen3.5-0.8B Q4_K_M | 21 of 21 | 0.42 | 9 of 10 | 1 of 3 equal |
| Qwen3.5-2B Q4_K_M | 21 of 21 | 0.33 | 10 of 10 | 2 of 3 equal |
| Qwen3.5-4B Q4_K_M | 21 of 21 | 0.30 | 8 of 10 | 2 of 3 equal |
| Falcon3-1B-Instruct Q4_K_M | 21 of 21 | 0.73 | 10 of 10 | 0 of 3 equal |
| Qwen1.5-0.5B-Chat Q8_0 | 21 of 21 | 0.15 | 10 of 10 | 3 of 3 equal |

Q8_0 follows closely over hundreds of tokens, so the linear layers and their state are right. Q4_K_M differs more, for a dense model such as Falcon3 as well, because the two programs round activations differently. Our own reference and parallel paths also differ from each other on these files, which is the [noise a quantized model has](#how-much-noise-a-quantized-model-has). Each time the likeliest token changed, the two candidates were within 0.13 of each other. The largest value, 0.73, is for a token with a probability of 2 percent.

llama.cpp is still much faster on these machines. In tokens per second, for a prompt (256 tokens there, 336 here) and for 32 new tokens:

| Model | llama.cpp prompt | Ours | llama.cpp generation | Ours |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B Q4_K_M | 278 | 60 | 52.7 | 17.8 |
| Qwen3.5-2B Q4_K_M | 119 | 25 | 25.3 | 7.9 |
| Qwen3.5-4B Q4_K_M | 80 | 9 | 7.1 | 3.0 |

Each row ran on one machine, but different rows may have run on different processors. Our build did not yet have the faster prompt kernels of Wave 57.

### Small weight types against `llama.cpp` (22 December 2026)

The decoders and the dot products of `Q3_K`, `IQ4_XS` and `IQ4_NL` give the same bits as the generic C code of `b13043`,
compiled alone and run on the same random bytes. `Q5_1` decodes to the same bits. Its products differ in one rounding,
because `llama.cpp` keeps a second activation factor in 16 bits. The test needs no model and runs in CI
(`test/test_lowbit.f90`).

Whole files, 8 short prompts each, against a local `llama-server` with AVX2 kernels (commit `22089e2be`). The difference
is the largest in log probability among its 10 likeliest tokens.

| Model | Weight types | Same likeliest token | Largest difference |
|---|---|---:|---:|
| Llama-3.2-1B-Instruct IQ4_XS | `IQ4_XS` | 8 of 8 | 0.60 |
| Llama-3.2-1B-Instruct Q3_K_L | `Q3_K`, `Q5_K` | 8 of 8 | 0.56 |
| Qwen2.5-0.5B-Instruct IQ4_XS | `IQ4_NL`, `Q5_1` | 8 of 8 | 0.60 |
| Qwen2.5-1.5B-Instruct Q4_K_M, for comparison | `Q4_K`, `Q6_K` | 8 of 8 | 0.83 |

### `stories260K.gguf` per-op numerical check vs `llama-eval-callback` R2

Prompt `"Once upon a time"` (`5` tokens, `P=0..4`):
- `L=0 P=0 attn_norm`: `llama.cpp` `[-0.4394, -1.2589, 1.7686]` vs `fortransformer` `[-4.394E-01, -1.259E+00, 1.769E+00]`
- `P=4 result_norm`: `llama.cpp` `[0.3868, -1.0253, -1.8844]` vs `fortransformer` `[3.868E-01, -1.025E+00, -1.884E+00]`
- `P=4 result_output` (`512` logits): `llama.cpp` `[-10.1366, -5.3295, -10.1381]` vs `fortransformer` `[-1.014E+01, -5.329E+00, -1.014E+01]`

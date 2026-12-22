# The math, in standard Fortran

A mathematical specification for every computation in the [roadmap](../ROADMAP.md), originally written before Wave 1 and now backed by the complete Wave 1 through Wave 17 implementation: the equation and why it is correct, the error analysis, the exact llama.cpp semantics, the Fortran form, and a test oracle whose tolerance is derived from the analysis. Every kernel is hand-written in standard Fortran 2018: no BLAS, no vendor library, no borrowed kernel, no C. All kernels K0 through K18 are implemented in `src/`, covered by the offline CI suite, and benchmarked on 11 real GGUF models in [docs/benchmarks.md](benchmarks.md) (plus Wave 14-17 extensions: Sparse MoE, L1-tiled K-quants, operator fusion, FIPS 205 `SLH-DSA`, `Q8_0` KV cache, YaRN RoPE, and modern samplers). Any item still awaiting hardware validation (such as Intel GPU offload) is marked **unverified** or **open**.

**Reference semantics** are cited at llama.cpp `b13043` (commit `6606b17dd38199a6320ea788536ab14007ebe60c`) as `path:line` relative to its repository root. The line numbers are facts about that commit; the parity work pins its own ([#7](https://github.com/pueo-labs/fortransformer/issues/7)).

| Chapter | Kernels |
|---|---|
| [1. Numbers](math/01-numbers.md) | floating-point model, dot-product error, rounding, bits without unsigned, binary16 and bfloat16, `exp`, GGUF primitives (K0, K1) |
| [2. Quantization](math/02-quantization.md) | block formats and decoders, activation quantization, quantized dots, the block-sum identity (K2, K5, K6) |
| [3. The forward pass](math/03-forward-pass.md) | embedding, matvec, RMSNorm, RoPE, attention, KV cache, SwiGLU, residuals, logits (K3, K4, K7 to K13) |
| [4. From logits to text](math/04-decoding.md) | softmax and the flip lemma, KL, sampling, random numbers, tokenizers, chat template (K14 to K17) |
| [5. Cost](math/05-cost.md) | parameter, FLOP and byte accounting on the fixtures, roofline, parallel cost model, tolerance classes, benchmark metrics (K18) |

## Notation

Defined once; used everywhere.

| Symbol | Meaning |
|---|---|
| $`u`$, $`u_{64}`$ | unit roundoff of binary32 ($`2^{-24}`$) and binary64 ($`2^{-53}`$) |
| $`\mathrm{fl}(\cdot)`$ | the floating-point result of an expression, evaluated as written |
| $`\gamma_k=\dfrac{ku}{1-ku}`$, $`\gamma^{(64)}_k`$ | accumulated rounding-error factor for $`k`$ operations, in binary32 and binary64 |
| $`S=\sum_i\lvert x_iy_i\rvert`$ | the scale against which dot-product errors are measured |
| $`d`$, $`d_{ff}`$ | model width (`n_embd`), feed-forward width |
| $`H`$, $`H_{kv}`$, $`G=H/H_{kv}`$, $`d_h`$ | query heads, key/value heads, group size, head width |
| $`L`$, $`V`$, $`t`$ or $`p`$ | layers, vocabulary size, number of attended positions or a position |
| $`W\in\mathbb R^{n_{\mathrm{in}}\times n_{\mathrm{out}}}`$, `W(n_in, n_out)` | a weight matrix; $`y_j=\sum_iW_{ij}x_i`$, so column $`j`$ is contiguous |
| $`\lVert\cdot\rVert_\infty`$ | maximum absolute entry |
| $`s_t,\ z_t,\ p_t`$ | attention score, shifted score $`s_t-\max s`$, probability |
| $`n_b`$ | number of quantization blocks in a dot product |

Indices are one-based in the mathematics and in Fortran; GGUF, llama.cpp and token ids are zero-based, and each boundary says which it uses. "ulp" is the spacing of binary32 numbers near the true value.

## Conventions

- **Kinds** come from `iso_fortran_env`: `real32` for activations and weights, `real64` only where the reference accumulates in double, and `int8` to `int64`. There are no unsigned types: bytes are widened with `iand(int(b, int32), 255)` and 32-bit words are held in `int64` and masked ([section 1.4](math/01-numbers.md#14-bits-without-unsigned-types)).
- **Procedures** on hot paths are `pure`; kernels live in the module of their caller so offload compilers can see them; array dummies are `contiguous` with explicit `intent`; no polymorphism or pointer appears in a loop body. Build CI with `-Warray-temporaries` (a gfortran option, [documented](https://gcc.gnu.org/onlinedocs/gfortran/Error-and-Warning-Options.html)) so hidden temporaries in kernels are visible.
- **Order is pinned by parentheses.** gfortran honors parentheses at every optimization level unless `-Ofast` is given ([`-fno-protect-parens`](https://gcc.gnu.org/onlinedocs/gfortran/Code-Gen-Options.html), checked), so a sum is a sequential `do` loop and a product that llama.cpp rounds to float is parenthesized the same way. Compilers will not vectorize a floating-point reduction written as `s = s + a(i)*b(i)` without reassociation, so vector structure that is wanted is written in the source: an `acc(k)` array whose inner loop has no dependence between `k`, combined in a fixed parenthesized tree.
- **No contraction on reference builds.** `-ffp-contract=off`; never `-ffast-math`. GCC's default `-ffp-contract=fast` forms fused multiply-adds when the target has them ([GCC optimize options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html)), so a fused build is not the reference.
- **No library-backed intrinsics.** `matmul`, `dot_product` and `sum` are standard Fortran and may be *measured* as labeled benchmark rows, but they are compiler-supplied kernels and never the default. Flags or modules that route them to a library are not used: gfortran `-fexternal-blas` and `-fexternal-blas64` ([documented](https://gcc.gnu.org/onlinedocs/gfortran/Code-Gen-Options.html)), Intel MKL linking and `-qopt-matmul` (ifx behavior **unverified**), nvfortran `use cutensorex` and `-cudalib` ([NVIDIA blog](https://developer.nvidia.com/blog/bringing-tensor-cores-to-standard-fortran/)). Enforcement belongs to [#10](https://github.com/pueo-labs/fortransformer/issues/10).
- **Blocks are read as bytes.** A quantized tensor is read with stream I/O into one `integer(int8)` array and decoded by offset arithmetic; no `sequence` derived types, since the standard does not promise a packed 34-byte layout.

## Reference build and its consequences

What "bit-exact with llama.cpp" can mean depends on how llama.cpp was built. Verified at `b13043`:

| Fact | Where |
|---|---|
| F32 dot product in builds with SIMD: `float sumf`, `GGML_F32_ARR` partial-sum vectors reduced at the end, then a float tail. AVX2: 4 vectors of 8 lanes (32 partial sums); AVX-512: 64; NEON: 16 elements per step. | `ggml/src/ggml-cpu/vec.cpp:18-19`, `:107-125`; `simd-mappings.h:358`, `:473`, `:608` |
| F32 dot product with no SIMD macro: `ggml_float sumf` (`double`), sequential, each product rounded to float first. | `vec.cpp:128-133` |
| x86 quantized dots fall back to `*_generic` without AVX2; the generic Q4_0, Q8_0, Q4_K, Q5_K, Q6_K dots are plain C with exact integer sums. | `ggml/src/ggml-cpu/arch/x86/quants.c:2341`; `ggml/src/ggml-cpu/quants.c:230`, `:490`, `:735`, `:810`, `:890` |
| `GGML_NATIVE` defaults on. With it off, the x86 instruction options default **on** (`INS_ENB`), so a generic build must also switch them off. | `ggml/CMakeLists.txt:105-109`, `:123`, `:141-145`, `:154-166` |
| `GGML_LLAMAFILE` is turned on by the top-level build and `GGML_CPU_REPACK` defaults on. Both change the matmul route and so the rounding. | `CMakeLists.txt:167-168`; `ggml/CMakeLists.txt:152`; `ggml/src/ggml-cpu/ggml-cpu.c:1391-1409`; `ggml/src/ggml-cpu/repack.cpp` |
| `ggml_v_expf` (SSE2, AVX2, AVX-512, NEON `silu`, `swiglu` and `softmax`): on x86-64 `__SSE2__` is baseline, so even generic builds call the non-FMA SSE2 `ggml_v_expf` on blocks of 4 (max error stated as 1.45358 plus 0.5 ulp) and libm `expf` on the `n mod 4` tail; softmax reduces each 4-lane block in binary32 as `(v0+v1)+(v2+v3)` before the `double` add. | `ggml/src/ggml-cpu/vec.h:1276-1378`; `vec.cpp:459-515`, `:704-777` |
| `GGML_PREC_BF16` on the KQ product is a hint to GPU backends; the CPU path ignores it. | `src/llama-graph.cpp:3315`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp:7169` |

**Decision R1: two paths, kept for good.** The *reference path* is slow and obviously correct: sequential loops, the accumulation type and order of llama.cpp's non-SIMD build, parenthesized products, no fused multiply-add. It is the test oracle and the text a new reader starts with. The *optimized paths* (blocked, multi-accumulator, repacked, `do concurrent`, GPU) are tested against the reference path under class T2, not directly against llama.cpp.

**Decision R2 (x86-64 only; confirmed on Linux x86-64 in [docs/parity.md](parity.md) section 7): the reference build for bit-exactness is a generic x86-64 build:** `-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF` with `-march=x86-64 -ffp-contract=off` in `CMAKE_C_FLAGS` and `CMAKE_CXX_FLAGS`, run with `-t 1 -fa off --cache-type-k f32 --cache-type-v f32`. Record the compiler's predefined macros (`-dM -E`) alongside the goldens to confirm `__SSE3__` and `__FMA__` are absent. On this x86-64 build the F32 dot is the sequential double loop and the quantized dots are the generic ones, while `silu`, `swiglu` and `softmax` take the `__SSE2__` non-FMA `ggml_v_expf` path on blocks of four (with libm `expf` on the tail and 4-lane binary32 reduction in softmax). The Fortran reference path reproduces that non-FMA SSE2 `ggml_v_expf` and 4-lane reduction in standard Fortran so those ops stay T0 against R2. On ARM/AArch64 the bit-exact R2 claim does not apply (NEON is enabled by default). If the build log shows unexpected SIMD flags, or a dump disagrees, the claim falls back to the tolerance classes of [section 5.5](math/05-cost.md#55-tolerance-classes-and-how-they-are-set), and the finding is written down.

## What has been checked

Programs in [`docs/math/checks/`](math/checks) (standard Fortran 2018; outside the fpm build, compiled in CI under the `reference` `-Werror` flags with the fast checks run in CI) and the results the chapters rely on.

| Program | What it checks | Result |
|---|---|---|
| `check_dot.f90` | dot-product error against $`\gamma_nS`$, four summation orders, $`n=64\ldots4096`$ | bound never exceeded; max ratio 0.12 (positive data), sequential rms error grows like $`\sqrt n`$ |
| `check_exp.f90` | ulp error of `expf`, ggml's polynomial, Taylor 5, 6, 7 | 0.501, 1.864, 39.4, 2.94, 1.19 ulp on 2.2 M inputs |
| `check_f16.f90` | binary32 to binary16 encoder, all $`2^{32}`$ patterns | equal to numpy `float16` (the first draft failed; fixed) |
| `check_bf16.f90` | binary32 to bfloat16 encoder, all $`2^{32}`$ patterns | equal to `ml_dtypes.bfloat16` |
| `check_quant.f90` | Q4_K block-sum identity, integer bounds, Q8_0 scale-error bound | 0 mismatches in 20,000 blocks; bounds as tabulated; Q8_0 ratio 0.556 against 0.562, and the bound fails for subnormal scales |
| `check_rms.f90` | RMSNorm accumulation error against the derived bounds | sum error $`4\times10^{-6}`$ against $`\gamma_d=2.4\times10^{-4}`$ at $`d=4096`$ (float accumulation); below the bound at $`d=64`$ to $`4096`$ |
| `check_softmax.f90` | softmax and SiLU relative error against the derived bounds | softmax ratios 0.30, 0.52, 0.78; SiLU 0.97 |
| `check_rope.f90` | relative-position identity (binary64 and binary32 drift); table angle error | binary64 $`2\times10^{-13}`$; binary32 drift up to $`1.5\times10^{-4}`$ at $`p=131071`$; pair 0 exact for $`p<2^{24}`$, max angle error $`\approx p\,u`$ |
| `check_rng.f90` | xoshiro128\*\* in masked `int64` against the authors' C reference | first five outputs and a $`10^6`$-output checksum identical |

Also checked, outside the repository (numpy, throwaway): the softmax Jacobian eigenvalue bound, the greedy flip lemma by fuzzing, the Gumbel-max draw by a $`\chi^2`$ test, the online-softmax identity, and the quantized-dot variance model. Fixture hyperparameters and tensor tables were read with `gguf-py`; the xoshiro reference was the authors' published C file; citations to papers were checked against arXiv metadata.

## Kernel order

The table tracks Waves 1 through 17. See the [support matrix](benchmarks.md) for later hardware results, including the RTX 4090 and [AMD Gorgon Halo](gorgon-halo.md).

| Kernel | Section | Wave | Issue / Status | Gate |
|---|---|---|---|---|
| K0 GGUF primitives | [1.8](math/01-numbers.md#18-gguf-primitives-k0) | 1 | [#5](https://github.com/pueo-labs/fortransformer/issues/5) (done) | matches `gguf_dump.py` field for field |
| K16 UTF-8 and SPM tokenizer | [4.4](math/04-decoding.md#44-tokenizers-k16) | 2 | [#6](https://github.com/pueo-labs/fortransformer/issues/6) (done) | 100% on the SPM vocabulary test files |
| Reference build, goldens, tie rule, tolerance table | [5.5](math/05-cost.md#55-tolerance-classes-and-how-they-are-set) | 3 prerequisite | [#7](https://github.com/pueo-labs/fortransformer/issues/7) (done) | R2 confirmed, goldens verified |
| K3 embedding, K4 F32 matvec (reference path), K7 RMSNorm, K8 RoPE (normal), K9 attention with GQA, K10 F32 KV, K11 SwiGLU, K12 residuals, K13 logits and argmax | [3](math/03-forward-pass.md) | 3 | [#8](https://github.com/pueo-labs/fortransformer/issues/8) (done) | per-op T0/T1 on stories260K, then T3 on stories15M |
| K1 binary16 codec (scales), K2 Q8_0 and Q4_0 decode, K5 Q8_0 activation quantization, K6 Q8_0 and Q4_0 dots | [1.5](math/01-numbers.md#15-binary16-and-bfloat16), [2](math/02-quantization.md) | 4 | [#11](https://github.com/pueo-labs/fortransformer/issues/11) (done) | T0 per block, then T3 on the Q8_0 and Q4_0 variants |
| K16 byte-level BPE and scanners, K8 NEOX RoPE, K12 bias adds, tied embeddings | [4.4](math/04-decoding.md#44-tokenizers-k16), [3.4](math/03-forward-pass.md#34-rotary-position-embedding-k8) | 5 | done | tokenizer pairs 100%, then T3 on BPE fixtures |
| K1 binary16 weights and K10 binary16 cache | [1.5](math/01-numbers.md#15-binary16-and-bfloat16), [3.6](math/03-forward-pass.md#36-kv-cache-k10) | 6 | done | T2 against llama.cpp's F16 runs |
| K2, K5, K6 for Q5_0, Q4_K, Q5_K, Q6_K (and Q8_K) | [2](math/02-quantization.md) | 7 | done | T0 per block, then T3 |
| K4 optimized variants (blocked, multi-accumulator, L1-tiled K-quants), K18 benchmark harness | [3.2](math/03-forward-pass.md#32-matrix-vector-and-matrix-matrix-products-k4), [5.7](math/05-cost.md#57-benchmark-metrics-k18) | 8, 15 | done | T2 per op, published one-thread and 16T tables |
| K4, K6, K9 under `do concurrent` and coarrays | [5.6](math/05-cost.md#56-cost-model-for-the-parallel-plans) | 9 | [#9](https://github.com/pueo-labs/fortransformer/issues/9) (done) | T0/T2, thread curves, parity re-verified |
| GPU layouts and offload of K4 to K11, K13 | [3](math/03-forward-pass.md) | 10 | [#13](https://github.com/pueo-labs/fortransformer/issues/13) (F32 spike verified; quantized open), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15) | GPU tolerance from measured CPU $`\varepsilon_{T3}`$, rows published or findings written |
| K14 samplers (plus Wave 17 DRY/XTC/Top-N-Sigma/Typical-P/Mirostat v2), K15 RNG, K17 chat template, plain output mode | [4.2](math/04-decoding.md#42-sampling-k14), [4.3](math/04-decoding.md#43-random-numbers-without-unsigned-integers-k15), [4.5](math/04-decoding.md#45-chat-template-k17) | 11, 17 | done | byte-identical across runs and two compilers |
| Fixed reduction order, engine-owned `exp`, `sin`, `cos`, `ln` and power, determinism matrix | [1.6](math/01-numbers.md#16-exp), [5.6](math/05-cost.md#56-cost-model-for-the-parallel-plans) | 12, 51 | done | pinned logit digests on every CI platform, [receipts](receipts.md) |
| All kernels on real open-weight models, plus Sparse MoE, `Q8_0` KV cache, YaRN RoPE, FIPS 205 `SLH-DSA`, and agentic workbench | all | 13-17 | [#12](https://github.com/pueo-labs/fortransformer/issues/12) (CPU done; [#35](https://github.com/pueo-labs/fortransformer/issues/35) packaging open) | published table with parity on every row |

Dependencies that decide the order: K1 before K5 (the Q8_0 scale is stored as binary16); K2 before K6 (the dot is specified against the decoded values); K4's reference path before any optimized K4 (T2 needs an oracle); K10's layout fixed in Wave 3 so K9 does not change when binary16 arrives; K8's iterative table built before any table optimization.

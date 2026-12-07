# The math, in standard Fortran

A plan for every computation the [roadmap](../ROADMAP.md) implies, written before the code. Each kernel is hand-written in standard Fortran 2018: no BLAS, no vendor library, no borrowed kernel, no C. Nothing here is implemented, and nothing here has been measured. Items marked **unverified** are design bets that a spike or a wave must confirm.

**Reference semantics are cited at llama.cpp `b13043` (commit `6606b17dd38199a6320ea788536ab14007ebe60c`)**, as `path:line`. Paths are relative to the repository root. The line numbers are facts about that commit only; the parity work pins its own commit ([#7](https://github.com/pueo-labs/fortransformer/issues/7)).

Contents: [conventions](#conventions) · [reference build and tolerances](#reference-build-and-tolerances) · [kernels K0 to K18](#kernels) · [kernel order](#kernel-order)

## Conventions

- **Weights** are `W(n_in, n_out)`: the first Fortran index runs along the input dimension and is contiguous, which is exactly GGUF's `ne[0]`, so no transpose on load (see [research.md](research.md), "GGUF tensor layout"). Activations are `x(n_in)` or `X(n_in, n_tok)`. Token positions and ids are zero-based in the file and in llama.cpp. Fortran arrays here are one-based, and every boundary says which it uses.
- **Kinds** come from `iso_fortran_env`: `real32` for activations and weights, `real64` only where the reference accumulates in double, `int8`, `int16`, `int32`, `int64`. There are no unsigned types: bytes are widened with `iand(int(b, int32), 255)`, and 32-bit words are held in `int64` and masked.
- **Procedures** on hot paths are `pure`, kernels are in the module of their caller (so offload compilers can see them), array dummies are `contiguous` with explicit `intent`, and there is no polymorphism or pointer in a loop body.
- **Order is pinned by parentheses.** Where bit-exactness is the goal, every sum is a sequential `do` loop and every product that llama.cpp rounds to float is parenthesized the same way. Reference builds use `-ffp-contract=off` and never `-ffast-math`. GCC's default is `-ffp-contract=fast`, which forms fused multiply-adds when the target has them ([GCC optimize options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html)), so a fused build is not the reference.
- **No library-backed intrinsics.** `matmul`, `dot_product` and `sum` are standard Fortran and may be *measured* (K4), but flags or modules that route them to a library are not used: gfortran `-fexternal-blas`/`-fexternal-blas64` ([gfortran code-gen options](https://gcc.gnu.org/onlinedocs/gfortran/Code-Gen-Options.html)), ifort-era `-qopt-matmul` and MKL linking (ifx behavior **unverified**), nvfortran `use cutensorex` and `-cudalib` ([NVIDIA blog](https://developer.nvidia.com/blog/bringing-tensor-cores-to-standard-fortran/)). Enforcement belongs to [#10](https://github.com/pueo-labs/fortransformer/issues/10).
- **Blocks are read as bytes.** A quantized tensor is read with stream I/O into one `integer(int8)` array and decoded by offset arithmetic. Derived types with `sequence` are not used for blocks, because standard Fortran does not promise a packed 34-byte layout.

## Reference build and tolerances

llama.cpp's own result depends on how it was built, which decides what "bit-exact" can mean. Verified at `b13043`:

| Fact | Where |
|---|---|
| F32 dot product, SIMD builds: `float sumf`, with `GGML_F32_ARR` partial-sum vectors reduced at the end, then a float tail. On AVX2 that is 4 vectors of 8 lanes (32 partial sums), on AVX-512 64, on NEON 16 elements per step. | `ggml/src/ggml-cpu/vec.cpp:18-19` and `:107-125`; `simd-mappings.h:358`, `:473`, `:608` |
| F32 dot product, no SIMD macro: `ggml_float sumf` (double), sequential, each product rounded to float first. | `vec.cpp:128-133` |
| `x86` quantized dots fall back to `*_generic` when AVX2 is not defined. The generic Q4_0, Q8_0, Q4_K, Q5_K and Q6_K dots are plain C with exact integer sums. | `ggml/src/ggml-cpu/arch/x86/quants.c:2341`; `ggml/src/ggml-cpu/quants.c:230`, `:490`, `:735`, `:810`, `:890` |
| `GGML_NATIVE` defaults on. With it off, the x86 instruction options default **on** (`INS_ENB`), so a generic reference build must also switch them off. | `ggml/CMakeLists.txt:105-109`, `:123`, `:141-145`, `:154-166` |
| `GGML_LLAMAFILE` is turned on by the top-level build, and `GGML_CPU_REPACK` defaults on (runtime Q4_0 repack). Both change the matmul route and so the rounding. | `CMakeLists.txt:167-168`; `ggml/CMakeLists.txt:152`; `ggml/src/ggml-cpu/ggml-cpu.c:1391-1409` (llamafile) and `ggml/src/ggml-cpu/repack.cpp` (repack) |
| `ggml_v_expf` (used by the AVX2, AVX-512 and NEON `silu` and `softmax` kernels) has a stated maximum error of 1.45358 plus 0.5 ulp. The scalar tail uses `expf`. | `ggml/src/ggml-cpu/vec.h:1276-1280`; `vec.cpp:459-500`, `:704-770` |
| The KQ product is tagged with `GGML_PREC_BF16`, which is a hint to GPU backends (Vulkan, OpenVINO, zDNN read it); the CPU path ignores it. | `src/llama-graph.cpp:3315`; `ggml/src/ggml-vulkan/ggml-vulkan.cpp:7169` |

**Decision R1: two paths, kept for good.**

- The **reference path** is slow and obviously correct: sequential loops, the accumulation type and order llama.cpp uses in its non-SIMD build, parenthesized products, no fused multiply-add. It is the test oracle and the text a new reader starts with.
- The **optimized paths** (blocked, multi-accumulator, repacked, `do concurrent`, GPU) are tested against the reference path, not directly against llama.cpp.

**Decision R2: the llama.cpp reference build for bit-exactness is a generic build** (**unverified**; confirm in [#7](https://github.com/pueo-labs/fortransformer/issues/7)): `-DGGML_NATIVE=OFF -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF`, with `-ffp-contract=off` in the C flags, run with `-t 1 -fa off --cache-type-k f32 --cache-type-v f32`. The hypothesis to test is that on this build the F32 dot is the sequential double loop and the quantized dots are the generic ones, so the Fortran reference path can match them to the last bit. If the build log shows SIMD flags, or a dump disagrees, the claim falls back to the tolerance classes below, and the finding is written down.

**Tolerance classes** (used by every kernel below). Numbers are starting points to be replaced by measured ones before any speed row is published ([#8](https://github.com/pueo-labs/fortransformer/issues/8)).

| Class | Meaning | Applies to |
|---|---|---|
| **T0** | Bit-identical to llama.cpp's R2 build, every element. | tokenization, F16 codec, dequant, activation quantization, integer dots and their float block sums, add, mul, matvec on the reference path, RMSNorm (`sqrtf` is correctly rounded) |
| **T1** | Bit-identical when the C library's `expf`, `sinf`, `cosf`, `powf`, `logf` are the same as the Fortran runtime's (same glibc), else within 2 ulp per element. A native llama.cpp build is itself up to about 2 ulp from libm in `silu` and `softmax` (see the table above). | SiLU and SwiGLU, softmax, RoPE tables |
| **T2** | Optimized path versus reference path: per op, maximum relative L2 error and maximum absolute error against limits **fixed from measurement** (run both on stories15M, take the worst observed, set the limit at a stated multiple, commit it with the test). Expected order for F32 ops is about 1e-6 relative (estimate, not measured). | blocked, multi-accumulator, repacked and `do concurrent` kernels |
| **T3** | End to end: final-logit maximum absolute difference, relative L2, top-1 agreement and KL divergence per position against llama.cpp's `--kl-divergence` files, then greedy tokens with the numerical-tie rule from #7. | the forward pass, per backend |

GPU tolerances are a stated multiple of the measured CPU T2 error, fixed before GPU rows are published ([ROADMAP.md](../ROADMAP.md), Wave 10).

## Kernels

Each entry gives: the equation, the llama.cpp semantics with citations, the Fortran form, precision and accumulation, the parity test, and the fit under the Wave 10 GPU plan.

### K0. GGUF primitives (Wave 1, #5)

- **Equation:** `n_bytes = (n_elements / block_elems) * block_bytes` per tensor type; data offset is the end of the header rounded up to `general.alignment` (default 32); tensor offsets are relative to that start.
- **Reference:** sizes from `ggml/src/ggml.c` type traits and `ggml-common.h`; layout and no-transpose cites are in [research.md](research.md). Byte-order rule: little-endian files, with big-endian files existing and not detectable (GGUF spec).
- **Fortran:** `access="stream"` reads of `int32`, `int64`, `real32`; `uint64` counts are read as `int64` and rejected above `huge(0_int64)`; strings are a length plus `character(len=1)` bytes. Big-endian files are byte-swapped with `mvbits` or `ishftc` on the integer image, never with a vendor `convert=` extension. Sizes are checked against file size before any allocation.
- **Precision:** none; this is integer arithmetic. Overflow of `n_bytes` is checked with `int64` and `huge`.
- **Parity test:** the inspector output equals `gguf_dump.py` on every fixture, field for field, including malformed-file rejection.
- **GPU fit:** none; host only.

### K1. F16 codec (Wave 4 for scales, Wave 6 for weights; #11)

- **Equation:** IEEE binary16 to binary32 is exact: `h = (-1)^s * 2^(e-15) * (1 + m/1024)`, subnormal `2^-14 * m/1024`, `e = 31` infinity or NaN. Binary32 to binary16 rounds to nearest even, with overflow to infinity and gradual underflow.
- **Reference:** decode `ggml/src/ggml-impl.h:439-460`; encode `ggml-impl.h:462-` (scale trick, round to nearest even).
- **Fortran:** `real16` is not binary16 in gfortran (it is a 128-bit type), so the codec is integer bits. Read the two bytes into an `int16`, widen with `iand(int(raw, int32), 65535)`, split with `ishft` and `iand`. Decode: `e == 0` gives `scale(real(m, real32), -24)`, `0 < e < 31` gives `scale(real(1024 + m, real32), e - 25)`, `e == 31` uses `ieee_value`. Both `scale` results are exact. Encode works on the integer image from `transfer(f, 0_int32)` and rounds by hand. `elemental`, `pure`.
- **Precision:** decode exact; encode correctly rounded.
- **Checked while writing this plan** (throwaway program, gfortran 14.2, `-std=f2018`): the decode above equals numpy `float16` on all 65,536 patterns (NaN payloads aside); Fortran `nint` rounds ties away from zero (`nint(2.5)` is 3, `nint(-2.5)` is -3) while `ieee_rint` rounds ties to even (2, 4, -2). The encode half is not yet written or tested.
- **Parity test (T0):** decode all 65,536 patterns and compare to a golden table made with a different implementation (numpy `float16`, a development-time tool). Encode: every half pattern and its two float neighbours, plus the rounding midpoints, plus at least 10^7 random floats, against the same tool.
- **GPU fit:** elementwise, `do concurrent` friendly. The decode may be fused into the matvec load on unified memory (Wave 10 spike decides).

### K2. Dequantization decoders (Wave 4 Q8_0 and Q4_0; Wave 7 K-quants)

All decoders produce float32 and are used for embeddings (K3), for the oracle tests, and as the readable specification. The fast matvec uses integer dots (K6) instead.

| Type | Block (bytes) | Layout and decode | Reference |
|---|---|---|---|
| Q8_0 | 34: F16 `d`, 32 int8 | `y = qs(j) * d` | `ggml-common.h:255`; `ggml-quants.c:556` |
| Q4_0 | 18: F16 `d`, 16 bytes | element `j` (0 to 15) is the low nibble of byte `j`, element `j+16` is the high nibble, both minus 8, times `d` | `ggml-common.h:198`; `ggml-quants.c:462-476` |
| Q4_K | 144: F16 `d`, F16 `dmin`, 12 scale bytes, 128 quant bytes | 256 elements in 4 groups of 64; each group has two sub-blocks of 32; `y = d1 * (q & 15) - m1` for the low nibbles of 32 bytes, then `d2 * (q >> 4) - m2` for the high nibbles; `(sc, m)` per sub-block from `get_scale_min_k4`, `d1 = d*sc`, `m1 = dmin*m` | `ggml-common.h:337`; `ggml-quants.c:889-895` (scale/min), `:1539` (decode) |
| Q5_K | 176: as Q4_K plus 32 bytes `qh` | as Q4_K, plus 16 when the matching bit of `qh` is set; the bit mask starts at 1 and 2 and shifts left by 2 per group | `ggml-common.h:355`; `ggml-quants.c:1741` |
| Q6_K | 210: 128 `ql`, 64 `qh`, 16 int8 scales, F16 `d` last | 256 elements in 2 halves of 128; each element is `((ql nibble) or (2 bits of qh) << 4) - 32`, times `d` times the int8 scale of its 16-element group; four elements per `l` at stride 32 | `ggml-common.h:367`; `ggml-quants.c:1949` |
| Q8_K (activations only) | 292: F32 `d`, 256 int8, 16 int16 block sums | see K5 | `ggml-common.h:375` |

`get_scale_min_k4(j, q)`: for `j < 4`, `d = q(j) & 63`, `m = q(j+4) & 63`; otherwise `d = (q(j+4) & 15) | ((q(j-4) >> 6) << 4)` and `m = (q(j+4) >> 4) | ((q(j) >> 6) << 4)`. Transcribed from `ggml-quants.c:889-895`.

- **Fortran:** decode into an `int32` after `iand(int(b, int32), 255)`, never through a signed `int8` shift; `ishft(b, -4)` on the widened value. K-quant scales are decoded per sub-block with the function above; the C dot's 32-bit `utmp` tricks are not reproduced, only their values.
- **Precision:** `d * sc` and `dmin * m` are float products in that order; the integer part is exact. Matches the reference expression order, so **T0**.
- **Parity test (T0):** decode every block of every tensor in the fixture files and compare the float arrays to `gguf-py`'s dequantizer output and to a `llama-eval-callback` dump of a `get_rows` node; plus synthetic blocks that hit nibble extremes (all 0, all 15), scale extremes, and `dmin` subtraction.
- **GPU fit:** blockwise, independent: `do concurrent` over blocks. Memory-bound; on GPUs the decode is not a standalone kernel but part of K6.

### K3. Embedding lookup (Wave 3)

- **Equation:** `h(:, t) = E(:, token(t))` where `E(n_embd, n_vocab)`; quantized `E` is dequantized row by row.
- **Reference:** `ggml_get_rows`; quantized rows use `to_float` (`ggml/src/ggml-cpu/ops.cpp:5388-5430`, F32 variant `:5514`). Graph: `src/llama-graph.cpp:2829`.
- **Fortran:** a column copy `h(:, t) = E(:, ids(t))` for F32; a per-column K2 decode otherwise. Token ids are zero-based in the file; the `+1` is applied in one place.
- **Precision:** exact copy or K2 decode (**T0**).
- **Parity test:** the first-layer input dump of `llama-eval-callback` for the fixture prompt.
- **GPU fit:** gather, `do concurrent` over `(t, i)`.

### K4. Matvec and matmul (Wave 3 F32; Waves 4, 6, 7 other types)

- **Equation:** `y(j) = sum_i W(i,j) * x(i)` for decode; `Y(j,t) = sum_i W(i,j) * X(i,t)` for prefill. Grouped projections (`Q`, `K`, `V`) are separate matvecs; a fused `wqkv` file is split by views (`src/llama-graph.cpp:2076-2150`), and biases (Qwen2) are added after.
- **Reference:** `ggml_mul_mat` is, per output element, one `vec_dot` over the entire input row (`ggml/src/ggml-cpu/ggml-cpu.c:1279`); threads split output rows and never an inner sum. The activation is first converted to the weight type's `vec_dot_type` (`ggml-cpu.c:1460`; table at `:218-340`): F32 and F16 weights use F32, Q4_0/Q5_0/Q8_0 use Q8_0, Q4_1/Q5_1 use Q8_1, K-quants use Q8_K. F32 dot accumulation: see the reference-build table above. F16 weights: `ggml_vec_dot_f16_f32` widens to F32 and accumulates in F32 over 4 partial sums on AVX2 and AVX-512 builds, adding chunks into a double (`vec.cpp:380-458`).
- **Fortran form, reference path:** `do j`, sequential inner `do i`, accumulator `real64`, `s = s + real(W(i,j) * x(i), real64)`. The product is rounded to float first, like `(ggml_float)(x[i]*y[i])` at `vec.cpp:132`. The inner loop runs over the contiguous first index.
- **Fortran form, optimized path:** a measured choice, not a decision made here. Candidates, each a labeled row in `docs/benchmarks.md`: (a) the reference loop; (b) `do concurrent (j)` with an inner `dot_product(W(:,j), x)`; (c) a hand-blocked loop with 4 or 8 independent float accumulators, a tile over `j`, and (for prefill) a tile over `t` so a loaded `W(:,j)` is reused for several columns of `X`; (d) the `matmul` intrinsic, `y = matmul(x, W)` for the vector case and `Y = matmul(transpose(W), X)` (possible temporary) for prefill. (d) is a compiler-supplied kernel (gfortran's own `libgfortran` code unless `-fexternal-blas` is passed, which is forbidden), so it is measured and labeled and is **not** the default. The default is the fastest hand-written variant that meets a margin stated in advance (ROADMAP, Wave 8).
- **Precision and order:** the reference path is sequential, double, no fused multiply-add. Optimized paths change only the summation order and precision of the float partial sums; they are T2. Row partitioning never splits an inner sum, so `reduce` (Fortran 2023) is never needed.
- **Parity test:** T0 on the reference path against the R2 build's per-op dump (`llama-eval-callback`, tensor names `Qcur`, `Kcur`, `Vcur`, `attn_out`, `ffn_up`, `ffn_gate`, `ffn_out`, `result_output`; cb names in `src/models/llama.cpp`); T2 for each optimized variant against the reference path on random matrices of the model's shapes and on the real tensors.
- **GPU fit:** a thread per `j` reading `W(:,j)` strides by `n_in` between neighbouring threads, which is uncoalesced. **Design hypothesis (unmeasured):** the loader repacks to a GPU layout `Wg(n_out, n_in)` so that a thread per `j` reads consecutively across `j` while looping `i` sequentially; this keeps the per-element order identical to the reference path (so GPU rows can be nearly bitwise), at the cost of a second copy or a load-time transpose on discrete GPUs. Repack is plain Fortran. The NVIDIA, AMD and Intel spikes ([#13](https://github.com/pueo-labs/fortransformer/issues/13), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15)) measure both layouts. `matmul` and `dot_product` inside a `do concurrent` body may not offload on every compiler (**unverified**).

### K5. Activation quantization (Wave 4 Q8_0; Wave 7 Q8_K)

- **Equation (Q8_0):** per block of 32: `amax = max|x|`, `d = amax / 127`, `id = 1/d` (0 if `d` is 0), `q = round(x * id)`, store `d` as F16. The rounding uses the **unrounded** `d`.
- **Reference:** `ggml/src/ggml-quants.c:273-296` (`quantize_row_q8_0_ref`; `roundf` rounds half away from zero). Q8_K: `ggml-quants.c:2784-2815`: `iscale = -127 / max` where `max` is the signed element of largest magnitude, `q = min(127, nearest_int(iscale * x))`, `bsums(j) = sum of 16 quants`, `d = 1/iscale`; `nearest_int` is the add-12582912 trick at `ggml-quants.c:630-635`, which rounds half to even.
- **Fortran:** Q8_0 uses `nint(x * id)` (Fortran `nint` rounds ties away from zero, like `roundf`) and the F16 encode from K1. Q8_K uses `int(ieee_rint(iscale * x(j)))`: round-to-nearest-even, **not** `nint`, which differs on exact halves. Quants are kept in `integer(int8)`, block sums in `int32`. The two quantizers and their rounding rules are the likeliest source of off-by-one parity failures.
- **Precision:** float division and multiplication in the reference order; the integer result is exact.
- **Parity test (T0):** quantize each captured activation row and compare `d` bits and every `q` to the reference quantizer; synthetic rows with exact `.5` products, `amax` ties, an all-zero block, and one negative-dominant block (Q8_K sign of `max`).
- **GPU fit:** one block per iteration; `max` over 32 or 256 elements is a short sequential loop. Cheap relative to K6.

### K6. Quantized dot products (Wave 4 Q8_0 and Q4_0; Wave 7 Q4_K, Q5_K, Q6_K)

- **Equation:** for one output element, per block `i`: `sumi = sum_l qx(l) * qy(l)` in exact integer arithmetic, then `sumf += real(sumi) * dx * dy` (Q4_0, Q8_0), with block-minimum terms for K-quants.
- **Reference (generic):** Q4_0·Q8_0 `ggml-cpu/quants.c:230-263` (`sumi0` over the low nibbles against `y(j)`, `sumi1` over the high nibbles against `y(j+16)`, both minus 8; `sumf += sumi * d_x * d_y` evaluated left to right in float). Q8_0·Q8_0 `:490-514` (`sumf += sumi * (d_x * d_y)`: note the different grouping). Q4_K·Q8_K `:735-808`: eight float lanes `sums(l) += d * aux32(l)` with `d = d_x * d_y`, then `sumf -= dmin * sumi` where `sumi = sum_j bsums(j) * mins(j/2)`, and a final `sumf += sums(l)` over the 8 lanes; Q5_K `:810-888` is the same with the high bit; Q6_K `:890-940` has no minimum term and uses int8 group scales.
- **Fortran:** one function per type, `pure`, with `integer(int32)` accumulators and `real32` block sums; parenthesize exactly as the C does. The 8-lane float structure of the K-quant dots is reproduced literally on the reference path, because the lane assignment decides rounding. Per-element decoding of nibbles and `qh` bits is K2's. **Load-time repack** (Wave 8) may unpack nibbles to `int8` and move scales to a separate float array; it changes memory layout only, so results stay T0 because the integer sums are exact.
- **Precision:** integers exact (`aux32` stays below 2^24, so the float conversion is exact; **verify** the bound per type in the Wave 7 tests). The only roundings are the float multiplies and the cross-block float accumulation, so fixing that order fixes the result.
- **Parity test (T0 on the generic build):** per-row dot against the reference for random blocks and real tensor rows; first with dequantize-then-F32-dot (T2, a sanity bound), then block-exact (T0). Fixtures: stories15M Q8_0 and Q4_0 variants (Wave 4); a small K-quant fixture chosen in Wave 7 (a fixture only, license checked).
- **GPU fit (strong):** the integer part is exact on any hardware, so GPU rows are bit-identical to the reference path if each thread owns whole rows and sums the float block terms in the same order. That makes the quantized matvec the best case for GPU parity, and `int32` accumulation is a plain `do concurrent` body. The packed-nibble loads and layout (K4 hypothesis) are the speed question.

### K7. RMSNorm (Wave 3)

- **Equation:** `y(i) = x(i) * scale * w(i)`, `scale = 1 / sqrt(mean(x^2) + eps)`, `eps` from `attention.layer_norm_rms_epsilon`.
- **Reference:** `ggml/src/ggml-cpu/ops.cpp:4230-4293`: `sum += (ggml_float)(x[i]*x[i])` (float square, widened, double sum, `:4266`), `mean = sum/ne00` converted to float, `scale = 1.0f/sqrtf(mean + eps)`, then `x * scale * w` left to right. Graph: `src/llama-graph.cpp:2026-2060`, norm then weight multiply (`models/llama.cpp:132-134`, `:172-174`, `:215-217`). A fused norm-and-multiply path exists at `ops.cpp:4276-4284` with the same order.
- **Fortran:** `s` as `real64`, `s = s + real(x(i)*x(i), real64)`; `mean = real(s / n, real32)`; `scale = 1.0_real32 / sqrt(mean + eps)`; `y(i) = (x(i) * scale) * w(i)`. `pure`, with `contiguous` `intent(in)` arrays. One call per token (and per head for Qwen3-style per-head norms, later).
- **Precision:** square in float, sum in double, then float. `sqrt` is correctly rounded in IEEE, so **T0**.
- **Parity test:** per-layer `attn_norm`, `ffn_norm`, `result_norm` dumps; edge cases: all-zero input (`scale` finite because of `eps`), large magnitudes near float overflow of the square (reference squares in float, so it overflows too: test that behavior).
- **GPU fit:** one iteration per token (decode has one), a sequential double sum per row is cheap; for large `n_embd` a two-stage chunked sum (partial sums in an array, then a second loop) replaces a reduction clause. That changes the order, so it is T2 and only on the GPU path.

### K8. RoPE (Wave 3 normal; Wave 5 NeoX; scaling as models require)

- **Equation:** for each head vector and position `p`, rotate pairs by `theta_k = p * f_k` where `f_k = freq_base^(-2k/n_dims)`: `x'_a = x_a cos(theta) - x_b sin(theta)`, `x'_b = x_a sin(theta) + x_b cos(theta)`. `n_dims` is the rotary width; channels beyond it are copied unchanged.
- **Reference:** `ggml/src/ggml-cpu/ops.cpp:6442-6600`. The table is built iteratively: `theta_scale = powf(freq_base, -2.0f/n_dims)` (`:6503`), then per pair `theta = theta_base`, with `theta *= theta_scale` after each pair (`:6335-6352`), and `cos`/`sin` from `cosf`/`sinf` times `mscale` (`rope_yarn`, `:6318-6333`). Position `p` is the starting `theta_base`, so the angle for pair `k` is `p` times `theta_scale^k` accumulated by repeated float multiplication, not a `pow` per pair. **Variants:** `GGML_ROPE_TYPE_NORMAL` pairs adjacent channels `(2k, 2k+1)` (`:6566`, `rotate_pairs` with scale 1 at `:6423-6440`); NEOX pairs channel `k` with `k + n_dims/2` (`:6572`). Llama architectures use NORMAL (`src/llama-model.cpp:3931`, `:3982`); Qwen2 uses NEOX (`:4007`, `:4080`). Parameters: `freq_base` from `rope.freq_base` default 10000 (`llama-model.cpp:1743-1744`); `freq_scale = 1/rope.scaling.factor` or 1 (`:1765`); YaRN is off unless `ext_factor` is nonzero (`llama-context.cpp:267-278`); with `ext_factor = 0` and `freq_scale = 1`, `theta` is used as is and `mscale = attn_factor` (default 1). Frequency factor tables (`rope_freqs`, long/short factors) divide `theta` by `ff` (`ops.cpp:6339`). M-RoPE and vision modes are out of scope.
- **Fortran:** build a per-position `cos_t(n_dims/2)`, `sin_t(n_dims/2)` table by the same iterative loop in `real32` (`theta = theta * theta_scale`), using `cos` and `sin` on `real32`, and `theta_scale = freq_base ** (-2.0_real32 / n_dims)` (`powf` equivalent). The rotation is an `elemental`-style loop over `(head, pair)`; the NORMAL and NEOX variants differ only in which two indices are paired, so one kernel takes the pair stride. Tables for all positions up to the context length are precomputed on the host (one array, `n_ctx * n_dims/2` reals) but must be built by the same iteration as the reference, not by `p * f_k`, or they will not match.
- **Precision:** the iterated product accumulates rounding error in `theta` (this is the reference's behavior and is reproduced on purpose); `cosf`, `sinf`, `powf` are libm calls, so **T1**. The rotation arithmetic is plain float, no contraction.
- **Parity test:** `Qcur` and `Kcur` after-RoPE dumps (cb names `Qcur`, `Kcur` after `build_rope`, `models/llama.cpp:143-144`) at positions 0, 1, a mid position, and the last position of the fixture context; a table-only test for `cos`/`sin` at large `p` to catch the difference between iterated and direct angles.
- **GPU fit:** `do concurrent (h, k)` per token; tables live in device-visible memory. `cos`/`sin` on a GPU may differ from libm in the last bits (**unverified**), so GPU RoPE is T2 unless the tables are built on the host.

### K9. Attention (Wave 3, with GQA from the start)

- **Equation:** for head `h` (kv head `g = h / (n_head / n_head_kv)`, integer division, consecutive heads share): `s(t) = scale * dot(q_h, k_g(t))` for cached positions `t <= p`, `a = softmax(s)`, `o_h = sum_t a(t) * v_g(t)`, then the concatenated heads go through `wo`. `scale = 1/sqrt(head_dim)` (`models/llama.cpp:122`).
- **Reference (non-fused, `-fa off`):** `src/llama-graph.cpp:3197-3395`: `kq = mul_mat(k, q)` (`:3312`), `soft_max_ext(kq, mask, scale, alibi)` (`:3339`), `kqv = mul_mat(v, kq)` (`:3349`). **Causal mask:** a cache cell with position `p0 > p1` (the query position) gets `-INFINITY` (`src/llama-kv-cache.cpp:1842-1845`, `mask_drop` at `:1734`, `:1877`); other cells get 0. **GQA:** `mul_mat` broadcasts `src0` with `i02 = i12 / r2`, `r2 = ne12/ne02` (`ggml-cpu.c:1217`, `:1256`), so query head `h` uses kv head `h / (n_head/n_head_kv)`. **Softmax** (`ops.cpp:5940-6050`): `wp = x * scale (+ slope * mask)` (`:6002`), `max`, `sum = ggml_vec_soft_max_f32` which computes `expf(x - max)` and accumulates the sum in double (`vec.cpp:704-770`), then `1.0 / sum` and a float scale of the row (`ops.cpp:6031`, `:6038`). Fused flash attention is a separate path (`ops.cpp:9582`) and is off for the reference (`-fa off`); its default is auto (`llama-context.cpp:4475`).
- **Fortran form:** per query token and head, scores into a work array `s(0:p)`; a sequential max; `e(t) = exp(s(t) - mx)` with `sum` in `real64`; `a(t) = e(t) * real(1/sum)` where `inv = real(1.0_real64/sum, real32)`; then `o = sum_t a(t) * v(:,t)` as an axpy over the contiguous head dimension. The causal mask is **not materialized**: only positions `0..p` are scored, which equals the reference (masked entries give `exp(-inf) = 0` exactly and do not change the double sum). `-inf` never appears. Prefill loops tokens in order; `do concurrent` is over `(head, token)` with all reads of the cache and writes to a per-iteration slice.
- **Precision:** scores are float dots (K4 order), softmax as above (double sum, float exp: T1), value mix is a float axpy in position order. Stability: subtracting the row max before `exp` is required and is what the reference does; a row of all `-inf` cannot occur because position `p` always sees itself.
- **Parity test:** dumps of `kq`, `kq_soft_max`, `kqv` and `attn_out` (callback names set at `llama-graph.cpp:3313`, near `:3340` and `:3350`, and `models/llama.cpp:160`) for position 0 (softmax of one element is 1), a short prompt, and a prompt of several tokens so that each query position sees a different cache length; a synthetic case with `n_head_kv = 1` and one with `n_head_kv = n_head`.
- **GPU fit:** `do concurrent (h, t)` for scores and value mix is natural. The row max and the double-precision sum are reductions: use a chunked two-pass sum in the same module (no `reduce`). GPU softmax is T2. Long contexts make the KV read the bandwidth limit, so the KV layout below matters.

### K10. KV cache layout (Wave 3 F32; Wave 6 F16)

- **Layout in llama.cpp:** per layer, K is a 2D tensor `(n_embd_k_gqa, kv_size)`, i.e. `head_dim * n_head_kv` contiguous per position, position slowest (`src/llama-kv-cache.cpp:1425-1443` view; `cpy_k` `:1497-1530`). V with `-fa off` is stored **transposed** (`v_trans`), position fastest: `(kv_size, n_embd_v_gqa)` (`:1458-1475` view; the flag comes from `!cparams.flash_attn`, `llama-model.cpp:3181`), and written by a transposing copy (`cpy_v`, `:1532-`). The cache is sized with padding to multiples of 256 (`:1321-1326`, `:1404-1422`). Default cache type is F16 (`common/common.h:365-366`); the reference uses F32 (`--cache-type-k f32 --cache-type-v f32`).
- **Fortran decision:** `K(head_dim, n_head_kv, n_ctx)` and `V(head_dim, n_head_kv, n_ctx)` per layer, position last. Both are position-slowest, so appending a token writes one contiguous slab and the score loop reads `K(:, g, t)` contiguously. This differs from llama.cpp's transposed V; the arithmetic is unchanged because the value mix sums over `t` in the same order. (The transposed V layout is a GPU-friendly alternative to test in Wave 10: position fastest gives coalesced reads when threads span positions; **unmeasured**.)
- **Precision:** F32 reference; F16 cache (Wave 6) stores through K1 encode and reads through K1 decode, which is rounding-visible and so T2 against llama.cpp's F16-cache runs.
- **Parity test:** after each decode step, the cache contents equal the `Kcur` and `Vcur` dumps (up to the F16 rounding rule when that mode exists); a context-overflow test fails cleanly (no silent shift, matching [#12](https://github.com/pueo-labs/fortransformer/issues/12)'s bounded-context requirement).
- **GPU fit:** the cache lives in GPU-visible memory for the whole run; on unified-memory hardware it is the same array, on separate-memory hardware it is the one buffer that must stay resident (Wave 10 memory design).

### K11. SiLU and SwiGLU (Wave 3)

- **Equation:** `act(i) = silu(gate(i)) * up(i)`, `silu(x) = x / (1 + exp(-x))`; then the down projection. `gate = Wg x`, `up = Wu x`.
- **Reference:** `build_ffn` with `LLM_FFN_SILU` and `LLM_FFN_PAR` calls `ggml_swiglu_split(gate_out, up_out)` (`src/llama-graph.cpp:2191-2260`, `models/llama.cpp:177-182`); CPU: `ggml_vec_swiglu_f32` computes `ggml_silu_f32(x[i]) * g[i]` with `ggml_silu_f32(x) = x/(1.0f + expf(-x))` (`ggml-cpu/vec.h:1090-1092`, `vec.cpp:500-540`, call at `ops.cpp:3420`). SIMD builds use `ggml_v_silu` with `ggml_v_expf` (see the build table), the scalar tail `expf`.
- **Fortran:** `elemental`, `pure`: `y = (x / (1.0_real32 + exp(-x))) * g`. Note the multiplication order: silu first, then the up value.
- **Precision:** float throughout; `exp` is the only libm call, so **T1**. Large negative `x` underflows `exp(-x)` to infinity and `silu` to 0 or -0 consistently with the reference (test it).
- **Parity test:** `ffn_swiglu` dump; scalar test over 10^6 values including `|x|` near 88 and 104 (the vector `expf` flush thresholds, `vec.h:1278-1279`) to bound the difference to a native llama.cpp build.
- **GPU fit:** pure elementwise, fused with the preceding two matvec outputs if the compiler allows; otherwise `do concurrent` over `i`.

### K12. Residual adds and bias adds (Wave 3)

- **Equation:** `h = h + sublayer(h)` after attention and after the FFN; optional `+ bias` after a projection.
- **Reference:** `ggml_add` (`models/llama.cpp:166`, `:204`; `ggml-cpu/ops.cpp` add). Bias adds: `src/llama-graph.cpp:2208-2211` for the FFN, and in `build_qkv`.
- **Fortran:** whole-array `h = h + a` on `contiguous` arrays; the compiler vectorizes it, and one rounding per element makes it T0. No hand loop needed.
- **Parity test:** `ffn_inp` and `l_out` dumps per layer.
- **GPU fit:** whole-array expressions are offloadable as `do concurrent` or by the compiler; fusing into the preceding kernel avoids a pass.

### K13. Final norm and logits (Wave 3)

- **Equation:** `logits(v) = sum_i Wout(i, v) * hn(i)`, `hn = RMSNorm(h_last) * w_out_norm`. Only the last position is needed for generation; for perplexity and the KL ladder every position is.
- **Reference:** `models/llama.cpp:215-224`. If the file has no `output.weight`, the token embedding is reused (tied embeddings; `models/llama.cpp:37-46`). `ggml_get_rows` on `inp_out_ids` keeps only the requested rows before the last layer's FFN (`:162-165`). Logits are float32.
- **Fortran:** K7 then K4 against the output matrix `(n_embd, n_vocab)`; for tied embeddings the same array is used by reference, not copied. `n_vocab` can be 150k, so this is often the biggest single matvec: partition over `v` with `do concurrent`; argmax for greedy is a separate sequential pass, lowest index wins on exact ties (matching `std::max_element` semantics; confirm against the reference's tie behavior in #7).
- **Precision:** as K4. Logits are the T3 comparison point.
- **Parity test:** `result_output` dump, then the KL ladder ([ROADMAP.md](../ROADMAP.md)).
- **GPU fit:** the vocabulary matvec benefits most from GPU memory bandwidth; the argmax stays on the host or is a chunked two-pass maximum.

### K14. Sampling (Wave 11)

- **Semantics (reference, definitions only; draw-for-draw parity is not a goal):** temperature divides logits, or when `temp <= 0` keeps only the argmax (`src/llama-sampler.cpp:266-292`); softmax subtracts the max, `expf`, float sum, divide (`:294-320`, note: float sum here, not double); top-k sorts descending and truncates to `k` (`:322-340`, `k <= 0` disables); top-p softmaxes, sorts, keeps tokens until the cumulative probability reaches `p` and at least `min_keep` (`:1556-1610`, `p >= 1` disables); min-p keeps tokens with `logit >= max_logit + log(p)` and at least `min_keep` (`:1756-1810`, `p <= 0` disables). The draw uses `std::mt19937` and `std::discrete_distribution` (`:218-247`, `:1129`), which is library-defined and not reproducible in Fortran.
- **Fortran:** filters operate on a candidate array of `(logit, id)` with a stable insertion sort or heap partial sort written by hand; ties break by lower token id so results are deterministic. Chain order is explicit and documented (default: top-k, top-p, min-p, temperature, draw), because order changes results. The draw is inverse-CDF on the filtered, renormalized probabilities with one uniform `u` from K15, or Gumbel-max if Wave 11 needs it to reuse greedy parity machinery.
- **Precision:** probabilities in `real32`, cumulative sums in `real64` (a design choice that is stricter than the reference; the filters' kept sets are tested against the reference's, and differences at the exact boundary are listed, not hidden).
- **Parity test:** the kept set and its order after each filter equal the reference's on seeded random logits (compare sets, not draws); distribution unit tests check filtered probabilities against exactly computable expectations; the same seed gives byte-identical output across runs and two compilers (Wave 11 exit).
- **GPU fit:** host only. Sampling touches one vocabulary-sized array per token; transfer cost is small next to the logits matvec.

### K15. Integer RNG without unsigned types (Wave 11)

- **Decision:** xoshiro128** with four 32-bit words held in `int64` and masked after each operation, because every step is an integer operation that standard Fortran defines: `ieor`, `ishft`, `iand`, and small multiplications that stay far below `2^63`. State seeding uses a 32-bit splitmix-style mixer in the same masked arithmetic. `rotl(x, k) = iand(ior(ishft(x, k), ishft(x, k - 32)), mask32)` with `ishft` of an `int64` holding a 32-bit value (no sign issue, because the value is below `2^32`). Output to a float: take the top 24 bits and multiply by `2^-24` (`scale`), giving `u` in `[0, 1)` exactly.
- **Why not `random_number`:** its stream is processor dependent, so seeds are not reproducible across compilers.
- **Precision:** integer-exact. The only float step is the `2^-24` scaling.
- **Checked while writing this plan:** the masked-`int64` form (throwaway program, gfortran 14.2, `-std=f2018`) gives 11520, 0, 5927040, 70819200, 2031721883 for state `(1, 2, 3, 4)`, equal to an independent Python transcription of the same algorithm. Cite the algorithm's published vectors from a primary source when the wave starts.
- **Parity test:** those vectors, plus a cross-compiler golden file of the first 10^6 outputs for a fixed seed (T0).
- **GPU fit:** host only. A per-sequence stream avoids any shared state.

### K16. Tokenizers: UTF-8, SentencePiece, byte-level BPE (Wave 2 SPM; Wave 5 BPE)

- **UTF-8 (both):** llama.cpp splits text into symbols by the length from the lead byte's high nibble, table `{1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4}`, clamped to the remaining bytes, with **no validation** at this step (`src/unicode.cpp:17-21`; used at `llama-vocab.cpp:123-126` and `:741-743`). Strict decoding to code points, which rejects overlong forms, bad continuation bytes, surrogates and values above `0x10FFFF`, is a separate function (`unicode.cpp:31-` onward) that throws. Fortran: operate on bytes as `int32` after `iand(…, 255)`; implement the lookup exactly (so invalid bytes tokenize like the reference) and a strict decoder for the BPE pre-tokenizer.
- **SentencePiece (SPM, Llama-family, Wave 2):** equation: start with one symbol per UTF-8 character; repeatedly merge the adjacent pair whose concatenation is a vocabulary token with the **highest score**, ties to the **lower left index**; unmerged symbols that are not tokens fall back to byte tokens `<0xXX>`.
  - Reference: `src/llama-vocab.cpp:96-108` (comparator: higher score first, equal scores prefer smaller `left`), `:114-175` (merge loop with the "already merged" check on lengths), `:177-207` (resegment: a symbol that is not a token is split back along recorded merges, else emitted as bytes through `byte_to_token`, `:4436-4450`), `:209-235` (`try_add_bigram`). Pre-processing: spaces are replaced by `▁` (U+2581, bytes `E2 96 81`) (`:3791-3793`), and a leading `▁` is prepended when `add_space_prefix` is set (`:3843-3857`), with BOS added first when requested; special-token fragments are partitioned out before SPM runs (`tokenizer_st_partition`, `:3656`). Detokenization removes the one prefix space (`:4233`).
  - Fortran: symbols in arrays `sym_start`, `sym_len`, `prev`, `next` (integers); the work queue is a hand-written binary heap keyed `(score descending, left ascending)`, written with integer indices (no recursion; the reference removed recursion too, `:177`). Token lookup by exact byte string uses a hand-written open-addressing hash table built at load (FNV-1a in masked `int64`); `rev_merge` is an array of `(left, right)` per symbol rather than a string map. Scores are `real32`; equal-score comparisons must be exact float equality.
  - Parity test (T0): `llama-tokenize` and the shipped vocabulary test files: paired `.inp`/`.out` next to `ggml-vocab-llama-spm.gguf` (`models/`, `tests/test-tokenizer-0.cpp:83`), 100% id match; plus invalid UTF-8, empty string, only spaces, `<0xXX>` byte fallback, leading-space handling with and without BOS, special tokens inside text.
- **Byte-level BPE (Wave 5, SmolLM2 and Qwen2 style):** equation: pre-tokenize text into words with a model-specific pattern, map each byte to a printable code point with the GPT-2 byte table, split each word to characters, then repeatedly merge the adjacent pair with the **lowest merge rank**, ties to the lower left index (`llama-vocab.cpp:270-283` comparator; `add_new_bigram` `:846-866`; merge loop `:766-800`; rank lookup `llama_vocab::find_bpe_rank`, `:4626`).
  - Byte table: printable ranges `0x21-0x7E`, `0xA1-0xAC`, `0xAE-0xFF` map to themselves, and the remaining 68 bytes map to `U+0100` upward in order (`unicode.cpp:155-172`).
  - Pre-tokenizer patterns are chosen by `tokenizer.ggml.pre` (`llama-vocab.cpp:296-`); SmolLM uses two passes, `\p{N}` (digits split singly) then `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)` (`:374-383`); the GPT-2 family uses the second alone (`:384-391`). There is no regex engine in Fortran: **one hand-written scanner per supported pattern**, working on code points, with the category tests `\p{L}`, `\p{N}`, `\s` from tables generated at development time from `UnicodeData.txt` pinned to llama.cpp's Unicode version (`scripts/gen-unicode-data.py`; the tables in `src/unicode-data.cpp`), committed as plain data. The negative lookahead `\s+(?!\S)` is a scanner state (a whitespace run gives up its last character if a non-space follows), not a regex feature.
  - Parity test (T0): `ggml-vocab-gpt-2`, `ggml-vocab-llama-bpe` and the chosen fixture's own vocabulary test pairs; plus the pre-tokenizer on adversarial inputs (digits, apostrophes, CJK, emoji, combining marks, runs of whitespace and newlines). A mismatch in the scanner is the most likely tokenizer failure, so the scanner is tested split by split before merges.
- **Detokenization:** concatenate token strings; BPE maps code points back to bytes through the inverse byte table; SPM maps `▁` back to a space and decodes `<0xXX>` byte tokens; incomplete UTF-8 at a token boundary is buffered until the next token, not printed.
- **GPU fit:** none; host only, once per request.

### K17. Chat template (Wave 11)

- **Decision:** hard-code the template of each supported instruct model as Fortran string assembly. No Jinja interpreter. The special tokens are inserted as ids, not as text to be re-tokenized.
- **Parity test:** the prompt token ids equal those from `llama-tokenize` on the rendered template for the supported model, for single-turn and multi-turn inputs.
- **GPU fit:** none.

### K18. Bench metrics (Wave 8, extended in Waves 9, 10, 13)

- **Definitions** (same as `llama-bench`): `pp<N>` is prompt processing of `N` tokens, `tg<M>` is generation of `M` tokens; the unit is tokens per second, reported as mean and standard deviation over repetitions (`tools/llama-bench/llama-bench.cpp:2058-2070`, `avg_ts`/`stdev_ts` at `:1543-1545`; defaults `pp512`, `tg128`, 5 repetitions at `:387-388`, `:417`). This project adds: cold load time and peak resident memory separately; the share of llama.cpp's number on the same machine; and the **fraction of measured memory bandwidth** (bytes of weights read per token divided by time, over a measured STREAM-style rate, **estimate** where the bytes are inferred).
- **Fortran:** `system_clock` with `count_rate` as `int64`, a monotonic clock check (a negative or zero difference aborts the row), and warm-up passes excluded and counted. The bandwidth probe is a Fortran copy and a triad loop sized well above the last-level cache.
- **Precision:** timer resolution is recorded; rows with fewer than 5 repetitions are not published.
- **Parity test:** every row prints its parity status from the T3 ladder; a row with no status is rejected by the table writer. Cross-check: our `pp`/`tg` harness run on a fixed synthetic workload against `llama-bench` on the same file, within the run-to-run spread, before any comparison is published.
- **GPU fit:** GPU rows additionally record the memory mode (`managed`, `unified`, `separate`, `HSA_XNACK`), whether weights were resident, and whether the first call included a copy; `pp` and `tg` exclude the load.

## Kernel order

Which kernel lands in which wave, and the issue that carries it. "No issue yet" means the issue is filed when that wave starts.

| Kernel | Wave | Issue | Gate to move on |
|---|---|---|---|
| K0 GGUF primitives | 1 | [#5](https://github.com/pueo-labs/fortransformer/issues/5) | matches `gguf_dump.py` field for field |
| K16 UTF-8 and SPM tokenizer | 2 | [#6](https://github.com/pueo-labs/fortransformer/issues/6) | 100% on the SPM vocabulary test files |
| Reference build, golden files, tie rule, tolerance table | 3 prerequisite | [#7](https://github.com/pueo-labs/fortransformer/issues/7) | R2 build confirmed, goldens committed or hashed |
| K3 embedding, K4 F32 matvec (reference path), K7 RMSNorm, K8 RoPE (normal), K9 attention with GQA, K10 F32 KV, K11 SwiGLU, K12 residuals, K13 logits and argmax | 3 | [#8](https://github.com/pueo-labs/fortransformer/issues/8) | per-op T0/T1 on stories260K, then T3 on stories15M |
| K1 F16 codec (scales), K2 Q8_0 and Q4_0 decode, K5 Q8_0 activation quantization, K6 Q8_0 and Q4_0 dots | 4 | [#11](https://github.com/pueo-labs/fortransformer/issues/11) | T0 per block, then T3 on the Q8_0 and Q4_0 variants |
| K16 byte-level BPE and scanners, K8 NEOX RoPE, K12 bias adds, tied embeddings | 5 | no issue yet | tokenizer pairs 100%, then T3 on SmolLM2-135M (fixture) |
| K1 F16 weights and K10 F16 cache | 6 | no issue yet | T2 against llama.cpp's F16 runs |
| K2/K5/K6 for Q4_K, Q5_K, Q6_K (and Q8_K) | 7 | no issue yet | T0 per block, then T3 |
| K4 optimized variants (blocked, multi-accumulator, repack), K18 benchmark harness | 8 | no issue yet | T2 per op, published one-thread table |
| K4, K6, K9 under `do concurrent` and coarrays | 9 | [#9](https://github.com/pueo-labs/fortransformer/issues/9) (CPU spike) | T2, threads curves, parity re-verified |
| GPU layouts and offload of K4 to K11, K13 | 10 | [#13](https://github.com/pueo-labs/fortransformer/issues/13), [#14](https://github.com/pueo-labs/fortransformer/issues/14), [#15](https://github.com/pueo-labs/fortransformer/issues/15) | GPU tolerance from measured CPU T2, rows published or findings written |
| K14 samplers, K15 RNG, K17 chat template, plain output mode | 11 | no issue yet | byte-identical across runs and two compilers |
| Fixed reduction order, own `exp`, determinism matrix | 12 | no issue yet | bitwise-identical matrix in CI |
| All kernels on a current useful model, every backend | 13 | [#12](https://github.com/pueo-labs/fortransformer/issues/12) covers the usable-release bar | published table with parity on every row |

Dependencies that decide the order: K1 comes before K5 (the Q8_0 scale is stored as F16); K2 before K6 (the dot is specified against the decoded values); K4's reference path before any optimized K4 (T2 needs an oracle); K10's layout is fixed in Wave 3 so that K9 does not change when F16 arrives; K8's iterative table is built before any position-table optimization.

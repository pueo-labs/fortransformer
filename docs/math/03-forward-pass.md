# 3. The forward pass

Every kernel of one decoder layer, in the order the graph runs them: embedding, matrix-vector products, RMSNorm, RoPE, attention, KV cache, SwiGLU, residuals, final norm and logits. Each section gives the equation and why it is correct, the llama.cpp reference at `b13043` (`6606b17d`), the Fortran form, the error analysis, and the oracle with a tolerance derived from it. Notation: [index](../math.md#notation); error model: [chapter 1](01-numbers.md).

## 3.1 Embedding (K3)

$`h_t = E_{:,\,\mathrm{id}_t}`$, with $`E`$ of shape $`(d, V)`$: GGUF stores `token_embd.weight` with the model width contiguous (`ne[0] = d`), which is exactly Fortran's `E(d, V)`, so one token is one contiguous column. Token ids are zero-based in the file; the single `+1` is applied at one boundary in the code. Using the wrong index yields fluent nonsense, because neighboring ids are related strings.

Reference: `ggml_get_rows` (`ops.cpp:5388-5430` for quantized rows, which decode through the type's `to_float`; F32 variant `:5514`). Quantized rows use the decoders of [section 2.2](02-quantization.md#22-the-formats-decoders-kernel-k2). Exact copy or exact decode: tolerance T0. Oracle: the first-layer input from `llama-eval-callback` on the fixture prompt.

## 3.2 Matrix-vector and matrix-matrix products (K4)

**Equation.** For $`W\in\mathbb R^{n_{\mathrm{in}}\times n_{\mathrm{out}}}`$ stored as `W(n_in, n_out)`,

```math
y_j = \sum_{i=1}^{n_{\mathrm{in}}} W_{ij}\,x_i , \qquad Y_{jt} = \sum_{i} W_{ij}X_{it}.
```

Column $`j`$ of `W` is contiguous in memory and holds the weights of output $`j`$, so each output is a dot product of two contiguous vectors; this is the "dot form". The alternative "axpy form" ($`y \mathrel{+}= x_i W_{:,i}`$) reads a column per input and updates the whole output vector $`n_{\mathrm{in}}`$ times; it needs $`y`$ in cache and loses the independent-output structure that parallel loops want. GGUF's layout makes the dot form the natural one: no transpose at load.

**Reference semantics** (`ggml/src/ggml-cpu/ggml-cpu.c:1279`): one `vec_dot` over the entire input row per output element; threads split output rows and never an inner sum. The activation is first converted to the weight type's `vec_dot_type` (`:1460`, table `:218-340`; [section 2.3](02-quantization.md#23-activation-quantization-kernel-k5)). For F32 the dot is the loop of [section 1.2](01-numbers.md#12-dot-products): in builds with SIMD it is `float` partial sums in 32 (AVX2), 64 (AVX-512) or 16 (NEON) lanes (`vec.cpp:18-19`, `:107-125`; `simd-mappings.h:358`, `:473`, `:608`), and in the non-SIMD build it is a sequential `double` sum of products rounded to float (`vec.cpp:128-133`). F16 weights widen to F32 (`vec.cpp:380-458`). A fused `wqkv` tensor is split by views (`llama-graph.cpp:2076-2150`); biases (Qwen2) are added after (`:2208-2211` for the FFN).

**Fortran, reference path.** Sequential, binary64 accumulator, products rounded to binary32 first, no contraction:

```fortran
pure subroutine matvec_ref(y, W, x)
  real(real32), intent(out) :: y(:)
  real(real32), intent(in), contiguous :: W(:, :), x(:)      ! W(n_in, n_out)
  real(real64) :: s
  real(real32) :: p
  integer :: i, j
  do j = 1, size(W, 2)
    s = 0.0_real64
    do i = 1, size(W, 1)
      p = W(i, j) * x(i)                                      ! rounded to binary32, like (ggml_float)(x[i]*y[i])
      s = s + real(p, real64)
    end do
    y(j) = real(s, real32)
  end do
end subroutine
```

**Optimized paths (a measured choice).** Candidates, each a labeled row in the benchmark table: (a) the loop above; (b) `do concurrent (j = 1:n_out)` with an inner `dot_product(W(:, j), x)`; (c) a hand-blocked loop with $`k`$ independent binary32 accumulators (the `acc(k)` array form, whose inner loop over $`k`$ has no dependence and vectorizes without reassociation) and a tile over $`j`$ and, in prefill, over tokens, so a loaded `W(:, j)` is reused across several columns of `X`; (d) the `matmul` intrinsic, `y = matmul(x, W)` (the vector case) or `Y = matmul(transpose(W), X)`. (d) is standard Fortran but a compiler-supplied kernel (libgfortran's code, or a library with `-fexternal-blas`, which is forbidden), so it is measured and labeled and never the default. The default is the fastest hand-written variant that clears a margin stated in advance (ROADMAP, Wave 8).

**Error and tolerance.** The reference path is bounded by $`(2u+\gamma^{(64)}_n)S`$ and each optimized order by the table in [section 1.2](01-numbers.md#12-dot-products); the T2 gate between them is $`(\gamma_{m_\omega}+2u+\gamma^{(64)}_n)S`$ with $`S=\sum_i\lvert W_{ij}x_i\rvert`$ computed by the test. On the x86-64 R2 reference build the reference path was confirmed against `llama.cpp` `b13043` in [docs/parity.md](../parity.md) section 7; on other architectures or optimized builds the T2/T3 gate applies. Oracle: dumps named `Qcur`, `Kcur`, `Vcur`, `attn_out`, `ffn_up`, `ffn_gate`, `ffn_out`, `result_output` from `llama-eval-callback`, and random matrices of the model's shapes.

**GPU fit.** A thread per output $`j`$ reading `W(:, j)` strides by $`n_{\mathrm{in}}`$ between neighbouring threads (uncoalesced). Repacking to `Wg(n_out, n_in)` lets neighbouring threads read neighbouring $`j`$ while each thread loops over $`i`$ in the reference order. Confirmed on NVIDIA RTX 4090 (`nvfortran 26.3-0 -Mnofma -stdpar=gpu`, Issue [#13](https://github.com/pueo-labs/fortransformer/issues/13), [docs/benchmarks.md](../benchmarks.md) section 2.7): `Wg(n_out, n_in)` achieved **`2.10x` pure GPU kernel speedup** (`11.10 ms -> 5.27 ms` median on `4096x4096` via `nsys`) with `0` bit differences (T0) against the CPU layout. The [Gorgon Halo probe](../gorgon-halo.md) also preserved every output bit. Intel hardware validation is open ([#15](https://github.com/pueo-labs/fortransformer/issues/15)).

## 3.3 RMSNorm (K7)

**Equation.**

```math
\mathrm{RMSNorm}(x; g)_i = g_i\,\frac{x_i}{\sqrt{\frac1d\sum_{k=1}^d x_k^2+\varepsilon}} .
```

**Why this form.** With $`\varepsilon\to0`$ the map $`x\mapsto x/\mathrm{rms}(x)`$ is invariant under $`x\mapsto cx`$ for $`c>0`$ and sends $`x`$ to the sphere of radius $`\sqrt d`$; the gain $`g`$ then rescales each coordinate (Zhang and Sennrich, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467), LayerNorm without the mean subtraction). A residual stream whose norm grows with depth therefore does not change what the block after the norm sees. $`\varepsilon`$ comes from the file (`layer_norm_rms_epsilon`; $`10^{-5}`$ in the fixtures).

**Reference** (`ops.cpp:4230-4293`): `sum += (ggml_float)(x[i]*x[i])` (the square is rounded to float, then widened, summed in double: `:4266`); `mean = sum/ne00` converted to float; `scale = 1.0f/sqrtf(mean + eps)`; output `x[i] * scale * w[i]`, evaluated left to right (`:4276-4284` for the fused multiply). In the graph the norm is followed by the weight multiply (`models/llama.cpp:132-134`, `:172-174`, `:215-217`).

**Fortran:**

```fortran
pure subroutine rmsnorm_ref(y, x, w, eps)
  real(real32), intent(out) :: y(:)
  real(real32), intent(in), contiguous :: x(:), w(:)
  real(real32), intent(in) :: eps
  real(real64) :: s
  real(real32) :: p, mean, scale_
  integer :: i
  s = 0.0_real64
  do i = 1, size(x)
    p = x(i) * x(i)                       ! float square, as in the reference
    s = s + real(p, real64)
  end do
  mean = real(s / real(size(x), real64), real32)
  scale_ = 1.0_real32 / sqrt(mean + eps)
  do i = 1, size(x)
    y(i) = (x(i) * scale_) * w(i)
  end do
end subroutine
```

**Error analysis.** Every term of the sum is nonnegative, so $`\sum\lvert x_k^2\rvert = \sum x_k^2`$ and the bound of [section 1.2](01-numbers.md#12-dot-products) is a bound on the *relative* error of the sum itself (no cancellation): a binary32 accumulator gives $`\gamma_d`$, the reference's binary64 accumulator gives $`u + \gamma^{(64)}_d`$. Write the relative errors in order: the mean $`\varepsilon_1\le\gamma_d+u`$ (accumulation, then the division by $`d`$); $`+\varepsilon`$ adds $`u`$; the square root halves what it receives and adds $`u`$; the reciprocal adds $`u`$. Hence

```math
\left\lvert\frac{\widehat{\mathrm{scale}}-\mathrm{scale}}{\mathrm{scale}}\right\rvert \;\le\; \tfrac12\gamma_d + 3u + O(u^2)\ \ (\text{binary32 accumulator}), \qquad \le\; \tfrac12 u + \tfrac12\gamma^{(64)}_d + 3u\ \ (\text{reference}),
```

and the output $`y_i`$ adds two more roundings, $`2u`$. **Checked** ([`check_rms.f90`](checks/check_rms.f90), 20,000 heavy-tailed vectors per width, error of the scale against binary64):

| $`d`$ | $`\gamma_d`$ | max rel. error of sum, binary32 | max rel. error of scale, binary32 acc. | bound $`\tfrac12\gamma_d+3u`$ | scale error, reference path | bound ($`\approx 3.5u`$) |
|---|---|---|---|---|---|---|
| 64 | $`3.8\times10^{-6}`$ | $`5.5\times10^{-7}`$ | $`2.8\times10^{-7}`$ | $`2.1\times10^{-6}`$ | $`1.30\times10^{-7}`$ | $`2.1\times10^{-7}`$ |
| 288 | $`1.7\times10^{-5}`$ | $`1.1\times10^{-6}`$ | $`5.5\times10^{-7}`$ | $`8.8\times10^{-6}`$ | $`1.24\times10^{-7}`$ | $`2.1\times10^{-7}`$ |
| 576 | $`3.4\times10^{-5}`$ | $`1.5\times10^{-6}`$ | $`8.4\times10^{-7}`$ | $`1.7\times10^{-5}`$ | $`1.27\times10^{-7}`$ | $`2.1\times10^{-7}`$ |
| 4096 | $`2.4\times10^{-4}`$ | $`4.7\times10^{-6}`$ | $`2.3\times10^{-6}`$ | $`1.2\times10^{-4}`$ | $`1.22\times10^{-7}`$ | $`2.1\times10^{-7}`$ |

The reference path's scale error stays at about $`2u`$ independent of $`d`$: accumulating in binary64 removes the $`d`$-dependence that a binary32 accumulator would add. This is why the reference accumulates in double, and why the optimized path may use a binary32 accumulator for small $`d`$ only with the derived bound as its gate.

**Tolerance.** Reference path: T0. Optimized path against the reference path, elementwise: $`\lvert\hat y_i-\hat y_i^{\mathrm{ref}}\rvert\le(\tfrac12\gamma_d+11u)\lvert y_i\rvert`$ (the optimized path contributes $`\tfrac12\gamma_d+3u+2u`$, the reference $`3.5u+2u`$, and the sum is rounded up). Edge cases to test: an all-zero input (finite scale thanks to $`\varepsilon`$); inputs whose float square overflows (the reference squares in float and overflows too, so the test pins that behavior).

**GPU fit.** One row per token in decode; a sequential double sum is cheap. A GPU path with a chunked two-stage sum (partial sums into an array, then a second loop; no `reduce`) changes the order, so it is T2 with the binary32-accumulator bound.

## 3.4 Rotary position embedding (K8)

**Construction.** Split a head vector of rotary width $`n_r`$ into $`n_r/2`$ pairs. Pair $`k`$ ($`k=0,\dots,n_r/2-1`$) at position $`p`$ is rotated by the angle $`p\,\omega_k`$:

```math
\omega_k = b^{-2k/n_r}, \qquad \begin{pmatrix} x'_a\\ x'_b\end{pmatrix} = \begin{pmatrix}\cos p\omega_k & -\sin p\omega_k\\ \sin p\omega_k & \cos p\omega_k\end{pmatrix}\begin{pmatrix} x_a\\ x_b\end{pmatrix},
```

with base $`b`$ (`rope.freq_base`, default 10000 in llama.cpp, `llama-model.cpp:1743-1744`). Channels beyond $`n_r`$ are copied unchanged. This is multiplication of $`x_a+ix_b`$ by $`e^{ip\omega_k}`$ (Su et al., RoFormer, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)).

**Why the score depends only on the offset.** Write $`R(\alpha)`$ for the rotation by $`\alpha`$; $`R(\alpha)^{\top}=R(-\alpha)`$ and $`R(\alpha)R(\beta)=R(\alpha+\beta)`$. For the query at position $`m`$ and the key at position $`n`$,

```math
\bigl(R(m\omega)q\bigr)^{\top}\bigl(R(n\omega)k\bigr) = q^{\top}R(-m\omega)R(n\omega)\,k = q^{\top}R\bigl((n-m)\omega\bigr)\,k ,
```

summed over pairs. Absolute positions never appear in a score; this is the property the whole kernel exists to provide, and it holds only as accurately as the table angles are accurate (below). **Checked:** `check_rope.f90` ([source](checks/check_rope.f90)), 1000 random cases in binary64 (largest difference $`2\times10^{-13}`$, from binary64 angle rounding near 2000 rad), plus the binary32 iterative-table drift at fixed offset 7 relative to position 100 (up to $`4.7\times10^{-6}`$ at base position 2047, $`1.4\times10^{-4}`$ at 32767, and $`1.5\times10^{-4}`$ at 131071).

**Pairing variants.** NORMAL rotates adjacent channels $`(2k, 2k+1)`$ (`ops.cpp:6566`, `rotate_pairs` at `:6423-6440`); NEOX rotates $`(k, k+n_r/2)`$ (`:6572`). They are the same operation on a permuted basis: the Hugging Face Llama layout is half-split, and llama.cpp's converter permutes the query and key weight rows so that GGUF Llama models use adjacent pairs (`conversion/llama.py:176-182`, applied at `:275-277`). Llama architectures use NORMAL (`llama-model.cpp:3931`, `:3982`), Qwen2 uses NEOX (`:4007`, `:4080`); **verify per architecture**. A wrong pairing produces text that is grammatical for a few tokens and then degrades, because nearby positions still receive nearly right rotations. One kernel with the pair stride as an argument implements both.

**Scaling variants** (`ops.cpp:6318-6352`). The table entry for pair $`k`$ is computed from $`\theta=\theta_{\mathrm{ext}}/\mathrm{ff}_k`$ where $`\mathrm{ff}_k`$ is an optional per-pair frequency factor (`rope_freqs`, e.g. Llama 3 style), then $`\theta_{\mathrm{interp}} = f_s\theta`$ with $`f_s=1/\text{rope.scaling.factor}`$ (`llama-model.cpp:1765`). YaRN applies only when `ext_factor` $`\ne0`$ (`llama-context.cpp:267-278`): $`\theta = \theta_{\mathrm{interp}}(1-r_k)+\theta r_k`$ with the ramp $`r_k`$ and magnitude scale $`\mathrm{mscale}\mathrel{*}=1+0.1\ln(1/f_s)`$. With $`\mathrm{ext\_factor}=0`$ and $`f_s=1`$ the angle is used as is, and $`\cos`$, $`\sin`$ are multiplied by `attn_factor` (default 1). The RoPE module takes the frequency vector as an input, so each extension is a change to table construction only.

**Reference table construction** (`ops.cpp:6335-6352`, `:6503`): `theta_scale = powf(freq_base, -2.0f/n_dims)`; then, per position, `theta = p` (as float) and per pair `theta *= theta_scale` after the table entry is formed from `cosf(theta)` and `sinf(theta)`. The angle of pair $`k`$ is therefore $`p\,\hat s^{\,k}`$ built by $`k`$ successive float multiplications, **not** `p * omega_k`; a table built the second way does not match.

```fortran
pure subroutine rope_table(cs, sn, p, n_r, freq_base)       ! one position; cs, sn dimensioned n_r/2
  real(real32), intent(out) :: cs(:), sn(:)
  integer, intent(in) :: p, n_r
  real(real32), intent(in) :: freq_base
  real(real32) :: theta, theta_scale
  integer :: k
  theta_scale = freq_base ** (-2.0_real32 / real(n_r, real32))   ! powf
  theta = real(p, real32)
  do k = 1, n_r / 2
    cs(k) = cos(theta); sn(k) = sin(theta)
    theta = theta * theta_scale
  end do
end subroutine
```

**Angle numerics.** In `ggml_rope_cache_init` (`ops.cpp:6335-6349`, `:6503`), pair 0 uses `theta = theta_base = p` as a binary32 float, which is exact for every integer $`p < 2^{24}`$ (zero angle error). The angle error enters on pairs $`k \ge 1`$ through the iterated product `theta *= theta_scale` with a rounded `theta_scale = powf(freq_base, -2.0f/n_dims)`, growing with both $`p`$ and the pair index: at $`n_r=64, b=10^4`$, the worst error is $`1.96\times10^{-4}`$ rad at $`p=8191`$ (pair 4) and $`1.37\times10^{-3}`$ rad at $`p=131071`$ (pair 8). A rotation by an angle off by $`\delta`$ moves a vector by $`\delta\lVert x\rVert`$, so each pair adds at most $`\delta_q\lVert q\rVert\lVert k\rVert+\delta_k\lVert q\rVert\lVert k\rVert`$ to a score. **Checked** ([`check_rope.f90`](checks/check_rope.f90), $`n_r=64`$, $`b=10^4`$; error of the table angle against binary64, maximum over all 32 pairs):

| Position $`p`$ | iterative angle error (rad) | direct `p * f` angle error | max $`\lvert\cos,\sin\rvert`$ error, iterative |
|---|---|---|---|
| 1 | $`1.0\times10^{-8}`$ | $`1.0\times10^{-8}`$ | $`2.9\times10^{-8}`$ |
| 2047 | $`6.2\times10^{-5}`$ | $`2.6\times10^{-5}`$ | $`6.2\times10^{-5}`$ |
| 8191 | $`2.0\times10^{-4}`$ | $`1.7\times10^{-4}`$ | $`2.0\times10^{-4}`$ |
| 131071 | $`1.4\times10^{-3}`$ | $`1.7\times10^{-3}`$ | $`1.3\times10^{-3}`$ |

Iterative and direct construction are equally inaccurate (both about $`p\cdot u`$); neither is "better". At long contexts the table error dominates the attention score error by three to four orders of magnitude over the dot-product rounding of [section 1.2](01-numbers.md#12-dot-products). Parity mode copies the iterative construction bit for bit; an **accurate mode** (angle in binary64, `cos` and `sin` evaluated in binary64, rounded once) is a separate measured option whose benefit is measured on long-context perplexity.

**Tolerance and oracle.** Table entries: T1 (the same `cosf`, `sinf`, `powf` from the same libm gives equal bits; otherwise the difference is whatever the two libm versions allow, which the test measures and records). The rotation itself is two products and a sum per pair, bounded by $`\gamma_2`$ relative to $`\lvert x_a\cos\rvert+\lvert x_b\sin\rvert`$ with no contraction (the reference build disables it), T0 otherwise. Oracle: `Qcur` and `Kcur` after RoPE (callback names set in `models/llama.cpp:143-144`) at positions 0, 1, a middle position, and the last position of the fixture context, plus a table-only test at a large $`p`$ that catches iterated-versus-direct construction.

**GPU fit.** `do concurrent (h, k)` per token, with the tables in device-visible memory. Confirmed in the RTX 4090 spike (`nvfortran 26.3-0`, [docs/benchmarks.md](../benchmarks.md) section 2.7): device `cos`/`sin`/`exp` differed from host glibc libm by at most `2`/`2`/`1` ULP over 1,000 points, so a table built on the host keeps GPU RoPE at T0 against the host table, and a device-built table is T2.

## 3.5 Attention (K9)

**Equations.** For query head $`h`$ ($`1\le h\le H`$) at position $`p`$, served by key/value head $`g(h)`$, over the cached positions $`t=1,\dots,p`$ (one-based here):

```math
s_t = \sigma\,\langle q_h,\,k_{g(h),t}\rangle,\qquad a = \mathrm{softmax}(s),\qquad o_h = \sum_{t=1}^{p} a_t\,v_{g(h),t},\qquad \sigma = \frac{1}{\sqrt{d_h}} ,
```

and the heads' outputs are concatenated and projected by $`W_o`$. In llama.cpp $`\sigma`$ is `1.0f/sqrtf(float(n_embd_head))` (`models/llama.cpp:122`), applied to the score after the dot product, not to $`q`$ (`soft_max_ext(kq, mask, scale)`, `llama-graph.cpp:3339`). For $`d_h=8`$ and $`d_h=48`$ (the two fixture families) $`\sigma`$ is irrational and its rounding matters; only for $`d_h`$ a power of four is it exact.

**Why $`\sigma`$.** If the entries of $`q`$ and $`k`$ were independent with mean zero and variance one, $`\langle q,k\rangle`$ would have variance $`d_h`$; scaling restores unit variance and keeps the softmax away from a one-hot regime. This motivates the constant; correctness here means matching the reference.

**Grouped-query attention.** With $`G=H/H_{kv}`$ query heads per key/value head,

```math
g(h) = \lceil h/G\rceil \quad (\text{one-based}),\qquad i_{kv} = \lfloor i_q/G\rfloor \quad (\text{zero-based}),
```

The zero-based form is `i02 = i12 / r2` in `ggml/src/ggml-cpu/ggml-cpu.c:1217, 1256`. Consecutive query heads share a key/value head and the cache shrinks by $`G`$. **The first fixture already exercises it:** stories260K has 8 query heads and 4 key/value heads ($`G=2`$), read with `gguf-py` from the file; stories15M has $`H=H_{kv}=6`$.

**Causal mask.** The reference adds $`-\infty`$ to every cache cell with position greater than the query's (`llama-kv-cache.cpp:1842-1845`, `mask_drop` at `:1734`, `:1877`) and adds 0 elsewhere; the softmax then gives those cells weight $`e^{-\infty}=0`$ exactly. Because adding exact zeros to a sum changes nothing, **scoring only $`t\le p`$ is equal to the reference bit for bit**, and no mask is materialized. The row maximum is finite (position $`p`$ always sees itself), so $`-\infty`$ never enters arithmetic.

**Softmax: stability and error.** Let $`m=\max_t s_t`$ and $`z_t=s_t-m\le0`$.

*Shift invariance.* $`e^{s_t}/\sum_u e^{s_u} = e^{s_t-m}/\sum_u e^{s_u-m}`$, since $`e^{m}`$ cancels.

*Stability.* All exponent arguments are $`\le0`$, so $`e^{z_t}\in(0,1]`$ and nothing overflows. The largest term has $`z=0`$, so $`e^0=1`$ exactly and the denominator lies in $`[1,n]`$: it can neither underflow nor vanish. Without the shift, $`e^{s}`$ overflows binary32 for $`s>88.7`$ (**checked:** `exp(1000.0)` is $`+\infty`$ while `exp(1000.0-1000.0)` is 1), and scores that large occur.

*Error.* Let $`\hat z_t=\mathrm{fl}(s_t-m)`$, so $`\hat z_t=z_t(1+\delta)`$, $`\lvert\delta\rvert\le u`$ (the subtraction of the exactly representable $`m`$ from $`s_t`$ is rounded once). The argument error $`\lvert z_t\rvert u`$ becomes a relative error of $`e^{z_t}`$ of the same size, plus the error $`\epsilon`$ ulp of the library `exp`, which is at most $`2\epsilon u`$ relative. The denominator is a weighted combination of these errors, with weights $`p_j`$; since $`-\sum_jp_jz_j = H(p)-\ln Z\le\ln n`$ (for $`Z\ge1`$ and entropy $`H(p)\le\ln n`$), its relative error is at most $`(2\epsilon+\ln n)u`$, plus the rounding of the reciprocal and of the final product, $`2u`$. Altogether

```math
\frac{\lvert\hat p_t-p_t\rvert}{p_t} \;\le\; \bigl(\lvert z_t\rvert + 4\epsilon + 2 + \ln n\bigr)\,u + O(u^2)
```

for the reference's binary64 denominator, with $`\epsilon=0.5`$ for libm and $`1.95`$ for ggml's vector `expf`. **Checked** ([`check_softmax.f90`](checks/check_softmax.f90): $`n=2048`$, 2000 trials per spread, exact softmax of the same binary32 scores in binary64): the largest observed ratio of error to bound is 0.30, 0.52 and 0.78 for score spreads 1.7, 6.8 and 17. The relative error of the *smallest* probabilities grows with $`\lvert z_t\rvert`$ (hence the first term) but their contribution to $`o_h`$ is weighted by $`p_t`$, so the absolute error of the output stays $`O(u)`$.

**Reference softmax** (`ops.cpp:5940-6050`): `wp = x*scale + slope*mask` (`:6002`), maximum, then `ggml_vec_soft_max_f32` (`vec.cpp:704-777`). On the x86-64 R2 build (`__SSE2__` defined, no `__FMA__`), `ggml_vec_soft_max_f32` (`vec.cpp:725-738`) evaluates the non-FMA SSE2 `ggml_v_expf` (`vec.h:1336-1378`, including its special-range branches for $`\lvert n\rvert>126`$ and $`\lvert n\rvert>192`$ at `vec.h:1365-1377`) on blocks of four, reduces each group of four in binary32 as `(v0 + v1) + (v2 + v3)` (`vec.cpp:733-736`) before adding that binary32 sum to the `double` accumulator, and evaluates the $`n\bmod 4`$ scalar tail with libm `expf` (`vec.cpp:772-777`). Finally `sum = 1.0/sum` and a float scale of the row (`ops.cpp:6031`, `:6038`).

**Reference value mix.** With `-fa off` the cache of V is stored transposed (position contiguous, [section 3.6](#36-kv-cache-k10)) and `kqv = mul_mat(v, kq)` (`llama-graph.cpp:3349`) is, per output channel, a `vec_dot` over positions: on the R2 build a sequential double sum of float products. The reference Fortran therefore writes the value mix as a **dot product over $`t`$ per channel** in binary64, not as an axpy in float; an optimized path may use the axpy form $`o \mathrel{+}= a_t v_t`$ with float accumulation and is gated by $`\gamma_p\sum_t a_t\lvert v_{t,c}\rvert`$.

```fortran
! one head, reference path (x86-64 R2): positions 1..npos, k(:, t), v(:, t) contiguous in the head dimension
do t = 1, npos
  s(t) = scale_ * dot_ref(q, k(:, t))                        ! the same loop as matvec_ref, then * sigma
end do
mx = maxval(s(1:npos))
sum_ = 0.0_real64
nb = npos - mod(npos, 4)
do t = 1, nb, 4                                              ! SSE2 non-FMA ggml_v_expf + 4-lane binary32 reduction
  e(t)     = v_expf_sse2_ref(s(t)     - mx)
  e(t + 1) = v_expf_sse2_ref(s(t + 1) - mx)
  e(t + 2) = v_expf_sse2_ref(s(t + 2) - mx)
  e(t + 3) = v_expf_sse2_ref(s(t + 3) - mx)
  blk = (e(t) + e(t + 1)) + (e(t + 2) + e(t + 3))
  sum_ = sum_ + real(blk, real64)
end do
do t = nb + 1, npos                                          ! scalar tail
  e(t) = real(exp(real(s(t) - mx, real64)), real32)
  sum_ = sum_ + real(e(t), real64)
end do
inv = real(1.0_real64 / sum_, real32)
do t = 1, npos; a(t) = e(t) * inv; end do
do c = 1, d_h                                               ! o(c) = dot over t, binary64
  acc = 0.0_real64
  do t = 1, npos
    acc = acc + real(v(c, t) * a(t), real64)
  end do
  o(c) = real(acc, real32)
end do
```

**Online softmax (the fused path).** Process scores one at a time with running maximum $`m`$, normalizer $`l`$, accumulator $`o`$:

```math
m' = \max(m, s_t),\qquad l' = l\,e^{m-m'} + e^{s_t-m'},\qquad o' = o\,e^{m-m'} + e^{s_t-m'}v_t,\qquad o_h = o/l .
```

*Proof by induction:* after $`j`$ steps $`m_j=\max_{i\le j}s_i`$, $`l_j=\sum_{i\le j}e^{s_i-m_j}`$, $`o_j=\sum_{i\le j}e^{s_i-m_j}v_i`$; the update multiplies the old sums by $`e^{m_j-m_{j+1}}`$, which gives $`\sum_{i\le j}e^{s_i-m_{j+1}}`$ and adds the new term. Every exponent is $`\le0`$, so there is no overflow either (Milakov and Gimelshein, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867); blockwise in FlashAttention, Dao et al., [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)). **Checked** (throwaway numpy script, not committed): equal to the two-pass result to $`2.4\times10^{-15}`$ at $`n=1000`$ in binary64. It reads the scores once instead of three times but changes the summation order, and llama.cpp's fused path keeps `S` and `M` in `float` (`ops.cpp:9068-9069`, update at `:9129-9175`), not in `double` as the non-fused softmax does. The fused path therefore cannot be bit-identical to the non-fused one; the reference runs use `-fa off` (default is auto, `llama-context.cpp:4475`), and the fused path is a separate T2 kernel.

**Tolerance and oracle.** Scores: T0 (the K4 order). The four-lane softmax path targets T0 against x86-64 R2 with the same arithmetic. For the final one to three entries we subtract in binary32, evaluate the exponential in binary64 and round once to binary32 before the accumulation. This avoids a measured one-bit host/device disagreement in `expf` on gfx1151. A library `expf` near a rounding midpoint may differ by a bit from this path. Compare the scalar tail to R2 at T1 with the bound above. The internal Fortran tests still require bit equality between serial and parallel attention. Value mix: T0 on the reference form. Oracle: dumps `kq`, `kq_soft_max`, `kqv` and `attn_out` (`llama-graph.cpp:3313`, near `:3340` and `:3350`; `models/llama.cpp:160`) at position 0 (the softmax of one element is exactly 1), a short prompt, and a prompt where every query sees a different cache length; synthetic shapes with $`H_{kv}=1`$ and $`H_{kv}=H`$.

**GPU fit.** `do concurrent (h, t)` for scores and value mix. The row maximum and the sum are reductions: a chunked two-pass sum in the same module (no `reduce`). GPU softmax is T2. At long context the KV read is the bandwidth limit ([chapter 5](05-cost.md)), so the layout below matters.

## 3.6 KV cache (K10)

**Layout in llama.cpp.** Per layer, $`K`$ is a tensor $`(d_h H_{kv}, n_{\mathrm{ctx}})`$: the $`d_hH_{kv}`$ values of one position are contiguous, position slowest (`llama-kv-cache.cpp:1425-1443`, `cpy_k` `:1497-1530`). With `-fa off`, $`V`$ is stored **transposed**, position fastest (`:1458-1475`; `v_trans` follows `!cparams.flash_attn`, `llama-model.cpp:3181`), written by a transposing copy (`cpy_v`, `:1532-`). The cache is padded to multiples of 256 (`:1321-1326`, `:1404-1422`). The default cache type is F16 (`common/common.h:365-366`); the reference configuration uses F32 (`--cache-type-k f32 --cache-type-v f32`).

**Fortran decision.** `K(d_h, H_kv, n_ctx)` and `V(d_h, H_kv, n_ctx)` per layer, position last: appending a token writes one contiguous slab and the score loop reads `K(:, g, t)` contiguously. This differs from llama.cpp's transposed $`V`$; the arithmetic is the same because the value mix sums over $`t`$ in the same order. The cache is allocated once at load for the full context and never reallocated; a context overflow is a clean error, not a silent shift. A position-fastest $`V`$ (coalesced when GPU threads span positions) is a Wave 10 alternative to measure.

**F16 cache error.** Storing $`k`$ and $`v`$ through the binary16 codec gives each element a relative error $`\le2^{-11}`$ (normal range). With $`\hat k_i=k_i(1+\delta_i)`$, $`\lvert\delta_i\rvert\le2^{-11}`$, the score changes by at most $`\sigma\,2^{-11}\sum_i\lvert q_ik_i\rvert`$, and each of the two dot products adds its own rounding, so the gate against the F32-cache path is $`\lvert\hat s-s\rvert\le(2^{-11}+2\gamma_{d_h})\,\sigma\sum_i\lvert q_ik_i\rvert`$. The value mix inherits $`2^{-11}\sum_t a_t\lvert v_{t,c}\rvert`$ in the same way. The softmax between them amplifies a score error $`\Delta s`$ into a relative probability error of at most $`2\lvert\Delta s\rvert_\infty`$ (the Jacobian argument of [section 4.1](04-decoding.md#41-logits-softmax-and-greedy-decoding)). Bytes per position: $`2LH_{kv}d_h`$ values times 4 (F32) or 2 (F16).

**Oracle.** After each decode step the cache equals the `Kcur` and `Vcur` dumps (up to the binary16 rounding rule in F16 mode).

**GPU fit.** The cache stays resident in GPU-visible memory for the whole run; on unified-memory hardware it is the same array; on separate-memory hardware it is the one buffer that must stay on the device (Wave 10 memory design).

## 3.7 SiLU and SwiGLU (K11)

**Equation.** $`\mathrm{FFN}(x) = W_{\mathrm{down}}\bigl(\mathrm{silu}(W_{\mathrm{gate}}x)\odot(W_{\mathrm{up}}x)\bigr)`$ with $`\mathrm{silu}(a)=a/(1+e^{-a})`$ (Shazeer, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)). The gate is an input-dependent mask: hidden unit $`i`$ is passed with weight $`\mathrm{silu}(\text{gate}_i)`$ and carries the value $`\text{up}_i`$.

**Reference.** `build_ffn` with `LLM_FFN_SILU` and `LLM_FFN_PAR` calls `ggml_swiglu_split(gate, up)` $`=\mathrm{silu}(\text{gate})\cdot\text{up}`$ (`llama-graph.cpp:2191-2260`, `models/llama.cpp:177-182`); on CPU `ggml_vec_swiglu_f32` computes `ggml_silu_f32(x[i]) * g[i]` with `ggml_silu_f32(x) = x/(1.0f + expf(-x))` (`vec.h:1090-1092`, `vec.cpp:469-472`, `:500-540`, call at `ops.cpp:3420`). On x86-64 R2 (`__SSE2__`, no FMA) and on AVX2/AVX-512/NEON builds, both `ggml_vec_silu_f32` and `ggml_vec_swiglu_f32` take the vector branch using `ggml_v_expf` on blocks of 4 (or wider) and libm `expf` only on the scalar tail. Multiplication order: the silu result first, then the up value.

**Fortran:** reference path for x86-64 R2 uses `v_expf_sse2_ref(-x(i))` on blocks of 4 (`i = 1..n - mod(n, 4)`) and `exp(-x(i))` on the `n mod 4` tail, forming `(x(i) / (1.0_real32 + e)) * g(i)`. For finite inputs with `-x` at or above binary32 `0x42B17218`, the exponential saturates to positive infinity. Bound the evaluated argument by its predecessor `0x42B17217` before selecting infinity. This preserves signed zero in SiLU even if a compiler evaluates both branches, without setting an overflow flag. Plain scalar form (T1): `y = (x / (1.0_real32 + exp(-x))) * g`.

**Error.** Let $`E=\mathrm{fl}(e^{-a})`$ with $`\epsilon`$ ulp error, relative error $`\le2\epsilon u`$. Then $`1+E`$ adds at most $`u`$ (and $`E/(1+E)\le1`$ weights the first error by at most 1), the division adds $`u`$, and the product with $`\text{up}`$ adds $`u`$:

```math
\text{silu: } \le (2\epsilon+2)u + O(u^2), \qquad \text{SwiGLU: } \le (2\epsilon+3)u + O(u^2).
```

**Checked** ([`check_softmax.f90`](checks/check_softmax.f90), $`4\times10^6`$ inputs in $`[-30,30]`$, libm $`\epsilon=0.5`$): the largest observed relative error of silu is 0.97 of the bound $`3u`$, so the bound is nearly tight. For large negative $`a`$, $`e^{-a}`$ overflows to $`+\infty`$ and $`a/(1+\infty)`$ is $`-0`$, the correct limit (checked at $`a=-200,-104`$; at $`a=-88`$ the result $`-5.3\times10^{-37}`$ is a normal number).

**Tolerance and oracle.** T0 on x86-64 R2 for the reference path implementing non-FMA SSE2 `v_expf_sse2_ref` on blocks of 4 and libm `exp` on the tail (with same libm on the tail, and unit tests covering the special-range branches $`\lvert n\rvert>126`$ and $`\lvert n\rvert>192`$ at `vec.h:1365-1377`). Plain libm `exp` against R2 or native SIMD llama.cpp is T1 within $`(2\cdot1.95+3)u`$ plus the Fortran side's $`(2\cdot0.5+3)u`$, about $`11u`$ relative. Oracle: the `ffn_swiglu` dump; a scalar test over $`10^6`$ values including $`\lvert a\rvert`$ near 88 and 104 (the vector `expf` flush thresholds, `vec.h:1276-1279`).

**GPU fit.** Pure elementwise; fused with the output of the two matvecs where the compiler allows, otherwise `do concurrent` over $`i`$. Fusing the gate and up matvecs (one pass over the output index, the input in cache) halves the passes over the input; it is an optimization under T2, not the reference.

## 3.8 Residual adds and biases (K12)

$`h \leftarrow h + f(h)`$ after attention and after the FFN; optional $`+b`$ after a projection (Qwen2, `llama-graph.cpp:2208-2211`, `build_qkv`). One rounding per element: $`\lvert\hat h-h\rvert\le u\lvert h+f\rvert`$ per add, and across $`L`$ layers the stream accumulates $`2L`$ such additions, which is why the stream stays in binary32 even when weights are 4-bit. Reference `ggml_add` (`models/llama.cpp:166`, `:204`). Fortran: whole-array `h = h + a` on contiguous arrays (single rounding, so T0). Oracle: `ffn_inp` and `l_out` per layer.

## 3.9 Final norm and logits (K13)

$`z_v = \sum_i W^{\mathrm{out}}_{iv}\,\hat h_i`$ with $`\hat h=\mathrm{RMSNorm}(h_{\mathrm{last}};g_{\mathrm{out}})`$ (`models/llama.cpp:215-224`). Without `output.weight` in the file the token embedding is reused (tied embeddings, `models/llama.cpp:37-46`); **stories260K and stories15M both ship a separate `output.weight`** (read with `gguf-py`). Generation needs only the last position, so `ggml_get_rows` on `inp_out_ids` drops the other rows before the last layer's FFN (`models/llama.cpp:162-165`); perplexity and the KL ladder need every position. Logits are binary32 and are the T3 comparison point.

$`V`$ can be 150,000, so this is often the largest single matvec: partition over $`v`$ with `do concurrent`. Its error bound is that of a dot product of length $`d`$ ([section 1.2](01-numbers.md#12-dot-products)) per logit. **Argmax tie rule.** llama.cpp's greedy sampler keeps the first maximum: it scans from index 0 and replaces the selection only on a strictly greater logit (`llama-sampler.cpp:1054-1061`), so the lowest token id wins an exact tie; the Fortran argmax does the same.

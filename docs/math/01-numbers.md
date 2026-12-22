# 1. Numbers

Floating-point model, the dot-product error bound that every tolerance in this plan is derived from, integer rounding, bit manipulation without unsigned types, the binary16 and bfloat16 formats, and `exp`. Notation is defined in [the index](../math.md#notation).

## 1.1 The arithmetic model

For a basic operation $`\circ \in \{+,-,\times,\div,\sqrt{\;}\}`$ in round-to-nearest-even, absent overflow and underflow,

```math
\mathrm{fl}(a \circ b) = (a \circ b)(1+\delta), \qquad \lvert\delta\rvert \le u .
```

The unit roundoff is $`u = 2^{-p}`$ for a significand of $`p`$ bits: $`2^{-24}`$ for binary32, $`2^{-53}`$ for binary64, $`2^{-11}`$ for binary16 and $`2^{-8}`$ for bfloat16. We write $`u`$ for binary32 and $`u_{64}`$ for binary64. Addition, multiplication, division and square root are correctly rounded by IEEE 754; `exp`, `sin`, `cos`, `log` and `pow` are not, and are treated in [section 1.6](#16-exp).

The standard accumulates the products of $`k`$ factors $`(1+\delta_i)^{\pm1}`$ into

```math
\prod_{i=1}^{k}(1+\delta_i)^{\rho_i} = 1+\theta_k, \quad \rho_i=\pm1, \quad \lvert\theta_k\rvert \le \gamma_k := \frac{ku}{1-ku}, \quad ku<1 .
```

(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, Lemma 3.1.) The error unit used below is the unit in the last place, $`\mathrm{ulp}(x)`$, the spacing of binary32 numbers around $`x`$; a correctly rounded result is within $`\tfrac12\mathrm{ulp}`$, which is a relative error of at most $`u`$.

**Contraction.** A fused multiply-add rounds $`ab+c`$ once instead of twice, so it changes results. GCC defaults to `-ffp-contract=fast` and fuses when the target has the instruction ([GCC optimize options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html)); the reference path is built with `-ffp-contract=off`. gfortran honors parentheses unless `-Ofast` is given ([gfortran code-gen options](https://gcc.gnu.org/onlinedocs/gfortran/Code-Gen-Options.html), `-fno-protect-parens`; checked), which is what lets source parentheses pin an evaluation order. Fortran 2018 has no intrinsic that forces a fused operation, so an optimized path cannot ask for one portably.

## 1.2 Dot products

Let $`S = \sum_{i=1}^{n}\lvert x_i y_i\rvert`$.

**Theorem (recursive summation).** The sequential loop `s = s + x(i)*y(i)` in binary32 satisfies

```math
\lvert \mathrm{fl}(x^{\top}y) - x^{\top}y \rvert \le \gamma_n\, S .
```

*Proof.* Term 1 passes through one multiplication and $`n-1`$ additions, term $`i\ge2`$ through one multiplication and $`n-i+1`$ additions: at most $`n`$ rounding errors each. By Lemma 3.1 each computed term is $`x_iy_i(1+\theta^{(i)})`$ with $`\lvert\theta^{(i)}\rvert\le\gamma_n`$, so the error is at most $`\gamma_n\sum_i\lvert x_iy_i\rvert`$. $`\square`$

The bound is on $`S`$, not on $`\lvert x^{\top}y\rvert`$: when the true dot product is small because of cancellation, the relative error of the result can be large, so **a test must compare against $`S`$**, never against $`\lvert y\rvert`$.

Other evaluation orders change only the subscript of $`\gamma`$ (Higham, ch. 3 and 4):

| Order | Bound on $`\lvert\hat y - y\rvert / S`$ |
|---|---|
| Sequential, binary32 | $`\gamma_n`$ |
| $`k`$ accumulators over interleaved lanes, combined sequentially | $`\gamma_{\lceil n/k\rceil + k - 1}`$ |
| $`k`$ accumulators, combined by a balanced tree | $`\gamma_{\lceil n/k\rceil + \lceil\log_2 k\rceil}`$ |
| Pairwise (recursive halving), binary32 | $`\gamma_{\lceil\log_2 n\rceil + 1}`$ |
| Reference path: products rounded to binary32, sum in binary64, result rounded to binary32 | $`2u + \gamma^{(64)}_{n}`$, with $`\gamma^{(64)}_n = nu_{64}/(1-nu_{64})`$ |

The last row is the llama.cpp non-SIMD loop (`ggml/src/ggml-cpu/vec.cpp:128-133`): `sumf += (ggml_float)(x[i]*y[i])`, where `ggml_float` is `double`. Each product costs one $`u`$, the double sum is negligible ($`n u_{64} < 2^{-33}`$ for $`n < 2^{20}`$), and the final narrowing costs one more $`u`$.

**Observed error is far below the bound.** Check program [`check_dot.f90`](checks/check_dot.f90) (gfortran 14.2, `-O2 -ffp-contract=off`; random vectors uniform in $`[-1,1]`$ (mixed) or $`[0,1]`$ (positive), 2000 trials per size, exact reference by exact products summed in binary64):

| $`n`$ | max err / $`\gamma_nS`$ (mixed) | max err / $`\gamma_nS`$ (positive) | rms err / $`uS`$ (mixed) | rms err / $`uS`$ (positive) |
|---|---|---|---|---|
| 64 | 0.056 | 0.119 | 0.41 | 1.9 |
| 576 | 0.0038 | 0.035 | 0.40 | 5.9 |
| 1536 | 0.0015 | 0.025 | 0.39 | 9.8 |
| 4096 | 0.00057 | 0.011 | 0.40 | 14.1 |

All columns are for sequential binary32 accumulation; the generator is seeded, so the table reproduces exactly. For positive data the sequential rms error grows like $`\sqrt n`$ (14.1 at $`n=4096`$ is $`0.22\sqrt{4096}`$), not like $`n`$; the worst case $`n u`$ needs adversarially aligned rounding. In the same runs the binary64-accumulation path stayed at 0.01 to 0.5 $`uS`$, and 16 accumulators and pairwise stayed between those two.

**Derived tolerance for an optimized kernel against the reference path (class T2).** For one output element with $`n`$ inputs, an optimized order $`\omega`$ with subscript $`m_\omega`$ from the table, and $`S`$ computed in binary64 by the test:

```math
\lvert \hat y_\omega - \hat y_{\mathrm{ref}} \rvert \;\le\; \bigl(\gamma_{m_\omega} + 2u + \gamma^{(64)}_n\bigr)\, S .
```

This is a theorem about both kernels, so a violation is a bug, not a calibration miss. Because the bound is loose by one to four orders of magnitude, each kernel also records the *observed* ratio $`\max \lvert\hat y_\omega-\hat y_{\mathrm{ref}}\rvert / S`$ on the model's real tensors as a regression threshold, set at a stated multiple of the first measurement (ROADMAP, Wave 8).

## 1.3 Rounding to integers

llama.cpp uses two different integer roundings, and the difference is the likeliest cause of an off-by-one parity failure.

| Where | C | Rule | Fortran |
|---|---|---|---|
| Q8_0 activation quantization (`ggml-quants.c:273-296`) | `roundf` | ties away from zero | `nint(x)` |
| Q8_K activation quantization (`nearest_int`, `ggml-quants.c:630-635`) | add $`1.5\cdot2^{23}`$, subtract | ties to even (current rounding mode) | `transfer(bias + x, 0_int32) - bias_bits` (checked against `ieee_rint`) |
| Q4_0 and Q4_K weight *encoding* (`ggml-quants.c:138`) | `(int8_t)(x + 8.5f)` | truncation of a positive value: round half up | not needed by the engine |

Checked (gfortran 14.2): `nint(2.5)`$`=3`$, `nint(-2.5)`$`=-3`$, `nint(0.5)`$`=1`$; `ieee_rint(2.5)`$`=2`$, `ieee_rint(3.5)`$`=4`$, `ieee_rint(-2.5)`$`=-2`$. The magic-number trick is exact for $`\lvert x\rvert < 2^{22}`$, which covers $`127\cdot\lvert x\rvert/\max\lvert x\rvert`$.

**Native Q8_0 activation quantizer variants.** The generic row above (`id = 1/d`, `roundf`, ties away from zero) is what the R2 generic build executes, so `nint(x)` stays the rule for Wave 4 ([#11](https://github.com/pueo-labs/fortransformer/issues/11)). Native SIMD builds of llama.cpp use ties-to-even instead: x86 AVX/AVX2 (`ggml/src/ggml-cpu/arch/x86/quants.c:330-346`) uses `id = 127/amax` and `_mm256_round_ps(..., _MM_ROUND_NEAREST)`, and ARM NEON (`ggml/src/ggml-cpu/arch/arm/quants.c:63-72`) uses `id = 1/d` and `vcvtnq_s32_f32`. On $`10^6`$ random Gaussian blocks, generic disagrees with x86 AVX on 0.0069% of blocks and with NEON on 0.0059% (exact ties such as $`a_{\max}=127, x=2.5`$ give 3 in generic and 2 in AVX/NEON). T2 and T3 comparisons against native llama.cpp builds should therefore expect a small rate of one-step quant differences rather than treat them as bugs.

## 1.4 Bits without unsigned types

Standard Fortran has no unsigned integers, and signed overflow is not defined, so:

- **Bytes.** A raw byte read into `integer(int8)` is signed. Widen before any shift: `ub = iand(int(b, int32), 255)`. Then `lo = iand(ub, 15)`, `hi = ishft(ub, -4)`. `ishft` is a logical shift (zero fill) on the bit model of the standard; `ishftc` rotates; `ibits(i, pos, len)` extracts a field; `mvbits` moves bit ranges. There are only 256 byte values, so every byte-level decoder is tested on all of them.
- **32-bit words.** Keep a `uint32` in `int64`, mask with `4294967295_int64` after every operation that can leave $`[0, 2^{32})`$, and never multiply two such values: $`(2^{32}-1)^2 > 2^{63}`$. Multiplication by a small constant is safe, since $`2^{32}\cdot 9 < 2^{36}`$.
- **64-bit counts.** A `uint64` read from a GGUF file (tensor counts, string lengths) is read into `int64` and rejected if negative, because no valid file reaches $`2^{63}`$; the check is a bound on the file size before any allocation.
- **Reinterpretation.** `transfer(x, 0_int32)` and `transfer(i, 0.0_real32)` are the standard bit casts. They are exact and, with optimization on, free.

## 1.5 binary16 and bfloat16

```math
\begin{aligned}
\text{binary32:}\; & (-1)^s\, 2^{e-127}\,(1 + m/2^{23}), && s{:}1,\; e{:}8,\; m{:}23, \quad u=2^{-24}\\
\text{binary16:}\; & (-1)^s\, 2^{e-15}\,(1 + m/2^{10}), && s{:}1,\; e{:}5,\; m{:}10, \quad u=2^{-11}\\
\text{bfloat16:}\; & (-1)^s\, 2^{e-127}\,(1 + m/2^{7}), && s{:}1,\; e{:}8,\; m{:}7, \quad u=2^{-8}
\end{aligned}
```

with $`e=0`$ subnormal ($`2^{1-\mathrm{bias}}\cdot m/2^{\mathrm{mantissa}}`$ without the leading one) and $`e=e_{\max}`$ infinity or NaN. bfloat16 is the top 16 bits of binary32.

`real16` in gfortran is **not** binary16 (it is a 128-bit type on the box compiler), so both codecs are integer code.

**Decode (binary16 to binary32) is exact.** Every binary16 value has an 11-bit significand and an exponent in $`[-24, 15]`$, both inside binary32's range. With `m = iand(h, 1023)` and `e = iand(ishft(h, -10), 31)`:

```math
v = \begin{cases} m\cdot 2^{-24} & e = 0 \\ (1024+m)\cdot 2^{e-25} & 0<e<31 \end{cases}
```

since $`(m/1024)\,2^{-14} = m\,2^{-24}`$ and $`(1+m/1024)\,2^{e-15} = (1024+m)\,2^{e-25}`$. In Fortran `scale(real(m, real32), -24)` and `scale(real(1024+m, real32), e-25)` compute these exactly (`scale(x, i)` multiplies by $`2^i`$ without rounding). Reference: `ggml/src/ggml-impl.h:439-460`. **Checked:** all 65,536 patterns equal numpy `float16` (NaN payloads excluded).

**Encode (binary32 to binary16), round to nearest even.** Let `a` be the magnitude bits of the input and `e = ishft(a, -23)` its biased exponent.

- $`e \ge 113`$ (value $`\ge 2^{-14}`$): the 13 low mantissa bits are dropped. Let `rem = iand(a, 8191)`; round up when `rem > 4096`, or `rem == 4096` and the kept result is odd. A carry out of the mantissa increments the exponent, and the largest finite half (65504) rounds up to the infinity pattern exactly when the input is $`\ge 65520`$, the midpoint between 65504 and $`2^{16}`$ (a tie, which rounds to the even pattern, infinity). Inputs of $`2^{16}`$ and above produce a rebased value past the infinity pattern, so the result is clamped to it (`min`).
- $`e < 113`$: a subnormal half or zero. The half value is the 24-bit significand `mant` (with its implicit one) shifted right by $`s = 126 - e`$; if $`s>24`$ the result is zero, because the input is at most half the smallest subnormal and a tie at exactly half rounds to the even value, zero.

```fortran
pure function f32_to_f16_bits(b) result(h)    ! b: integer image of a binary32 value, not NaN
  use iso_fortran_env, only: int32
  integer(int32), intent(in) :: b
  integer(int32) :: h, sign, a, e, mant, s, rem, half
  sign = iand(ishft(b, -16), 32768_int32)
  a = iand(b, 2147483647_int32)
  if (a >= 2139095040_int32) then                    ! infinity
    h = 31744_int32
  else
    e = ishft(a, -23)
    if (e >= 113_int32) then
      h = ishft(a, -13) - 114688_int32               ! rebias: 112 * 1024
      rem = iand(a, 8191_int32)
      if (rem > 4096_int32 .or. (rem == 4096_int32 .and. iand(h, 1_int32) == 1_int32)) h = h + 1_int32
      h = min(h, 31744_int32)                        ! 2**16 and above: infinity
    else
      s = 126_int32 - e
      if (s > 24_int32) then
        h = 0_int32
      else
        mant = ior(iand(a, 8388607_int32), 8388608_int32)
        h = ishft(mant, -s)
        rem = iand(mant, ishft(1_int32, s) - 1_int32)
        half = ishft(1_int32, s - 1_int32)
        if (rem > half .or. (rem == half .and. iand(h, 1_int32) == 1_int32)) h = h + 1_int32
      end if
    end if
  end if
  h = ior(h, sign)
end function
```

**Checked, exhaustively:** [`check_f16.f90`](checks/check_f16.f90) encodes all $`2^{32}`$ binary32 bit patterns (7.5 s at `-O2`); the sum of results and a position-weighted sum equal those computed from numpy `float16` conversion (round to nearest even) over the same patterns, with 16,777,214 NaN patterns excluded from both. The first draft of the encoder omitted the clamp and the exhaustive run caught it (the checksums disagreed); the version above is the one that matches. NaN handling is a policy, not a numeric question: the engine maps any NaN to a quiet NaN.

**bfloat16 encode** (`ggml-impl.h:726-740`, `ggml_compute_fp32_to_bf16`): for non-NaN $`a`$ (magnitude bits), $`h = (a + \mathtt{0x7FFF} + ((a \gg 16)\ \&\ 1)) \gg 16`$ with the sign bit appended: adding $`\mathtt{0x7FFF}`$ plus the parity bit of the kept part rounds half to even. Working on the magnitude keeps the addition below $`2^{31}`$, so no signed overflow occurs in `int32`. **Checked, exhaustively:** [`check_bf16.f90`](checks/check_bf16.f90) over all $`2^{32}`$ patterns matches `ml_dtypes.bfloat16` in the same two checksums. Decode is `transfer(ishft(h, 16), 0.0_real32)` on the widened pattern.

A 65,536-entry decode table (256 KB in binary32, `ft_f16_bits_to_f32_fast` in `src/core/ft_f16.f90`) was implemented and measured in Phase 2 (Issue #37), lifting F16 KV-cache decode on `stories260K` by `3.0x` with zero bit differences against bit-level decode ([docs/benchmarks.md](../benchmarks.md)).

## 1.6 `exp`

`exp` is the only transcendental in softmax and SiLU, so it sets the T1 class.

**Reduction.** Write $`x = n\ln 2 + b`$ with $`n = \operatorname{round}(x/\ln 2)`$ and $`\lvert b\rvert \le \tfrac12\ln 2 \approx 0.3466`$. Then $`e^x = 2^n e^b`$, and the factor $`2^n`$ is applied exactly by `scale(p, n)`. To keep $`b`$ accurate, $`\ln 2`$ is split into a short high part and a low correction (Cody and Waite), $`b = (x - n\,\mathrm{hi}) - n\,\mathrm{lo}`$, so that $`n\,\mathrm{hi}`$ is exact.

**Truncation error of a Taylor polynomial of degree $`k`$ on $`\lvert b\rvert\le 0.3466`$**, relative to $`e^b`$:

```math
\frac{\lvert b\rvert^{k+1}}{(k+1)!} \le \frac{0.3466^{k+1}}{(k+1)!}:\qquad k=5:\ 2.4\times10^{-6},\quad k=6:\ 1.2\times10^{-7},\quad k=7:\ 5.2\times10^{-9}.
```

One ulp of a binary32 value near 1 is $`1.2\times10^{-7}`$ relative, so degree 5 loses about 20 ulp, degree 6 about one, degree 7 is negligible. **Checked** ([`check_exp.f90`](checks/check_exp.f90), gfortran 14.2, every 1009th binary32 in $`[-87, 87]`$ with a normal result, 2,217,444 samples, error against binary64 `exp`, measured in ulp of the true value, no fused multiply-add):

| Variant | max error (ulp) | mean |
|---|---|---|
| `expf` from the system libm (glibc, the box's) | 0.501 | 0.062 |
| ggml's degree-5 minimax polynomial (`vec.h:1276-1330`, constants copied) | 1.864 | 0.093 |
| Taylor, degree 5 | **39.4** | 0.361 |
| Taylor, degree 6 | 2.94 | 0.071 |
| Taylor, degree 7 | 1.19 | 0.063 |

ggml states "the maximum error is 1.45358 plus 0.5 ulps" for its vector `expf` (`vec.h:1276`); the measured 1.864 without fused multiply-add is inside that 1.95. A plain Taylor polynomial needs degree 7 for about 1 ulp; degree 5 works only with fitted (minimax) coefficients.

**Consequences for tolerance class T1 and R2.** Two implementations with maximum errors $`\epsilon_1, \epsilon_2`$ ulp of the true value differ by at most $`\epsilon_1+\epsilon_2`$ ulp. The system `expf` (0.5) and ggml's vector `expf` (1.95) therefore differ by at most **2.5 ulp**. On x86-64, `__SSE2__` is part of the baseline architecture, so even the R2 generic build (with all `GGML_*` instruction options off and no `__FMA__`) executes the non-FMA SSE2 `ggml_v_expf` (`ggml/src/ggml-cpu/vec.h:1336-1378`) on blocks of four in `silu`, `swiglu` and `softmax`, calling libm `expf` only on the $`n \bmod 4`$ scalar tail (`vec.cpp:469-472`, `:510-513`, `:725-738`, `:772-777`). On every binary32 value in $`[-30, 0]`$, non-FMA SSE2 `ggml_v_expf` differs from glibc `expf` on 4.16% of inputs. A Fortran path calling libm `exp` is therefore T1 (within 2.5 ulp per element) against both R2 and native SIMD builds. To stay T0 against R2, the Fortran reference path implements the non-FMA SSE2 `ggml_v_expf` in standard Fortran (integer and float arithmetic only: `transfer`, `ishft`, `iand`, parenthesized products and sums, no FMA, including the special-range branches for $`\lvert n\rvert > 126`$ and $`\lvert n\rvert > 192`$ at `vec.h:1365-1377`) on blocks of four and calls `exp` on the tail (confirmed against the Linux x86-64 R2 build in [docs/parity.md](../parity.md) section 7).

**Overflow.** Checked: in binary32 `exp(100.0)` is `+Inf` and `exp(1000.0-1000.0)` is 1. For SiLU, $`x/(1+e^{-x})`$ at $`x=-200`$ and $`x=-104`$ evaluates `exp(-x)` to `+Inf` and returns $`-0`$, the correct limit; at $`x=-88`$ it returns $`-5.33\times10^{-37}`$, a normal number. The vector `expf` flushes inputs below $`-103.97`$ to zero and above $`88.38`$ to infinity (`vec.h:1276-1279`), matching.

An engine-owned `exp` (Wave 12, for cross-compiler determinism) uses the reduction above with a degree-5 minimax or degree-7 Taylor polynomial in a parenthesized Horner order; it is accepted only with a measured maximum error over all binary32 inputs published next to the table above.

**Sine, cosine, logarithm and power.** Deterministic mode builds the rotary table with Fortran versions in binary64 and rounds once to binary32. Sine and cosine subtract $`n\pi/2`$ in two parts, where the first product is exact for $`\lvert n\rvert < 2^{20}`$, then use Taylor series on $`\lvert r\rvert \le \pi/4`$. The logarithm uses the series in $`s = (m-1)/(m+1)`$ and the power is $`e^{y\ln x}`$. Over 200,001 points each, the largest differences from the Windows math library were $`1.1\times10^{-16}`$ for sine and cosine, $`2.2\times10^{-16}`$ relative for the logarithm and $`2.2\times10^{-15}`$ relative for the power. [`test_repro.f90`](../../test/test_repro.f90) repeats this and pins the resulting bits.

## 1.7 Division, square root and reciprocal square root

Division and square root are correctly rounded, so `1.0_real32 / sqrt(v)` is two roundings and matches llama.cpp's `1.0f/sqrtf(v)` bit for bit. A hardware reciprocal-square-root estimate is not used on any path that claims T0.

## 1.8 GGUF primitives (K0)

A tensor of $`N`$ elements in a type with block size $`B`$ elements and $`b`$ bytes per block occupies $`Nb/B`$ bytes ($`N`$ must be a multiple of $`B`$; per-type $`(B,b)`$ in [section 2.2](02-quantization.md#22-the-formats-decoders-kernel-k2)). The tensor data start at the end of the header rounded up to the alignment $`a`$ (`general.alignment`, default 32), $`\lceil h/a\rceil\,a`$, and each tensor's offset is relative to that start and a multiple of $`a`$. **Checked** on stories260K, stories15M Q8_0 and Q4_0 (`gguf-py` for the data offset and sizes): data offset plus the sum of tensor bytes equals the file size in all three.

The first array index is GGUF's `ne[0]`, the contiguous axis (llama.cpp `ggml/src/gguf.cpp` lines 668 to 679 and 754 to 756; see [research.md](../research.md)); stories260K's `attn_k.weight` is listed as `ne = [64, 32]`, i.e. Fortran `W(64, 32)`.

Reading uses standard stream I/O; `int32`, `int64`, `real32` and `real64` values are read directly in a little-endian file and byte-swapped otherwise with `mvbits` or `ishftc` on the integer image (no `convert=` extension). `uint32` is held in `int64`; `uint64` counts and lengths are read into `int64` and rejected when negative, and every count and length is checked against the file size before anything is allocated. The GGUF specification says big-endian files cannot be detected from the header, so the detection rule is an explicit decision documented in [#5](https://github.com/pueo-labs/fortransformer/issues/5). Oracle: `gguf_dump.py` field for field on every fixture, including the big-endian and split variants and truncated or corrupt files (clean error, never a crash).

## Binary32 exponential saturation on the activation path

The largest finite IEEE binary32 value is (2 - 2^-23) 2^127. In round-to-nearest
mode the overflow boundary for positive results is the midpoint 2^128 - 2^103.
Its natural logarithm lies between consecutive binary32 inputs
`0x42b17217` (88.72283172607422) and `0x42b17218` (88.72283935546875).
Return the positive infinity bit pattern starting at the latter. For x <= -104,
exp(x) is below half the least subnormal, so returning zero is safe. Intermediate
underflow in the subnormal band remains possible and is distinct from overflow.

This matters for SwiGLU. At a finite gate of -90, the reference binary32
denominator 1 + exp(90) rounds to infinity. Dividing by that infinity gives
negative zero. A mathematically equivalent reformulation could give a tiny
nonzero value and change subsequent rounding. We retain the reference zero
and avoid overflowing the range reduction or scale multiply. `test_kernels_ref`
checks the adjacent inputs, signed zeros, scalar tails and the IEEE overflow flag.
A Windows gfortran 16.2 Qwen3-0.6B-Q4_K_M handoff comparison with
`-O2 -ffp-contract=off -ffpe-trap=invalid,overflow,zero` originally stopped
inside `ft_v_expf_sse2_ref`. All three cases completed after the guard with the
same decisions and prompt/output counts as the [untrapped study](../../samples/handoff_investigator/README.md).

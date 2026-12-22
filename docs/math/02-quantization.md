# 2. Quantization

Block formats, decoders, activation quantization, and the quantized dot product with its exactness argument. Reference semantics are llama.cpp `b13043` (`6606b17d`). Notation: [index](../math.md#notation); error model and rounding functions: [chapter 1](01-numbers.md).

## 2.1 Block quantization

A tensor is stored as blocks of $`B`$ consecutive elements along the contiguous axis ($`B=32`$ for Q4_0 and Q8_0, $`B=256`$ for the K-quants), each with its own scale. An outlier then inflates the step size only inside its block.

For a uniform quantizer with step $`\Delta`$ and rounding to nearest, $`x - \Delta\,\mathrm{round}(x/\Delta)`$ lies in $`[-\Delta/2, \Delta/2]`$. When the signal spans many steps the error is close to uniform on that interval, with variance

```math
\sigma_q^2 = \frac{\Delta^2}{12} .
```

Each added bit halves $`\Delta`$ and lowers the noise by about 6.02 dB. This is a model, not a bound; the bound is the first sentence.

**Lemma (Q8_0 reconstruction).** Let $`a=\max_i\lvert x_i\rvert`$, $`d = a/127`$, $`q_i = \mathrm{round}(x_i/d)`$ with $`\lvert q_i\rvert\le127`$, and store $`\hat d = d(1+\delta)`$ as binary16, $`\lvert\delta\rvert\le2^{-11}`$ (which requires $`2^{-14}\le d\le 65504`$, so that the stored scale is a normal binary16 number). Then

```math
\lvert x_i - \hat d\, q_i\rvert \;\le\; \frac d2 + 127\, d\, 2^{-11} \;=\; 0.562\,d .
```

*Proof.* $`\lvert x_i - dq_i\rvert\le d/2`$ by rounding, and $`\lvert dq_i - \hat dq_i\rvert = d\lvert\delta\rvert\lvert q_i\rvert\le127d\,2^{-11}`$. $`\square`$

Note that the quants are computed with the *unrounded* $`d`$ and reconstructed with the binary16 one (`ggml-quants.c:273-296`). **Checked** ([`check_quant.f90`](checks/check_quant.f90), 200,000 random blocks with scales from $`10^{-4}`$ to $`10^{3}`$): the largest observed ratio is 0.558 for blocks whose scale is a normal binary16 number. **The bound fails for subnormal scales**: with $`d<2^{-14}`$ the stored scale has fewer than 11 significant bits, and the same program reports ratios up to about 10 (up to 127 when the scale rounds to zero). Real activations rarely hit this, but the test suite must contain such a block, because the dequantized value, not the quantizer, is what the dot product sees.

## 2.2 The formats (decoders, kernel K2)

Block layouts from `ggml/src/ggml-common.h` (struct end lines in the table). All decoders produce binary32 and are the readable specification; the fast matvec uses integer dots ([2.4](#24-quantized-dot-products-kernel-k6)). `d`, `dmin` are binary16 scales, $`x`$ the decoded value, $`e`$ the zero-based element index in the block, $`\mathrm{lo}`$ and $`\mathrm{hi}`$ the nibbles of a byte.

| Type | Bytes per block | Bits per element | Decode | Source |
|---|---|---|---|---|
| Q8_0 | 34 = 2 + 32 | 8.5 | $`x_e = d\,q_e`$, $`q_e`$ signed byte | `ggml-common.h:255`; `ggml-quants.c:556` |
| Q4_0 | 18 = 2 + 16 | 4.5 | $`x_e = d\,(\mathrm{lo}(b_e)-8)`$ for $`e<16`$, $`x_e = d\,(\mathrm{hi}(b_{e-16})-8)`$ for $`e\ge16`$ | `ggml-common.h:198`; `ggml-quants.c:462-476` |
| Q4_K | 144 = 2 + 2 + 12 + 128 | 4.5 | $`x_e = d\,s_k\,q_e - d_{\min}\,m_k`$, sub-block $`k=\lfloor e/32\rfloor`$, $`q_e\in[0,15]`$ | `ggml-common.h:337`; `ggml-quants.c:889-895`, `:1539` |
| Q5_K | 176 = 144 + 32 | 5.5 | as Q4_K with $`q_e\in[0,31]`$: nibble plus 16 times a bit of `qh` | `ggml-common.h:355`; `ggml-quants.c:1741` |
| Q6_K | 210 = 128 + 64 + 16 + 2 | 6.5625 | $`x_e = d\,s_g\,(q_e-32)`$, group $`g=\lfloor e/16\rfloor`$, $`s_g`$ signed byte, $`q_e\in[0,63]`$ | `ggml-common.h:367`; `ggml-quants.c:1949` |
| Q3_K | 110 = 32 + 64 + 12 + 2 | 3.4375 | $`x_e = d\,(s_g-32)\,(q_e-4)`$, group $`g=\lfloor e/16\rfloor`$, $`s_g\in[0,63]`$, $`q_e\in[0,7]`$ | `ggml-common.h:315`; `ggml-quants.c`, `dequantize_row_q3_K` |
| IQ4_XS | 136 = 2 + 2 + 4 + 128 | 4.25 | $`x_e = d\,(s_g-32)\,T(q_e)`$, group $`g=\lfloor e/32\rfloor`$, $`T`$ a table of 16 values from $`-127`$ to $`113`$ | `ggml-common.h:454`; `ggml-quants.c`, `dequantize_row_iq4_xs` |
| IQ4_NL | 18 = 2 + 16 | 4.5 | $`x_e = d\,T(q_e)`$, nibble order as Q4_0 | `ggml-common.h:448`; `ggml-quants.c`, `dequantize_row_iq4_nl` |
| Q5_1 | 24 = 2 + 2 + 4 + 16 | 6 | $`x_e = d\,q_e + m`$, $`q_e\in[0,31]`$, bits as Q5_0 | `ggml-quants.c`, `dequantize_row_q5_1` |
| Q8_K (activations) | 292 = 4 + 256 + 32 | 9.125 | float `d`, 256 signed bytes, 16 `int16` sums of 16 quants | `ggml-common.h:375` |

Layout details that decide correctness:

- **Q4_0 nibble order** is *not* interleaved: byte $`j`$ holds element $`j`$ in its low nibble and element $`j+16`$ in its high nibble. The encoder sets $`d=\max/{-8}`$ with $`\max`$ the signed element of largest magnitude, so that element maps to code 0 and decodes to $`-8\hat d`$: the extreme value survives up to the binary16 rounding of $`d`$ (`ggml-quants.c:110-145`; the code is `(int8_t)(x*id + 8.5f)` clamped to 15).
- **Q4_K, Q5_K** hold eight sub-blocks of 32. The 256 elements are four groups of 64; in each group the 32 low nibbles of 32 bytes are the first sub-block and the 32 high nibbles the second. The 12 scale bytes pack eight 6-bit scales $`s_k`$ and eight 6-bit minimums $`m_k`$; with `q` the 12 bytes, `get_scale_min_k4(k)` returns, for $`k<4`$, $`s=q_k \mathbin{\&} 63`$ and $`m=q_{k+4}\mathbin{\&}63`$, and for $`k\ge4`$, $`s=(q_{k+4}\mathbin{\&}15)\mid((q_{k-4}\gg6)\ll4)`$ and $`m=(q_{k+4}\gg4)\mid((q_k\gg6)\ll4)`$ (`ggml-quants.c:889-895`). The Fortran decoder calls an equivalent function per sub-block; it does not reproduce the 32-bit mask trick used by the C dot product.
- **Q5_K** takes the fifth bit from `qh`: the bit mask starts at $`1`$ for the first sub-block of a group and $`2`$ for the second and shifts left by 2 per group (`ggml-quants.c:1741`).
- **Q6_K** packs 128 low nibbles (`ql`) and 64 bytes of high bit pairs (`qh`); for $`l=0..31`$ in each half of 128 the four elements $`l, l+32, l+64, l+96`$ take their low four bits from `ql[l]` low, `ql[l+32]` low, `ql[l]` high, `ql[l+32]` high and their upper two bits from `qh[l]` at bit positions 0, 2, 4, 6. The `d` scale is the *last* two bytes (`ggml-common.h:367`).

- **Q3_K** keeps the high bit of code $`e`$ in bit $`\lfloor e/32\rfloor`$ of byte $`e \bmod 32`$ and the low two bits in the 64 bytes after it. The 16 scales have their low four bits in eight bytes, scales 0 to 7 in the low nibbles, and their high two bits in the last four bytes: scale $`g`$ in byte $`g \bmod 4`$ at bit $`2\lfloor g/4\rfloor`$. The scale $`d`$ comes last.
- **IQ4_XS** has the high two bits of its eight scales in one 16-bit number, which follows the byte order of the file, and the low four bits in the next four bytes.

Total bytes of a tensor with $`N`$ elements and block size $`B`$, block bytes $`b`$: $`Nb/B`$; the inspector (issue #5) checks this against the file: data offset plus the sum over tensors equals the file size (**checked** on stories260K, stories15M Q8_0 and Q4_0: $`14{,}176 + 1{,}171{,}200 = 1{,}185{,}376`$, $`727{,}136 + 25{,}944{,}192 = 26{,}671{,}328`$, $`727{,}136 + 18{,}350{,}208 = 19{,}077{,}344`$ bytes, equal to the files' sizes, with tensor shapes read by `gguf-py`).

**Fortran form.** One `integer(int8)` array per tensor, filled by one stream read. For block $`i`$ of a row, `off = i*block_bytes`. The scale is `f16_bits_to_f32(ior(iand(int(b(off+1),int32),255), ishft(iand(int(b(off+2),int32),255), 8)))`. Decoders are `pure`, take `intent(in), contiguous` byte arrays and write a `real32` array. No `sequence` derived type: the standard does not promise a packed layout.

**Oracle and tolerance (T0).** Every block of every tensor of the fixtures decodes to the same binary32 values as `gguf-py`'s dequantizer, compared bitwise, plus synthetic blocks at the extremes: all nibbles 0 and 15, scale and minimum bytes at 0 and 63, $`d_{\min}`$ subtraction, Q6_K scales $`-128`$ and $`127`$. Decoding is exact given the float products, so there is no tolerance.

## 2.3 Activation quantization (kernel K5)

Weights multiply an activation that llama.cpp first converts to the weight's `vec_dot_type`: Q8_0 for Q4_0, Q5_0 and Q8_0 weights; Q8_K for K-quants; F32 for F32 and F16 weights (`ggml-cpu.c:218-340`, conversion at `:1460`). Dequantizing the weights to float and doing a float dot is therefore a *different computation* from what the reference does, and is only a sanity bound.

**Q8_0** (`ggml-quants.c:273-296`), per block of 32: $`a=\max\lvert x_i\rvert`$, $`d = a/127`$ in float, $`\mathrm{id} = 1/d`$ (zero if $`d=0`$), $`q_i = \mathrm{roundf}(x_i\cdot\mathrm{id})`$, and $`d`$ stored as binary16. Fortran: `nint(x(i) * id)`; the scale is stored through the encoder of [section 1.5](01-numbers.md#15-binary16-and-bfloat16). This matches the R2 generic build bit for bit; native x86 AVX/AVX2 (`arch/x86/quants.c:330-346`: `id = 127/amax`, ties to even) and ARM NEON (`arch/arm/quants.c:63-72`: `id = 1/d`, ties to even) differ on exact ties (~0.006% to 0.007% of random Gaussian blocks), so T2/T3 checks against native builds expect occasional one-step differences.

**Q8_K** (`ggml-quants.c:2784-2815`), per block of 256: let $`x_m`$ be the element of largest magnitude (signed), $`\mathrm{iscale} = -127/x_m`$, $`q_i = \min(127, \mathrm{nint_{even}}(\mathrm{iscale}\cdot x_i))`$, $`d = 1/\mathrm{iscale}`$ (stored as float, not binary16), and $`\mathrm{bsums}_j = \sum_{i\in\text{group }j}q_i`$ for 16 groups of 16. Both activation paths use `ft_quantize_q8_k_block`. The sign convention ($`x_m`$ signed, so the extreme element maps to exactly $`-127`$) and the tie rule differ from Q8_0.

First clamp the binary32 product to [-128,127]. Adding the result to
`bias = 1.5 * 2**23` keeps the sum in [2^23,2^24), where adjacent
binary32 values are exactly one apart. The bias is even. In nearest
mode the addition therefore rounds half steps to the even integer.
Subtract the integer encoding of the bias from the encoding of the
sum to recover that signed integer. The product must round separately
before the addition. Avoid reassociation and contraction. The test
oracle still uses `ieee_rint`.

An extreme of magnitude at most `31.75 * tiny(1.0_real32)` would require
a reciprocal scale of magnitude at least 2^128. Emit a zero block there
and for a nonfinite extreme. Individual nonfinite lanes map to zero.
Tests include both neighbors of signed half steps and the first usable
magnitude above the cutoff, with an overflow flag check.

**Oracle (T0).** `d` bits, every `q`, and every `bsums` equal the reference quantizer's output on captured activation rows. Synthetic rows: exact $`.5`$ products on both sides of zero, ties for the maximum magnitude, an all-zero block, a block dominated by negative values (Q8_K sign), and a block with $`d`$ a binary16 subnormal.

## 2.4 Quantized dot products (kernel K6)

Take Q8_0 weights $`x_e = d_x q^x_e`$ and Q8_0 activations $`y_e = d_y q^y_e`$ over $`n_b = n/32`$ blocks. Then

```math
\sum_{e} x_e y_e \;=\; \sum_{b=1}^{n_b} d_{x,b}\,d_{y,b}\;\underbrace{\sum_{l=1}^{32} q^x_{b,l}\,q^y_{b,l}}_{s_b\ \in\ \mathbb Z} .
```

The inner sum is an integer. llama.cpp computes it in `int32` and then does the float step `sumf += (float)s_b * (d_x * d_y)` for Q8_0 and `sumf += (float)s_b * d_x * d_y` for Q4_0 (evaluated left to right), over blocks in order (`ggml-cpu/quants.c:490-514` and `:230-263`).

**Integer exactness.** The integer part is exact in `int32`, so reordering or vectorizing it cannot change $`s_b`$. Bounds (constructed worst cases; **checked** in [`check_quant.f90`](checks/check_quant.f90)):

| Dot | Per-product bound | Bound on one block's integer sum | Note |
|---|---|---|---|
| Q8_0 $`\cdot`$ Q8_0 | $`127\cdot127`$ | $`32\cdot127^2 = 516{,}128`$ | $`524{,}288`$ if $`-128`$ is allowed on both sides |
| Q4_0 $`\cdot`$ Q8_0 | $`8\cdot127`$ | $`32\cdot8\cdot127 = 32{,}512`$ | weights $`q-8\in[-8,7]`$ |
| Q4_K $`\cdot`$ Q8_K, one int32 lane (32 terms of $`s_k q p`$) | $`63\cdot15\cdot127`$ | $`3{,}840{,}480`$ | below $`2^{24}=16{,}777{,}216`$ |
| Q5_K $`\cdot`$ Q8_K, one lane | $`63\cdot31\cdot127`$ | $`7{,}936{,}992`$ | below $`2^{24}`$ |
| Q6_K $`\cdot`$ Q8_K, one lane (32 terms) | $`128\cdot32\cdot127`$ | $`16{,}646{,}144`$ | below $`2^{24}`$, by 0.8% |

Every lane sum is below $`2^{24}`$, so converting it to binary32 is exact: **the only roundings in a quantized dot are the float products by the scales and the cross-block float accumulation.** The `int16` intermediates in the generic C code also fit ($`15\cdot127=1905`$ for Q4_K, $`32\cdot127=4064`$ for Q6_K).

**The K-quant eight-lane structure and exact float-step order.** The generic K-quant dots keep eight `int32` lanes `aux32[l]` per block and eight running binary32 lane sums `sums[l]` (`quants.c:735-808` for Q4_K; Q5_K `:810-888`; Q6_K `:890-940`). For Q4_K (`quants.c:801-806`) and Q5_K (`quants.c:810-888`), the float step meets the minimum term in a fixed order: per superblock, compute `d = fp16(x.d) * y.d` and accumulate `sums[l] += d * real(aux32[l])` for `l = 0..7`, then compute `dmin = fp16(x.dmin) * y.d` and subtract `sumf -= dmin * real(sumi)` directly into the running scalar `sumf`; only after the last superblock, add `sumf += sums[l]` for `l = 0..7` in ascending lane order. The lane of element $`e`$ is $`e \bmod 8`$, and both the lane assignment and this superblock-versus-final accumulation order fix the binary32 rounding, so the reference path reproduces them literally; optimized paths may not change them and still claim T0.

**The block-sum identity (Q4_K, Q5_K).** With the affine decode $`x_e = d\,s_k q_e - d_{\min} m_k`$ and Q8_K activations $`y_e = d_a p_e`$ (sub-blocks $`k=1..8`$ of 32 elements),

```math
\sum_e x_e y_e = d\,d_a \sum_{k=1}^{8} s_k \sum_{e\in k} q_e p_e \;-\; d_{\min} d_a \sum_{k=1}^{8} m_k \sum_{e\in k} p_e .
```

The second inner sum needs only the sum of the activation quants over each 32-element sub-block, which is the sum of two of Q8_K's 16-element `bsums`: the reference computes `sumi = sum_j bsums[j] * mins[j/2]` (`quants.c:735-808`). The minimum term therefore costs 16 integer multiply-adds per superblock instead of 256, and is computed once per activation block and shared by every output row. **Checked:** [`check_quant.f90`](checks/check_quant.f90) verifies the identity exactly in `int64` on 20,000 random blocks (0 mismatches).

**Corner case for optimized paths (unverified analysis).** The x86 AVX2 paths compute signed byte products by taking $`\lvert x\rvert`$, moving the sign of $`x`$ onto $`y`$, and using `maddubs` (`arch/x86/quants.c:30-38`, `:122-134`). Negating $`-128`$ in eight bits gives $`-128`$, so a block that contains $`-128`$ is where such a path can differ from the exact integer result, and `maddubs` also saturates its `int16` pair sums. The generic C path is exact. Quantizers never emit $`-128`$ (Q8_0 and Q8_K quants lie in $`[-127,127]`$), but a *stored* Q8_0 weight may. The parity suite includes blocks with $`-128`$ weights and activations, to learn whether the reference build in use deviates.

**Float step: tolerance for the T2 class.** Since each $`s_b`$ converts exactly, an optimized path that only changes the order of the $`n_b`$ float terms satisfies, with $`S=\sum_b\lvert d_{x,b}d_{y,b}s_b\rvert`$ computed in binary64 by the test,

```math
\lvert \hat y_\omega - \hat y_{\mathrm{ref}}\rvert \le (\gamma_{m_\omega} + \gamma_{m_{\mathrm{ref}}})\,S, \qquad m \text{ from the table in section 1.2 with } n \text{ replaced by } n_b .
```

For $`n=4096`$ that is $`n_b=128`$ terms instead of 4096, so a quantized dot product is tested to a bound $`32\times`$ tighter than a float one. Different integer order alone gives a difference of exactly zero.

**Oracle and tolerance.** Per block, $`s_b`$ is compared as an integer (T0, exact). The float result against the R2 reference build is T0. Against the dequantize-then-float-dot sanity path, the difference is dominated by activation quantization, bounded by the error model below, and is a sanity check, not a gate.

## 2.5 Error of a quantized dot product

Write the quantized operands as $`w+e_w`$ and $`a+e_a`$. Then

```math
(w+e_w)^{\top}(a+e_a) - w^{\top}a \;=\; e_w^{\top}a + w^{\top}e_a + e_w^{\top}e_a .
```

If the errors are independent with zero mean and variances $`\sigma_w^2, \sigma_a^2`$ per element, the three terms are uncorrelated and

```math
\mathrm{Var} \;\approx\; n\left(\sigma_w^2\,\mathbb E[a^2] + \sigma_a^2\,\mathbb E[w^2]\right) + n\,\sigma_w^2\sigma_a^2 .
```

The last term is smaller than the others by the factor $`\sigma^2/\mathbb E[\cdot^2]\approx10^{-5}`$ at 8 bits and is dropped. **Checked** (throwaway numpy script, not committed: Q8_0 on both operands, $`n=4096`$, Gaussian data, 3,000 trials): measured variance $`0.2291`$, model $`0.2343`$, ratio $`0.978`$. With $`\sigma^2=\Delta^2/12`$ per format the model predicts the error of every matrix-vector product from block scales alone, and the layer-by-layer difference between prediction and measurement is where outliers and correlated errors show.

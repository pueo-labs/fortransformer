# 4. From logits to text

The softmax and what greedy decoding can and cannot tell us about numerical agreement, KL divergence, sampling, the random generator, and the tokenizers. Notation: [index](../math.md#notation); error model: [chapter 1](01-numbers.md).

## 4.1 Logits, softmax and greedy decoding

A decoder defines $`p(x_1,\dots,x_T)=\prod_t p(x_t\mid x_{<t})`$ by the chain rule, with $`p(\cdot\mid x_{<t})=\mathrm{softmax}(z)`$ and $`z\in\mathbb R^V`$ the logits of the forward pass. Computing $`z`$ exactly is the forward pass; choosing a token from $`p`$ is sampling. Parity is tested with greedy decoding because $`\arg\max_i z_i`$ depends on nothing but the forward pass.

**The softmax Jacobian.**

```math
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij}-p_j),\qquad J = \mathrm{diag}(p)-pp^{\top}.
```

*Claim.* $`J`$ is symmetric positive semidefinite, $`J\mathbf 1=0`$, and $`\lambda_{\max}(J)\le\tfrac12`$.

*Proof.* For any $`v`$, $`v^{\top}Jv=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2=\mathrm{Var}_p(v)\ge0`$, which is zero for $`v=\mathbf 1`$. For $`\lVert v\rVert_2=1`$ every pair satisfies $`(v_i-v_j)^2\le2(v_i^2+v_j^2)\le2`$, so $`\max v-\min v\le\sqrt2`$, and Popoviciu's inequality $`\mathrm{Var}\le(\max-\min)^2/4`$ gives $`\mathrm{Var}_p(v)\le\tfrac12`$. Equality holds at $`p=(\tfrac12,\tfrac12)`$, $`v=(1,-1)/\sqrt2`$. $`\square`$

**Checked** (throwaway numpy script, not committed): the largest eigenvalue over 20,000 random $`p`$ (2 to 39 entries) is $`0.49999977`$ and exactly $`0.5`$ at $`p=(\tfrac12,\tfrac12)`$. Consequence: to first order $`\lVert\Delta p\rVert_2\le\tfrac12\lVert\Delta z\rVert_2`$, and, since $`\Delta\ln p_i=\Delta z_i-\sum_jp_j\Delta z_j`$,

```math
\lvert\Delta\ln p_i\rvert \le 2\lVert\Delta z\rVert_\infty .
```

**Greedy decoding is discontinuous: the flip lemma.** Let $`\tilde z=z+\Delta z`$ and let $`m=z_{(1)}-z_{(2)}`$ be the margin between the largest and second-largest logit.

*Lemma.* If $`\arg\max\tilde z\ne\arg\max z`$ then $`m\le2\lVert\Delta z\rVert_\infty`$. Equivalently, if $`\lVert\Delta z\rVert_\infty<m/2`$ the argmax is unchanged.

*Proof.* Let $`a=\arg\max z`$ and $`b=\arg\max\tilde z\ne a`$. Then $`\tilde z_b\ge\tilde z_a`$, so $`z_b+\Delta z_b\ge z_a+\Delta z_a`$ and $`m\le z_a-z_b\le\Delta z_b-\Delta z_a\le2\lVert\Delta z\rVert_\infty`$. $`\square`$

**Checked** (throwaway numpy fuzz, not committed; 200,000 trials with adversarial perturbation of the top two logits by $`\mp\varepsilon`$): no violation of "flips iff $`m\le2\varepsilon`$".

**How this fixes the parity rule.** The lemma is one-directional and holds for any perturbation, so the *tie rule* is a corollary of the logit gate, not an independent test:

1. The primary gate is T3 on the logits themselves: $`\lVert z^{\mathrm{ours}}_t-z^{\mathrm{ref}}_t\rVert_\infty\le\varepsilon_{T3}`$ at every position $`t`$ (same prefix, teacher forcing), with $`\varepsilon_{T3}`$ fixed from measurement ([section 5.5](05-cost.md#55-tolerance-classes-and-how-they-are-set)).
2. Given that, a greedy disagreement at position $`t`$ is *certified a numerical tie* exactly when the reference margin satisfies $`m_t\le2\varepsilon_{T3}`$; the lemma says no disagreement with a larger margin can exist if the gate holds. A disagreement with $`m_t>2\varepsilon_{T3}`$ therefore proves the gate was violated, i.e. a bug.
3. Collect the margin distribution of the test corpus: the expected number of certified ties is the number of positions with $`m_t\le2\varepsilon_{T3}`$, known before running a comparison.

On a reference build where the whole F32 path is bit-identical ($`\varepsilon_{T3}=0`$) there are no ties: every disagreement is a bug.

**Cross-entropy, perplexity and KL.** Per-token cross-entropy $`H=-\tfrac1T\sum_t\ln p(x_t\mid x_{<t})`$, perplexity $`e^H`$. To compare two engines on the same model use the KL divergence of the next-token distributions, averaged over positions, computed stably: with logits $`a`$ and $`b`$ and $`\mathrm{lse}(a)=\max a+\ln\sum_i e^{a_i-\max a}`$,

```math
\ln p_i = a_i-\mathrm{lse}(a),\qquad \ln q_i = b_i-\mathrm{lse}(b),\qquad \mathrm{KL}(p\Vert q)=\sum_i e^{\ln p_i}\,(\ln p_i-\ln q_i),
```

never forming $`p_i/q_i`$, accumulated in binary64. llama.cpp's `--kl-divergence` does the same with a binary64 sum (`tools/perplexity/perplexity.cpp:79-105` for the base file; `sum_exp` is `double`).

**The base-file resolution floor and `-16` truncation.** The saved base distribution is quantized and truncated: the writer (`tools/perplexity/perplexity.cpp:79-105`) sets `min_logit = max(min_logit, max_logit - 16)`, stores every logit at or below `min_logit` as `0`, and stores `min_log_prob = min_logit - max_logit - log_sum_exp` (where `log_sum_exp` covers the full unclipped vocabulary) alongside `uint16` quantized offsets on a grid of step $`s=(\max-\min)/65535\le16/65535=2.44\times10^{-4}`$. The reader (`perplexity.cpp:191-238`) reconstructs `p_log_base = scale*q + min_log_prob` (`:225`) and includes a token in the KL sum **only when `p_log_base > -16.f`** (`:229-232`). Clipped tokens satisfy `p_log_base = -16 - log_sum_exp <= -16` and are dropped, as is any other token whose base log-probability is at or below `-16`. Tail mass is therefore **dropped**, not inflated, and because the sum runs over a subset of the support it is not guaranteed non-negative per position. For the kept terms, a per-logit quantization error uniform on $`[-s/2,s/2]`$ gives a resolution floor of $`\mathrm{KL}\approx\tfrac12\mathrm{Var}_p(\delta)\le\tfrac12\cdot s^2/12\approx2.5\times10^{-9}`$ (at most $`7.5\times10^{-9}`$), so values below a few $`10^{-9}`$ are noise. When comparing against `llama-perplexity`'s summary, compute and label the truncated (`p_log_base > -16`) KL separately; report the full-vocabulary KL from direct binary32 `result_output` dumps separately for T0 to T2 and T3.

## 4.2 Sampling (K14)

Each sampler is a deterministic transformation of the logits followed by a draw. Reference semantics are llama.cpp's, at `llama-sampler.cpp`:

- **Temperature**: $`z\leftarrow z/T`$; for $`T\le0`$ only the argmax survives (`:266-292`). As $`T\to0`$ the distribution concentrates on the argmax; as $`T\to\infty`$ it tends to uniform.
- **Softmax**: subtract the max, `expf`, a *float* sum, divide (`:294-320`; note the float sum here, unlike the attention softmax).
- **Top-k**: sort descending, truncate to $`k`$ (`:322-340`; $`k\le0`$ disables).
- **Top-p**: the smallest prefix of the descending order whose cumulative probability reaches $`p`$, keeping at least `min_keep` (`:1556-1610`; $`p\ge1`$ disables).
- **Min-p**: keep tokens with $`p_i\ge p_{\min}\,p_{\max}`$. Because $`p_i/p_{\max}=e^{z_i-z_{\max}}`$ this is $`z_i\ge z_{\max}+\ln p_{\min}`$, which is how the reference tests it (`:1756-1810`; $`p_{\min}\le0`$ disables).
- **Draw**: `std::mt19937` with `std::discrete_distribution` (`:218-247`, `:1129`). It is defined by the C++ library and cannot be reproduced bit for bit in Fortran, so **draw-for-draw parity with llama.cpp is not a goal.**

The order of the filters changes the result; the chain is explicit and documented (default: top-k, top-p, min-p, temperature, draw).

**What is tested.** Greedy is the parity mode. For stochastic modes the *kept sets* after each filter are compared with the reference's on seeded random logits (sets, not draws), exact-boundary differences are listed; filtered probabilities are checked against closed-form expectations; and the same seed gives byte-identical output across runs, thread counts and two compilers.

**Fortran form.** Candidates are `(logit, id)` pairs sorted by a hand-written stable insertion sort or heap partial sort, ties broken by the lower token id (deterministic, and the same rule as the greedy argmax of [section 3.9](03-forward-pass.md#39-final-norm-and-logits-k13)). Probabilities in binary32; cumulative sums in binary64, which is stricter than the reference.

**The draw: inverse CDF, or Gumbel-max.** With one uniform $`u\in[0,1)`$ from the generator of [section 4.3](#43-random-numbers-without-unsigned-integers-k15), the inverse-CDF draw returns the first index whose cumulative probability exceeds $`u`$. The Gumbel-max alternative draws $`U_i`$ independently on $`(0,1)`$ and returns $`\arg\max_i(z_i+G_i)`$ with $`G_i=-\ln(-\ln U_i)`$.

*Theorem.* $`\Pr[\arg\max_i(z_i+G_i)=i]=e^{z_i}/\sum_je^{z_j}`$.

*Proof.* $`G_j`$ has CDF $`\exp(-e^{-g})`$, so $`z_j+G_j`$ has CDF $`F_j(x)=\exp(-e^{z_j-x})`$ and density $`f_i(x)=e^{z_i-x}F_i(x)`$. Then $`\Pr[i\text{ wins}]=\int f_i(x)\prod_{j\ne i}F_j(x)\,dx=\int e^{z_i-x}\exp\bigl(-Z e^{-x}\bigr)dx`$ with $`Z=\sum_je^{z_j}`$; substituting $`w=e^{-x}`$ gives $`e^{z_i}\int_0^\infty e^{-Zw}dw=e^{z_i}/Z`$. $`\square`$

It needs no normalization and no cumulative sum, and the draw for index $`i`$ depends only on its own $`U_i`$, so splitting the vocabulary loop across threads does not change the result (Maddison, Tarlow and Minka, 2014). **Avoid 24-bit midpoint rounding to 1.0 in binary32:** for a 24-bit integer $`k_i = 2^{24}-1`$, the exact midpoint $`(k_i+\tfrac12)2^{-24} = 1 - 2^{-25}`$ is not representable in binary32 and ties-to-even to `1.0_real32`, giving $`G_i = -\ln(-\ln 1) = +\infty`$ so that vocabulary index wins the argmax regardless of its logit (~0.19% of tokens at $`V=32{,}000`$, ~0.9% at $`V=151{,}936`$). Instead, form $`U_i`$ in binary32 from the **top 23 bits** $`k_i \in [0, 2^{23})`$ via `U = scale(real(2*k + 1, real32), -24)` (exact in binary32 for every $`k_i`$, strictly inside $`[2^{-24}, 1 - 2^{-24}]`$, max `9.999999404e-1`, never 0 or 1), or evaluate $`U_i`$ and $`G_i`$ in `real64` from 24-bit $`k_i`$. On the 23-bit midpoint grid, the extreme-tail distortion is explicitly bounded: $`U_{\min} = 2^{-24}`$ truncates the lower Gumbel tail at $`G_{\min} = -\ln(24\ln 2) \approx -2.8115`$ and $`U_{\max} = 1 - 2^{-24}`$ caps the upper Gumbel tail at $`G_{\max} = -\ln(-\ln(1 - 2^{-24})) \approx +16.6355`$, each clipping $`2^{-24} \approx 5.96\times 10^{-8}`$ of per-token tail probability (a token more than ~19.4 nats below the leader cannot draw a Gumbel noise large enough to overtake it). **Checked** (throwaway numpy script, not committed): $`2\times10^6`$ draws from 5 logits, $`\chi^2=1.02`$ with 4 degrees of freedom (95% critical value 9.49). Wave 11 tests include a T0 endpoint test at both ends of $`k`$ (`k = 0` and `k = 2**23 - 1`, checking `0 < U < 1` and `G` finite) beside the $`\chi^2`$ check.

**GPU fit.** Host only: sampling touches one vocabulary-sized array per token.

## 4.3 Random numbers without unsigned integers (K15)

The intrinsic `random_number` is standard but its algorithm and seeding are processor dependent, so seeded runs would differ between compilers. Two Fortran facts constrain the generator: there is no unsigned type, and signed integer overflow is undefined, so generators that rely on 64-bit wrap-around multiplication (PCG, LCGs, splitmix64) cannot be written directly.

**Decision: xoshiro128\*\*** (Blackman and Vigna, [arXiv:1805.01407](https://arxiv.org/abs/1805.01407); reference code `xoshiro128starstar.c`, version 1.1, public domain). Its operations are `ieor`, shifts, rotations and two multiplications by the small constants 5 and 9, so with 32-bit words held in `int64` and masked after each step every intermediate stays below $`2^{36}`$:

```fortran
pure function rotl(x, k) result(y)                 ! x in [0, 2**32)
  integer(int64), intent(in) :: x
  integer, intent(in) :: k
  integer(int64) :: y
  y = iand(ior(ishft(x, k), ishft(x, k - 32)), 4294967295_int64)
end function
! next output:  res = iand(rotl(iand(s(2)*5, m32), 7) * 9, m32);  t = iand(ishft(s(2), 9), m32)
!               s(3) = ieor(s(3), s(1)); s(4) = ieor(s(4), s(2)); s(2) = ieor(s(2), s(3)); s(1) = ieor(s(1), s(4))
!               s(3) = ieor(s(3), t);    s(4) = rotl(s(4), 11)
```

**Checked against the authors' C reference** ([`check_rng.f90`](checks/check_rng.f90); the C file compiled on the box): for state $`(1,2,3,4)`$ both give $`11520,\ 0,\ 5927040,\ 70819200,\ 2031721883`$, and the XOR and the sum of the first $`10^6`$ outputs are identical ($`6769285`$ and $`2148380728420541`$).

**Seeding.** The state must not be all zero. A 32-bit seed is expanded to four words by xorshift32 steps (shifts and exclusive-or only, Marsaglia, "Xorshift RNGs", *J. Stat. Softw.* 8(14), 2003), with seed 0 replaced by a fixed non-zero constant. **Verified in `test/test_rng_sampler.f90`:** the four expanded words are never all zero and distinct seeds produce distinct states.

**Floats.** For inverse-CDF draws on $`[0, 1)`$, take the top 24 bits of an output and scale: `u = scale(real(ishft(r, -8), real32), -24)`, exactly $`k\,2^{-24}`$, $`k\in[0,2^{24})`$, and $`u<1`$ (includes `0.0`, which is safe for inverse-CDF). For Gumbel-max draws that require $`U \in (0, 1)`$ strictly, take the top 23 bits `k = ishft(r, -9)` and compute `u = scale(real(2_int64*k + 1_int64, real32), -24)` in `[2**-24, 1 - 2**-24]` (or evaluate in `real64`). Never divide by a huge integer.

## 4.4 Tokenizers (K16)

Parity here is exact: the token ids must equal llama.cpp's. The algorithms below are specified from `src/llama-vocab.cpp` and `src/unicode.cpp` at `b13043`; the tests are the ladder's first rung.

**UTF-8 splitting (both families).** llama.cpp splits text into symbols by the length given by the lead byte's high nibble, using the table $`\{1,1,1,1,1,1,1,1,1,1,1,1,2,2,3,4\}`$ indexed by `byte >> 4`, clamped to the remaining bytes, with **no validation** at this step (`unicode.cpp:17-21`; used at `llama-vocab.cpp:123-126`, `:741-743`). Strict decoding to code points, which rejects overlong forms, bad continuation bytes, surrogates and values above `0x10FFFF`, is a separate function that throws (`unicode.cpp:31-`). The Fortran code operates on bytes as `int32` after `iand(., 255)`, implements the lookup exactly, so invalid bytes tokenize like the reference, and has a strict decoder for the BPE pre-tokenizer.

**SentencePiece (Llama family).** *Equation:* start with one symbol per UTF-8 character; repeatedly merge the adjacent pair whose concatenation is a vocabulary token with the **highest score**, ties to the **smaller left index**; symbols that are not tokens fall back to byte tokens `<0xXX>`.

- *Why the tie rule is part of the specification:* two candidate merges of equal score can be applied in either order and give different segmentations of the same string; the ordering (score descending, then left position ascending) is what makes the result unique (`llama-vocab.cpp:96-108`).
- *Reference:* merge loop `:114-175` (a candidate is dropped if the lengths of its operands no longer match the symbols, i.e. one was already merged), resegmentation `:177-207` (a symbol that is not a token is split back along the recorded merges, else emitted as bytes through `byte_to_token`, `:4436-4450`), `try_add_bigram` `:209-235`. Preprocessing: each space becomes `▁` (U+2581, bytes `E2 96 81`, `:3791-3793`), a leading `▁` is prepended when `add_space_prefix` is set (`:3843-3857`), BOS first when requested; special-token fragments are partitioned out before SPM runs (`tokenizer_st_partition`, `:3656`). Detokenization removes the one prefix space (`:4233`).
- *Fortran:* integer arrays `sym_start`, `sym_len`, `prev`, `next`; the work queue is a hand-written binary heap on integer indices keyed (score descending, left ascending); token lookup by exact byte string uses a hand-written open-addressing hash table built at load (FNV-1a over bytes in masked `int64`: the multiply is by the 32-bit prime 16777619, so each step stays below $`2^{57}`$ before masking); `rev_merge` is an array of `(left, right)` per symbol. Scores are `real32` and equal-score comparisons are exact float equality. Cost: $`O(n\log n)`$ for $`n`$ symbols.

**Byte-level BPE (GPT-2 family, SmolLM, Qwen2 style).** *Equation:* pre-tokenize into words with a model-specific pattern; map each byte to a printable code point with the GPT-2 byte table; split each word into characters; repeatedly merge the adjacent pair of **lowest merge rank**, ties to the smaller left index (`llama-vocab.cpp:270-283`, `add_new_bigram` `:846-866`, merge loop `:766-800`, `find_bpe_rank` `:4626`).

- *Byte table* (`unicode.cpp:155-172`): the printable ranges `0x21-0x7E` (94 bytes), `0xA1-0xAC` (12) and `0xAE-0xFF` (82) map to themselves, and the remaining $`256-188=68`$ bytes map to code points from `U+0100` upward in order.
- *Pre-tokenizer* is chosen by `tokenizer.ggml.pre` (`llama-vocab.cpp:296-`). SmolLM uses two passes: `\p{N}` (digits split singly), then `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)` (`:374-383`); the GPT-2 family uses the second alone (`:384-391`). The [full list of names](../gguf.md#what-the-model-loader-refuses) is in the GGUF contract. There is no regex engine in Fortran, so **one hand-written scanner per supported pattern**, working on code points, with the category tests `\p{L}`, `\p{N}`, `\s` from tables generated at development time from `UnicodeData.txt` pinned to llama.cpp's Unicode version (`scripts/gen-unicode-data.py`; tables in `src/unicode-data.cpp`) and committed as plain data. The lookahead `\s+(?!\S)` is a scanner state: a whitespace run gives up its last character when a non-space follows.
- *Oracle:* `ggml-vocab-gpt-2`, `ggml-vocab-llama-bpe` and the fixture's vocabulary test pairs (`tests/test-tokenizer-0.cpp:83`), plus adversarial pre-tokenizer inputs (digits, apostrophes, CJK, emoji, combining marks, runs of whitespace and newlines). The scanner is tested split by split before merges, since it is the most likely failure.

**SentencePiece oracle.** `llama-tokenize` and the shipped paired `.inp`/`.out` files next to `ggml-vocab-llama-spm.gguf`, 100% id match; plus invalid UTF-8, the empty string, only spaces, `<0xXX>` byte fallback, the leading space with and without BOS, special tokens inside text.

**Detokenization.** Concatenate token strings; BPE maps code points back to bytes through the inverse byte table; SPM maps `▁` to a space and decodes `<0xXX>` tokens; incomplete UTF-8 at a token boundary is buffered until the next token and not printed.

## 4.5 Chat template (K17)

The template of each supported instruct model is hard-coded as Fortran string assembly; there is no Jinja interpreter. Special tokens are inserted as ids, not as text to be re-tokenized. Oracle: the prompt token ids equal those from `llama-tokenize` on the rendered template for single-turn and multi-turn inputs.

## Speculative verification and the sampling grid

For a fixed prefix let the target and proposal probabilities be p and q.
[Leviathan, Kalman and Matias](https://proceedings.mlr.press/v202/leviathan23a.html)
accept proposal i with probability min(1, p_i/q_i) on the support of q.
Thus accepted mass is min(p_i,q_i). The rejection probability R equals both
the sum of positive differences (p_i - q_i) and half the L1 distance.
A correction drawn proportionally to those positive differences contributes
exactly the missing mass. When R is zero, no correction is needed. Applying
the argument conditionally requires that both models see the same committed
prefix after rejection. Greedy agreement alone cannot test this property.

The implementation uses shifted binary64 softmax with a temperature floor
of 1e-6 and exponent floor of -700 for finite inputs. See the rounding analysis
of [Blanchard, Higham and Higham](https://arxiv.org/abs/1909.03469).
The acceptance test compares u*q_i to p_i without a denominator floor.
For a uniform draw on the 2^24 point left grid, an interval [a,b) has
probability (ceil(2^24 b) - ceil(2^24 a))/2^24. Its error is strictly
less than 2^-24, even if a rare leading interval receives the zero draw
and a trailing one disappears. With fixed exact interval boundaries the
categorical total variation error is at most V / 2^25. By coupling the
proposal, acceptance and correction draws, a single verified step costs
at most (V+1) / 2^24 in total variation from grid rounding alone. This
assumes independent uniform words. It excludes finite arithmetic in the
CDF, temperature clipping, logit drift and PRNG correlations.

In `test_phase_d1`, p=(2,1,1)/4 and q=(1,3,0)/4 yield accepted counts
(6,6,0) and correction counts (6,0,6) in 24 equal cells. These are
continuous-law quadrature cells aligned to all boundaries, not a histogram
of PRNG outputs. A second test finds a single two-token round rejecting
proposal two and compares both next-logit vectors with full-prefix replay.

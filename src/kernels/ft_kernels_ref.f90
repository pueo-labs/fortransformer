!> Wave 3 pure reference forward-pass kernels (K3, K4, K7, K8, K9, K11, K12, K13).
!>
!> Reference semantics match llama.cpp b13043 (commit 6606b17d) under Decision R2
!> (generic x86-64 build, -ffp-contract=off, -t 1 -fa off --cache-type-k/v f32):
!>   - Explicit sequential loops only (zero matmul/dot_product/sum intrinsics).
!>   - Products rounded to binary32, accumulated in binary64 (K4, K7, K9 value mix).
!>   - Non-FMA SSE2 ggml_v_expf on blocks of 4 + libm exp on the tail (K9, K11).
!>   - 4-lane binary32 reduction before real64 accumulation in attention softmax (K9).
!>   - Iterative RoPE angle table theta *= theta_scale (K8).
!>   - Minimal GQA mapping kv_h = (h - 1) / G + 1 matching i02 = i12 / r2 (K9).
!>
!> All procedures are pure, operate on contiguous arrays, and allocate no heap memory.
module ft_kernels_ref
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_f16, only: ft_f16_bits_to_f32_fast
  use ft_math_portable, only: ft_ln_portable, ft_pow_portable, ft_sincos_portable
  implicit none
  private

  ! First binary32 input above log of the round-to-nearest overflow midpoint.
  real(real32), parameter :: EXP_OVERFLOW = transfer(int(z'42B17218',int32), 0.0_real32)
  ! Bound even speculatively evaluated exponentials on vectorizing compilers.
  ! Specify the predecessor as bits. A folded NEAREST can lose the last bit.
  real(real32), parameter :: EXP_LAST_FINITE = transfer(int(z'42B17217',int32), 0.0_real32)
  integer(int32), parameter :: INF_BITS = int(z'7F800000',int32)
  public :: ft_v_expf_sse2_ref
  public :: ft_embed_f32_ref
  public :: ft_dot_f32_ref
  public :: ft_matvec_f32_ref
  public :: ft_lora_add_ref
  public :: ft_rmsnorm_f32_ref
  public :: ft_rope_table_ref
  public :: ft_rope_table_yarn_ref
  public :: ft_rope_apply_normal_ref
  public :: ft_rope_apply_neox_ref
  public :: ft_softmax_f32_ref
  public :: ft_attention_head_f32_ref
  public :: ft_attention_gqa_f32_ref
  public :: ft_attention_gqa_f16kv_ref
  public :: ft_attention_gqa_q8kv_ref
  public :: ft_silu_f32_ref
  public :: ft_swiglu_f32_ref
  public :: ft_residual_add_f32_ref
  public :: ft_bias_add_f32_ref
  public :: ft_argmax_f32_ref

  ! Exact IEEE-754 binary32 constants from pinned llama.cpp vec.h:1351-1372
  integer(int32), parameter :: BITS_R      = 1262485504_int32 ! 0x4b400000 = 0x1.8p23f
  integer(int32), parameter :: BITS_LOG2E  = 1069066811_int32 ! 0x3fb8aa3b = 0x1.715476p+0f
  integer(int32), parameter :: BITS_LN2_HI = 1060205056_int32 ! 0x3f317200 = 0x1.62e4p-1f
  integer(int32), parameter :: BITS_LN2_LO =  901758606_int32 ! 0x35bfbe8e = 0x1.7f7d1cp-20f
  integer(int32), parameter :: BITS_C5     = 1007099920_int32 ! 0x3c072010 = 0x1.0e4020p-7f
  integer(int32), parameter :: BITS_C4     = 1026268951_int32 ! 0x3d2b9f17 = 0x1.573e2ep-5f
  integer(int32), parameter :: BITS_C3     = 1042984755_int32 ! 0x3e2aaf33 = 0x1.555e66p-3f
  integer(int32), parameter :: BITS_C2     = 1056964315_int32 ! 0x3efffedb = 0x1.fffdb6p-2f
  integer(int32), parameter :: BITS_C1     = 1065353206_int32 ! 0x3f7ffff6 = 0x1.ffffecp-1f

  integer(int64), parameter :: U32_MASK    = 4294967295_int64 ! 0xffffffff
  integer(int64), parameter :: U32_SIGN    = 2147483648_int64 ! 0x80000000
  integer(int64), parameter :: U32_MOD     = 4294967296_int64 ! 2**32
  integer(int64), parameter :: U32_ONE_F32 = 1065353216_int64 ! 0x3f800000 (1.0f)
  integer(int64), parameter :: U32_G_NEG   = 2181038080_int64 ! 0x82000000
  integer(int64), parameter :: U32_S1_BASE = 2130706432_int64 ! 0x7f000000

contains

  !> Convert an unsigned 32-bit bit pattern held in int64 [0, 2**32) to real32
  !> without signed integer overflow.
  pure function u32_bits_to_f32(u) result(val)
    integer(int64), intent(in) :: u
    real(real32) :: val
    integer(int32) :: i32

    if (u >= U32_SIGN) then
      i32 = int(u - U32_MOD, int32)
    else
      i32 = int(u, int32)
    end if
    val = transfer(i32, 0.0_real32)
  end function u32_bits_to_f32

  !> Exact standard-Fortran implementation of llama.cpp's non-FMA SSE2
  !> ggml_v_expf (ggml/src/ggml-cpu/vec.h:1350-1378), including the special-range
  !> branches for |n| > 126 and |n| > 192 (Issue #18).
  pure function ft_v_expf_sse2_ref(x) result(y)
    real(real32), intent(in) :: x
    real(real32) :: y
    real(real32) :: r, log2e, ln2_hi, ln2_lo, c5, c4, c3, c2, c1
    real(real32) :: z, n, b, b1, u, p_hi, p_lo, j, k, s1, s2, t1
    integer(int32) :: z_i32, e_i32
    integer(int64) :: e_u32, k_u32, g_u32, s1_u32, s2_u32

    ! Avoid overflow in range reduction and in the final scaling product.
    if (ieee_is_nan(x)) then
      y = x
      return
    else if (x >= EXP_OVERFLOW) then
      y = transfer(INF_BITS,0.0_real32)
      return
    else if (x <= -104.0_real32) then
      y = 0.0_real32
      return
    end if
    r      = transfer(BITS_R, 0.0_real32)
    log2e  = transfer(BITS_LOG2E, 0.0_real32)
    ln2_hi = transfer(BITS_LN2_HI, 0.0_real32)
    ln2_lo = transfer(BITS_LN2_LO, 0.0_real32)
    c5     = transfer(BITS_C5, 0.0_real32)
    c4     = transfer(BITS_C4, 0.0_real32)
    c3     = transfer(BITS_C3, 0.0_real32)
    c2     = transfer(BITS_C2, 0.0_real32)
    c1     = transfer(BITS_C1, 0.0_real32)

    z  = (x * log2e) + r
    n  = z - r
    b1 = x - (n * ln2_hi)
    b  = b1 - (n * ln2_lo)

    z_i32 = transfer(z, 0_int32)
    e_i32 = ishft(z_i32, 23)
    e_u32 = iand(int(e_i32, int64), U32_MASK)
    k_u32 = iand(e_u32 + U32_ONE_F32, U32_MASK)
    k     = u32_bits_to_f32(k_u32)

    u    = b * b
    p_hi = (c5 * b) + c4
    p_lo = (c3 * b) + c2
    t1   = (p_hi * u) + p_lo
    j    = (t1 * u) + (c1 * b)

    if (.not. (abs(n) > 126.0_real32)) then
      y = (j * k) + k
      return
    end if

    if (n <= 0.0_real32) then
      g_u32 = U32_G_NEG
    else
      g_u32 = 0_int64
    end if
    s1_u32 = iand(g_u32 + U32_S1_BASE, U32_MASK)
    s2_u32 = iand(e_u32 - g_u32 + U32_MOD, U32_MASK)
    s1 = u32_bits_to_f32(s1_u32)
    s2 = u32_bits_to_f32(s2_u32)

    y = ((s2 * j) + s2) * s1
  end function ft_v_expf_sse2_ref

  !> K3: Embedding row gather.
  !> table has shape (d, V), token_id is 0-based (single +1 boundary).
  pure subroutine ft_embed_f32_ref(out, table, token_id)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: table(:, :)
    integer(int32), intent(in) :: token_id
    integer :: i, col, d

    col = int(token_id) + 1
    d = size(table, 1)
    do i = 1, d
      out(i) = table(i, col)
    end do
  end subroutine ft_embed_f32_ref

  !> K4 primitive: sequential F32 dot product matching llama.cpp non-SIMD R2
  !> (ggml/src/ggml-cpu/vec.cpp:128-133): float product, binary64 sum, float result.
  pure function ft_dot_f32_ref(a, b, n) result(res)
    real(real32), contiguous, intent(in) :: a(:), b(:)
    integer, intent(in) :: n
    real(real32) :: res, prod
    real(real64) :: acc
    integer :: i

    acc = 0.0_real64
    do i = 1, n
      prod = a(i) * b(i)
      acc = acc + real(prod, real64)
    end do
    res = real(acc, real32)
  end function ft_dot_f32_ref

  !> K4: Matrix-vector product y = W^T x with GGUF column-contiguous W(n_in, n_out).
  pure subroutine ft_matvec_f32_ref(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), x(:)
    real(real64) :: acc
    real(real32) :: prod
    integer :: i, j, n_in, n_out

    n_in = size(w, 1)
    n_out = size(w, 2)
    do j = 1, n_out
      acc = 0.0_real64
      do i = 1, n_in
        prod = w(i, j) * x(i)
        acc = acc + real(prod, real64)
      end do
      y(j) = real(acc, real32)
    end do
  end subroutine ft_matvec_f32_ref

  !> Add scale * B^T t to a projection y, where t = A^T x has one value per rank.
  !> B^T t is rounded to binary32 before scaling, as llama.cpp does.
  pure subroutine ft_lora_add_ref(y, b, t, scale_val)
    real(real32), contiguous, intent(inout) :: y(:)
    real(real32), contiguous, intent(in) :: b(:, :), t(:)
    real(real32), intent(in) :: scale_val
    real(real64) :: acc
    real(real32) :: prod
    integer :: i, j

    do j = 1, size(b, 2)
      acc = 0.0_real64
      do i = 1, size(b, 1)
        prod = b(i, j) * t(i)
        acc = acc + real(prod, real64)
      end do
      y(j) = y(j) + scale_val * real(acc, real32)
    end do
  end subroutine ft_lora_add_ref

  !> K7: RMSNorm matching llama.cpp (ops.cpp:4230-4293):
  !> float-rounded squares summed in binary64, mean rounded to float,
  !> scale = 1.0f / sqrtf(mean + eps), output (x(i) * scale) * w(i).
  pure subroutine ft_rmsnorm_f32_ref(y, x, w, eps)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:), w(:)
    real(real32), intent(in) :: eps
    real(real64) :: acc
    real(real32) :: sq, mean_val, scale_val
    integer :: i, d

    d = size(x)
    if (d <= 0) return
    acc = 0.0_real64
    do i = 1, d
      sq = x(i) * x(i)
      acc = acc + real(sq, real64)
    end do
    mean_val = real(acc / real(d, real64), real32)
    scale_val = 1.0_real32 / sqrt(mean_val + eps)
    do i = 1, d
      y(i) = (x(i) * scale_val) * w(i)
    end do
  end subroutine ft_rmsnorm_f32_ref

  !> K8: Build single-position RoPE cos/sin table using llama.cpp's exact iterative
  !> multiplication theta *= theta_scale (ops.cpp:6335-6352, :6503).
  !> pos0 is 0-based position; cs and sn have length >= n_rot / 2.
  !> With portable=.true. the power, sine and cosine do not use the math library.
  !> divisors holds one number per pair that slows its rotation, as Llama 3.1 and
  !> later store in rope_freqs.weight. An unallocated array counts as absent.
  pure subroutine ft_rope_table_ref(cs, sn, pos0, n_rot, freq_base, freq_scale, portable, divisors)
    real(real32), contiguous, intent(out) :: cs(:), sn(:)
    integer, intent(in) :: pos0, n_rot
    real(real32), intent(in) :: freq_base
    real(real32), intent(in), optional :: freq_scale
    logical, intent(in), optional :: portable
    real(real32), intent(in), optional :: divisors(:)
    real(real32) :: theta, theta_scale, angle, fs
    real(real64) :: s64, c64
    logical :: own
    integer :: k, n_pairs

    if (n_rot < 2) return
    fs = 1.0_real32
    if (present(freq_scale)) fs = freq_scale
    own = .false.
    if (present(portable)) own = portable
    n_pairs = n_rot / 2
    if (own) then
      theta_scale = real(ft_pow_portable(real(freq_base, real64), real(-2.0_real32 / real(n_rot, real32), real64)), real32)
    else
      theta_scale = freq_base ** (-2.0_real32 / real(n_rot, real32))
    end if
    theta = real(pos0, real32) * fs
    do k = 1, n_pairs
      angle = theta
      if (present(divisors)) angle = theta / divisors(k)
      if (own) then
        call ft_sincos_portable(real(angle, real64), s64, c64)
        cs(k) = real(c64, real32)
        sn(k) = real(s64, real32)
      else
        cs(k) = cos(angle)
        sn(k) = sin(angle)
      end if
      theta = theta * theta_scale
    end do
  end subroutine ft_rope_table_ref

  !> Wave 17 K8-YaRN: Build single-position YaRN long-context RoPE cos/sin table
  !> (Peng et al. 2023 / llama.cpp YaRN wavelength ramp + attention mscale).
  !> For yarn_scale <= 1.0, reduces smoothly to standard RoPE frequencies with mscale=1.
  pure subroutine ft_rope_table_yarn_ref(cs, sn, pos0, n_rot, freq_base, yarn_scale, &
                                         orig_ctx, beta_fast, beta_slow, attn_factor, portable, divisors)
    real(real32), contiguous, intent(out) :: cs(:), sn(:)
    integer, intent(in) :: pos0, n_rot, orig_ctx
    real(real32), intent(in) :: freq_base, yarn_scale
    real(real32), intent(in), optional :: beta_fast, beta_slow, attn_factor
    logical, intent(in), optional :: portable
    real(real32), intent(in), optional :: divisors(:)
    real(real64), parameter :: TWO_PI = 6.283185307179586476925286766559_real64
    real(real64) :: sc, bf, bs, af, inv_f, ramp, low_dim, high_dim, denom
    real(real64) :: eff_inv_f, theta, mscale, log_fb, s64, c64
    integer :: k, n_pairs, octx
    logical :: own

    if (n_rot < 2) return
    own = .false.
    if (present(portable)) own = portable
    sc = max(1.0_real64, real(yarn_scale, real64))
    octx = max(1, orig_ctx)
    bf = 32.0_real64
    if (present(beta_fast)) bf = real(beta_fast, real64)
    bs = 1.0_real64
    if (present(beta_slow)) bs = real(beta_slow, real64)
    af = 1.0_real64
    if (present(attn_factor)) af = real(attn_factor, real64)
    if (bf <= bs) bf = bs + 1.0_real64

    if (sc > 1.0_real64) then
      mscale = (0.1_real64 * ln(sc) + 1.0_real64) * af
    else
      mscale = af
    end if

    n_pairs = n_rot / 2
    ! Peng et al. (2023) Eq. (18)-(21) / llama.cpp ggml_rope_yarn_corr_dims:
    ! linear ramp in dimension index k-1 between low=floor(corr_dim(bf)) and high=ceil(corr_dim(bs)).
    log_fb = 2.0_real64 * ln(max(real(freq_base, real64), 1.0_real64 + 1.0e-12_real64))
    low_dim = floor(real(n_rot, real64) * ln(real(octx, real64) / (TWO_PI * bf)) / log_fb)
    high_dim = ceiling(real(n_rot, real64) * ln(real(octx, real64) / (TWO_PI * bs)) / log_fb)
    low_dim = max(0.0_real64, low_dim)
    high_dim = min(real(n_pairs - 1, real64), high_dim)
    denom = max(1.0_real64, high_dim - low_dim)

    do k = 1, n_pairs
      if (own) then
        inv_f = ft_pow_portable(real(freq_base, real64), -real(2 * (k - 1), real64) / real(n_rot, real64))
      else
        inv_f = real(freq_base, real64) ** (-real(2 * (k - 1), real64) / real(n_rot, real64))
      end if
      if (present(divisors)) inv_f = inv_f / real(divisors(k), real64)
      if (sc <= 1.0_real64) then
        eff_inv_f = inv_f
      else
        ramp = 1.0_real64 - max(0.0_real64, min(1.0_real64, (real(k - 1, real64) - low_dim) / denom))
        eff_inv_f = (1.0_real64 - ramp) * (inv_f / sc) + ramp * inv_f
      end if
      theta = real(pos0, real64) * eff_inv_f
      if (own) then
        call ft_sincos_portable(theta, s64, c64)
        cs(k) = real(c64 * mscale, real32)
        sn(k) = real(s64 * mscale, real32)
      else
        cs(k) = real(cos(theta) * mscale, real32)
        sn(k) = real(sin(theta) * mscale, real32)
      end if
    end do
  contains
    pure real(real64) function ln(x)
      real(real64), intent(in) :: x
      if (own) then
        ln = ft_ln_portable(x)
      else
        ln = log(x)
      end if
    end function ln
  end subroutine ft_rope_table_yarn_ref

  !> K8: Apply NORMAL-layout (adjacent-pair) RoPE in place to flat contiguous
  !> vector vec(d_h * n_heads), organized as n_heads blocks of d_h elements.
  !> Channels beyond n_rot within each head are left untouched.
  pure subroutine ft_rope_apply_normal_ref(vec, n_heads, d_h, n_rot, cs, sn)
    integer, intent(in) :: n_heads, d_h, n_rot
    real(real32), contiguous, intent(inout) :: vec(:)
    real(real32), contiguous, intent(in) :: cs(:), sn(:)
    real(real32) :: x0, x1, c, s
    integer :: h, k, base, idx0, idx1, n_pairs

    n_pairs = min(n_rot, d_h) / 2
    do h = 1, n_heads
      base = (h - 1) * d_h
      do k = 1, n_pairs
        idx0 = base + 2 * k - 1
        idx1 = base + 2 * k
        x0 = vec(idx0)
        x1 = vec(idx1)
        c = cs(k)
        s = sn(k)
        vec(idx0) = (x0 * c) - (x1 * s)
        vec(idx1) = (x0 * s) + (x1 * c)
      end do
    end do
  end subroutine ft_rope_apply_normal_ref

  !> K8: Apply NEOX-layout (half-split pair (k, k + n_rot/2)) RoPE in place to
  !> flat contiguous vec(d_h * n_heads) (Qwen2, ops.cpp:6572).
  !> Channels beyond n_rot within each head are left untouched.
  pure subroutine ft_rope_apply_neox_ref(vec, n_heads, d_h, n_rot, cs, sn)
    integer, intent(in) :: n_heads, d_h, n_rot
    real(real32), contiguous, intent(inout) :: vec(:)
    real(real32), contiguous, intent(in) :: cs(:), sn(:)
    real(real32) :: x0, x1, c, s
    integer :: h, k, base, idx0, idx1, n_pairs

    n_pairs = min(n_rot, d_h) / 2
    do h = 1, n_heads
      base = (h - 1) * d_h
      do k = 1, n_pairs
        idx0 = base + k
        idx1 = base + k + n_pairs
        x0 = vec(idx0)
        x1 = vec(idx1)
        c = cs(k)
        s = sn(k)
        vec(idx0) = (x0 * c) - (x1 * s)
        vec(idx1) = (x0 * s) + (x1 * c)
      end do
    end do
  end subroutine ft_rope_apply_neox_ref

  !> K9 softmax: matches x86-64 R2 ggml_vec_soft_max_f32 (vec.cpp:725-777):
  !>   - manual max over x(1:n)
  !>   - blocks of 4: ft_v_expf_sse2_ref(x - mx), 4-lane binary32 sum
  !>     (v0 + v1) + (v2 + v3) added into real64 accumulator
  !>   - scalar tail: binary32 difference, binary64 exp, binary32 result
  !>   - inv = real(1.0_real64 / acc, real32), y(t) = y(t) * inv
  pure subroutine ft_softmax_f32_ref(y, x, n)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n
    real(real64) :: acc
    real(real32) :: mx, blk, inv, e0, e1, e2, e3
    integer :: t, nb

    if (n <= 0) return

    mx = x(1)
    do t = 2, n
      if (x(t) > mx) mx = x(t)
    end do

    acc = 0.0_real64
    nb = n - mod(n, 4)
    do t = 1, nb, 4
      e0 = ft_v_expf_sse2_ref(x(t)     - mx)
      e1 = ft_v_expf_sse2_ref(x(t + 1) - mx)
      e2 = ft_v_expf_sse2_ref(x(t + 2) - mx)
      e3 = ft_v_expf_sse2_ref(x(t + 3) - mx)
      y(t)     = e0
      y(t + 1) = e1
      y(t + 2) = e2
      y(t + 3) = e3
      blk = (e0 + e1) + (e2 + e3)
      acc = acc + real(blk, real64)
    end do

    do t = nb + 1, n
      ! Match the device tail even when host and device expf differ by a bit.
      e0 = real(exp(real(x(t) - mx, real64)), real32)
      y(t) = e0
      acc = acc + real(e0, real64)
    end do

    inv = real(1.0_real64 / acc, real32)
    do t = 1, n
      y(t) = y(t) * inv
    end do
  end subroutine ft_softmax_f32_ref

  !> K9 single-head causal attention over positions 1..n_pos (contiguous head view).
  !> Value mix is a binary64 dot product over positions per channel (docs/math/03-forward-pass.md).
  pure subroutine ft_attention_head_f32_ref(out_h, q_h, k_head, v_head, n_pos, d_h, &
                                            scale_val, scores, probs)
    integer, intent(in) :: n_pos, d_h
    real(real32), contiguous, intent(out) :: out_h(:)
    real(real32), contiguous, intent(in) :: q_h(:)
    real(real32), contiguous, intent(in) :: k_head(:, :), v_head(:, :)
    real(real32), intent(in) :: scale_val
    real(real32), contiguous, intent(inout) :: scores(:), probs(:)
    real(real64) :: acc
    real(real32) :: prod
    integer :: t, c

    do t = 1, n_pos
      acc = 0.0_real64
      do c = 1, d_h
        prod = q_h(c) * k_head(c, t)
        acc = acc + real(prod, real64)
      end do
      scores(t) = real(acc, real32) * scale_val
    end do

    call ft_softmax_f32_ref(probs, scores, n_pos)

    do c = 1, d_h
      acc = 0.0_real64
      do t = 1, n_pos
        prod = v_head(c, t) * probs(t)
        acc = acc + real(prod, real64)
      end do
      out_h(c) = real(acc, real32)
    end do
  end subroutine ft_attention_head_f32_ref

  !> K9 multi-head grouped-query attention over one contiguous layer KV slab
  !> k_layer(d_h, n_kv_heads, n_ctx), v_layer(d_h, n_kv_heads, n_ctx).
  !> q_vec and out_vec are flat contiguous vectors of length d_h * n_heads.
  !> GQA mapping: kv_h = (h - 1) / G + 1, exact 1-based equivalent of i02 = i12 / r2.
  !> Zero array temporaries: indexes k_layer and v_layer directly.
  pure subroutine ft_attention_gqa_f32_ref(out_vec, q_vec, k_layer, v_layer, &
                                           n_pos, n_heads, n_kv_heads, d_h, &
                                           scores, probs, win_start)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(out) :: out_vec(:)
    real(real32), contiguous, intent(in) :: q_vec(:)
    real(real32), contiguous, intent(in) :: k_layer(:, :, :)
    real(real32), contiguous, intent(in) :: v_layer(:, :, :)
    real(real32), contiguous, intent(inout) :: scores(:), probs(:)
    integer, intent(in), optional :: win_start
    real(real64) :: acc
    real(real32) :: scale_val, prod
    integer :: h, kv_h, g_ratio, t, c, base, t0, n_win

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    g_ratio = n_heads / n_kv_heads
    scale_val = 1.0_real32 / sqrt(real(d_h, real32))

    do h = 1, n_heads
      kv_h = (h - 1) / g_ratio + 1
      base = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do c = 1, d_h
          prod = q_vec(base + c) * k_layer(c, kv_h, t)
          acc = acc + real(prod, real64)
        end do
        scores(t - t0 + 1) = real(acc, real32) * scale_val
      end do

      call ft_softmax_f32_ref(probs, scores, n_win)

      do c = 1, d_h
        acc = 0.0_real64
        do t = t0, n_pos
          prod = v_layer(c, kv_h, t) * probs(t - t0 + 1)
          acc = acc + real(prod, real64)
        end do
        out_vec(base + c) = real(acc, real32)
      end do
    end do
  end subroutine ft_attention_gqa_f32_ref

  !> Wave 6 K9/K10: Multi-head GQA attention reading binary16 KV cache slabs
  !> k_layer_f16(d_h, n_kv_heads, n_ctx), v_layer_f16(d_h, n_kv_heads, n_ctx)
  !> stored as raw 16-bit bit patterns in int16. Zero array temporaries.
  pure subroutine ft_attention_gqa_f16kv_ref(out_vec, q_vec, k_layer_f16, v_layer_f16, &
                                             n_pos, n_heads, n_kv_heads, d_h, &
                                             scores, probs, win_start)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(out) :: out_vec(:)
    real(real32), contiguous, intent(in) :: q_vec(:)
    integer(int16), contiguous, intent(in) :: k_layer_f16(:, :, :)
    integer(int16), contiguous, intent(in) :: v_layer_f16(:, :, :)
    real(real32), contiguous, intent(inout) :: scores(:), probs(:)
    integer, intent(in), optional :: win_start
    real(real64) :: acc
    real(real32) :: scale_val, prod, kv_val
    integer :: h, kv_h, g_ratio, t, c, base, t0, n_win
    integer(int32) :: bits16

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    g_ratio = n_heads / n_kv_heads
    scale_val = 1.0_real32 / sqrt(real(d_h, real32))

    do h = 1, n_heads
      kv_h = (h - 1) / g_ratio + 1
      base = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do c = 1, d_h
          bits16 = iand(int(k_layer_f16(c, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_fast(bits16)
          prod = q_vec(base + c) * kv_val
          acc = acc + real(prod, real64)
        end do
        scores(t - t0 + 1) = real(acc, real32) * scale_val
      end do

      call ft_softmax_f32_ref(probs, scores, n_win)

      do c = 1, d_h
        acc = 0.0_real64
        do t = t0, n_pos
          bits16 = iand(int(v_layer_f16(c, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_fast(bits16)
          prod = kv_val * probs(t - t0 + 1)
          acc = acc + real(prod, real64)
        end do
        out_vec(base + c) = real(acc, real32)
      end do
    end do
  end subroutine ft_attention_gqa_f16kv_ref

  !> Wave 17 K9/K10: Multi-head GQA attention reading Q8_0 quantized KV cache
  !> slabs k_q8/v_q8(d_h, n_kv_heads, n_ctx) and per-32-block F16 scales
  !> k_sc/v_sc(n_blk, n_kv_heads, n_ctx). Strict reference path (zero intrinsics).
  pure subroutine ft_attention_gqa_q8kv_ref(out_vec, q_vec, k_q8, k_sc, v_q8, v_sc, &
                                            n_pos, n_heads, n_kv_heads, d_h, &
                                            scores, probs, win_start)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(out) :: out_vec(:)
    real(real32), contiguous, intent(in) :: q_vec(:)
    integer(int8), contiguous, intent(in) :: k_q8(:, :, :), v_q8(:, :, :)
    integer(int16), contiguous, intent(in) :: k_sc(:, :, :), v_sc(:, :, :)
    real(real32), contiguous, intent(inout) :: scores(:), probs(:)
    integer, intent(in), optional :: win_start
    real(real64) :: acc
    real(real32) :: scale_val, prod, d_blk, kv_val
    integer :: h, kv_h, g_ratio, t, c, base, t0, n_win, b, c0, c1, n_blk
    integer(int32) :: bits16

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    g_ratio = n_heads / n_kv_heads
    scale_val = 1.0_real32 / sqrt(real(d_h, real32))
    n_blk = (d_h + 31) / 32

    do h = 1, n_heads
      kv_h = (h - 1) / g_ratio + 1
      base = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do b = 1, n_blk
          bits16 = iand(int(k_sc(b, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_fast(bits16)
          c0 = (b - 1) * 32 + 1
          c1 = min(d_h, b * 32)
          do c = c0, c1
            kv_val = real(k_q8(c, kv_h, t), real32) * d_blk
            prod = q_vec(base + c) * kv_val
            acc = acc + real(prod, real64)
          end do
        end do
        scores(t - t0 + 1) = real(acc, real32) * scale_val
      end do

      call ft_softmax_f32_ref(probs, scores, n_win)

      do c = 1, d_h
        b = (c - 1) / 32 + 1
        acc = 0.0_real64
        do t = t0, n_pos
          bits16 = iand(int(v_sc(b, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_fast(bits16)
          kv_val = real(v_q8(c, kv_h, t), real32) * d_blk
          prod = kv_val * probs(t - t0 + 1)
          acc = acc + real(prod, real64)
        end do
        out_vec(base + c) = real(acc, real32)
      end do
    end do
  end subroutine ft_attention_gqa_q8kv_ref

  pure real(real32) function exp_tail(x) result(y)
    real(real32), intent(in) :: x
    y = exp(min(x, EXP_LAST_FINITE))
    if (x >= EXP_OVERFLOW) y = transfer(INF_BITS,0.0_real32)
  end function exp_tail

  !> K11: SiLU matching x86-64 R2 ggml_vec_silu_f32 (vec.cpp:469-472):
  !> blocks of 4 use ft_v_expf_sse2_ref(-x), tail uses libm exp(-x).
  pure subroutine ft_silu_f32_ref(y, x, n)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n
    real(real32) :: e_neg
    integer :: i, nb

    nb = n - mod(n, 4)
    do i = 1, nb
      e_neg = ft_v_expf_sse2_ref(min(-x(i), EXP_LAST_FINITE))
      if (-x(i) >= EXP_OVERFLOW) e_neg = transfer(INF_BITS,0.0_real32)
      y(i) = x(i) / (1.0_real32 + e_neg)
    end do
    do i = nb + 1, n
      e_neg = exp_tail(-x(i))
      y(i) = x(i) / (1.0_real32 + e_neg)
    end do
  end subroutine ft_silu_f32_ref

  !> K11: SwiGLU matching x86-64 R2 ggml_vec_swiglu_f32 (vec.cpp:510-513):
  !> silu(gate(i)) * up(i), with block-of-4 SSE2 expf and libm exp tail.
  pure subroutine ft_swiglu_f32_ref(y, gate, up, n)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: gate(:), up(:)
    integer, intent(in) :: n
    real(real32) :: e_neg, s_val
    integer :: i, nb

    nb = n - mod(n, 4)
    do i = 1, nb
      e_neg = ft_v_expf_sse2_ref(min(-gate(i), EXP_LAST_FINITE))
      if (-gate(i) >= EXP_OVERFLOW) e_neg = transfer(INF_BITS,0.0_real32)
      s_val = gate(i) / (1.0_real32 + e_neg)
      y(i) = s_val * up(i)
    end do
    do i = nb + 1, n
      e_neg = exp_tail(-gate(i))
      s_val = gate(i) / (1.0_real32 + e_neg)
      y(i) = s_val * up(i)
    end do
  end subroutine ft_swiglu_f32_ref

  !> K12: In-place residual add h <- h + delta (single binary32 rounding per element).
  pure subroutine ft_residual_add_f32_ref(h, delta, n)
    real(real32), contiguous, intent(inout) :: h(:)
    real(real32), contiguous, intent(in) :: delta(:)
    integer, intent(in) :: n
    integer :: i

    do i = 1, n
      h(i) = h(i) + delta(i)
    end do
  end subroutine ft_residual_add_f32_ref

  !> K12: In-place projection bias add y <- y + b (Qwen2 Q/K/V/FFN biases).
  pure subroutine ft_bias_add_f32_ref(y, bias, n)
    real(real32), contiguous, intent(inout) :: y(:)
    real(real32), contiguous, intent(in) :: bias(:)
    integer, intent(in) :: n
    integer :: i

    do i = 1, n
      y(i) = y(i) + bias(i)
    end do
  end subroutine ft_bias_add_f32_ref

  !> K13: Greedy argmax matching llama.cpp (llama-sampler.cpp:1054-1061).
  !> Scans from 0-based index 0 and replaces only on strictly greater logit, so
  !> exact ties always select the lowest token ID. Also returns the top-2 margin.
  pure subroutine ft_argmax_f32_ref(logits, n, best_id, best_val, second_id, second_val)
    real(real32), contiguous, intent(in) :: logits(:)
    integer, intent(in) :: n
    integer(int32), intent(out) :: best_id, second_id
    real(real32), intent(out) :: best_val, second_val
    integer :: i
    logical :: have_best, have_second

    if (n <= 0) then
      best_id = -1_int32
      second_id = -1_int32
      best_val = 0.0_real32
      second_val = 0.0_real32
      return
    end if

    best_id = 0_int32
    best_val = logits(1)
    second_id = -1_int32
    second_val = -huge(1.0_real32)
    have_best = .not. ieee_is_nan(logits(1))
    have_second = .false.
    if (n == 1) return

    do i = 2, n
      if (ieee_is_nan(logits(i))) cycle
      if (.not. have_best) then
        best_id = int(i - 1, int32)
        best_val = logits(i)
        have_best = .true.
      else if (logits(i) > best_val) then
        second_id = best_id
        second_val = best_val
        have_second = .true.
        best_id = int(i - 1, int32)
        best_val = logits(i)
      else if (.not. have_second .or. logits(i) > second_val) then
        second_id = int(i - 1, int32)
        second_val = logits(i)
        have_second = .true.
      end if
    end do
    if (.not. have_second) then
      second_id = 1_int32
      second_val = logits(2)
    end if
  end subroutine ft_argmax_f32_ref

end module ft_kernels_ref

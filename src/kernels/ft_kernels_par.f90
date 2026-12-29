!> Wave 9 multi-core & GPU-offload-ready kernels in 100% standard Fortran 2018.
!>
!> Parallelism discipline (README.md, docs/math/05-cost.md Section 5.6):
!>   - Standard Fortran 2018 `do concurrent` with explicit `default(none)`,
!>     `shared(...)`, and `local(...)` locality specifiers only.
!>   - Zero `!$omp`, zero `!$acc`, zero Fortran 2023 `reduce(...)`.
!>   - Determinism by decomposition: every output element y(j) is computed by
!>     exactly one iteration using the exact same balanced tree as ft_kernels_opt,
!>     guaranteeing T0 bit-identical results across any thread count or offload
!>     target, and T2 agreement against ft_kernels_ref.
!>   - Widened parallel regions (fused QKV and fused Gate+Up) amortize fork
!>     overhead t_f on small and medium models.
!>   - GPU-coalesced repacked layout W_gpu(n_out, n_in) lets adjacent `do concurrent`
!>     threads coalesce memory loads while staying bit-identical to CPU W(n_in, n_out).
module ft_kernels_par
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_f16, only: ft_f32_to_f16_bits
  use ft_quant_ref, only: FT_QK8_0, FT_Q8_0_BYTES, FT_QK4_0, FT_Q4_0_BYTES, &
                          FT_QK5_0, FT_Q5_0_BYTES
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, ft_quantize_q8_k_block
  use ft_lowbit_ref, only: FT_Q3_K_BYTES, FT_IQ4_XS_BYTES, FT_QK4_NL, FT_IQ4_NL_BYTES, FT_Q5_1_BYTES
  use, intrinsic :: iso_fortran_env, only: compiler_options
  implicit none
  private

  public :: FT_QT_F16, FT_QT_BF16, FT_QT_Q8_0, FT_QT_Q4_0, FT_QT_Q5_0, &
            FT_QT_Q4_K, FT_QT_Q5_K, FT_QT_Q6_K, FT_QT_Q3_K, FT_QT_IQ4_XS, FT_QT_IQ4_NL, FT_QT_Q5_1, FT_PREFILL_TBLK
  public :: ft_f16_bits_to_f32_dc
  public :: ft_matvec_f32_dc, ft_matvec_qkv_f32_dc, ft_matvec_gate_up_f32_dc
  public :: ft_matvec_qkv_q_dc, ft_matvec_gate_up_q_dc
  public :: ft_matvec_f16_dc, ft_matvec_bf16_dc
  public :: ft_matvec_q8_0_dc, ft_matvec_q4_0_dc, ft_matvec_q5_0_dc
  public :: ft_matvec_q4_k_dc, ft_matvec_q5_k_dc, ft_matvec_q6_k_dc
  public :: ft_matvec_q4_k_i8_dc, ft_matvec_q6_k_i8_dc
  public :: ft_matmul_f32_dc, ft_matmul_f16_dc, ft_matmul_bf16_dc
  public :: ft_lora_add_dc
  public :: ft_matvec_lowbit, ft_matmul_lowbit_dc, ft_matmul_smallblock_dc
  public :: ft_matmul_q8_0_dc, ft_matmul_q4_0_dc, ft_matmul_q5_0_dc
  public :: ft_matmul_q4_k_dc, ft_matmul_q5_k_dc, ft_matmul_q6_k_dc, ft_quantize_q8_k_wide
  public :: ft_matmul_q4_k_i8_dc, ft_matmul_q6_k_i8_dc
  public :: ft_matmul_gate_up_q4_k_dc, ft_matmul_gate_up_q5_k_dc, &
            ft_matmul_gate_up_q6_k_dc, ft_matmul_gate_up_q8_0_dc
  public :: ft_matmul_gate_up_q4_k_i8_dc, ft_matmul_gate_up_q6_k_i8_dc
  public :: ft_kquant_dot_i8_active, ft_kquant_dot_i8_options
  public :: ft_attention_gqa_f32_dc, ft_attention_gqa_f16kv_dc, &
            ft_attention_gqa_q8kv_dc
  public :: ft_attention_gqa_f16kv_grouped_dc, ft_grouped_heads_fit
  public :: ft_attention_gqa_batch_f32_dc, ft_attention_gqa_batch_f16kv_dc, &
            ft_attention_gqa_batch_q8kv_dc
  public :: ft_repack_w_gpu_f32, ft_matvec_f32_gpu_dc
  public :: ft_rmsnorm_quant_q8_0, ft_rmsnorm_quant_q8_k, &
            ft_rope_kv_store_f32, ft_rope_kv_store_f16

  integer, parameter :: FT_QT_F16  = 1
  integer, parameter :: FT_QT_BF16 = 2
  integer, parameter :: FT_QT_Q8_0 = 3
  integer, parameter :: FT_QT_Q4_0 = 4
  integer, parameter :: FT_QT_Q5_0 = 5
  integer, parameter :: FT_QT_Q4_K = 6
  integer, parameter :: FT_QT_Q5_K = 7
  integer, parameter :: FT_QT_Q6_K = 8
  integer, parameter :: FT_QT_Q3_K = 9
  integer, parameter :: FT_QT_IQ4_XS = 10
  integer, parameter :: FT_QT_IQ4_NL = 11
  integer, parameter :: FT_QT_Q5_1 = 12
  integer, parameter :: FT_PREFILL_TBLK = 64
  integer(int8), parameter :: TOP_BIT = -huge(1_int8) - 1_int8
  integer, parameter :: ROW_BLOCK = 4 !! output rows that share one pass over the activations
  integer, parameter :: MAX_GROUP = 32 !! max prompt tokens packed per L1-resident panel pass
  integer, parameter :: PANEL_ELEMS_MAX = 196608 !! 384 KiB ceiling for packed int16 activation panel
  ! LLVM fills a whole register with 16-bit products only under this option, and
  ! then one running sum is fastest. Without it, or on Arm, four sums are. The
  ! results are the same exact integers. See docs/inference-comparison.md.
  logical, parameter :: ONE_SUM = index(compiler_options(), "vectorizer-maximize-bandwidth") > 0
  ! On Arm64 targets with FEAT_DotProd (Apple Silicon, Armv8.2-A+dotprod,
  ! Armv8.4-A+, Armv9-A, Neoverse), Flang 23 lowers int(a, int32)*int(b, int32)
  ! over int8 arrays into `sdot` instead of `smlal` (4x fewer multiply ops).
  ! Integer sums stay exact, so outputs keep T0 bit-identity.
  logical, parameter :: DOT_I8 = &
    (index(compiler_options(), "dotprod") > 0 .and. &
     index(compiler_options(), "nodotprod") == 0) .or. &
    index(compiler_options(), "apple-m") > 0 .or. &
    index(compiler_options(), "arm64-apple") > 0 .or. &
    index(compiler_options(), "aarch64-apple") > 0 .or. &
    index(compiler_options(), "armv8.4") > 0 .or. &
    index(compiler_options(), "armv8.5") > 0 .or. &
    index(compiler_options(), "armv8.6") > 0 .or. &
    index(compiler_options(), "armv8.7") > 0 .or. &
    index(compiler_options(), "armv8.8") > 0 .or. &
    index(compiler_options(), "armv8.9") > 0 .or. &
    index(compiler_options(), "armv9") > 0 .or. &
    index(compiler_options(), "neoverse-") > 0
  integer, parameter :: TOKEN_LANES = 8 !! tokens that share one vector at the end of a superblock
  ! Independent value channels, one FP64 accumulator per lane.
  integer, parameter :: VALUE_TILE = 32
  ! Query heads that share one K and V row in the grouped decode kernels.
  integer, parameter :: HEAD_LANES = 4, HEAD_DIM_MAX = 256, MIN_GROUP_TASKS = 8

  ! Same-module IEEE-754 binary16/binary32 constants for GPU-offload-pure decode
  integer(int32), parameter :: DC_F32_INF_BITS  = 2139095040_int32 ! 0x7f800000
  integer(int32), parameter :: DC_F32_QNAN_BITS = 2143289344_int32 ! 0x7fc00000
  integer(int32), parameter :: DC_F32_EXP2M24   =  864026624_int32 ! 0x33800000 = 2**-24

  ! Exact IEEE-754 binary32 constants from pinned llama.cpp vec.h:1351-1372
  integer(int32), parameter :: DC_BITS_R      = 1262485504_int32 ! 0x4b400000
  integer(int32), parameter :: DC_BITS_LOG2E  = 1069066811_int32 ! 0x3fb8aa3b
  integer(int32), parameter :: DC_BITS_LN2_HI = 1060205056_int32 ! 0x3f317200
  integer(int32), parameter :: DC_BITS_LN2_LO =  901758606_int32 ! 0x35bfbe8e
  integer(int32), parameter :: DC_BITS_C5     = 1007099920_int32 ! 0x3c072010
  integer(int32), parameter :: DC_BITS_C4     = 1026268951_int32 ! 0x3d2b9f17
  integer(int32), parameter :: DC_BITS_C3     = 1042984755_int32 ! 0x3e2aaf33
  integer(int32), parameter :: DC_BITS_C2     = 1056964315_int32 ! 0x3efffedb
  integer(int32), parameter :: DC_BITS_C1     = 1065353206_int32 ! 0x3f7ffff6

  integer(int64), parameter :: DC_U32_MASK    = 4294967295_int64 ! 0xffffffff
  integer(int64), parameter :: DC_U32_SIGN    = 2147483648_int64 ! 0x80000000
  integer(int64), parameter :: DC_U32_MOD     = 4294967296_int64 ! 2**32
  integer(int64), parameter :: DC_U32_ONE_F32 = 1065353216_int64 ! 0x3f800000
  integer(int64), parameter :: DC_U32_G_NEG   = 2181038080_int64 ! 0x82000000
  integer(int64), parameter :: DC_U32_S1_BASE = 2130706432_int64 ! 0x7f000000

contains

  !> Report whether this compilation unit selected the int8 K-quant dot path.
  pure logical function ft_kquant_dot_i8_active() result(use_i8)
    use_i8 = DOT_I8
  end function ft_kquant_dot_i8_active

  !> Option-string predicate matching the compile-time DOT_I8 selector.
  !> Kept pure so offline tests verify all Arm64, Apple, Linux, x86 and GPU flag strings.
  pure logical function ft_kquant_dot_i8_options(opts) result(use_i8)
    character(len=*), intent(in) :: opts

    use_i8 = &
      (index(opts, "dotprod") > 0 .and. index(opts, "nodotprod") == 0) .or. &
      index(opts, "apple-m") > 0 .or. &
      index(opts, "arm64-apple") > 0 .or. &
      index(opts, "aarch64-apple") > 0 .or. &
      index(opts, "armv8.4") > 0 .or. &
      index(opts, "armv8.5") > 0 .or. &
      index(opts, "armv8.6") > 0 .or. &
      index(opts, "armv8.7") > 0 .or. &
      index(opts, "armv8.8") > 0 .or. &
      index(opts, "armv8.9") > 0 .or. &
      index(opts, "armv9") > 0 .or. &
      index(opts, "neoverse-") > 0
  end function ft_kquant_dot_i8_options

  pure real(real32) function reduce8_tree(a) result(s)
    real(real32), intent(in) :: a(0:7)
    s = ((a(0) + a(1)) + (a(2) + a(3))) + ((a(4) + a(5)) + (a(6) + a(7)))
  end function reduce8_tree

  !> Wave 20 GPU-offload-pure binary16 -> binary32 decode (same-module pure bit ops,
  !> zero cross-module calls, zero static LUT lookups, zero scale/ldexpf runtime calls;
  !> bit-identical to ft_f16_bits_to_f32 across all 65,536 16-bit patterns).
  pure real(real32) function ft_f16_bits_to_f32_dc(h) result(val)
    integer(int32), intent(in) :: h
    integer(int32) :: hu, s, e, m, bits
    real(real32) :: mag

    hu = iand(h, 65535_int32)
    s  = iand(hu, 32768_int32)
    e  = ibits(hu, 10, 5)
    m  = ibits(hu, 0, 10)

    if (e == 31_int32) then
      bits = ior(merge(DC_F32_INF_BITS, DC_F32_QNAN_BITS, m == 0_int32), ishft(s, 16))
    else
      ! Block scales of small weights are often subnormal. Forming both cases and
      ! choosing one keeps the processor from guessing at every block.
      mag  = real(m, real32) * transfer(DC_F32_EXP2M24, 0.0_real32)
      bits = ior(merge(transfer(mag, 0_int32), ior(ishft(e + 112_int32, 23), ishft(m, 13)), e == 0_int32), &
                 ishft(s, 16))
    end if
    val = transfer(bits, 0.0_real32)
  end function ft_f16_bits_to_f32_dc

  !> Same-module pure binary16 byte-pair decode for device/host do concurrent loops.
  pure real(real32) function f16_decode_bytes_dc(buf, offset1, is_le) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    integer(int32) :: b0, b1, h

    b0 = iand(int(buf(offset1), int32), 255_int32)
    b1 = iand(int(buf(offset1 + 1_int64), int32), 255_int32)
    if (is_le) then
      h = ior(b0, ishft(b1, 8))
    else
      h = ior(ishft(b0, 8), b1)
    end if
    val = ft_f16_bits_to_f32_dc(h)
  end function f16_decode_bytes_dc

  !> Same-module pure bfloat16 byte-pair decode for device/host do concurrent loops.
  pure real(real32) function bf16_decode_bytes_dc(buf, offset1, is_le) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: offset1
    logical, intent(in) :: is_le
    integer(int32) :: b0, b1, h

    b0 = iand(int(buf(offset1), int32), 255_int32)
    b1 = iand(int(buf(offset1 + 1_int64), int32), 255_int32)
    if (is_le) then
      h = ior(b0, ishft(b1, 8))
    else
      h = ior(ishft(b0, 8), b1)
    end if
    val = transfer(ishft(h, 16), 0.0_real32)
  end function bf16_decode_bytes_dc

  !> Same-module pure uint32 byte decode for device/host do concurrent loops.
  pure integer(int64) function decode_u32_dc(buf, pos, is_le) result(val)
    integer(int8), contiguous, intent(in) :: buf(:)
    integer(int64), intent(in) :: pos
    logical, intent(in) :: is_le
    integer(int64) :: b0, b1, b2, b3

    b0 = iand(int(buf(pos), int64), 255_int64)
    b1 = iand(int(buf(pos + 1_int64), int64), 255_int64)
    b2 = iand(int(buf(pos + 2_int64), int64), 255_int64)
    b3 = iand(int(buf(pos + 3_int64), int64), 255_int64)
    if (is_le) then
      val = ior(ior(b0, ishft(b1, 8)), ior(ishft(b2, 16), ishft(b3, 24)))
    else
      val = ior(ior(ishft(b0, 24), ishft(b1, 16)), ior(ishft(b2, 8), b3))
    end if
  end function decode_u32_dc

  pure real(real32) function u32_bits_to_f32_dc(u) result(val)
    integer(int64), intent(in) :: u
    integer(int32) :: i32

    if (u >= DC_U32_SIGN) then
      i32 = int(u - DC_U32_MOD, int32)
    else
      i32 = int(u, int32)
    end if
    val = transfer(i32, 0.0_real32)
  end function u32_bits_to_f32_dc

  !> Same-module pure copy of pinned llama.cpp non-FMA SSE2 ggml_v_expf
  !> (bit-identical to ft_v_expf_sse2_ref; zero cross-module calls in do concurrent).
  pure real(real32) function v_expf_sse2_dc(x) result(y)
    real(real32), intent(in) :: x
    real(real32) :: r, log2e, ln2_hi, ln2_lo, c5, c4, c3, c2, c1
    real(real32) :: z, n, b, b1, u, p_hi, p_lo, j, k, s1, s2, t1
    integer(int32) :: z_i32, e_i32
    integer(int64) :: e_u32, k_u32, g_u32, s1_u32, s2_u32

    r      = transfer(DC_BITS_R, 0.0_real32)
    log2e  = transfer(DC_BITS_LOG2E, 0.0_real32)
    ln2_hi = transfer(DC_BITS_LN2_HI, 0.0_real32)
    ln2_lo = transfer(DC_BITS_LN2_LO, 0.0_real32)
    c5     = transfer(DC_BITS_C5, 0.0_real32)
    c4     = transfer(DC_BITS_C4, 0.0_real32)
    c3     = transfer(DC_BITS_C3, 0.0_real32)
    c2     = transfer(DC_BITS_C2, 0.0_real32)
    c1     = transfer(DC_BITS_C1, 0.0_real32)

    z  = (x * log2e) + r
    n  = z - r
    b1 = x - (n * ln2_hi)
    b  = b1 - (n * ln2_lo)

    z_i32 = transfer(z, 0_int32)
    e_i32 = ishft(z_i32, 23)
    e_u32 = iand(int(e_i32, int64), DC_U32_MASK)
    k_u32 = iand(e_u32 + DC_U32_ONE_F32, DC_U32_MASK)
    k     = u32_bits_to_f32_dc(k_u32)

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
      g_u32 = DC_U32_G_NEG
    else
      g_u32 = 0_int64
    end if
    s1_u32 = iand(g_u32 + DC_U32_S1_BASE, DC_U32_MASK)
    s2_u32 = iand(e_u32 - g_u32 + DC_U32_MOD, DC_U32_MASK)
    s1 = u32_bits_to_f32_dc(s1_u32)
    s2 = u32_bits_to_f32_dc(s2_u32)

    if (abs(n) > 192.0_real32) then
      y = s1 * s1
    else
      y = ((s2 * j) + s2) * s1
    end if
  end function v_expf_sse2_dc

  !> Output-parallel F32 matvec (bit-identical to ft_matvec_f32_opt).
  !> Uses 8 scalar registers a0..a7 + select case(r) so GPU compilers map
  !> output rows across both blockidx%x and threadidx%x with zero shared/local memory.
  pure subroutine ft_matvec_f32_dc(y, w, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w(:, :), x(:)
    integer :: n_in, n_out, n8, j, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w, x, n_in, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + w(i + 0, j) * x(i + 0)
        a1 = a1 + w(i + 1, j) * x(i + 1)
        a2 = a2 + w(i + 2, j) * x(i + 2)
        a3 = a3 + w(i + 3, j) * x(i + 3)
        a4 = a4 + w(i + 4, j) * x(i + 4)
        a5 = a5 + w(i + 5, j) * x(i + 5)
        a6 = a6 + w(i + 6, j) * x(i + 6)
        a7 = a7 + w(i + 7, j) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        prod = w(i, j) * x(i)
        select case (r)
        case (0); a0 = a0 + prod
        case (1); a1 = a1 + prod
        case (2); a2 = a2 + prod
        case (3); a3 = a3 + prod
        case (4); a4 = a4 + prod
        case (5); a5 = a5 + prod
        case (6); a6 = a6 + prod
        case default; a7 = a7 + prod
        end select
      end do
      y(j) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    end do
  end subroutine ft_matvec_f32_dc

  !> Widened-region fused Q, K, V F32 matvec in ONE single do concurrent loop
  !> (amortizes parallel fork overhead t_f 3x; bit-identical to separate calls).
  pure subroutine ft_matvec_qkv_f32_dc(q, k, v, wq, wk, wv, x)
    real(real32), contiguous, intent(out) :: q(:), k(:), v(:)
    real(real32), contiguous, intent(in) :: wq(:, :), wk(:, :), wv(:, :), x(:)
    integer :: n_in, nq, nk, nv, n_tot, n8, j, jj, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_in  = size(wq, 1)
    nq    = size(wq, 2)
    nk    = size(wk, 2)
    nv    = size(wv, 2)
    n_tot = nq + nk + nv
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_tot) default(none) &
        shared(q, k, v, wq, wk, wv, x, n_in, nq, nk, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, jj, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      if (j <= nq) then
        jj = j
        do i = 1, n8, 8
          a0 = a0 + wq(i + 0, jj) * x(i + 0)
          a1 = a1 + wq(i + 1, jj) * x(i + 1)
          a2 = a2 + wq(i + 2, jj) * x(i + 2)
          a3 = a3 + wq(i + 3, jj) * x(i + 3)
          a4 = a4 + wq(i + 4, jj) * x(i + 4)
          a5 = a5 + wq(i + 5, jj) * x(i + 5)
          a6 = a6 + wq(i + 6, jj) * x(i + 6)
          a7 = a7 + wq(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          prod = wq(i, jj) * x(i)
          select case (r)
          case (0); a0 = a0 + prod
          case (1); a1 = a1 + prod
          case (2); a2 = a2 + prod
          case (3); a3 = a3 + prod
          case (4); a4 = a4 + prod
          case (5); a5 = a5 + prod
          case (6); a6 = a6 + prod
          case default; a7 = a7 + prod
          end select
        end do
        q(jj) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
      else if (j <= nq + nk) then
        jj = j - nq
        do i = 1, n8, 8
          a0 = a0 + wk(i + 0, jj) * x(i + 0)
          a1 = a1 + wk(i + 1, jj) * x(i + 1)
          a2 = a2 + wk(i + 2, jj) * x(i + 2)
          a3 = a3 + wk(i + 3, jj) * x(i + 3)
          a4 = a4 + wk(i + 4, jj) * x(i + 4)
          a5 = a5 + wk(i + 5, jj) * x(i + 5)
          a6 = a6 + wk(i + 6, jj) * x(i + 6)
          a7 = a7 + wk(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          prod = wk(i, jj) * x(i)
          select case (r)
          case (0); a0 = a0 + prod
          case (1); a1 = a1 + prod
          case (2); a2 = a2 + prod
          case (3); a3 = a3 + prod
          case (4); a4 = a4 + prod
          case (5); a5 = a5 + prod
          case (6); a6 = a6 + prod
          case default; a7 = a7 + prod
          end select
        end do
        k(jj) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
      else
        jj = j - nq - nk
        do i = 1, n8, 8
          a0 = a0 + wv(i + 0, jj) * x(i + 0)
          a1 = a1 + wv(i + 1, jj) * x(i + 1)
          a2 = a2 + wv(i + 2, jj) * x(i + 2)
          a3 = a3 + wv(i + 3, jj) * x(i + 3)
          a4 = a4 + wv(i + 4, jj) * x(i + 4)
          a5 = a5 + wv(i + 5, jj) * x(i + 5)
          a6 = a6 + wv(i + 6, jj) * x(i + 6)
          a7 = a7 + wv(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          prod = wv(i, jj) * x(i)
          select case (r)
          case (0); a0 = a0 + prod
          case (1); a1 = a1 + prod
          case (2); a2 = a2 + prod
          case (3); a3 = a3 + prod
          case (4); a4 = a4 + prod
          case (5); a5 = a5 + prod
          case (6); a6 = a6 + prod
          case default; a7 = a7 + prod
          end select
        end do
        v(jj) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
      end if
    end do
  end subroutine ft_matvec_qkv_f32_dc

  !> Widened-region fused Gate + Up F32 matvec in ONE single do concurrent loop.
  pure subroutine ft_matvec_gate_up_f32_dc(hb, hb2, wgate, wup, x)
    real(real32), contiguous, intent(out) :: hb(:), hb2(:)
    real(real32), contiguous, intent(in) :: wgate(:, :), wup(:, :), x(:)
    integer :: n_in, n_ff, n_tot, n8, j, jj, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_in  = size(wgate, 1)
    n_ff  = size(wgate, 2)
    n_tot = 2 * n_ff
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_tot) default(none) &
        shared(hb, hb2, wgate, wup, x, n_in, n_ff, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, jj, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      if (j <= n_ff) then
        jj = j
        do i = 1, n8, 8
          a0 = a0 + wgate(i + 0, jj) * x(i + 0)
          a1 = a1 + wgate(i + 1, jj) * x(i + 1)
          a2 = a2 + wgate(i + 2, jj) * x(i + 2)
          a3 = a3 + wgate(i + 3, jj) * x(i + 3)
          a4 = a4 + wgate(i + 4, jj) * x(i + 4)
          a5 = a5 + wgate(i + 5, jj) * x(i + 5)
          a6 = a6 + wgate(i + 6, jj) * x(i + 6)
          a7 = a7 + wgate(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          prod = wgate(i, jj) * x(i)
          select case (r)
          case (0); a0 = a0 + prod
          case (1); a1 = a1 + prod
          case (2); a2 = a2 + prod
          case (3); a3 = a3 + prod
          case (4); a4 = a4 + prod
          case (5); a5 = a5 + prod
          case (6); a6 = a6 + prod
          case default; a7 = a7 + prod
          end select
        end do
        hb(jj) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
      else
        jj = j - n_ff
        do i = 1, n8, 8
          a0 = a0 + wup(i + 0, jj) * x(i + 0)
          a1 = a1 + wup(i + 1, jj) * x(i + 1)
          a2 = a2 + wup(i + 2, jj) * x(i + 2)
          a3 = a3 + wup(i + 3, jj) * x(i + 3)
          a4 = a4 + wup(i + 4, jj) * x(i + 4)
          a5 = a5 + wup(i + 5, jj) * x(i + 5)
          a6 = a6 + wup(i + 6, jj) * x(i + 6)
          a7 = a7 + wup(i + 7, jj) * x(i + 7)
        end do
        do i = n8 + 1, n_in
          r = i - n8 - 1
          prod = wup(i, jj) * x(i)
          select case (r)
          case (0); a0 = a0 + prod
          case (1); a1 = a1 + prod
          case (2); a2 = a2 + prod
          case (3); a3 = a3 + prod
          case (4); a4 = a4 + prod
          case (5); a5 = a5 + prod
          case (6); a6 = a6 + prod
          case default; a7 = a7 + prod
          end select
        end do
        hb2(jj) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
      end if
    end do
  end subroutine ft_matvec_gate_up_f32_dc

  !> Output-parallel F16 matvec (bit-identical to ft_matvec_f16_opt).
  pure subroutine ft_matvec_f16_dc(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le) &
        local(row_off, off, i, lane, a)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + f16_decode_bytes_dc(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_f16_dc

  !> Output-parallel BF16 matvec (bit-identical to ft_matvec_bf16_opt).
  pure subroutine ft_matvec_bf16_dc(y, w_raw, n_in, n_out, is_le, x)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:)
    integer :: j, i, lane
    integer(int64) :: row_off, off
    real(real32) :: a(0:7)

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le) &
        local(row_off, off, i, lane, a)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        a(lane) = a(lane) + bf16_decode_bytes_dc(w_raw, off, is_le) * x(i)
      end do
      y(j) = reduce8_tree(a)
    end do
  end subroutine ft_matvec_bf16_dc

  !> Output-parallel Q8_0 matvec (clean stride-1 SIMD inner loop, T0 bit-identical to ref).
  pure subroutine ft_matvec_q8_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK8_0
    row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK8_0
        s_b = 0_int32
        do l = 1, FT_QK8_0
          s_b = s_b + int(w_raw(qoff + int(l, int64)), int32) * int(act_q(abase + l), int32)
        end do
        sumf = sumf + real(s_b, real32) * (d_w * act_scales(b + 1))
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q8_0_dc

  !> Output-parallel Q5_0 matvec (bit-identical to ft_matvec_q5_0_opt and ref).
  pure subroutine ft_matvec_q5_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff, qh
    integer(int32) :: s0, s1, ub, xh0, xh1, x0, x1, s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK5_0
    row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, qh, sumf, d_w, b, l, abase, s0, s1, ub, xh0, xh1, x0, x1, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qh = decode_u32_dc(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        s0 = 0_int32; s1 = 0_int32
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
          x1 = ior(ishft(ub, -4), xh1) - 16_int32
          s0 = s0 + x0 * int(act_q(abase + l + 1), int32)
          s1 = s1 + x1 * int(act_q(abase + l + 17), int32)
        end do
        s_b = s0 + s1
        sumf = sumf + (d_w * act_scales(b + 1)) * real(s_b, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q5_0_dc

  !> Output-parallel Q4_0 matvec (clean stride-1 SIMD inner loop, T0 bit-identical to ref).
  pure subroutine ft_matvec_q4_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_scales(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: ub, qlo, qhi, s_b
    real(real32) :: sumf, d_w

    n_blocks = n_in / FT_QK4_0
    row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, ub, qlo, qhi, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        s_b = 0_int32
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          qlo = iand(ub, 15_int32) - 8_int32
          qhi = ishft(ub, -4) - 8_int32
          s_b = s_b + qlo * int(act_q(abase + l), int32) + &
                      qhi * int(act_q(abase + l + 16), int32)
        end do
        sumf = sumf + (real(s_b, real32) * d_w) * act_scales(b + 1)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q4_0_dc

  !> Output-parallel Q4_K matvec over the shared row function. Integer sums are
  !> exact, so the result has the bits of ft_matvec_q4_k_opt.
  pure subroutine ft_matvec_q4_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: j

    ! The Q8_0 and unquantized activation arguments are not read for Q4_K.
    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, act_sc, act_q, act_bs, n_in, is_le)
      y(j) = row_dot_quant_any(FT_QT_Q4_K, w_raw, j, n_in, is_le, act_sc, &
                               act_sc, act_q, act_sc, act_q, act_bs)
    end do
  end subroutine ft_matvec_q4_k_dc

  !> Wave 20 GPU-offload-pure output-parallel Q5_K matvec: fused zero-tile
  !> unpack + exact scalar int32 inner reductions (T0 bit-identical to _opt).
  pure subroutine ft_matvec_q5_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, l, bs_base, act_base, b1, b2
    integer(int64) :: row_bytes, row_off, off, qh_off, qs_off
    integer(int32) :: sc(0:7), mn(0:7), aux, s0, s1, sumi, ub, qhb, q0, q1, q2, sc0, sc1
    real(real32) :: sumf, d_w, dmin_w, d_a

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le) &
        local(row_off, off, qh_off, qs_off, sumf, d_w, dmin_w, d_a, &
              sc, mn, aux, s0, s1, sumi, ub, qhb, q0, q1, q2, sc0, sc1, &
              b, g, l, bs_base, act_base, b1, b2)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        d_a    = act_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_bs(bs_base + 2 * g + 1) + act_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux = 0_int32
        qh_off = off + 16_int64
        do g = 0, 3
          b1 = 2 * g
          b2 = 2 * g + 1
          qs_off = off + 48_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(b1)
          sc1 = sc(b2)
          s0 = 0_int32
          s1 = 0_int32
          do l = 0, 31
            ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
            qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
            s0 = s0 + ior(iand(ub, 15_int32), ishft(iand(ishft(qhb, -b1), 1_int32), 4)) * &
                      int(act_q(act_base + l + 1), int32)
            s1 = s1 + ior(ishft(ub, -4),      ishft(iand(ishft(qhb, -b2), 1_int32), 4)) * &
                      int(act_q(act_base + l + 33), int32)
          end do
          aux = aux + sc0 * s0 + sc1 * s1
        end do
        sumf = sumf + (d_w * d_a) * real(aux, real32) - (dmin_w * d_a) * real(sumi, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q5_k_dc

  !> Output-parallel Q4_K matvec using the int8 byte-product group-scaled dot path.
  !> Integer sums are exact, so every output bit matches ft_matvec_q4_k_opt (T0).
  pure subroutine ft_matvec_q4_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int32), contiguous, intent(in) :: act_bs(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, g, bs_base, act_base
    integer(int64) :: row_bytes, row_off, off
    integer(int8) :: q_code(0:31, 0:7)
    integer(int32) :: sc(0:7), mn(0:7), aux, sumi
    real(real32) :: sumf, d_w, dmin_w, d_a

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, act_bs, n_sb, row_bytes, is_le) &
        local(row_off, off, sumf, d_w, dmin_w, d_a, q_code, sc, mn, aux, sumi, &
              b, g, bs_base, act_base)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        d_a    = act_sc(b + 1)
        call q4_k_unpack_i8(w_raw(off + 4_int64:off + 143_int64), q_code, sc, mn)
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_bs(bs_base + 2 * g + 1) + act_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        act_base = b * FT_QK_K + 1
        aux = q4_k_dot_i8(q_code, sc, act_q(act_base:act_base + 255))
        sumf = sumf + (d_w * d_a) * real(aux, real32) - (dmin_w * d_a) * real(sumi, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q4_k_i8_dc

  !> Output-parallel Q6_K matvec using the int8 byte-product group-scaled dot path.
  !> Integer sums are exact, so every output bit matches ft_matvec_q6_k_opt (T0).
  pure subroutine ft_matvec_q6_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, act_base
    integer(int64) :: row_bytes, row_off, off
    integer(int32) :: aux
    real(real32) :: sumf, d_w, d_a

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, n_sb, row_bytes, is_le) &
        local(row_off, off, sumf, d_w, d_a, aux, b, act_base)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off + 208_int64, is_le)
        d_a = act_sc(b + 1)
        act_base = b * FT_QK_K + 1
        aux = q6_k_block_sum_i8(w_raw(off:off + 207_int64), act_q(act_base:act_base + 255))
        sumf = sumf + (d_w * d_a) * real(aux, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q6_k_i8_dc

  !> Wave 20 GPU-offload-pure output-parallel Q6_K matvec: fused zero-tile
  !> unpack + exact scalar int32 inner reductions (T0 bit-identical to _opt).
  pure subroutine ft_matvec_q6_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
    real(real32), contiguous, intent(out) :: y(:)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer, intent(in) :: n_in, n_out
    logical, intent(in) :: is_le
    integer :: n_sb, j, b, half, ig, l, act_base
    integer(int64) :: row_bytes, row_off, off, ql_off, qh_off, sc_off
    integer(int32) :: aux, t1, t2, t3, t4, ql0, ql1, qhb, s0, s2, s4, s6
    real(real32) :: sumf, d_w, d_a

    if (DOT_I8) then
      call ft_matvec_q6_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q)
      return
    end if
    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_sc, act_q, n_sb, row_bytes, is_le) &
        local(row_off, off, ql_off, qh_off, sc_off, sumf, d_w, d_a, &
              aux, t1, t2, t3, t4, ql0, ql1, qhb, &
              s0, s2, s4, s6, b, half, ig, l, act_base)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off + 208_int64, is_le)
        d_a = act_sc(b + 1)
        aux = 0_int32
        do half = 0, 1
          ql_off = off + int(64 * half, int64)
          qh_off = off + 128_int64 + int(32 * half, int64)
          sc_off = off + 192_int64 + int(8 * half, int64)
          act_base = b * FT_QK_K + 128 * half
          do ig = 0, 1
            s0 = int(w_raw(sc_off + int(ig + 0, int64)), int32)
            s2 = int(w_raw(sc_off + int(ig + 2, int64)), int32)
            s4 = int(w_raw(sc_off + int(ig + 4, int64)), int32)
            s6 = int(w_raw(sc_off + int(ig + 6, int64)), int32)
            t1 = 0_int32; t2 = 0_int32; t3 = 0_int32; t4 = 0_int32
            do l = 0, 15
              ql0 = iand(int(w_raw(ql_off + int(16 * ig + l, int64)), int32), 255_int32)
              ql1 = iand(int(w_raw(ql_off + int(16 * ig + l + 32, int64)), int32), 255_int32)
              qhb = iand(int(w_raw(qh_off + int(16 * ig + l, int64)), int32), 255_int32)
              t1 = t1 + (ior(iand(ql0, 15_int32), ishft(iand(qhb, 3_int32), 4)) - 32_int32) * &
                        int(act_q(act_base + 16 * ig + l + 1), int32)
              t2 = t2 + (ior(iand(ql1, 15_int32), ishft(iand(ishft(qhb, -2), 3_int32), 4)) - 32_int32) * &
                        int(act_q(act_base + 16 * ig + l + 33), int32)
              t3 = t3 + (ior(ishft(ql0, -4),      ishft(iand(ishft(qhb, -4), 3_int32), 4)) - 32_int32) * &
                        int(act_q(act_base + 16 * ig + l + 65), int32)
              t4 = t4 + (ior(ishft(ql1, -4),      ishft(iand(ishft(qhb, -6), 3_int32), 4)) - 32_int32) * &
                        int(act_q(act_base + 16 * ig + l + 97), int32)
            end do
            aux = aux + s0 * t1 + s2 * t2 + s4 * t3 + s6 * t4
          end do
        end do
        sumf = sumf + (d_w * d_a) * real(aux, real32)
      end do
      y(j) = sumf
    end do
  end subroutine ft_matvec_q6_k_dc

  !> Head-parallel causal GQA attention in pure standard Fortran 2018 do concurrent.
  !> Uses a 2D per-head scratch matrix scores_2d(n_ctx, n_heads) / probs_2d(n_ctx, n_heads)
  !> so heads never alias and produce BIT-IDENTICAL output to ft_attention_gqa_f32_ref!
  pure subroutine ft_attention_gqa_f32_dc(out, q, k_layer, v_layer, n_pos, &
                                          n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                          win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:), k_layer(:, :, :), v_layer(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win, n4
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n4 = n_win - mod(n_win, 4)

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_layer, v_layer, scores_2d, probs_2d, &
               n_pos, t0, n_win, n4, d_h, group_size, inv_sqrt_d) &
        local(base, lanes, values, &
              kv_h, q_off, t, i, acc, vmax, sum_d, inv_sum, v0, v1, v2, v3, p01, p23, prod)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          prod = q(q_off + i) * k_layer(i, kv_h, t)
          acc = acc + real(prod, real64)
        end do
        scores_2d(t - t0 + 1, h) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = scores_2d(1, h)
      do t = 2, n_win
        if (scores_2d(t, h) > vmax) vmax = scores_2d(t, h)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(scores_2d(t + 0, h) - vmax)
        v1 = v_expf_sse2_dc(scores_2d(t + 1, h) - vmax)
        v2 = v_expf_sse2_dc(scores_2d(t + 2, h) - vmax)
        v3 = v_expf_sse2_dc(scores_2d(t + 3, h) - vmax)
        probs_2d(t + 0, h) = v0
        probs_2d(t + 1, h) = v1
        probs_2d(t + 2, h) = v2
        probs_2d(t + 3, h) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(scores_2d(t, h) - vmax, real64)), real32)
        probs_2d(t, h) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        probs_2d(t, h) = probs_2d(t, h) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          do i = 1, lanes
            prod = v_layer(base + i, kv_h, t) * probs_2d(t - t0 + 1, h)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out(q_off + base + i) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_f32_dc

  !> Head-parallel causal GQA attention reading binary16 KV cache via the 65,536-entry
  !> F16 LUT (bit-identical to ft_attention_gqa_f16kv_ref).
  pure subroutine ft_attention_gqa_f16kv_dc(out, q, k_layer_f16, v_layer_f16, n_pos, &
                                            n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                            win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:)
    integer(int16), contiguous, intent(in) :: k_layer_f16(:, :, :), v_layer_f16(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win, n4
    integer(int32) :: bits16
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod, kv_val
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n4 = n_win - mod(n_win, 4)

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_layer_f16, v_layer_f16, scores_2d, probs_2d, &
               n_pos, t0, n_win, n4, d_h, group_size, inv_sqrt_d) &
        local(base, lanes, values, &
              kv_h, q_off, t, i, bits16, kv_val, acc, vmax, sum_d, inv_sum, &
              v0, v1, v2, v3, p01, p23, prod)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          bits16 = iand(int(k_layer_f16(i, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_dc(bits16)
          prod = q(q_off + i) * kv_val
          acc = acc + real(prod, real64)
        end do
        scores_2d(t - t0 + 1, h) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = scores_2d(1, h)
      do t = 2, n_win
        if (scores_2d(t, h) > vmax) vmax = scores_2d(t, h)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(scores_2d(t + 0, h) - vmax)
        v1 = v_expf_sse2_dc(scores_2d(t + 1, h) - vmax)
        v2 = v_expf_sse2_dc(scores_2d(t + 2, h) - vmax)
        v3 = v_expf_sse2_dc(scores_2d(t + 3, h) - vmax)
        probs_2d(t + 0, h) = v0
        probs_2d(t + 1, h) = v1
        probs_2d(t + 2, h) = v2
        probs_2d(t + 3, h) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(scores_2d(t, h) - vmax, real64)), real32)
        probs_2d(t, h) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        probs_2d(t, h) = probs_2d(t, h) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          do i = 1, lanes
            bits16 = iand(int(v_layer_f16(base + i, kv_h, t), int32), 65535_int32)
            kv_val = ft_f16_bits_to_f32_dc(bits16)
            prod = kv_val * probs_2d(t - t0 + 1, h)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out(q_off + base + i) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_f16kv_dc

  !> Wave 17: Head-parallel causal GQA attention reading Q8_0 quantized KV cache
  !> (T0 bit-identical to ft_attention_gqa_q8kv_ref).
  pure subroutine ft_attention_gqa_q8kv_dc(out, q, k_q8, k_sc, v_q8, v_sc, n_pos, &
                                           n_heads, n_kv_heads, d_h, scores_2d, probs_2d, &
                                           win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:)
    integer(int8), contiguous, intent(in) :: k_q8(:, :, :), v_q8(:, :, :)
    integer(int16), contiguous, intent(in) :: k_sc(:, :, :), v_sc(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, h, kv_h, q_off, t, i, t0, n_win, n4, b, c0, c1, n_blk
    integer(int32) :: bits16
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod, d_blk, kv_val
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n4 = n_win - mod(n_win, 4)
    n_blk = (d_h + 31) / 32

    do concurrent (h = 1:n_heads) default(none) &
        shared(out, q, k_q8, k_sc, v_q8, v_sc, scores_2d, probs_2d, &
               n_pos, t0, n_win, n4, d_h, n_blk, group_size, inv_sqrt_d) &
        local(base, lanes, values, &
              kv_h, q_off, t, i, b, c0, c1, bits16, d_blk, kv_val, acc, vmax, &
              sum_d, inv_sum, v0, v1, v2, v3, p01, p23, prod)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do b = 1, n_blk
          bits16 = iand(int(k_sc(b, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_dc(bits16)
          c0 = (b - 1) * 32 + 1
          c1 = min(d_h, b * 32)
          do i = c0, c1
            kv_val = real(k_q8(i, kv_h, t), real32) * d_blk
            prod = q(q_off + i) * kv_val
            acc = acc + real(prod, real64)
          end do
        end do
        scores_2d(t - t0 + 1, h) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = scores_2d(1, h)
      do t = 2, n_win
        if (scores_2d(t, h) > vmax) vmax = scores_2d(t, h)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(scores_2d(t + 0, h) - vmax)
        v1 = v_expf_sse2_dc(scores_2d(t + 1, h) - vmax)
        v2 = v_expf_sse2_dc(scores_2d(t + 2, h) - vmax)
        v3 = v_expf_sse2_dc(scores_2d(t + 3, h) - vmax)
        probs_2d(t + 0, h) = v0
        probs_2d(t + 1, h) = v1
        probs_2d(t + 2, h) = v2
        probs_2d(t + 3, h) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(scores_2d(t, h) - vmax, real64)), real32)
        probs_2d(t, h) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        probs_2d(t, h) = probs_2d(t, h) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          bits16 = iand(int(v_sc(base/32 + 1, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_dc(bits16)
          do i = 1, lanes
            kv_val = real(v_q8(base + i, kv_h, t), real32) * d_blk
            prod = kv_val * probs_2d(t - t0 + 1, h)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out(q_off + base + i) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_q8kv_dc

  !> Stable softmax over one head's scores, shared by the grouped kernels.
  pure subroutine softmax_head_dc(scores, probs, n)
    real(real32), contiguous, intent(in) :: scores(:)
    real(real32), contiguous, intent(inout) :: probs(:)
    integer, intent(in) :: n
    integer :: t, n4
    real(real32) :: vmax, v0, v1, v2, v3, p01, p23, inv_sum
    real(real64) :: total

    n4 = n - mod(n, 4)
    vmax = scores(1)
    do t = 2, n
      if (scores(t) > vmax) vmax = scores(t)
    end do
    total = 0.0_real64
    do t = 1, n4, 4
      v0 = v_expf_sse2_dc(scores(t) - vmax)
      v1 = v_expf_sse2_dc(scores(t + 1) - vmax)
      v2 = v_expf_sse2_dc(scores(t + 2) - vmax)
      v3 = v_expf_sse2_dc(scores(t + 3) - vmax)
      probs(t) = v0
      probs(t + 1) = v1
      probs(t + 2) = v2
      probs(t + 3) = v3
      p01 = v0 + v1
      p23 = v2 + v3
      total = total + real(p01 + p23, real64)
    end do
    do t = n4 + 1, n
      v0 = real(exp(real(scores(t) - vmax, real64)), real32)
      probs(t) = v0
      total = total + real(v0, real64)
    end do
    inv_sum = real(1.0_real64 / total, real32)
    do t = 1, n
      probs(t) = probs(t) * inv_sum
    end do
  end subroutine softmax_head_dc

  !> True where the grouped F16 kernel won at every measured thread count
  !> (docs/attention-tiles.md). Fewer tasks than this can leave cores idle.
  pure logical function ft_grouped_heads_fit(n_heads, n_kv_heads, d_h) result(fits)
    integer, intent(in) :: n_heads, n_kv_heads, d_h
    integer :: group_size

    fits = .false.
    if (n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0 .or. d_h > HEAD_DIM_MAX) return
    if (mod(n_heads, n_kv_heads) /= 0) return
    group_size = n_heads / n_kv_heads
    if (group_size < 2) return
    fits = n_kv_heads * ((group_size - 1) / HEAD_LANES + 1) >= MIN_GROUP_TASKS
  end function ft_grouped_heads_fit

  !> Decode attention that reads each K and V row once for up to HEAD_LANES query
  !> heads of one KV group. Bit-identical to ft_attention_gqa_f16kv_dc.
  !> The caller must keep d_h within HEAD_DIM_MAX (see ft_grouped_heads_fit).
  pure subroutine ft_attention_gqa_f16kv_grouped_dc(out, q, k_f16, v_f16, n_pos, &
      n_heads, n_kv_heads, d_h, scores_2d, probs_2d, win_start)
    real(real32), contiguous, intent(out) :: out(:)
    real(real32), contiguous, intent(in) :: q(:)
    integer(int16), contiguous, intent(in) :: k_f16(:, :, :), v_f16(:, :, :)
    integer, intent(in) :: n_pos, n_heads, n_kv_heads, d_h
    real(real32), contiguous, intent(inout) :: scores_2d(:, :), probs_2d(:, :)
    integer, intent(in), optional :: win_start
    integer :: group_size, per_kv, unit, kv_h, h0, n_lane, t, i, m, t0, n_win, base, lanes
    real(real32) :: inv_sqrt_d, row(VALUE_TILE), qg(HEAD_LANES, HEAD_DIM_MAX), prod
    real(real64) :: acc(HEAD_LANES), values(VALUE_TILE, HEAD_LANES)

    if (n_pos <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    if (d_h > HEAD_DIM_MAX) return
    t0 = 1
    if (present(win_start)) t0 = max(1, min(n_pos, win_start))
    n_win = n_pos - t0 + 1
    group_size = n_heads / n_kv_heads
    per_kv = (group_size + HEAD_LANES - 1) / HEAD_LANES
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))

    do concurrent (unit = 1:n_kv_heads * per_kv) default(none) &
        shared(out, q, k_f16, v_f16, scores_2d, probs_2d, n_pos, t0, n_win, d_h, &
               group_size, per_kv, inv_sqrt_d) &
        local(kv_h, h0, n_lane, t, i, m, base, lanes, row, qg, prod, acc, values)
      kv_h = (unit - 1) / per_kv + 1
      h0 = (kv_h - 1) * group_size + mod(unit - 1, per_kv) * HEAD_LANES
      n_lane = min(HEAD_LANES, kv_h * group_size - h0)

      ! Interleave the queries so independent head sums advance side by side.
      do i = 1, d_h
        do m = 1, HEAD_LANES
          qg(m, i) = 0.0_real32
          if (m <= n_lane) qg(m, i) = q((h0 + m - 1) * d_h + i)
        end do
      end do
      do t = t0, n_pos
        acc = 0.0_real64
        do base = 0, d_h - 1, VALUE_TILE
          lanes = min(VALUE_TILE, d_h - base)
          do i = 1, lanes
            row(i) = ft_f16_bits_to_f32_dc(iand(int(k_f16(base + i, kv_h, t), int32), 65535_int32))
          end do
          do i = 1, lanes
            do m = 1, HEAD_LANES
              prod = qg(m, base + i) * row(i)
              acc(m) = acc(m) + real(prod, real64)
            end do
          end do
        end do
        do m = 1, n_lane
          scores_2d(t - t0 + 1, h0 + m) = real(acc(m), real32) * inv_sqrt_d
        end do
      end do

      do m = 1, n_lane
        call softmax_head_dc(scores_2d(:, h0 + m), probs_2d(:, h0 + m), n_win)
      end do

      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          do i = 1, lanes
            row(i) = ft_f16_bits_to_f32_dc(iand(int(v_f16(base + i, kv_h, t), int32), 65535_int32))
          end do
          do m = 1, n_lane
            do i = 1, lanes
              prod = row(i) * probs_2d(t - t0 + 1, h0 + m)
              values(i, m) = values(i, m) + real(prod, real64)
            end do
          end do
        end do
        do m = 1, n_lane
          do i = 1, lanes
            out((h0 + m - 1) * d_h + base + i) = real(values(i, m), real32)
          end do
        end do
      end do
    end do
  end subroutine ft_attention_gqa_f16kv_grouped_dc

  !> Wave 22 batched causal GQA attention (F32 KV): evaluates all nb prompt tokens
  !> and n_heads query heads in ONE single do concurrent launch (64x fewer GPU
  !> launches and 2x less scratch D2H than per-token calls; T0 bit-identical to
  !> ft_attention_gqa_f32_dc on CPU).
  pure subroutine ft_attention_gqa_batch_f32_dc(out_blk, q_blk, k_layer, v_layer, &
                                                pos_start, nb, n_heads, n_kv_heads, d_h, &
                                                work_3d, swa_window)
    real(real32), contiguous, intent(out) :: out_blk(:, :)
    real(real32), contiguous, intent(in) :: q_blk(:, :), k_layer(:, :, :), v_layer(:, :, :)
    integer, intent(in) :: pos_start, nb, n_heads, n_kv_heads, d_h, swa_window
    real(real32), contiguous, intent(inout) :: work_3d(:, :, :)
    integer :: group_size, tb, h, kv_h, q_off, t, i, n_pos, t0, n_win, n4
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (nb <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))

    do concurrent (tb = 1:nb, h = 1:n_heads) default(none) &
        shared(out_blk, q_blk, k_layer, v_layer, work_3d, &
               pos_start, d_h, group_size, inv_sqrt_d, swa_window) &
        local(base, lanes, values, &
              kv_h, q_off, n_pos, t0, n_win, n4, t, i, acc, vmax, sum_d, inv_sum, &
              v0, v1, v2, v3, p01, p23, prod)
      n_pos = pos_start + tb - 1
      t0 = 1
      if (swa_window > 0) t0 = max(1, n_pos - swa_window + 1)
      n_win = n_pos - t0 + 1
      n4 = n_win - mod(n_win, 4)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          prod = q_blk(q_off + i, tb) * k_layer(i, kv_h, t)
          acc = acc + real(prod, real64)
        end do
        work_3d(t - t0 + 1, h, tb) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = work_3d(1, h, tb)
      do t = 2, n_win
        if (work_3d(t, h, tb) > vmax) vmax = work_3d(t, h, tb)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(work_3d(t + 0, h, tb) - vmax)
        v1 = v_expf_sse2_dc(work_3d(t + 1, h, tb) - vmax)
        v2 = v_expf_sse2_dc(work_3d(t + 2, h, tb) - vmax)
        v3 = v_expf_sse2_dc(work_3d(t + 3, h, tb) - vmax)
        work_3d(t + 0, h, tb) = v0
        work_3d(t + 1, h, tb) = v1
        work_3d(t + 2, h, tb) = v2
        work_3d(t + 3, h, tb) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(work_3d(t, h, tb) - vmax, real64)), real32)
        work_3d(t, h, tb) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        work_3d(t, h, tb) = work_3d(t, h, tb) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          do i = 1, lanes
            prod = v_layer(base + i, kv_h, t) * work_3d(t - t0 + 1, h, tb)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out_blk(q_off + base + i, tb) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_batch_f32_dc

  !> Wave 22 batched causal GQA attention (F16 KV, single GPU/CPU launch per layer).
  pure subroutine ft_attention_gqa_batch_f16kv_dc(out_blk, q_blk, k_layer_f16, v_layer_f16, &
                                                  pos_start, nb, n_heads, n_kv_heads, d_h, &
                                                  work_3d, swa_window)
    real(real32), contiguous, intent(out) :: out_blk(:, :)
    real(real32), contiguous, intent(in) :: q_blk(:, :)
    integer(int16), contiguous, intent(in) :: k_layer_f16(:, :, :), v_layer_f16(:, :, :)
    integer, intent(in) :: pos_start, nb, n_heads, n_kv_heads, d_h, swa_window
    real(real32), contiguous, intent(inout) :: work_3d(:, :, :)
    integer :: group_size, tb, h, kv_h, q_off, t, i, n_pos, t0, n_win, n4
    integer(int32) :: bits16
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod, kv_val
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (nb <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))

    do concurrent (tb = 1:nb, h = 1:n_heads) default(none) &
        shared(out_blk, q_blk, k_layer_f16, v_layer_f16, work_3d, &
               pos_start, d_h, group_size, inv_sqrt_d, swa_window) &
        local(base, lanes, values, &
              kv_h, q_off, n_pos, t0, n_win, n4, t, i, bits16, kv_val, acc, vmax, &
              sum_d, inv_sum, v0, v1, v2, v3, p01, p23, prod)
      n_pos = pos_start + tb - 1
      t0 = 1
      if (swa_window > 0) t0 = max(1, n_pos - swa_window + 1)
      n_win = n_pos - t0 + 1
      n4 = n_win - mod(n_win, 4)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do i = 1, d_h
          bits16 = iand(int(k_layer_f16(i, kv_h, t), int32), 65535_int32)
          kv_val = ft_f16_bits_to_f32_dc(bits16)
          prod = q_blk(q_off + i, tb) * kv_val
          acc = acc + real(prod, real64)
        end do
        work_3d(t - t0 + 1, h, tb) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = work_3d(1, h, tb)
      do t = 2, n_win
        if (work_3d(t, h, tb) > vmax) vmax = work_3d(t, h, tb)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(work_3d(t + 0, h, tb) - vmax)
        v1 = v_expf_sse2_dc(work_3d(t + 1, h, tb) - vmax)
        v2 = v_expf_sse2_dc(work_3d(t + 2, h, tb) - vmax)
        v3 = v_expf_sse2_dc(work_3d(t + 3, h, tb) - vmax)
        work_3d(t + 0, h, tb) = v0
        work_3d(t + 1, h, tb) = v1
        work_3d(t + 2, h, tb) = v2
        work_3d(t + 3, h, tb) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(work_3d(t, h, tb) - vmax, real64)), real32)
        work_3d(t, h, tb) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        work_3d(t, h, tb) = work_3d(t, h, tb) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          do i = 1, lanes
            bits16 = iand(int(v_layer_f16(base + i, kv_h, t), int32), 65535_int32)
            kv_val = ft_f16_bits_to_f32_dc(bits16)
            prod = kv_val * work_3d(t - t0 + 1, h, tb)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out_blk(q_off + base + i, tb) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_batch_f16kv_dc

  !> Wave 22 batched causal GQA attention (Q8_0 KV, single GPU/CPU launch per layer).
  pure subroutine ft_attention_gqa_batch_q8kv_dc(out_blk, q_blk, k_q8, k_sc, v_q8, v_sc, &
                                                 pos_start, nb, n_heads, n_kv_heads, d_h, &
                                                 work_3d, swa_window)
    real(real32), contiguous, intent(out) :: out_blk(:, :)
    real(real32), contiguous, intent(in) :: q_blk(:, :)
    integer(int8), contiguous, intent(in) :: k_q8(:, :, :), v_q8(:, :, :)
    integer(int16), contiguous, intent(in) :: k_sc(:, :, :), v_sc(:, :, :)
    integer, intent(in) :: pos_start, nb, n_heads, n_kv_heads, d_h, swa_window
    real(real32), contiguous, intent(inout) :: work_3d(:, :, :)
    integer :: group_size, tb, h, kv_h, q_off, t, i, n_pos, t0, n_win, n4, b, c0, c1, n_blk
    integer(int32) :: bits16
    real(real32) :: inv_sqrt_d, vmax, inv_sum, v0, v1, v2, v3, p01, p23, prod, d_blk, kv_val
    integer :: base, lanes
    real(real64) :: acc, sum_d, values(VALUE_TILE)

    if (nb <= 0 .or. n_heads <= 0 .or. n_kv_heads <= 0 .or. d_h <= 0) return
    group_size = n_heads / n_kv_heads
    inv_sqrt_d = 1.0_real32 / sqrt(real(d_h, real32))
    n_blk = (d_h + 31) / 32

    do concurrent (tb = 1:nb, h = 1:n_heads) default(none) &
        shared(out_blk, q_blk, k_q8, k_sc, v_q8, v_sc, work_3d, &
               pos_start, d_h, n_blk, group_size, inv_sqrt_d, swa_window) &
        local(base, lanes, values, &
              kv_h, q_off, n_pos, t0, n_win, n4, t, i, b, c0, c1, bits16, d_blk, kv_val, &
              acc, vmax, sum_d, inv_sum, v0, v1, v2, v3, p01, p23, prod)
      n_pos = pos_start + tb - 1
      t0 = 1
      if (swa_window > 0) t0 = max(1, n_pos - swa_window + 1)
      n_win = n_pos - t0 + 1
      n4 = n_win - mod(n_win, 4)
      kv_h  = (h - 1) / group_size + 1
      q_off = (h - 1) * d_h

      do t = t0, n_pos
        acc = 0.0_real64
        do b = 1, n_blk
          bits16 = iand(int(k_sc(b, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_dc(bits16)
          c0 = (b - 1) * 32 + 1
          c1 = min(d_h, b * 32)
          do i = c0, c1
            kv_val = real(k_q8(i, kv_h, t), real32) * d_blk
            prod = q_blk(q_off + i, tb) * kv_val
            acc = acc + real(prod, real64)
          end do
        end do
        work_3d(t - t0 + 1, h, tb) = real(acc, real32) * inv_sqrt_d
      end do

      vmax = work_3d(1, h, tb)
      do t = 2, n_win
        if (work_3d(t, h, tb) > vmax) vmax = work_3d(t, h, tb)
      end do

      sum_d = 0.0_real64
      do t = 1, n4, 4
        v0 = v_expf_sse2_dc(work_3d(t + 0, h, tb) - vmax)
        v1 = v_expf_sse2_dc(work_3d(t + 1, h, tb) - vmax)
        v2 = v_expf_sse2_dc(work_3d(t + 2, h, tb) - vmax)
        v3 = v_expf_sse2_dc(work_3d(t + 3, h, tb) - vmax)
        work_3d(t + 0, h, tb) = v0
        work_3d(t + 1, h, tb) = v1
        work_3d(t + 2, h, tb) = v2
        work_3d(t + 3, h, tb) = v3
        p01 = v0 + v1
        p23 = v2 + v3
        sum_d = sum_d + real(p01 + p23, real64)
      end do
      do t = n4 + 1, n_win
        v0 = real(exp(real(work_3d(t, h, tb) - vmax, real64)), real32)
        work_3d(t, h, tb) = v0
        sum_d = sum_d + real(v0, real64)
      end do

      inv_sum = real(1.0_real64 / sum_d, real32)
      do t = 1, n_win
        work_3d(t, h, tb) = work_3d(t, h, tb) * inv_sum
      end do

      ! Read adjacent channels together. Each lane still visits keys in order.
      do base = 0, d_h - 1, VALUE_TILE
        lanes = min(VALUE_TILE, d_h - base)
        values = 0.0_real64
        do t = t0, n_pos
          bits16 = iand(int(v_sc(base/32 + 1, kv_h, t), int32), 65535_int32)
          d_blk = ft_f16_bits_to_f32_dc(bits16)
          do i = 1, lanes
            kv_val = real(v_q8(base + i, kv_h, t), real32) * d_blk
            prod = kv_val * work_3d(t - t0 + 1, h, tb)
            values(i) = values(i) + real(prod, real64)
          end do
        end do
        do i = 1, lanes
          out_blk(q_off + base + i, tb) = real(values(i), real32)
        end do
      end do
    end do
  end subroutine ft_attention_gqa_batch_q8kv_dc

  !> Repack CPU weight matrix W(n_in, n_out) into GPU-coalesced layout W_gpu(n_out, n_in)
  !> so adjacent do concurrent(j = 1:n_out) GPU threads read contiguous unit-stride words.
  pure subroutine ft_repack_w_gpu_f32(w_cpu, w_gpu)
    real(real32), contiguous, intent(in) :: w_cpu(:, :)
    real(real32), contiguous, intent(out) :: w_gpu(:, :)
    integer :: n_in, n_out, i, j

    n_in  = size(w_cpu, 1)
    n_out = size(w_cpu, 2)
    do concurrent (j = 1:n_out, i = 1:n_in) default(none) shared(w_cpu, w_gpu)
      w_gpu(j, i) = w_cpu(i, j)
    end do
  end subroutine ft_repack_w_gpu_f32

  !> GPU-coalesced F32 matvec over W_gpu(n_out, n_in):
  !> bit-identical to ft_matvec_f32_dc / ft_matvec_f32_opt (same 8-lane balanced tree).
  !> Uses 8 scalar accumulators (zero dynamic local-array indexing or GPU register spill).
  pure subroutine ft_matvec_f32_gpu_dc(y, w_gpu, x)
    real(real32), contiguous, intent(out) :: y(:)
    real(real32), contiguous, intent(in) :: w_gpu(:, :), x(:)
    integer :: n_out, n_in, n8, j, i, r
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_out = size(w_gpu, 1)
    n_in  = size(w_gpu, 2)
    n8    = n_in - mod(n_in, 8)

    do concurrent (j = 1:n_out) default(none) shared(y, w_gpu, x, n_in, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + w_gpu(j, i + 0) * x(i + 0)
        a1 = a1 + w_gpu(j, i + 1) * x(i + 1)
        a2 = a2 + w_gpu(j, i + 2) * x(i + 2)
        a3 = a3 + w_gpu(j, i + 3) * x(i + 3)
        a4 = a4 + w_gpu(j, i + 4) * x(i + 4)
        a5 = a5 + w_gpu(j, i + 5) * x(i + 5)
        a6 = a6 + w_gpu(j, i + 6) * x(i + 6)
        a7 = a7 + w_gpu(j, i + 7) * x(i + 7)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        prod = w_gpu(j, i) * x(i)
        select case (r)
        case (0); a0 = a0 + prod
        case (1); a1 = a1 + prod
        case (2); a2 = a2 + prod
        case (3); a3 = a3 + prod
        case (4); a4 = a4 + prod
        case (5); a5 = a5 + prod
        case (6); a6 = a6 + prod
        case default; a7 = a7 + prod
        end select
      end do
      y(j) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    end do
  end subroutine ft_matvec_f32_gpu_dc

  !> Integer sum of one Q4_K superblock: scale * code * activation. A scaled
  !> activation is at most 63 * 128, so 16 bits hold it and compilers can use one
  !> 16-bit multiply-and-add. The 256 terms fit in 32 bits. Bytes widen by
  !> assignment, because nvfortran cannot offload int(..., int16).
  pure integer(int32) function q4_k_block_sum(w, act) result(s)
    integer(int8), intent(in) :: w(0:139), act(0:63, 0:3)
    integer(int16) :: code, lo, hi, a0, a1, c0, c1, sc(0:7), mn(0:7), q0, q2, coeff(0:63, 0:3)
    integer :: g, l

    if (DOT_I8) then
      s = q4_k_block_sum_i8(w, act)
      return
    end if
    if (ONE_SUM) then
      call q4_k_unpack(w, coeff, mn)
      s = block_dot(coeff, act)
      return
    end if
    ! w starts at the 12 bytes of scales and minimums. The codes follow.
    do g = 0, 3
      q0 = w(g)
      q2 = w(8 + g)
      sc(g) = iand(q0, 63_int16)
      sc(g + 4) = ior(iand(q2, 15_int16), iand(q0, 192_int16) / 4_int16)
    end do
    s = 0_int32
    do g = 0, 3
      c0 = sc(2 * g)
      c1 = sc(2 * g + 1)
      do l = 0, 31
        code = w(12 + 32 * g + l)
        a0 = act(l, g)
        a1 = act(l + 32, g)
        lo = iand(code, 15_int16)
        hi = iand(code, 240_int16) / 16_int16
        a0 = a0 * c0
        a1 = a1 * c1
        s = s + int(lo, int32) * int(a0, int32) + int(hi, int32) * int(a1, int32)
      end do
    end do
  end function q4_k_block_sum

  pure integer(int32) function block_dot(coeff, act) result(s)
    integer(int16), intent(in) :: coeff(FT_QK_K)
    integer(int8), intent(in) :: act(FT_QK_K)
    integer :: l

    s = 0_int32
    do l = 1, FT_QK_K
      s = s + int(coeff(l), int32) * int(act(l), int32)
    end do
  end function block_dot

  !> The same for a Q6_K superblock, whose signed scales are at most 128, so a
  !> scaled activation is at most 2**14.
  pure integer(int32) function q6_k_block_sum(w, act) result(s)
    integer(int8), intent(in) :: w(0:207), act(0:127, 0:1)
    integer(int16) :: a0, a1, a2, a3, l0, l1, h, c0, c1, c2, c3, x0, x1, x2, x3
    integer :: half, ig, l, i

    if (DOT_I8) then
      s = q6_k_block_sum_i8(w, act)
      return
    end if
    s = 0_int32
    do half = 0, 1
      do ig = 0, 1
        c0 = w(192 + 8 * half + ig)
        c1 = w(194 + 8 * half + ig)
        c2 = w(196 + 8 * half + ig)
        c3 = w(198 + 8 * half + ig)
        do l = 0, 15
          i = 16 * ig + l
          l0 = w(64 * half + i)
          l1 = w(64 * half + 32 + i)
          h = w(128 + 32 * half + i)
          a0 = act(i, half)
          a1 = act(i + 32, half)
          a2 = act(i + 64, half)
          a3 = act(i + 96, half)
          x0 = ior(iand(l0, 15_int16), iand(h, 3_int16) * 16_int16) - 32_int16
          x1 = ior(iand(l1, 15_int16), iand(h, 12_int16) * 4_int16) - 32_int16
          x2 = ior(iand(l0, 240_int16) / 16_int16, iand(h, 48_int16)) - 32_int16
          x3 = ior(iand(l1, 240_int16) / 16_int16, iand(h, 192_int16) / 4_int16) - 32_int16
          a0 = a0 * c0
          a1 = a1 * c1
          a2 = a2 * c2
          a3 = a3 * c3
          s = s + int(x0, int32) * int(a0, int32) + int(x1, int32) * int(a1, int32) + &
                  int(x2, int32) * int(a2, int32) + int(x3, int32) * int(a3, int32)
        end do
      end do
    end do
  end function q6_k_block_sum

  !> Exact int32 Q4_K group-scaled byte dot over 8 groups of 32 int8 codes and
  !> 8 groups of 32 int8 activations. Structured for Arm64 `sdot` lowering.
  pure integer(int32) function q4_k_dot_i8(q_code, sc, act) result(s)
    integer(int8), intent(in) :: q_code(0:31, 0:7), act(0:31, 0:7)
    integer(int32), intent(in) :: sc(0:7)
    integer(int32) :: sg
    integer :: g, l

    s = 0_int32
    do g = 0, 7
      sg = 0_int32
      do l = 0, 31
        sg = sg + int(q_code(l, g), int32) * int(act(l, g), int32)
      end do
      s = s + sc(g) * sg
    end do
  end function q4_k_dot_i8

  !> Exact int32 Q4_K superblock sum using pure int8 byte products scaled per
  !> 32-element group (zero int(..., int8) or int8 shift; GPU-offload pure).
  pure integer(int32) function q4_k_block_sum_i8(w, act) result(s)
    integer(int8), intent(in) :: w(0:139), act(0:31, 0:7)
    integer(int8) :: q_code(0:31, 0:7)
    integer(int32) :: sc(0:7), mn(0:7)

    call q4_k_unpack_i8(w, q_code, sc, mn)
    s = q4_k_dot_i8(q_code, sc, act)
  end function q4_k_block_sum_i8

  !> Exact int32 Q6_K superblock sum using pure int8 byte products (-32..31
  !> times -128..127) scaled per 16-element group by signed int8 scale (-128..127).
  !> Structured for Arm64 `sdot` lowering; zero int(..., int8) or int8 shift.
  pure integer(int32) function q6_k_block_sum_i8(w, act) result(s)
    integer(int8), intent(in) :: w(0:207), act(0:15, 0:15)
    integer(int8) :: q_code(0:15, 0:15)
    integer(int32) :: sc(0:15), sg
    integer :: g, l

    call q6_k_unpack_i8(w, q_code, sc)
    s = 0_int32
    do g = 0, 15
      sg = 0_int32
      do l = 0, 15
        sg = sg + int(q_code(l, g), int32) * int(act(l, g), int32)
      end do
      s = s + sc(g) * sg
    end do
  end function q6_k_block_sum_i8

  !> Single-row quantized dot helper dispatched by FT_QT_* tag (T0 bit-identical
  !> to the per-dtype _dc kernels; enables single-barrier fused QKV and Gate+Up).
  pure real(real32) function row_dot_quant_any(qtype, w_raw, j, n_in, is_le, x, &
                                               act_q8_sc, act_q8_q, &
                                               act_qk_sc, act_qk_q, act_qk_bs) result(res)
    integer, intent(in) :: qtype, j, n_in
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q8_q(:), act_qk_q(:)
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_blocks, n_sb, b, g, l, lane, abase, bs_base, act_base, b1, b2
    integer(int64) :: row_bytes, row_off, off, qoff, qh, qs_off, qh_off
    integer(int32) :: s_b, s0, s1, ub, qlo, qhi, xh0, xh1, x0, x1
    integer(int32) :: sc(0:7), mn(0:7), aux
    integer(int32) :: sumi, q0, q1, q2, qhb, sc0, sc1
    real(real32) :: a(0:7), sumf, d_w, dmin_w, d_a

    res = 0.0_real32
    select case (qtype)
    case (FT_QT_F16)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do l = 1, n_in
        lane = iand(l - 1, 7)
        off = row_off + 2_int64 * int(l - 1, int64)
        a(lane) = a(lane) + f16_decode_bytes_dc(w_raw, off, is_le) * x(l)
      end do
      res = reduce8_tree(a)

    case (FT_QT_BF16)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a = 0.0_real32
      do l = 1, n_in
        lane = iand(l - 1, 7)
        off = row_off + 2_int64 * int(l - 1, int64)
        a(lane) = a(lane) + bf16_decode_bytes_dc(w_raw, off, is_le) * x(l)
      end do
      res = reduce8_tree(a)

    case (FT_QT_Q8_0)
      n_blocks = n_in / FT_QK8_0
      row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK8_0
        s_b = 0_int32
        do l = 1, FT_QK8_0
          s_b = s_b + int(w_raw(qoff + int(l, int64)), int32) * int(act_q8_q(abase + l), int32)
        end do
        sumf = sumf + real(s_b, real32) * (d_w * act_q8_sc(b + 1))
      end do
      res = sumf

    case (FT_QT_Q4_0)
      n_blocks = n_in / FT_QK4_0
      row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        s_b = 0_int32
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          qlo = iand(ub, 15_int32) - 8_int32
          qhi = ishft(ub, -4) - 8_int32
          s_b = s_b + qlo * int(act_q8_q(abase + l), int32) + &
                      qhi * int(act_q8_q(abase + l + 16), int32)
        end do
        sumf = sumf + (real(s_b, real32) * d_w) * act_q8_sc(b + 1)
      end do
      res = sumf

    case (FT_QT_Q5_0)
      n_blocks = n_in / FT_QK5_0
      row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qh = decode_u32_dc(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        s0 = 0_int32; s1 = 0_int32
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          x0 = ior(iand(ub, 15_int32), xh0) - 16_int32
          x1 = ior(ishft(ub, -4), xh1) - 16_int32
          s0 = s0 + x0 * int(act_q8_q(abase + l + 1), int32)
          s1 = s1 + x1 * int(act_q8_q(abase + l + 17), int32)
        end do
        s_b = s0 + s1
        sumf = sumf + (d_w * act_q8_sc(b + 1)) * real(s_b, real32)
      end do
      res = sumf

    case (FT_QT_Q4_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        d_a    = act_qk_sc(b + 1)
        do g = 0, 3
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          mn(g)     = iand(q1, 63_int32)
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_qk_bs(bs_base + 2 * g + 1) + act_qk_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        act_base = b * FT_QK_K + 1
        aux = q4_k_block_sum(w_raw(off + 4_int64:off + 143_int64), act_qk_q(act_base:act_base + 255))
        sumf = sumf + (d_w * d_a) * real(aux, real32) - (dmin_w * d_a) * real(sumi, real32)
      end do
      res = sumf

    case (FT_QT_Q5_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        d_a    = act_qk_sc(b + 1)
        do g = 0, 3
          q0 = iand(int(w_raw(off + 4_int64  + int(g, int64)), int32), 255_int32)
          q1 = iand(int(w_raw(off + 8_int64  + int(g, int64)), int32), 255_int32)
          q2 = iand(int(w_raw(off + 12_int64 + int(g, int64)), int32), 255_int32)
          sc(g)     = iand(q0, 63_int32)
          mn(g)     = iand(q1, 63_int32)
          sc(g + 4) = ior(iand(q2, 15_int32), ishft(ishft(q0, -6), 4))
          mn(g + 4) = ior(ishft(q2, -4),      ishft(ishft(q1, -6), 4))
        end do
        bs_base = b * 16
        sumi = 0_int32
        do g = 0, 7
          sumi = sumi + (act_qk_bs(bs_base + 2 * g + 1) + act_qk_bs(bs_base + 2 * g + 2)) * mn(g)
        end do
        aux = 0_int32
        qh_off = off + 16_int64
        do g = 0, 3
          b1 = 2 * g; b2 = 2 * g + 1
          qs_off = off + 48_int64 + int(32 * g, int64)
          act_base = b * FT_QK_K + 64 * g
          sc0 = sc(b1); sc1 = sc(b2)
          s0 = 0_int32
          s1 = 0_int32
          do l = 0, 31
            ub  = iand(int(w_raw(qs_off + int(l, int64)), int32), 255_int32)
            qhb = iand(int(w_raw(qh_off + int(l, int64)), int32), 255_int32)
            s0 = s0 + ior(iand(ub, 15_int32), ishft(iand(ishft(qhb, -b1), 1_int32), 4)) * &
                      int(act_qk_q(act_base + l + 1), int32)
            s1 = s1 + ior(ishft(ub, -4),      ishft(iand(ishft(qhb, -b2), 1_int32), 4)) * &
                      int(act_qk_q(act_base + l + 33), int32)
          end do
          aux = aux + sc0 * s0 + sc1 * s1
        end do
        sumf = sumf + (d_w * d_a) * real(aux, real32) - (dmin_w * d_a) * real(sumi, real32)
      end do
      res = sumf

    case (FT_QT_Q6_K)
      n_sb = n_in / FT_QK_K
      row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf = 0.0_real32
      do b = 0, n_sb - 1
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off + 208_int64, is_le)
        d_a = act_qk_sc(b + 1)
        act_base = b * FT_QK_K + 1
        aux = q6_k_block_sum(w_raw(off:off + 207_int64), act_qk_q(act_base:act_base + 255))
        sumf = sumf + (d_w * d_a) * real(aux, real32)
      end do
      res = sumf

    case (FT_QT_Q3_K, FT_QT_IQ4_XS)
      res = lowbit_row_dot(qtype, w_raw, j, n_in, is_le, act_qk_sc, act_qk_q)

    case (FT_QT_IQ4_NL, FT_QT_Q5_1)
      res = lowbit_row_dot(qtype, w_raw, j, n_in, is_le, act_q8_sc, act_q8_q)
    end select
  end function row_dot_quant_any

  !> One row of a Q3_K, IQ4_XS, IQ4_NL or Q5_1 matrix times the activations, which
  !> are Q8_K for the first two and Q8_0 for the others.
  pure real(real32) function lowbit_row_dot(qtype, w_raw, j, n_in, is_le, act_sc, act_q) result(res)
    integer, intent(in) :: qtype, j, n_in
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer(int16) :: coeff(FT_QK_K), val(FT_QK4_NL)
    integer(int32) :: s, total
    integer(int64) :: off
    real(real32) :: d_w, m_w
    integer :: b

    res = 0.0_real32
    if (qtype == FT_QT_IQ4_NL .or. qtype == FT_QT_Q5_1) then
      off = int(j - 1, int64) * int(n_in / FT_QK4_NL, int64) * lowbit_bytes(qtype) + 1_int64
      do b = 0, n_in / FT_QK4_NL - 1
        call small_unpack(qtype, w_raw, off, is_le, d_w, m_w, val)
        call small_dot(val, act_q(b * FT_QK4_NL + 1:(b + 1) * FT_QK4_NL), s, total)
        res = res + small_term(qtype, d_w, m_w, act_sc(b + 1), s, total)
        off = off + lowbit_bytes(qtype)
      end do
      return
    end if

    off = int(j - 1, int64) * int(n_in / FT_QK_K, int64) * lowbit_bytes(qtype) + 1_int64
    do b = 0, n_in / FT_QK_K - 1
      call lowbit_unpack(qtype, w_raw, off, is_le, d_w, coeff)
      s = block_dot(coeff, act_q(b * FT_QK_K + 1:(b + 1) * FT_QK_K))
      res = res + (d_w * act_sc(b + 1)) * real(s, real32)
      off = off + lowbit_bytes(qtype)
    end do
  end function lowbit_row_dot

  !> Bytes of one block.
  pure integer(int64) function lowbit_bytes(qtype) result(n)
    integer, intent(in) :: qtype

    select case (qtype)
    case (FT_QT_Q3_K); n = int(FT_Q3_K_BYTES, int64)
    case (FT_QT_IQ4_XS); n = int(FT_IQ4_XS_BYTES, int64)
    case (FT_QT_IQ4_NL); n = int(FT_IQ4_NL_BYTES, int64)
    case default; n = int(FT_Q5_1_BYTES, int64)
    end select
  end function lowbit_bytes

  !> Factor, offset and 32 values of the IQ4_NL or Q5_1 block at byte off.
  pure subroutine small_unpack(qtype, w_raw, off, is_le, d_w, m_w, val)
    integer, intent(in) :: qtype
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int64), intent(in) :: off
    logical, intent(in) :: is_le
    real(real32), intent(out) :: d_w, m_w
    integer(int16), intent(out) :: val(FT_QK4_NL)
    integer(int64) :: high
    integer(int16) :: code
    integer :: l

    d_w = f16_decode_bytes_dc(w_raw, off, is_le)
    m_w = 0.0_real32
    if (qtype == FT_QT_IQ4_NL) then
      do l = 1, 16
        val(l) = iq4_value(w_raw(off + 1_int64 + int(l, int64)), 1_int8, 2_int8, 4_int8, 8_int8)
        val(l + 16) = iq4_value(w_raw(off + 1_int64 + int(l, int64)), 16_int8, 32_int8, 64_int8, TOP_BIT)
      end do
      return
    end if
    m_w = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
    high = decode_u32_dc(w_raw, off + 4_int64, is_le)
    do l = 1, 16
      code = w_raw(off + 7_int64 + int(l, int64))
      val(l) = iand(code, 15_int16) + merge(16_int16, 0_int16, btest(high, l - 1))
      val(l + 16) = iand(code, 240_int16) / 16_int16 + merge(16_int16, 0_int16, btest(high, l + 15))
    end do
  end subroutine small_unpack

  !> Sum of val * act, and of act alone for the offset of Q5_1.
  pure subroutine small_dot(val, act, s, total)
    integer(int16), intent(in) :: val(FT_QK4_NL)
    integer(int8), intent(in) :: act(FT_QK4_NL)
    integer(int32), intent(out) :: s, total
    integer :: l

    s = 0_int32
    total = 0_int32
    do l = 1, FT_QK4_NL
      s = s + int(val(l), int32) * int(act(l), int32)
      total = total + int(act(l), int32)
    end do
  end subroutine small_dot

  !> What one block adds to the row. llama.cpp rounds the product of the
  !> activation scale and the sum to 16 bits before it applies the offset.
  pure real(real32) function small_term(qtype, d_w, m_w, d_a, s, total) result(t)
    integer, intent(in) :: qtype
    real(real32), intent(in) :: d_w, m_w, d_a
    integer(int32), intent(in) :: s, total

    t = (d_a * d_w) * real(s, real32)
    if (qtype == FT_QT_Q5_1) t = t + m_w * (d_a * real(total, real32))
  end function small_term

  !> The factor and the weight coefficients, group scale times value, of the
  !> superblock at byte off.
  pure subroutine lowbit_unpack(qtype, w_raw, off, is_le, d_w, coeff)
    integer, intent(in) :: qtype
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int64), intent(in) :: off
    logical, intent(in) :: is_le
    real(real32), intent(out) :: d_w
    integer(int16), intent(out) :: coeff(FT_QK_K)

    if (qtype == FT_QT_Q3_K) then
      d_w = f16_decode_bytes_dc(w_raw, off + 108_int64, is_le)
      call q3_k_unpack(w_raw(off:off + 107_int64), coeff)
    else
      d_w = f16_decode_bytes_dc(w_raw, off, is_le)
      call iq4_xs_unpack(w_raw(off + 2_int64:off + 135_int64), is_le, coeff)
    end if
  end subroutine lowbit_unpack

  !> At most 32 * 4. The high bits come first, then the low pairs, then 16
  !> six-bit scales.
  pure subroutine q3_k_unpack(w, coeff)
    integer(int8), intent(in) :: w(0:107)
    integer(int16), intent(out) :: coeff(0:15, 0:7, 0:1)
    integer(int16) :: sc(0:3, 0:3), low, next, high, code, bit, bit0, s0, s2, s4, s6
    integer :: half, i, l

    do i = 0, 3
      low = w(96 + i)
      next = w(100 + i)
      high = w(104 + i)
      sc(i, 0) = ior(iand(low, 15_int16), iand(high, 3_int16) * 16_int16) - 32_int16
      sc(i, 1) = ior(iand(next, 15_int16), iand(high, 12_int16) * 4_int16) - 32_int16
      sc(i, 2) = ior(iand(low, 240_int16) / 16_int16, iand(high, 48_int16)) - 32_int16
      sc(i, 3) = ior(iand(next, 240_int16) / 16_int16, iand(high, 192_int16) / 4_int16) - 32_int16
    end do
    bit0 = 1_int16
    do half = 0, 1
      do i = 0, 1
        s0 = sc(i, 2 * half)
        s2 = sc(i + 2, 2 * half)
        s4 = sc(i, 2 * half + 1)
        s6 = sc(i + 2, 2 * half + 1)
        do l = 0, 15
          code = w(32 + 32 * half + 16 * i + l)
          bit = w(16 * i + l)
          coeff(l, i, half) = s0 * (iand(code, 3_int16) - &
            merge(0_int16, 4_int16, iand(bit, bit0) /= 0_int16))
          coeff(l, i + 2, half) = s2 * (iand(code, 12_int16) / 4_int16 - &
            merge(0_int16, 4_int16, iand(bit, 2_int16 * bit0) /= 0_int16))
          coeff(l, i + 4, half) = s4 * (iand(code, 48_int16) / 16_int16 - &
            merge(0_int16, 4_int16, iand(bit, 4_int16 * bit0) /= 0_int16))
          coeff(l, i + 6, half) = s6 * (iand(code, 192_int16) / 64_int16 - &
            merge(0_int16, 4_int16, iand(bit, 8_int16 * bit0) /= 0_int16))
        end do
      end do
      bit0 = 16_int16
    end do
  end subroutine q3_k_unpack

  !> The table value of a four-bit code as a tree of selections, one level for
  !> each bit. m0 to m3 pick the bits of the byte, so that no shift is needed.
  !> Compilers turn this into vector blends, and a table lookup into single loads.
  pure integer(int8) function iq4_value(pair, m0, m1, m2, m3) result(v)
    integer(int8), intent(in) :: pair, m0, m1, m2, m3
    integer(int8) :: a, b, c, d

    a = merge(merge(-65_int8, -83_int8, iand(pair, m0) /= 0_int8), &
              merge(-104_int8, -127_int8, iand(pair, m0) /= 0_int8), iand(pair, m1) /= 0_int8)
    b = merge(merge(-10_int8, -22_int8, iand(pair, m0) /= 0_int8), &
              merge(-35_int8, -49_int8, iand(pair, m0) /= 0_int8), iand(pair, m1) /= 0_int8)
    c = merge(merge(38_int8, 25_int8, iand(pair, m0) /= 0_int8), &
              merge(13_int8, 1_int8, iand(pair, m0) /= 0_int8), iand(pair, m1) /= 0_int8)
    d = merge(merge(113_int8, 89_int8, iand(pair, m0) /= 0_int8), &
              merge(69_int8, 53_int8, iand(pair, m0) /= 0_int8), iand(pair, m1) /= 0_int8)
    v = merge(merge(d, c, iand(pair, m2) /= 0_int8), merge(b, a, iand(pair, m2) /= 0_int8), iand(pair, m3) /= 0_int8)
  end function iq4_value

  !> At most 32 * 127. w starts at the two bytes with the high bits of the
  !> scales, a 16-bit number in the file's byte order.
  pure subroutine iq4_xs_unpack(w, is_le, coeff)
    integer(int8), intent(in) :: w(0:133)
    logical, intent(in) :: is_le
    integer(int16), intent(out) :: coeff(0:31, 0:7)
    integer(int16) :: sc(0:7), high, low, next, code, scale
    integer(int8) :: first(0:127), second(0:127)
    integer :: half, g, l

    do half = 0, 1
      high = w(merge(half, 1 - half, is_le))
      low = w(2 + 2 * half)
      next = w(3 + 2 * half)
      sc(4 * half) = ior(iand(low, 15_int16), iand(high, 3_int16) * 16_int16) - 32_int16
      sc(4 * half + 1) = ior(iand(low, 240_int16) / 16_int16, iand(high, 12_int16) * 4_int16) - 32_int16
      sc(4 * half + 2) = ior(iand(next, 15_int16), iand(high, 48_int16)) - 32_int16
      sc(4 * half + 3) = ior(iand(next, 240_int16) / 16_int16, iand(high, 192_int16) / 4_int16) - 32_int16
    end do
    do l = 0, 127
      first(l) = iq4_value(w(6 + l), 1_int8, 2_int8, 4_int8, 8_int8)
      second(l) = iq4_value(w(6 + l), 16_int8, 32_int8, 64_int8, TOP_BIT)
    end do
    do g = 0, 7
      scale = sc(g)
      do l = 0, 15
        code = first(16 * g + l)
        coeff(l, g) = scale * code
      end do
      do l = 0, 15
        code = second(16 * g + l)
        coeff(l + 16, g) = scale * code
      end do
    end do
  end subroutine iq4_xs_unpack

  !> y = W x for one token and any of these types, on one core or on all.
  !> The results are the same bits.
  pure subroutine ft_matvec_lowbit(y, qtype, w_raw, n_in, n_out, is_le, act_sc, act_q, use_par)
    real(real32), contiguous, intent(out) :: y(:)
    integer, intent(in) :: qtype, n_in, n_out
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:)
    logical, intent(in) :: is_le, use_par
    real(real32), contiguous, intent(in) :: act_sc(:)
    integer :: j

    if (use_par) then
      do concurrent (j = 1:n_out) default(none) shared(y, qtype, w_raw, n_in, is_le, act_sc, act_q)
        y(j) = lowbit_row_dot(qtype, w_raw, j, n_in, is_le, act_sc, act_q)
      end do
    else
      do j = 1, n_out
        y(j) = lowbit_row_dot(qtype, w_raw, j, n_in, is_le, act_sc, act_q)
      end do
    end if
  end subroutine ft_matvec_lowbit

  !> Single-barrier fused quantized Q, K, V matvec (supports homogeneous or mixed
  !> F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K weights; T0 bit-identical to separate calls).
  pure subroutine ft_matvec_qkv_q_dc(q, k, v, wq_raw, wk_raw, wv_raw, &
                                     tq, tk, tv, n_in, nq, nk, nv, is_le, x, &
                                     act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
    real(real32), contiguous, intent(out) :: q(:), k(:), v(:)
    integer(int8), contiguous, intent(in) :: wq_raw(:), wk_raw(:), wv_raw(:)
    integer, intent(in) :: tq, tk, tv, n_in, nq, nk, nv
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int8), contiguous, intent(in) :: act_q8_q(:), act_qk_q(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_tot, j, jj

    n_tot = nq + nk + nv
    do concurrent (j = 1:n_tot) default(none) &
        shared(q, k, v, wq_raw, wk_raw, wv_raw, tq, tk, tv, n_in, nq, nk, is_le, &
               x, act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs) local(jj)
      if (j <= nq) then
        q(j) = row_dot_quant_any(tq, wq_raw, j, n_in, is_le, x, &
                                 act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else if (j <= nq + nk) then
        jj = j - nq
        k(jj) = row_dot_quant_any(tk, wk_raw, jj, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else
        jj = j - nq - nk
        v(jj) = row_dot_quant_any(tv, wv_raw, jj, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      end if
    end do
  end subroutine ft_matvec_qkv_q_dc

  !> Single-barrier fused quantized Gate + Up matvec (supports homogeneous or mixed
  !> F16/BF16/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K weights; T0 bit-identical to separate calls).
  pure subroutine ft_matvec_gate_up_q_dc(hb, hb2, wgate_raw, wup_raw, &
                                         tgate, tup, n_in, n_ff, is_le, x, &
                                         act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
    real(real32), contiguous, intent(out) :: hb(:), hb2(:)
    integer(int8), contiguous, intent(in) :: wgate_raw(:), wup_raw(:)
    integer, intent(in) :: tgate, tup, n_in, n_ff
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:), act_q8_sc(:), act_qk_sc(:)
    integer(int8), contiguous, intent(in) :: act_q8_q(:), act_qk_q(:)
    integer(int32), contiguous, intent(in) :: act_qk_bs(:)
    integer :: n_tot, j, jj

    n_tot = 2 * n_ff
    do concurrent (j = 1:n_tot) default(none) &
        shared(hb, hb2, wgate_raw, wup_raw, tgate, tup, n_in, n_ff, is_le, &
               x, act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs) local(jj)
      if (j <= n_ff) then
        hb(j) = row_dot_quant_any(tgate, wgate_raw, j, n_in, is_le, x, &
                                  act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      else
        jj = j - n_ff
        hb2(jj) = row_dot_quant_any(tup, wup_raw, jj, n_in, is_le, x, &
                                    act_q8_sc, act_q8_q, act_qk_sc, act_qk_q, act_qk_bs)
      end if
    end do
  end subroutine ft_matvec_gate_up_q_dc

  !> Multi-token batched F32 matmul (1 <= nb <= FT_PREFILL_TBLK): loads each weight
  !> column W(:, j) ONCE across all nb prompt tokens (bit-identical to ft_matvec_f32_dc).
  pure subroutine ft_matmul_f32_dc(y, w, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    real(real32), contiguous, intent(in) :: w(:, :), x(:, :)
    integer, intent(in) :: nb
    integer :: n_in, n_out, n8, j, i, r, t
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7, prod

    n_in  = size(w, 1)
    n_out = size(w, 2)
    n8    = n_in - mod(n_in, 8)
    do concurrent (t = 1:nb, j = 1:n_out) default(none) shared(y, w, x, n_in, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, prod, i, r)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + w(i + 0, j) * x(i + 0, t)
        a1 = a1 + w(i + 1, j) * x(i + 1, t)
        a2 = a2 + w(i + 2, j) * x(i + 2, t)
        a3 = a3 + w(i + 3, j) * x(i + 3, t)
        a4 = a4 + w(i + 4, j) * x(i + 4, t)
        a5 = a5 + w(i + 5, j) * x(i + 5, t)
        a6 = a6 + w(i + 6, j) * x(i + 6, t)
        a7 = a7 + w(i + 7, j) * x(i + 7, t)
      end do
      do i = n8 + 1, n_in
        r = i - n8 - 1
        prod = w(i, j) * x(i, t)
        select case (r)
        case (0); a0 = a0 + prod
        case (1); a1 = a1 + prod
        case (2); a2 = a2 + prod
        case (3); a3 = a3 + prod
        case (4); a4 = a4 + prod
        case (5); a5 = a5 + prod
        case (6); a6 = a6 + prod
        case default; a7 = a7 + prod
        end select
      end do
      y(j, t) = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    end do
  end subroutine ft_matmul_f32_dc

  !> Add scale * B^T t to nb projections, where t = A^T x has one value per rank.
  !> One token gives the same bits alone and in a batch.
  pure subroutine ft_lora_add_dc(n_out, rank, nb, y, b, t, scale_val)
    integer, intent(in) :: n_out, rank, nb
    real(real32), intent(inout) :: y(n_out, nb)
    real(real32), intent(in) :: b(rank, n_out), t(rank, nb), scale_val
    integer :: j, i, c, n8
    real(real32) :: a0, a1, a2, a3, a4, a5, a6, a7

    n8 = rank - mod(rank, 8)
    do concurrent (c = 1:nb, j = 1:n_out) default(none) shared(y, b, t, scale_val, rank, n8) &
        local(a0, a1, a2, a3, a4, a5, a6, a7, i)
      a0 = 0.0_real32; a1 = 0.0_real32; a2 = 0.0_real32; a3 = 0.0_real32
      a4 = 0.0_real32; a5 = 0.0_real32; a6 = 0.0_real32; a7 = 0.0_real32
      do i = 1, n8, 8
        a0 = a0 + b(i + 0, j) * t(i + 0, c)
        a1 = a1 + b(i + 1, j) * t(i + 1, c)
        a2 = a2 + b(i + 2, j) * t(i + 2, c)
        a3 = a3 + b(i + 3, j) * t(i + 3, c)
        a4 = a4 + b(i + 4, j) * t(i + 4, c)
        a5 = a5 + b(i + 5, j) * t(i + 5, c)
        a6 = a6 + b(i + 6, j) * t(i + 6, c)
        a7 = a7 + b(i + 7, j) * t(i + 7, c)
      end do
      do i = n8 + 1, rank
        a0 = a0 + b(i, j) * t(i, c)
      end do
      y(j, c) = y(j, c) + scale_val * (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)))
    end do
  end subroutine ft_lora_add_dc

  !> Multi-token batched F16 matmul (1 <= nb <= FT_PREFILL_TBLK): decodes each F16
  !> weight once via LUT across all nb tokens (bit-identical to ft_matvec_f16_dc).
  pure subroutine ft_matmul_f16_dc(y, w_raw, n_in, n_out, is_le, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:, :)
    integer :: j, i, lane, t
    integer(int64) :: row_off, off
    real(real32) :: a(0:7, FT_PREFILL_TBLK), wv

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le, nb) &
        local(row_off, off, a, wv, i, lane, t)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a(:, 1:nb) = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        wv = f16_decode_bytes_dc(w_raw, off, is_le)
        do t = 1, nb
          a(lane, t) = a(lane, t) + wv * x(i, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = reduce8_tree(a(:, t))
      end do
    end do
  end subroutine ft_matmul_f16_dc

  !> Multi-token batched BF16 matmul (1 <= nb <= FT_PREFILL_TBLK).
  pure subroutine ft_matmul_bf16_dc(y, w_raw, n_in, n_out, is_le, x, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: x(:, :)
    integer :: j, i, lane, t
    integer(int64) :: row_off, off
    real(real32) :: a(0:7, FT_PREFILL_TBLK), wv

    do concurrent (j = 1:n_out) default(none) shared(y, w_raw, x, n_in, is_le, nb) &
        local(row_off, off, a, wv, i, lane, t)
      row_off = int(j - 1, int64) * 2_int64 * int(n_in, int64) + 1_int64
      a(:, 1:nb) = 0.0_real32
      do i = 1, n_in
        lane = iand(i - 1, 7)
        off = row_off + 2_int64 * int(i - 1, int64)
        wv = bf16_decode_bytes_dc(w_raw, off, is_le)
        do t = 1, nb
          a(lane, t) = a(lane, t) + wv * x(i, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = reduce8_tree(a(:, t))
      end do
    end do
  end subroutine ft_matmul_bf16_dc

  !> Compute one 4-row block of a Q8_0 projection against packed int16 panels.
  pure subroutine matmul_q8_0_tile(w_raw, jb, n_blocks, n_out, row_bytes, is_le, &
                                   act_p, scale_t, group, n_tc, tc2, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_blocks, n_out, group, n_tc, tc2
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int16), intent(in) :: act_p(FT_QK8_0, group, 0:n_blocks - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_blocks - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int16) :: wblk(FT_QK8_0, ROW_BLOCK)
    real(real32) :: d_w(ROW_BLOCK), sc0, sc1
    integer(int32) :: a10, a20, a30, a40, a11, a21, a31, a41, x0, x1
    integer(int64) :: row_off, off, qoff
    integer :: b, l, r, tc

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_tc
        sumf(tc, r) = 0.0_real32
      end do
    end do
    do b = 0, n_blocks - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q8_0_BYTES, int64)
        d_w(r) = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        do l = 1, FT_QK8_0
          wblk(l, r) = w_raw(qoff + int(l, int64))
        end do
      end do
      if (rows == ROW_BLOCK) then
        do tc = 1, tc2, 2
          a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
          a11 = 0_int32; a21 = 0_int32; a31 = 0_int32; a41 = 0_int32
          do l = 1, FT_QK8_0
            x0 = int(act_p(l, tc, b), int32)
            x1 = int(act_p(l, tc + 1, b), int32)
            a10 = a10 + int(wblk(l, 1), int32) * x0
            a20 = a20 + int(wblk(l, 2), int32) * x0
            a30 = a30 + int(wblk(l, 3), int32) * x0
            a40 = a40 + int(wblk(l, 4), int32) * x0
            a11 = a11 + int(wblk(l, 1), int32) * x1
            a21 = a21 + int(wblk(l, 2), int32) * x1
            a31 = a31 + int(wblk(l, 3), int32) * x1
            a41 = a41 + int(wblk(l, 4), int32) * x1
          end do
          sc0 = scale_t(tc, b)
          sc1 = scale_t(tc + 1, b)
          sumf(tc, 1) = sumf(tc, 1) + real(a10, real32) * (d_w(1) * sc0)
          sumf(tc, 2) = sumf(tc, 2) + real(a20, real32) * (d_w(2) * sc0)
          sumf(tc, 3) = sumf(tc, 3) + real(a30, real32) * (d_w(3) * sc0)
          sumf(tc, 4) = sumf(tc, 4) + real(a40, real32) * (d_w(4) * sc0)
          sumf(tc + 1, 1) = sumf(tc + 1, 1) + real(a11, real32) * (d_w(1) * sc1)
          sumf(tc + 1, 2) = sumf(tc + 1, 2) + real(a21, real32) * (d_w(2) * sc1)
          sumf(tc + 1, 3) = sumf(tc + 1, 3) + real(a31, real32) * (d_w(3) * sc1)
          sumf(tc + 1, 4) = sumf(tc + 1, 4) + real(a41, real32) * (d_w(4) * sc1)
        end do
        do tc = tc2 + 1, n_tc
          a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
          do l = 1, FT_QK8_0
            x0 = int(act_p(l, tc, b), int32)
            a10 = a10 + int(wblk(l, 1), int32) * x0
            a20 = a20 + int(wblk(l, 2), int32) * x0
            a30 = a30 + int(wblk(l, 3), int32) * x0
            a40 = a40 + int(wblk(l, 4), int32) * x0
          end do
          sc0 = scale_t(tc, b)
          sumf(tc, 1) = sumf(tc, 1) + real(a10, real32) * (d_w(1) * sc0)
          sumf(tc, 2) = sumf(tc, 2) + real(a20, real32) * (d_w(2) * sc0)
          sumf(tc, 3) = sumf(tc, 3) + real(a30, real32) * (d_w(3) * sc0)
          sumf(tc, 4) = sumf(tc, 4) + real(a40, real32) * (d_w(4) * sc0)
        end do
      else
        do r = 1, rows
          do tc = 1, n_tc
            a10 = 0_int32
            do l = 1, FT_QK8_0
              a10 = a10 + int(wblk(l, r), int32) * int(act_p(l, tc, b), int32)
            end do
            sumf(tc, r) = sumf(tc, r) + real(a10, real32) * (d_w(r) * scale_t(tc, b))
          end do
        end do
      end if
    end do
  end subroutine matmul_q8_0_tile

  !> Multi-token batched Q8_0 matmul (1 <= nb <= FT_PREFILL_TBLK): packs the
  !> active token group into contiguous int16 block panels (avoiding 4K cache-set
  !> aliasing on power-of-two hidden dimensions) and computes 4 output rows
  !> together per pass (T0 bit-identical to ft_matvec_q8_0_dc).
  pure subroutine ft_matmul_q8_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, jb, r, rows, b, l, t, t0, t1, group, tc, n_tc, tc2, abase
    integer(int64) :: row_bytes
    integer(int16) :: act_p(FT_QK8_0, tile_group(n_in, nb), 0:n_in / FT_QK8_0 - 1)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK8_0 - 1)
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)

    n_blocks = n_in / FT_QK8_0
    row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      tc2 = merge(0, 2 * (n_tc / 2), ONE_SUM)
      do b = 0, n_blocks - 1
        abase = b * FT_QK8_0
        do tc = 1, n_tc
          t = t0 + tc - 1
          scale_t(tc, b) = act_scales(b + 1, t)
          do l = 1, FT_QK8_0
            act_p(l, tc, b) = act_q(abase + l, t)
          end do
        end do
      end do

      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p, scale_t, n_blocks, n_out, row_bytes, is_le, &
                 t0, group, n_tc, tc2) &
          local(sumf, r, rows, tc)
        call matmul_q8_0_tile(w_raw, jb, n_blocks, n_out, row_bytes, is_le, &
                              act_p, scale_t, group, n_tc, tc2, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine ft_matmul_q8_0_dc

  !> Fused Gate + Up batched Q8_0 matmul: packs activation panels once per token
  !> group and dispatches gate and up row blocks in a single do concurrent pass
  !> (T0 bit-identical to separate ft_matmul_q8_0_dc calls).
  pure subroutine ft_matmul_gate_up_q8_0_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                            act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, n_blk, jb, jg, r, rows, b, l, t, t0, t1, group, tc, n_tc, tc2, abase
    integer(int64) :: row_bytes
    integer(int16) :: act_p(FT_QK8_0, tile_group(n_in, nb), 0:n_in / FT_QK8_0 - 1)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK8_0 - 1)
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)

    n_blocks = n_in / FT_QK8_0
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_blocks, int64) * int(FT_Q8_0_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      tc2 = merge(0, 2 * (n_tc / 2), ONE_SUM)
      do b = 0, n_blocks - 1
        abase = b * FT_QK8_0
        do tc = 1, n_tc
          t = t0 + tc - 1
          scale_t(tc, b) = act_scales(b + 1, t)
          do l = 1, FT_QK8_0
            act_p(l, tc, b) = act_q(abase + l, t)
          end do
        end do
      end do

      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p, scale_t, n_blocks, n_blk, n_out, row_bytes, &
                 is_le, t0, group, n_tc, tc2) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q8_0_tile(wg_raw, jb, n_blocks, n_out, row_bytes, is_le, &
                                act_p, scale_t, group, n_tc, tc2, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q8_0_tile(wu_raw, jg, n_blocks, n_out, row_bytes, is_le, &
                                act_p, scale_t, group, n_tc, tc2, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine ft_matmul_gate_up_q8_0_dc

  !> Multi-token batched Q4_0 matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each Q4_0
  !> weight block ONCE across all nb prompt tokens (T0 bit-identical).
  pure subroutine ft_matmul_q4_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase, t
    integer(int64) :: row_bytes, row_off, off, qoff
    integer(int32) :: ub, wlo(16), whi(16), s_b
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w

    n_blocks = n_in / FT_QK4_0
    row_bytes = int(n_blocks, int64) * int(FT_Q4_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le, nb) &
        local(row_off, off, qoff, sumf, d_w, b, l, abase, t, ub, wlo, whi, s_b)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q4_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qoff = off + 1_int64
        abase = b * FT_QK4_0
        do l = 1, 16
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          wlo(l) = iand(ub, 15_int32) - 8_int32
          whi(l) = ishft(ub, -4) - 8_int32
        end do
        do t = 1, nb
          s_b = 0_int32
          do l = 1, 16
            s_b = s_b + wlo(l) * int(act_q(abase + l, t), int32) + &
                        whi(l) * int(act_q(abase + l + 16, t), int32)
          end do
          sumf(t) = sumf(t) + (real(s_b, real32) * d_w) * act_scales(b + 1, t)
        end do
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q4_0_dc

  !> Multi-token batched Q5_0 matmul (1 <= nb <= FT_PREFILL_TBLK): unpacks each Q5_0
  !> weight block ONCE across all nb prompt tokens (T0 bit-identical).
  pure subroutine ft_matmul_q5_0_dc(y, w_raw, n_in, n_out, is_le, act_scales, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    real(real32), contiguous, intent(in) :: act_scales(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_blocks, j, b, l, abase, t
    integer(int64) :: row_bytes, row_off, off, qoff, qh
    integer(int32) :: ub, xh0, xh1, w0(16), w1(16), s0, s1
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w

    n_blocks = n_in / FT_QK5_0
    row_bytes = int(n_blocks, int64) * int(FT_Q5_0_BYTES, int64)

    do concurrent (j = 1:n_out) default(none) &
        shared(y, w_raw, act_scales, act_q, n_blocks, row_bytes, is_le, nb) &
        local(row_off, off, qoff, qh, sumf, d_w, b, l, abase, t, ub, xh0, xh1, w0, w1, s0, s1)
      row_off = int(j - 1, int64) * row_bytes + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_blocks - 1
        off = row_off + int(b, int64) * int(FT_Q5_0_BYTES, int64)
        d_w = f16_decode_bytes_dc(w_raw, off, is_le)
        qh = decode_u32_dc(w_raw, off + 2_int64, is_le)
        qoff = off + 6_int64
        abase = b * FT_QK5_0
        do l = 0, 15
          ub = iand(int(w_raw(qoff + int(l, int64)), int32), 255_int32)
          xh0 = ishft(int(iand(ishft(qh, -l), 1_int64), int32), 4)
          xh1 = ishft(int(iand(ishft(qh, -(l + 16)), 1_int64), int32), 4)
          w0(l + 1) = ior(iand(ub, 15_int32), xh0) - 16_int32
          w1(l + 1) = ior(ishft(ub, -4), xh1) - 16_int32
        end do
        do t = 1, nb
          s0 = 0_int32; s1 = 0_int32
          do l = 1, 16
            s0 = s0 + w0(l) * int(act_q(abase + l, t), int32)
            s1 = s1 + w1(l) * int(act_q(abase + l + 16, t), int32)
          end do
          sumf(t) = sumf(t) + (d_w * act_scales(b + 1, t)) * real(s0 + s1, real32)
        end do
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_q5_0_dc

  !> Quantize to Q8_K with 16-bit codes, the operand width the batched kernels
  !> multiply. The values are those of ft_quantize_q8_k_ref.
  pure subroutine ft_quantize_q8_k_wide(x, n, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(in) :: x(:)
    integer, intent(in) :: n
    real(real32), contiguous, intent(out) :: act_sc(:)
    integer(int16), contiguous, intent(out) :: act_q(:)
    integer(int32), contiguous, intent(out) :: act_bs(:)
    integer(int8) :: code(FT_QK_K)
    real(real32) :: amax, xm
    integer :: b, i, base

    do b = 1, n / FT_QK_K
      base = (b - 1) * FT_QK_K
      amax = 0.0_real32
      xm = 0.0_real32
      do i = base + 1, base + FT_QK_K
        if (abs(x(i)) > amax) then
          amax = abs(x(i))
          xm = x(i)
        end if
      end do
      call ft_quantize_q8_k_block(x(base + 1:base + FT_QK_K), xm, act_sc(b), code, &
                                  act_bs(16 * b - 15:16 * b))
      act_q(base + 1:base + FT_QK_K) = code
    end do
  end subroutine ft_quantize_q8_k_wide

  !> Prompt tokens to take per pass over the rows. Bounded so the packed
  !> superblock activation panel stays L2-resident (<= 384 KiB) and each
  !> superblock slice fits in L1D without 4K set aliasing.
  pure integer function tile_group(n_in, nb) result(group)
    integer, intent(in) :: n_in, nb

    group = max(1, min(nb, MAX_GROUP))
    if (n_in * group > PANEL_ELEMS_MAX) group = min(group, 16)
    if (n_in * group > PANEL_ELEMS_MAX) group = min(group, 8)
  end function tile_group

  !> Tokens rounded up to whole vectors.
  pure integer function padded(nb) result(n)
    integer, intent(in) :: nb

    n = TOKEN_LANES * ((nb + TOKEN_LANES - 1) / TOKEN_LANES)
  end function padded

  !> Pack active token group t0..t1 into contiguous superblock activation panels
  !> act_p(FT_QK_K, 1:n_tc, 0:n_sb-1) (512-byte column stride, eliminating 4K
  !> cache-set aliasing on 2048/4096/6144-wide layers) and token-major scales
  !> and paired group sums padded with zeros to whole TOKEN_LANES vectors.
  pure subroutine pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1, act_bs, pair_t)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int16), contiguous, intent(out) :: act_p(:, :, 0:)
    real(real32), contiguous, intent(out) :: scale_t(:, 0:)
    integer, intent(in) :: n_sb, t0, t1
    integer(int32), contiguous, intent(in), optional :: act_bs(:, :)
    integer(int32), contiguous, intent(out), optional :: pair_t(:, 0:, 0:)
    integer :: b, g, l, t, tc, n_tc, n_pad, base

    n_tc = t1 - t0 + 1
    n_pad = padded(n_tc)
    do b = 0, n_sb - 1
      base = b * FT_QK_K
      do tc = 1, n_tc
        t = t0 + tc - 1
        scale_t(tc, b) = act_sc(b + 1, t)
        do l = 1, FT_QK_K
          act_p(l, tc, b) = act_q(base + l, t)
        end do
      end do
      do tc = n_tc + 1, n_pad
        scale_t(tc, b) = 0.0_real32
      end do
      if (present(pair_t)) then
        do g = 0, 7
          do tc = 1, n_tc
            t = t0 + tc - 1
            pair_t(tc, g, b) = act_bs(16 * b + 2 * g + 1, t) + act_bs(16 * b + 2 * g + 2, t)
          end do
          do tc = n_tc + 1, n_pad
            pair_t(tc, g, b) = 0_int32
          end do
        end do
      end if
    end do
  end subroutine pack_k_panel

  !> Pack active token group t0..t1 into contiguous int8 superblock activation
  !> panels act_p8(FT_QK_K, 1:n_tc, 0:n_sb-1) (256-byte column stride, half the
  !> footprint of int16 panels) plus token-major scales and paired group sums.
  !> Runs outside do concurrent so int(..., int8) stays host-only for GPU purity.
  pure subroutine pack_k_panel_i8(act_q, act_sc, act_p8, scale_t, n_sb, t0, t1, act_bs, pair_t)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int8), contiguous, intent(out) :: act_p8(:, :, 0:)
    real(real32), contiguous, intent(out) :: scale_t(:, 0:)
    integer, intent(in) :: n_sb, t0, t1
    integer(int32), contiguous, intent(in), optional :: act_bs(:, :)
    integer(int32), contiguous, intent(out), optional :: pair_t(:, 0:, 0:)
    integer :: b, g, l, t, tc, n_tc, n_pad, base

    n_tc = t1 - t0 + 1
    n_pad = padded(n_tc)
    do b = 0, n_sb - 1
      base = b * FT_QK_K
      do tc = 1, n_tc
        t = t0 + tc - 1
        scale_t(tc, b) = act_sc(b + 1, t)
        do l = 1, FT_QK_K
          act_p8(l, tc, b) = int(act_q(base + l, t), int8)
        end do
      end do
      do tc = n_tc + 1, n_pad
        scale_t(tc, b) = 0.0_real32
      end do
      if (present(pair_t)) then
        do g = 0, 7
          do tc = 1, n_tc
            t = t0 + tc - 1
            pair_t(tc, g, b) = act_bs(16 * b + 2 * g + 1, t) + act_bs(16 * b + 2 * g + 2, t)
          end do
          do tc = n_tc + 1, n_pad
            pair_t(tc, g, b) = 0_int32
          end do
        end do
      end if
    end do
  end subroutine pack_k_panel_i8

  !> Unpack a Q4_K superblock into 8 groups of 32 signed int8 nibble codes
  !> (values in 0..15), 8 group scales (0..63), and 8 group minimums (0..63).
  !> Uses pure int8 bit/arithmetic ops (zero int(..., int8), zero int8 shift).
  pure subroutine q4_k_unpack_i8(w, q_code, sc, mn)
    integer(int8), intent(in) :: w(0:139)
    integer(int8), intent(out) :: q_code(0:31, 0:7)
    integer(int32), intent(out) :: sc(0:7), mn(0:7)
    integer(int16) :: sc16(0:7), mn16(0:7)
    integer(int8) :: b
    integer :: g, l

    call scales_unpack(w(0:11), sc16, mn16)
    do g = 0, 7
      sc(g) = int(sc16(g), int32)
      mn(g) = int(mn16(g), int32)
    end do
    do g = 0, 3
      do l = 0, 31
        b = w(12 + 32 * g + l)
        q_code(l, 2 * g)     = iand(b, 15_int8)
        q_code(l, 2 * g + 1) = ior(iand(b, 112_int8) / 16_int8, merge(8_int8, 0_int8, b < 0_int8))
      end do
    end do
  end subroutine q4_k_unpack_i8

  !> Unpack a Q6_K superblock into 16 groups of 16 signed int8 codes (-32..31)
  !> and 16 signed int32 group scales (-128..127).
  !> Uses pure int8 bit/arithmetic ops (zero int(..., int8), zero int8 shift).
  pure subroutine q6_k_unpack_i8(w, q_code, sc)
    integer(int8), intent(in) :: w(0:207)
    integer(int8), intent(out) :: q_code(0:15, 0:15)
    integer(int32), intent(out) :: sc(0:15)
    integer(int8) :: low, next, high, lo_hi, nx_hi, hi_67
    integer :: half, i, l, g0

    do g0 = 0, 15
      sc(g0) = int(w(192 + g0), int32)
    end do
    do half = 0, 1
      g0 = 8 * half
      do i = 0, 1
        do l = 0, 15
          low  = w(64 * half + 16 * i + l)
          next = w(64 * half + 32 + 16 * i + l)
          high = w(128 + 32 * half + 16 * i + l)
          lo_hi = ior(iand(low, 112_int8) / 16_int8, merge(8_int8, 0_int8, low < 0_int8))
          nx_hi = ior(iand(next, 112_int8) / 16_int8, merge(8_int8, 0_int8, next < 0_int8))
          hi_67 = ior(iand(high, 64_int8) / 4_int8, merge(32_int8, 0_int8, high < 0_int8))
          q_code(l, g0 + i)     = ior(iand(low, 15_int8), iand(high, 3_int8) * 16_int8) - 32_int8
          q_code(l, g0 + i + 2) = ior(iand(next, 15_int8), iand(high, 12_int8) * 4_int8) - 32_int8
          q_code(l, g0 + i + 4) = ior(lo_hi, iand(high, 48_int8)) - 32_int8
          q_code(l, g0 + i + 6) = ior(nx_hi, hi_67) - 32_int8
        end do
      end do
    end do
  end subroutine q6_k_unpack_i8

  !> Weight coefficients of a Q4_K superblock: a six-bit scale times a four-bit
  !> code. w starts at the 12 bytes of scales and minimums. Fixed sizes let the
  !> compiler use whole vectors wherever this is called from.
  pure subroutine q4_k_unpack(w, coeff, mn)
    integer(int8), intent(in) :: w(0:139)
    integer(int16), intent(out) :: coeff(0:63, 0:3), mn(0:7)
    integer(int16) :: sc(0:7), code, c0, c1
    integer :: g, l

    call scales_unpack(w, sc, mn)
    do g = 0, 3
      c0 = sc(2 * g)
      c1 = sc(2 * g + 1)
      do l = 0, 31
        code = w(12 + 32 * g + l)
        coeff(l, g) = c0 * iand(code, 15_int16)
        coeff(l + 32, g) = c1 * (iand(code, 240_int16) / 16_int16)
      end do
    end do
  end subroutine q4_k_unpack

  !> The same for Q5_K, whose fifth bits lie between the scales and the codes.
  pure subroutine q5_k_unpack(w, coeff, mn)
    integer(int8), intent(in) :: w(0:171)
    integer(int16), intent(out) :: coeff(0:63, 0:3), mn(0:7)
    integer(int16) :: sc(0:7), code, high, c0, c1, b1, b2
    integer :: g, l

    call scales_unpack(w, sc, mn)
    b1 = 1_int16
    do g = 0, 3
      b2 = 2_int16 * b1
      c0 = sc(2 * g)
      c1 = sc(2 * g + 1)
      do l = 0, 31
        code = w(44 + 32 * g + l)
        high = w(12 + l)
        coeff(l, g) = c0 * (iand(code, 15_int16) + merge(16_int16, 0_int16, iand(high, b1) /= 0_int16))
        coeff(l + 32, g) = c1 * (iand(code, 240_int16) / 16_int16 + merge(16_int16, 0_int16, iand(high, b2) /= 0_int16))
      end do
      b1 = 4_int16 * b1
    end do
  end subroutine q5_k_unpack

  !> The same for Q6_K, whose sixteen signed scales follow the codes.
  pure subroutine q6_k_unpack(w, coeff)
    integer(int8), intent(in) :: w(0:207)
    integer(int16), intent(out) :: coeff(0:15, 0:7, 0:1)
    integer(int16) :: low, next, high, s0, s2, s4, s6
    integer :: half, i, l

    do half = 0, 1
      do i = 0, 1
        s0 = w(192 + 8 * half + i)
        s2 = w(194 + 8 * half + i)
        s4 = w(196 + 8 * half + i)
        s6 = w(198 + 8 * half + i)
        do l = 0, 15
          low = w(64 * half + 16 * i + l)
          next = w(64 * half + 32 + 16 * i + l)
          high = w(128 + 32 * half + 16 * i + l)
          coeff(l, i, half) = s0 * (ior(iand(low, 15_int16), iand(high, 3_int16) * 16_int16) - 32_int16)
          coeff(l, i + 2, half) = s2 * (ior(iand(next, 15_int16), iand(high, 12_int16) * 4_int16) - 32_int16)
          coeff(l, i + 4, half) = s4 * (ior(iand(low, 240_int16) / 16_int16, iand(high, 48_int16)) - 32_int16)
          coeff(l, i + 6, half) = s6 * (ior(iand(next, 240_int16) / 16_int16, iand(high, 192_int16) / 4_int16) - 32_int16)
        end do
      end do
    end do
  end subroutine q6_k_unpack

  !> Eight scales and eight minimums, six bits each, from 12 bytes.
  pure subroutine scales_unpack(w, sc, mn)
    integer(int8), intent(in) :: w(0:11)
    integer(int16), intent(out) :: sc(0:7), mn(0:7)
    integer(int16) :: q0, q1, q2
    integer :: g

    do g = 0, 3
      q0 = w(g)
      q1 = w(4 + g)
      q2 = w(8 + g)
      sc(g) = iand(q0, 63_int16)
      mn(g) = iand(q1, 63_int16)
      sc(g + 4) = ior(iand(q2, 15_int16), iand(q0, 192_int16) / 4_int16)
      mn(g + 4) = ior(iand(q2, 240_int16) / 16_int16, iand(q1, 192_int16) / 4_int16)
    end do
  end subroutine scales_unpack

  !> Exact integer dot products of up to ROW_BLOCK decoded superblocks against
  !> n_tc contiguous packed activation columns in act_blk(:, 1:n_tc).
  !> Full 4-row blocks use 4x2 register blocking (6 vector loads for 8 int16
  !> multiply-adds, zero stack spills in 16 vector registers) unless ONE_SUM is
  !> set for wide-bandwidth LLVM vectorizers, which use 4x1.
  pure subroutine tile_dots_4(coeff, act_blk, group, rows, n_tc, acc)
    integer(int16), intent(in) :: coeff(FT_QK_K, ROW_BLOCK)
    integer, intent(in) :: group, rows, n_tc
    integer(int16), intent(in) :: act_blk(FT_QK_K, group)
    integer(int32), intent(inout) :: acc(MAX_GROUP, ROW_BLOCK)
    integer(int32) :: a10, a20, a30, a40, a11, a21, a31, a41, x0, x1
    integer :: l, tc, tc2, r

    if (rows == ROW_BLOCK) then
      if (ONE_SUM) then
        tc2 = 0
      else
        tc2 = 2 * (n_tc / 2)
      end if
      do tc = 1, tc2, 2
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        a11 = 0_int32; a21 = 0_int32; a31 = 0_int32; a41 = 0_int32
        do l = 1, FT_QK_K
          x0 = int(act_blk(l, tc), int32)
          x1 = int(act_blk(l, tc + 1), int32)
          a10 = a10 + int(coeff(l, 1), int32) * x0
          a20 = a20 + int(coeff(l, 2), int32) * x0
          a30 = a30 + int(coeff(l, 3), int32) * x0
          a40 = a40 + int(coeff(l, 4), int32) * x0
          a11 = a11 + int(coeff(l, 1), int32) * x1
          a21 = a21 + int(coeff(l, 2), int32) * x1
          a31 = a31 + int(coeff(l, 3), int32) * x1
          a41 = a41 + int(coeff(l, 4), int32) * x1
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
        acc(tc + 1, 1) = a11; acc(tc + 1, 2) = a21; acc(tc + 1, 3) = a31; acc(tc + 1, 4) = a41
      end do
      do tc = tc2 + 1, n_tc
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        do l = 1, FT_QK_K
          x0 = int(act_blk(l, tc), int32)
          a10 = a10 + int(coeff(l, 1), int32) * x0
          a20 = a20 + int(coeff(l, 2), int32) * x0
          a30 = a30 + int(coeff(l, 3), int32) * x0
          a40 = a40 + int(coeff(l, 4), int32) * x0
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
      end do
    else
      do r = 1, rows
        do tc = 1, n_tc
          a10 = 0_int32
          do l = 1, FT_QK_K
            a10 = a10 + int(coeff(l, r), int32) * int(act_blk(l, tc), int32)
          end do
          acc(tc, r) = a10
        end do
      end do
    end if
  end subroutine tile_dots_4

  !> Exact int32 dot products of up to ROW_BLOCK Q4_K int8-code superblocks
  !> (8 groups of 32 int8 codes + 8 int32 scales) against n_tc packed int8
  !> activation columns. Each 32-term inner reduction uses int(a, int32) *
  !> int(b, int32) over contiguous int8 arrays so Flang 23 / Arm64 emits `sdot`.
  pure subroutine tile_dots_i8_32_4(q_code, sc, act_blk, group, rows, n_tc, acc)
    integer(int8), intent(in) :: q_code(32, 0:7, ROW_BLOCK)
    integer(int32), intent(in) :: sc(0:7, ROW_BLOCK)
    integer, intent(in) :: group, rows, n_tc
    integer(int8), intent(in) :: act_blk(32, 0:7, group)
    integer(int32), intent(inout) :: acc(MAX_GROUP, ROW_BLOCK)
    integer(int32) :: a10, a20, a30, a40, a11, a21, a31, a41
    integer(int32) :: s10, s20, s30, s40, s11, s21, s31, s41
    integer :: g, l, tc, tc2, r

    if (rows == ROW_BLOCK) then
      tc2 = 2 * (n_tc / 2)
      do tc = 1, tc2, 2
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        a11 = 0_int32; a21 = 0_int32; a31 = 0_int32; a41 = 0_int32
        do g = 0, 7
          s10 = 0_int32; s20 = 0_int32; s30 = 0_int32; s40 = 0_int32
          s11 = 0_int32; s21 = 0_int32; s31 = 0_int32; s41 = 0_int32
          do l = 1, 32
            s10 = s10 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc), int32)
            s20 = s20 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc), int32)
            s30 = s30 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc), int32)
            s40 = s40 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc), int32)
            s11 = s11 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc + 1), int32)
            s21 = s21 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc + 1), int32)
            s31 = s31 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc + 1), int32)
            s41 = s41 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc + 1), int32)
          end do
          a10 = a10 + sc(g, 1) * s10; a20 = a20 + sc(g, 2) * s20
          a30 = a30 + sc(g, 3) * s30; a40 = a40 + sc(g, 4) * s40
          a11 = a11 + sc(g, 1) * s11; a21 = a21 + sc(g, 2) * s21
          a31 = a31 + sc(g, 3) * s31; a41 = a41 + sc(g, 4) * s41
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
        acc(tc + 1, 1) = a11; acc(tc + 1, 2) = a21; acc(tc + 1, 3) = a31; acc(tc + 1, 4) = a41
      end do
      do tc = tc2 + 1, n_tc
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        do g = 0, 7
          s10 = 0_int32; s20 = 0_int32; s30 = 0_int32; s40 = 0_int32
          do l = 1, 32
            s10 = s10 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc), int32)
            s20 = s20 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc), int32)
            s30 = s30 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc), int32)
            s40 = s40 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc), int32)
          end do
          a10 = a10 + sc(g, 1) * s10; a20 = a20 + sc(g, 2) * s20
          a30 = a30 + sc(g, 3) * s30; a40 = a40 + sc(g, 4) * s40
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
      end do
    else
      do r = 1, rows
        do tc = 1, n_tc
          a10 = 0_int32
          do g = 0, 7
            s10 = 0_int32
            do l = 1, 32
              s10 = s10 + int(q_code(l, g, r), int32) * int(act_blk(l, g, tc), int32)
            end do
            a10 = a10 + sc(g, r) * s10
          end do
          acc(tc, r) = a10
        end do
      end do
    end if
  end subroutine tile_dots_i8_32_4

  !> Exact int32 dot products of up to ROW_BLOCK Q6_K int8-code superblocks
  !> (16 groups of 16 signed int8 codes + 16 signed int32 scales) against n_tc
  !> packed int8 activation columns. Each 16-byte group fills one Arm64 `sdot`.
  pure subroutine tile_dots_i8_16_4(q_code, sc, act_blk, group, rows, n_tc, acc)
    integer(int8), intent(in) :: q_code(16, 0:15, ROW_BLOCK)
    integer(int32), intent(in) :: sc(0:15, ROW_BLOCK)
    integer, intent(in) :: group, rows, n_tc
    integer(int8), intent(in) :: act_blk(16, 0:15, group)
    integer(int32), intent(inout) :: acc(MAX_GROUP, ROW_BLOCK)
    integer(int32) :: a10, a20, a30, a40, a11, a21, a31, a41
    integer(int32) :: s10, s20, s30, s40, s11, s21, s31, s41
    integer :: g, l, tc, tc2, r

    if (rows == ROW_BLOCK) then
      tc2 = 2 * (n_tc / 2)
      do tc = 1, tc2, 2
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        a11 = 0_int32; a21 = 0_int32; a31 = 0_int32; a41 = 0_int32
        do g = 0, 15
          s10 = 0_int32; s20 = 0_int32; s30 = 0_int32; s40 = 0_int32
          s11 = 0_int32; s21 = 0_int32; s31 = 0_int32; s41 = 0_int32
          do l = 1, 16
            s10 = s10 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc), int32)
            s20 = s20 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc), int32)
            s30 = s30 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc), int32)
            s40 = s40 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc), int32)
            s11 = s11 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc + 1), int32)
            s21 = s21 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc + 1), int32)
            s31 = s31 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc + 1), int32)
            s41 = s41 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc + 1), int32)
          end do
          a10 = a10 + sc(g, 1) * s10; a20 = a20 + sc(g, 2) * s20
          a30 = a30 + sc(g, 3) * s30; a40 = a40 + sc(g, 4) * s40
          a11 = a11 + sc(g, 1) * s11; a21 = a21 + sc(g, 2) * s21
          a31 = a31 + sc(g, 3) * s31; a41 = a41 + sc(g, 4) * s41
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
        acc(tc + 1, 1) = a11; acc(tc + 1, 2) = a21; acc(tc + 1, 3) = a31; acc(tc + 1, 4) = a41
      end do
      do tc = tc2 + 1, n_tc
        a10 = 0_int32; a20 = 0_int32; a30 = 0_int32; a40 = 0_int32
        do g = 0, 15
          s10 = 0_int32; s20 = 0_int32; s30 = 0_int32; s40 = 0_int32
          do l = 1, 16
            s10 = s10 + int(q_code(l, g, 1), int32) * int(act_blk(l, g, tc), int32)
            s20 = s20 + int(q_code(l, g, 2), int32) * int(act_blk(l, g, tc), int32)
            s30 = s30 + int(q_code(l, g, 3), int32) * int(act_blk(l, g, tc), int32)
            s40 = s40 + int(q_code(l, g, 4), int32) * int(act_blk(l, g, tc), int32)
          end do
          a10 = a10 + sc(g, 1) * s10; a20 = a20 + sc(g, 2) * s20
          a30 = a30 + sc(g, 3) * s30; a40 = a40 + sc(g, 4) * s40
        end do
        acc(tc, 1) = a10; acc(tc, 2) = a20; acc(tc, 3) = a30; acc(tc, 4) = a40
      end do
    else
      do r = 1, rows
        do tc = 1, n_tc
          a10 = 0_int32
          do g = 0, 15
            s10 = 0_int32
            do l = 1, 16
              s10 = s10 + int(q_code(l, g, r), int32) * int(act_blk(l, g, tc), int32)
            end do
            a10 = a10 + sc(g, r) * s10
          end do
          acc(tc, r) = a10
        end do
      end do
    end if
  end subroutine tile_dots_i8_16_4

  !> Compute one 4-row block of a Q4_K projection against packed int8 panels.
  pure subroutine matmul_q4_k_tile_i8(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                      act_p8, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_sb, n_out, group, n_tc, n_pad
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int8), intent(in) :: act_p8(FT_QK_K, group, 0:n_sb - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_sb - 1)
    integer(int32), intent(in) :: pair_t(MAX_GROUP, 0:7, 0:n_sb - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int8) :: q_code(32, 0:7, ROW_BLOCK)
    integer(int32) :: sc(0:7, ROW_BLOCK), mn(0:7, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK), sumi
    real(real32) :: d_w(ROW_BLOCK), dmin_w(ROW_BLOCK)
    integer(int64) :: row_off, off
    integer :: b, i, t, tc, r

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_pad
        sumf(tc, r) = 0.0_real32
        acc(tc, r) = 0_int32
      end do
    end do
    do b = 0, n_sb - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w(r)    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w(r) = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        call q4_k_unpack_i8(w_raw(off + 4_int64:off + 143_int64), q_code(:, :, r), sc(:, r), mn(:, r))
      end do
      call tile_dots_i8_32_4(q_code, sc, act_p8(:, :, b), group, rows, n_tc, acc)
      do r = 1, rows
        if (n_tc < TOKEN_LANES) then
          do i = 1, n_tc
            sumi = pair_t(i, 0, b) * mn(0, r) + pair_t(i, 1, b) * mn(1, r) + &
                   pair_t(i, 2, b) * mn(2, r) + pair_t(i, 3, b) * mn(3, r) + &
                   pair_t(i, 4, b) * mn(4, r) + pair_t(i, 5, b) * mn(5, r) + &
                   pair_t(i, 6, b) * mn(6, r) + pair_t(i, 7, b) * mn(7, r)
            sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32) - &
                         (dmin_w(r) * scale_t(i, b)) * real(sumi, real32)
          end do
        else
          do t = 1, n_tc, TOKEN_LANES
            do i = t, t + TOKEN_LANES - 1
              sumi = pair_t(i, 0, b) * mn(0, r) + pair_t(i, 1, b) * mn(1, r) + &
                     pair_t(i, 2, b) * mn(2, r) + pair_t(i, 3, b) * mn(3, r) + &
                     pair_t(i, 4, b) * mn(4, r) + pair_t(i, 5, b) * mn(5, r) + &
                     pair_t(i, 6, b) * mn(6, r) + pair_t(i, 7, b) * mn(7, r)
              sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32) - &
                           (dmin_w(r) * scale_t(i, b)) * real(sumi, real32)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_q4_k_tile_i8

  !> Batched Q4_K matmul using the int8 byte-product group-scaled dot path.
  !> Keeps codes and activations as int8 bytes and scales each 32-term group sum
  !> in int32 (T0 bit-identical to ft_matvec_q4_k_opt and the int16 path).
  pure subroutine ft_matmul_q4_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int8) :: act_p8(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel_i8(act_q, act_sc, act_p8, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p8, scale_t, pair_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(sumf, r, rows, tc)
        call matmul_q4_k_tile_i8(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                 act_p8, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine ft_matmul_q4_k_i8_dc

  !> Fused Gate + Up batched Q4_K matmul using the int8 byte-product path
  !> (T0 bit-identical to separate calls and the int16 path).
  pure subroutine ft_matmul_gate_up_q4_k_i8_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                               act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, n_blk, jb, jg, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int8) :: act_p8(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel_i8(act_q, act_sc, act_p8, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p8, scale_t, pair_t, n_sb, n_blk, n_out, &
                 row_bytes, is_le, t0, group, n_tc, n_pad) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q4_k_tile_i8(wg_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                   act_p8, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q4_k_tile_i8(wu_raw, jg, n_sb, n_out, row_bytes, is_le, &
                                   act_p8, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine ft_matmul_gate_up_q4_k_i8_dc

  !> Compute one 4-row block of a Q4_K projection against packed superblock panels.
  pure subroutine matmul_q4_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                   act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_sb, n_out, group, n_tc, n_pad
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int16), intent(in) :: act_p(FT_QK_K, group, 0:n_sb - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_sb - 1)
    integer(int32), intent(in) :: pair_t(MAX_GROUP, 0:7, 0:n_sb - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int16) :: coeff(FT_QK_K, ROW_BLOCK), mn(0:7, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK), sumi
    real(real32) :: d_w(ROW_BLOCK), dmin_w(ROW_BLOCK)
    integer(int64) :: row_off, off
    integer :: b, g, i, t, tc, r

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_pad
        sumf(tc, r) = 0.0_real32
        acc(tc, r) = 0_int32
      end do
    end do
    do b = 0, n_sb - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q4_K_BYTES, int64)
        d_w(r)    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w(r) = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        call q4_k_unpack(w_raw(off + 4_int64:off + 143_int64), coeff(:, r), mn(:, r))
      end do
      call tile_dots_4(coeff, act_p(:, :, b), group, rows, n_tc, acc)
      do r = 1, rows
        if (n_tc == 1) then
          sumi = 0_int32
          do g = 0, 7
            sumi = sumi + pair_t(1, g, b) * mn(g, r)
          end do
          sumf(1, r) = sumf(1, r) + (d_w(r) * scale_t(1, b)) * real(acc(1, r), real32) - &
                       (dmin_w(r) * scale_t(1, b)) * real(sumi, real32)
        else
          do t = 1, n_tc, TOKEN_LANES
            do i = t, t + TOKEN_LANES - 1
              sumi = pair_t(i, 0, b) * mn(0, r) + pair_t(i, 1, b) * mn(1, r) + &
                     pair_t(i, 2, b) * mn(2, r) + pair_t(i, 3, b) * mn(3, r) + &
                     pair_t(i, 4, b) * mn(4, r) + pair_t(i, 5, b) * mn(5, r) + &
                     pair_t(i, 6, b) * mn(6, r) + pair_t(i, 7, b) * mn(7, r)
              sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32) - &
                           (dmin_w(r) * scale_t(i, b)) * real(sumi, real32)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_q4_k_tile

  !> Batched Q4_K matmul (1 <= nb <= FT_PREFILL_TBLK): selects the int8 sdot
  !> path when DOT_I8 is active and the int16 packed-panel path otherwise.
  !> Both paths keep exact int32 sums (T0 bit-identical to ft_matvec_q4_k_opt).
  pure subroutine ft_matmul_q4_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le

    if (DOT_I8) then
      call ft_matmul_q4_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    else
      call matmul_q4_k_i16_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    end if
  end subroutine ft_matmul_q4_k_dc

  !> Batched Q4_K matmul over int16 superblock panels (default x86_64 / GPU path).
  pure subroutine matmul_q4_k_i16_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p, scale_t, pair_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(sumf, r, rows, tc)
        call matmul_q4_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                              act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine matmul_q4_k_i16_dc

  !> Fused Gate + Up batched Q4_K matmul: dispatches to int8 sdot path when
  !> DOT_I8 is active and int16 path otherwise (T0 bit-identical).
  pure subroutine ft_matmul_gate_up_q4_k_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                            act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le

    if (DOT_I8) then
      call ft_matmul_gate_up_q4_k_i8_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                        act_sc, act_q, act_bs, nb)
    else
      call matmul_gate_up_q4_k_i16_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                      act_sc, act_q, act_bs, nb)
    end if
  end subroutine ft_matmul_gate_up_q4_k_dc

  !> Fused Gate + Up batched Q4_K matmul over int16 superblock panels.
  pure subroutine matmul_gate_up_q4_k_i16_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                             act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, n_blk, jb, jg, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_sb, int64) * int(FT_Q4_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p, scale_t, pair_t, n_sb, n_blk, n_out, &
                 row_bytes, is_le, t0, group, n_tc, n_pad) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q4_k_tile(wg_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q4_k_tile(wu_raw, jg, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_gate_up_q4_k_i16_dc

  !> Compute one 4-row block of a Q5_K projection against packed superblock panels.
  pure subroutine matmul_q5_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                   act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_sb, n_out, group, n_tc, n_pad
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int16), intent(in) :: act_p(FT_QK_K, group, 0:n_sb - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_sb - 1)
    integer(int32), intent(in) :: pair_t(MAX_GROUP, 0:7, 0:n_sb - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int16) :: coeff(FT_QK_K, ROW_BLOCK), mn(0:7, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK), sumi
    real(real32) :: d_w(ROW_BLOCK), dmin_w(ROW_BLOCK)
    integer(int64) :: row_off, off
    integer :: b, g, i, t, tc, r

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_pad
        sumf(tc, r) = 0.0_real32
        acc(tc, r) = 0_int32
      end do
    end do
    do b = 0, n_sb - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q5_K_BYTES, int64)
        d_w(r)    = f16_decode_bytes_dc(w_raw, off, is_le)
        dmin_w(r) = f16_decode_bytes_dc(w_raw, off + 2_int64, is_le)
        call q5_k_unpack(w_raw(off + 4_int64:off + 175_int64), coeff(:, r), mn(:, r))
      end do
      call tile_dots_4(coeff, act_p(:, :, b), group, rows, n_tc, acc)
      do r = 1, rows
        if (n_tc == 1) then
          sumi = 0_int32
          do g = 0, 7
            sumi = sumi + pair_t(1, g, b) * mn(g, r)
          end do
          sumf(1, r) = sumf(1, r) + (d_w(r) * scale_t(1, b)) * real(acc(1, r), real32) - &
                       (dmin_w(r) * scale_t(1, b)) * real(sumi, real32)
        else
          do t = 1, n_tc, TOKEN_LANES
            do i = t, t + TOKEN_LANES - 1
              sumi = pair_t(i, 0, b) * mn(0, r) + pair_t(i, 1, b) * mn(1, r) + &
                     pair_t(i, 2, b) * mn(2, r) + pair_t(i, 3, b) * mn(3, r) + &
                     pair_t(i, 4, b) * mn(4, r) + pair_t(i, 5, b) * mn(5, r) + &
                     pair_t(i, 6, b) * mn(6, r) + pair_t(i, 7, b) * mn(7, r)
              sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32) - &
                           (dmin_w(r) * scale_t(i, b)) * real(sumi, real32)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_q5_k_tile

  !> Batched Q5_K matmul (1 <= nb <= FT_PREFILL_TBLK, T0 bit-identical).
  pure subroutine ft_matmul_q5_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p, scale_t, pair_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(sumf, r, rows, tc)
        call matmul_q5_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                              act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine ft_matmul_q5_k_dc

  !> Fused Gate + Up batched Q5_K matmul (T0 bit-identical).
  pure subroutine ft_matmul_gate_up_q5_k_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                            act_sc, act_q, act_bs, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int32), contiguous, intent(in) :: act_bs(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, n_blk, jb, jg, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int32) :: pair_t(MAX_GROUP, 0:7, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_sb, int64) * int(FT_Q5_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1, act_bs, pair_t)
      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p, scale_t, pair_t, n_sb, n_blk, n_out, &
                 row_bytes, is_le, t0, group, n_tc, n_pad) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q5_k_tile(wg_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q5_k_tile(wu_raw, jg, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, pair_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine ft_matmul_gate_up_q5_k_dc

  !> Compute one 4-row block of a Q6_K projection against packed int8 panels.
  pure subroutine matmul_q6_k_tile_i8(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                      act_p8, scale_t, group, n_tc, n_pad, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_sb, n_out, group, n_tc, n_pad
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int8), intent(in) :: act_p8(FT_QK_K, group, 0:n_sb - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_sb - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int8) :: q_code(16, 0:15, ROW_BLOCK)
    integer(int32) :: sc(0:15, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK)
    real(real32) :: d_w(ROW_BLOCK)
    integer(int64) :: row_off, off
    integer :: b, i, t, tc, r

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_pad
        sumf(tc, r) = 0.0_real32
        acc(tc, r) = 0_int32
      end do
    end do
    do b = 0, n_sb - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w(r) = f16_decode_bytes_dc(w_raw, off + 208_int64, is_le)
        call q6_k_unpack_i8(w_raw(off:off + 207_int64), q_code(:, :, r), sc(:, r))
      end do
      call tile_dots_i8_16_4(q_code, sc, act_p8(:, :, b), group, rows, n_tc, acc)
      do r = 1, rows
        if (n_tc < TOKEN_LANES) then
          do i = 1, n_tc
            sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32)
          end do
        else
          do t = 1, n_tc, TOKEN_LANES
            do i = t, t + TOKEN_LANES - 1
              sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_q6_k_tile_i8

  !> Batched Q6_K matmul using the int8 byte-product group-scaled dot path.
  !> Keeps codes (-32..31) and activations (-128..127) as int8 bytes and scales
  !> each 16-term group sum in int32 (T0 bit-identical to ft_matvec_q6_k_opt).
  pure subroutine ft_matmul_q6_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int8) :: act_p8(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel_i8(act_q, act_sc, act_p8, scale_t, n_sb, t0, t1)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p8, scale_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(sumf, r, rows, tc)
        call matmul_q6_k_tile_i8(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                 act_p8, scale_t, group, n_tc, n_pad, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine ft_matmul_q6_k_i8_dc

  !> Fused Gate + Up batched Q6_K matmul using the int8 byte-product path
  !> (T0 bit-identical to separate calls and the int16 path).
  pure subroutine ft_matmul_gate_up_q6_k_i8_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                               act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, n_blk, jb, jg, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int8) :: act_p8(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel_i8(act_q, act_sc, act_p8, scale_t, n_sb, t0, t1)
      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p8, scale_t, n_sb, n_blk, n_out, &
                 row_bytes, is_le, t0, group, n_tc, n_pad) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q6_k_tile_i8(wg_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                   act_p8, scale_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q6_k_tile_i8(wu_raw, jg, n_sb, n_out, row_bytes, is_le, &
                                   act_p8, scale_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine ft_matmul_gate_up_q6_k_i8_dc

  !> Compute one 4-row block of a Q6_K projection against packed superblock panels.
  pure subroutine matmul_q6_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                   act_p, scale_t, group, n_tc, n_pad, rows, sumf)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer, intent(in) :: jb, n_sb, n_out, group, n_tc, n_pad
    integer(int64), intent(in) :: row_bytes
    logical, intent(in) :: is_le
    integer(int16), intent(in) :: act_p(FT_QK_K, group, 0:n_sb - 1)
    real(real32), intent(in) :: scale_t(MAX_GROUP, 0:n_sb - 1)
    integer, intent(out) :: rows
    real(real32), intent(out) :: sumf(MAX_GROUP, ROW_BLOCK)
    integer(int16) :: coeff(FT_QK_K, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK)
    real(real32) :: d_w(ROW_BLOCK)
    integer(int64) :: row_off, off
    integer :: b, i, t, tc, r

    rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
    do r = 1, rows
      do tc = 1, n_pad
        sumf(tc, r) = 0.0_real32
        acc(tc, r) = 0_int32
      end do
    end do
    do b = 0, n_sb - 1
      do r = 1, rows
        row_off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + 1_int64
        off = row_off + int(b, int64) * int(FT_Q6_K_BYTES, int64)
        d_w(r) = f16_decode_bytes_dc(w_raw, off + 208_int64, is_le)
        call q6_k_unpack(w_raw(off:off + 207_int64), coeff(:, r))
      end do
      call tile_dots_4(coeff, act_p(:, :, b), group, rows, n_tc, acc)
      do r = 1, rows
        if (n_tc == 1) then
          sumf(1, r) = sumf(1, r) + (d_w(r) * scale_t(1, b)) * real(acc(1, r), real32)
        else
          do t = 1, n_tc, TOKEN_LANES
            do i = t, t + TOKEN_LANES - 1
              sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_q6_k_tile

  !> Batched Q6_K: selects the int8 sdot path when DOT_I8 is active and the
  !> int16 packed-panel path otherwise. Both keep the exact int32 sums and
  !> floating-point accumulation order (T0 bit-identical).
  pure subroutine ft_matmul_q6_k_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le

    if (DOT_I8) then
      call ft_matmul_q6_k_i8_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    else
      call matmul_q6_k_i16_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    end if
  end subroutine ft_matmul_q6_k_dc

  !> Batched Q6_K over int16 superblock panels (default x86_64 / GPU path).
  pure subroutine matmul_q6_k_i16_dc(y, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, w_raw, act_p, scale_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(sumf, r, rows, tc)
        call matmul_q6_k_tile(w_raw, jb, n_sb, n_out, row_bytes, is_le, &
                              act_p, scale_t, group, n_tc, n_pad, rows, sumf)
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine matmul_q6_k_i16_dc

  !> Fused Gate + Up batched Q6_K matmul: dispatches to int8 sdot path when
  !> DOT_I8 is active and int16 path otherwise (T0 bit-identical).
  pure subroutine ft_matmul_gate_up_q6_k_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                            act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le

    if (DOT_I8) then
      call ft_matmul_gate_up_q6_k_i8_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                        act_sc, act_q, nb)
    else
      call matmul_gate_up_q6_k_i16_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                      act_sc, act_q, nb)
    end if
  end subroutine ft_matmul_gate_up_q6_k_dc

  !> Fused Gate + Up batched Q6_K matmul over int16 superblock panels.
  pure subroutine matmul_gate_up_q6_k_i16_dc(yg, yu, wg_raw, wu_raw, n_in, n_out, is_le, &
                                             act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: yg(:, :), yu(:, :)
    integer(int8), contiguous, intent(in) :: wg_raw(:), wu_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, n_blk, jb, jg, r, rows, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    n_blk = (n_out - 1) / ROW_BLOCK + 1
    row_bytes = int(n_sb, int64) * int(FT_Q6_K_BYTES, int64)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1)
      do concurrent (jb = 0:2 * n_blk - 1) default(none) &
          shared(yg, yu, wg_raw, wu_raw, act_p, scale_t, n_sb, n_blk, n_out, &
                 row_bytes, is_le, t0, group, n_tc, n_pad) &
          local(sumf, jg, r, rows, tc)
        if (jb < n_blk) then
          call matmul_q6_k_tile(wg_raw, jb, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yg(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        else
          jg = jb - n_blk
          call matmul_q6_k_tile(wu_raw, jg, n_sb, n_out, row_bytes, is_le, &
                                act_p, scale_t, group, n_tc, n_pad, rows, sumf)
          do r = 1, rows
            do tc = 1, n_tc
              yu(jg * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
            end do
          end do
        end if
      end do
    end do
  end subroutine matmul_gate_up_q6_k_i16_dc

  !> The batched kernel for Q3_K and IQ4_XS. Each superblock is unpacked once for
  !> all tokens across a 4-row block, as for Q6_K.
  pure subroutine ft_matmul_lowbit_dc(y, qtype, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer(int8), contiguous, intent(in) :: w_raw(:)
    integer(int16), contiguous, intent(in) :: act_q(:, :)
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer, intent(in) :: qtype, n_in, n_out, nb
    logical, intent(in) :: is_le
    integer :: n_sb, jb, r, rows, b, i, t, tc, t0, t1, group, n_tc, n_pad
    integer(int64) :: row_bytes, off
    real(real32) :: sumf(MAX_GROUP, ROW_BLOCK), d_w(ROW_BLOCK)
    integer(int16) :: coeff(FT_QK_K, ROW_BLOCK)
    integer(int32) :: acc(MAX_GROUP, ROW_BLOCK)
    real(real32) :: scale_t(MAX_GROUP, 0:n_in / FT_QK_K - 1)
    integer(int16) :: act_p(FT_QK_K, tile_group(n_in, nb), 0:n_in / FT_QK_K - 1)

    n_sb = n_in / FT_QK_K
    row_bytes = int(n_sb, int64) * lowbit_bytes(qtype)
    group = tile_group(n_in, nb)

    do t0 = 1, nb, group
      t1 = min(nb, t0 + group - 1)
      n_tc = t1 - t0 + 1
      n_pad = padded(n_tc)
      call pack_k_panel(act_q, act_sc, act_p, scale_t, n_sb, t0, t1)
      do concurrent (jb = 0:(n_out - 1) / ROW_BLOCK) default(none) &
          shared(y, qtype, w_raw, act_p, scale_t, n_sb, n_out, row_bytes, is_le, &
                 t0, group, n_tc, n_pad) &
          local(off, sumf, d_w, coeff, acc, b, i, t, tc, r, rows)
        rows = min(ROW_BLOCK, n_out - jb * ROW_BLOCK)
        do r = 1, rows
          do tc = 1, n_pad
            sumf(tc, r) = 0.0_real32
            acc(tc, r) = 0_int32
          end do
        end do
        do b = 0, n_sb - 1
          do r = 1, rows
            off = int(jb * ROW_BLOCK + r - 1, int64) * row_bytes + int(b, int64) * lowbit_bytes(qtype) + 1_int64
            call lowbit_unpack(qtype, w_raw, off, is_le, d_w(r), coeff(:, r))
          end do
          call tile_dots_4(coeff, act_p(:, :, b), group, rows, n_tc, acc)
          do r = 1, rows
            if (n_tc == 1) then
              sumf(1, r) = sumf(1, r) + (d_w(r) * scale_t(1, b)) * real(acc(1, r), real32)
            else
              do t = 1, n_tc, TOKEN_LANES
                do i = t, t + TOKEN_LANES - 1
                  sumf(i, r) = sumf(i, r) + (d_w(r) * scale_t(i, b)) * real(acc(i, r), real32)
                end do
              end do
            end if
          end do
        end do
        do r = 1, rows
          do tc = 1, n_tc
            y(jb * ROW_BLOCK + r, t0 + tc - 1) = sumf(tc, r)
          end do
        end do
      end do
    end do
  end subroutine ft_matmul_lowbit_dc

  !> The batched kernel for IQ4_NL and Q5_1, with the bits of ft_matvec_lowbit.
  pure subroutine ft_matmul_smallblock_dc(y, qtype, w_raw, n_in, n_out, is_le, act_sc, act_q, nb)
    real(real32), contiguous, intent(out) :: y(:, :)
    integer, intent(in) :: qtype, n_in, n_out, nb
    integer(int8), contiguous, intent(in) :: w_raw(:), act_q(:, :)
    logical, intent(in) :: is_le
    real(real32), contiguous, intent(in) :: act_sc(:, :)
    integer(int16) :: val(FT_QK4_NL)
    integer(int32) :: s, total
    integer(int64) :: off
    real(real32) :: sumf(FT_PREFILL_TBLK), d_w, m_w
    integer :: j, b, t

    do concurrent (j = 1:n_out) default(none) &
        shared(y, qtype, w_raw, n_in, is_le, act_sc, act_q, nb) &
        local(val, s, total, off, sumf, d_w, m_w, b, t)
      off = int(j - 1, int64) * int(n_in / FT_QK4_NL, int64) * lowbit_bytes(qtype) + 1_int64
      sumf(1:nb) = 0.0_real32
      do b = 0, n_in / FT_QK4_NL - 1
        call small_unpack(qtype, w_raw, off, is_le, d_w, m_w, val)
        do t = 1, nb
          call small_dot(val, act_q(b * FT_QK4_NL + 1:(b + 1) * FT_QK4_NL, t), s, total)
          sumf(t) = sumf(t) + small_term(qtype, d_w, m_w, act_sc(b + 1, t), s, total)
        end do
        off = off + lowbit_bytes(qtype)
      end do
      do t = 1, nb
        y(j, t) = sumf(t)
      end do
    end do
  end subroutine ft_matmul_smallblock_dc

  ! ============================================================================
  ! Wave 15: L1-Hot Operator Fusion (RMSNorm+Quant, RoPE+KV-Store)
  ! ============================================================================

  !> Wave 15 operator fusion: fused RMSNorm + Q8_0 activation quantization in one
  !> L1-hot pass (writes both xb and act_sc/act_q; 100% T0 bit-identical to
  !> separate ft_rmsnorm_f32_ref + ft_quantize_q8_0_ref).
  pure subroutine ft_rmsnorm_quant_q8_0(xb, x, w, n, eps, act_sc, act_q)
    real(real32), contiguous, intent(out) :: xb(:), act_sc(:)
    real(real32), contiguous, intent(in) :: x(:), w(:)
    integer, intent(in) :: n
    real(real32), intent(in) :: eps
    integer(int8), contiguous, intent(out) :: act_q(:)
    real(real64) :: ss
    real(real32) :: sq, inv_rms, amax, d, id, v(FT_QK8_0)
    integer :: i, b, n_blk, base, qv

    if (n <= 0) return
    ss = 0.0_real64
    do i = 1, n
      sq = x(i) * x(i)
      ss = ss + real(sq, real64)
    end do
    inv_rms = 1.0_real32 / sqrt(real(ss / real(n, real64), real32) + eps)

    n_blk = n / FT_QK8_0
    do b = 1, n_blk
      base = (b - 1) * FT_QK8_0
      amax = 0.0_real32
      do i = 1, FT_QK8_0
        v(i) = (x(base + i) * inv_rms) * w(base + i)
        xb(base + i) = v(i)
        if (abs(v(i)) > amax) amax = abs(v(i))
      end do
      d = amax / 127.0_real32
      act_sc(b) = ft_f16_bits_to_f32_dc(ft_f32_to_f16_bits(d))
      if (d > tiny(1.0_real32) .and. ieee_is_finite(d)) then
        id = 1.0_real32 / d
        do i = 1, FT_QK8_0
          if (ieee_is_finite(v(i))) then
            qv = max(-127, min(127, nint(v(i) * id)))
          else
            qv = 0
          end if
          act_q(base + i) = int(qv, int8)
        end do
      else
        act_sc(b) = 0.0_real32
        act_q(base + 1:base + FT_QK8_0) = 0_int8
      end if
    end do
  end subroutine ft_rmsnorm_quant_q8_0

  !> Wave 15 operator fusion: fused RMSNorm + Q8_K activation quantization in one
  !> L1-hot pass (writes xb, act_sc, act_q, act_bs; 100% T0 bit-identical to
  !> separate ft_rmsnorm_f32_ref + ft_quantize_q8_k_ref).
  pure subroutine ft_rmsnorm_quant_q8_k(xb, x, w, n, eps, act_sc, act_q, act_bs)
    real(real32), contiguous, intent(out) :: xb(:), act_sc(:)
    real(real32), contiguous, intent(in) :: x(:), w(:)
    integer, intent(in) :: n
    real(real32), intent(in) :: eps
    integer(int8), contiguous, intent(out) :: act_q(:)
    integer(int32), contiguous, intent(out) :: act_bs(:)
    real(real64) :: ss
    real(real32) :: sq, inv_rms, amax, max_val
    integer :: i, b, n_sb, base, bs_base

    if (n <= 0) return
    ss = 0.0_real64
    do i = 1, n
      sq = x(i) * x(i)
      ss = ss + real(sq, real64)
    end do
    inv_rms = 1.0_real32 / sqrt(real(ss / real(n, real64), real32) + eps)

    n_sb = n / FT_QK_K
    do b = 1, n_sb
      base = (b - 1) * FT_QK_K
      max_val = 0.0_real32
      amax = 0.0_real32
      do i = 1, FT_QK_K
        xb(base + i) = (x(base + i) * inv_rms) * w(base + i)
        if (abs(xb(base + i)) > amax) then
          amax = abs(xb(base + i))
          max_val = xb(base + i)
        end if
      end do
      bs_base = (b - 1) * 16
      call ft_quantize_q8_k_block(xb(base+1:base+FT_QK_K), max_val, act_sc(b), &
                                  act_q(base+1:base+FT_QK_K), act_bs(bs_base+1:bs_base+16))
    end do
  end subroutine ft_rmsnorm_quant_q8_k

  !> Wave 15 operator fusion: apply RoPE (NeoX or Normal) to K and store both K
  !> and V directly into F32 KV cache in a single fused pass (T0 bit-identical).
  pure subroutine ft_rope_kv_store_f32(k_vec, v_vec, k_dst, v_dst, n_kv_heads, d_h, &
                                       n_rot, is_neox, use_rope, cs, sn)
    real(real32), contiguous, intent(inout) :: k_vec(:)
    real(real32), contiguous, intent(in) :: v_vec(:), cs(:), sn(:)
    real(real32), contiguous, intent(out) :: k_dst(:, :), v_dst(:, :)
    integer, intent(in) :: n_kv_heads, d_h, n_rot
    logical, intent(in) :: is_neox, use_rope
    integer :: kv_h, base, p, half_rot, c
    real(real32) :: k0, k1, r0, r1

    half_rot = n_rot / 2
    do kv_h = 1, n_kv_heads
      base = (kv_h - 1) * d_h
      if (use_rope .and. is_neox) then
        do p = 1, half_rot
          k0 = k_vec(base + p)
          k1 = k_vec(base + p + half_rot)
          r0 = k0 * cs(p) - k1 * sn(p)
          r1 = k0 * sn(p) + k1 * cs(p)
          k_vec(base + p) = r0
          k_vec(base + p + half_rot) = r1
          k_dst(p, kv_h) = r0
          k_dst(p + half_rot, kv_h) = r1
          v_dst(p, kv_h) = v_vec(base + p)
          v_dst(p + half_rot, kv_h) = v_vec(base + p + half_rot)
        end do
        do c = n_rot + 1, d_h
          k_dst(c, kv_h) = k_vec(base + c)
          v_dst(c, kv_h) = v_vec(base + c)
        end do
      else if (use_rope) then
        do p = 1, half_rot
          k0 = k_vec(base + 2 * p - 1)
          k1 = k_vec(base + 2 * p)
          r0 = k0 * cs(p) - k1 * sn(p)
          r1 = k0 * sn(p) + k1 * cs(p)
          k_vec(base + 2 * p - 1) = r0
          k_vec(base + 2 * p) = r1
          k_dst(2 * p - 1, kv_h) = r0
          k_dst(2 * p, kv_h) = r1
          v_dst(2 * p - 1, kv_h) = v_vec(base + 2 * p - 1)
          v_dst(2 * p, kv_h) = v_vec(base + 2 * p)
        end do
        do c = n_rot + 1, d_h
          k_dst(c, kv_h) = k_vec(base + c)
          v_dst(c, kv_h) = v_vec(base + c)
        end do
      else
        do c = 1, d_h
          k_dst(c, kv_h) = k_vec(base + c)
          v_dst(c, kv_h) = v_vec(base + c)
        end do
      end if
    end do
  end subroutine ft_rope_kv_store_f32

  pure integer(int16) function u16_bits_to_i16(u) result(res)
    integer(int32), intent(in) :: u
    if (u >= 32768_int32) then
      res = int(u - 65536_int32, int16)
    else
      res = int(u, int16)
    end if
  end function u16_bits_to_i16

  !> Wave 15 operator fusion: apply RoPE (NeoX or Normal) to K and store both K
  !> and V directly into F16 KV cache in a single fused pass (T0 bit-identical).
  pure subroutine ft_rope_kv_store_f16(k_vec, v_vec, k_dst, v_dst, n_kv_heads, d_h, &
                                       n_rot, is_neox, use_rope, cs, sn)
    real(real32), contiguous, intent(inout) :: k_vec(:)
    real(real32), contiguous, intent(in) :: v_vec(:), cs(:), sn(:)
    integer(int16), contiguous, intent(out) :: k_dst(:, :), v_dst(:, :)
    integer, intent(in) :: n_kv_heads, d_h, n_rot
    logical, intent(in) :: is_neox, use_rope
    integer :: kv_h, base, p, half_rot, c
    real(real32) :: k0, k1, r0, r1

    half_rot = n_rot / 2
    do kv_h = 1, n_kv_heads
      base = (kv_h - 1) * d_h
      if (use_rope .and. is_neox) then
        do p = 1, half_rot
          k0 = k_vec(base + p)
          k1 = k_vec(base + p + half_rot)
          r0 = k0 * cs(p) - k1 * sn(p)
          r1 = k0 * sn(p) + k1 * cs(p)
          k_vec(base + p) = r0
          k_vec(base + p + half_rot) = r1
          k_dst(p, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(r0))
          k_dst(p + half_rot, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(r1))
          v_dst(p, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + p)))
          v_dst(p + half_rot, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + p + half_rot)))
        end do
        do c = n_rot + 1, d_h
          k_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(k_vec(base + c)))
          v_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + c)))
        end do
      else if (use_rope) then
        do p = 1, half_rot
          k0 = k_vec(base + 2 * p - 1)
          k1 = k_vec(base + 2 * p)
          r0 = k0 * cs(p) - k1 * sn(p)
          r1 = k0 * sn(p) + k1 * cs(p)
          k_vec(base + 2 * p - 1) = r0
          k_vec(base + 2 * p) = r1
          k_dst(2 * p - 1, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(r0))
          k_dst(2 * p, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(r1))
          v_dst(2 * p - 1, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + 2 * p - 1)))
          v_dst(2 * p, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + 2 * p)))
        end do
        do c = n_rot + 1, d_h
          k_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(k_vec(base + c)))
          v_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + c)))
        end do
      else
        do c = 1, d_h
          k_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(k_vec(base + c)))
          v_dst(c, kv_h) = u16_bits_to_i16(ft_f32_to_f16_bits(v_vec(base + c)))
        end do
      end if
    end do
  end subroutine ft_rope_kv_store_f16

end module ft_kernels_par

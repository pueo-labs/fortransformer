!> Wave 7 offline tests for K-quants (Q4_K, Q5_K, Q6_K) and Q8_K activation quant:
!>   1. Q8_K ties-to-even (ieee_rint) exact .5 boundary test (contrasting with Q8_0 nint),
!>      signed extreme x_m convention, and 16-group bsums exactness.
!>   2. Q4_K, Q5_K, Q6_K decoders and fused 8-lane K6 integer dots (Issue #21 float-step
!>      order) vs independent real64 dequantized dot products on 512-element rows.
!>   3. Q6_K extreme signed scales (-128 and +127) and trailing scale d at byte +208.
!>   4. End-to-end mixed Q4_K_M-style (Q4_K + Q6_K) and Q5_K Llama GGUF models
!>      (LE == BE, decode-after-prefill == full re-eval, F32 vs Q6_K/Q5_K/Q4_K accuracy).
program test_kquants
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG
  use ft_f16, only: ft_f16_encode_bytes
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K
  use ft_kquants_ref, only: FT_QK_K, FT_Q4_K_BYTES, FT_Q5_K_BYTES, FT_Q6_K_BYTES, &
                            ft_quantize_q8_k_ref, &
                            ft_dequant_q4_k_row_ref, ft_dequant_q5_k_row_ref, &
                            ft_dequant_q6_k_row_ref, &
                            ft_pack_q4_k_block_ref, ft_pack_q5_k_block_ref, &
                            ft_pack_q6_k_block_ref, &
                            ft_vec_dot_q4_k_q8_k_ref, ft_vec_dot_q5_k_q8_k_ref, &
                            ft_vec_dot_q6_k_q8_k_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_forward_token_ref, ft_prefill_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_llama_quant_gguf
  implicit none

  call test_q8_k_ties_to_even_and_bsums()
  call test_q8_k_rounding_boundaries()
  call test_kquant_dots_vs_dequant_f64()
  call test_q6_k_extreme_signed_scales()
  call test_q4_k_m_and_q5_k_end_to_end()
  call test_kquant_security_bounds()

  print '(a)', "test_kquants: all Wave 7 Q4_K, Q5_K, Q6_K and Q8_K checks passed"

contains

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  !> K5 Q8_K: verify ieee_rint ties-to-even on exact .5 values, signed x_m, and bsums.
  subroutine test_q8_k_ties_to_even_and_bsums()
    real(real32) :: x(256), sc(1)
    integer(int8) :: q(256)
    integer(int32) :: bs(16), ref_sum
    integer :: g, j

    ! x_m = -127.0 -> iscale = -127 / (-127) = +1.0 exact, d = +1.0 exact!
    x = 0.0_real32
    x(1) = -127.0_real32
    x(2) =  2.5_real32   ! ties-to-even -> +2 (unlike Q8_0 nint -> +3!)
    x(3) =  3.5_real32   ! ties-to-even -> +4
    x(4) = -2.5_real32   ! ties-to-even -> -2
    x(5) = -3.5_real32   ! ties-to-even -> -4
    x(6) =  0.5_real32   ! ties-to-even ->  0
    x(7) = -0.5_real32   ! ties-to-even ->  0
    call ft_quantize_q8_k_ref(x, 256, sc, q, bs)

    if (transfer(sc(1), 0_int32) /= transfer(1.0_real32, 0_int32)) error stop "FAIL: Q8_K scale"
    if (q(1) /= -127_int8) error stop "FAIL: Q8_K x_m=-127"
    if (q(2) /=  2_int8)   error stop "FAIL: Q8_K +2.5 must tie-to-even -> 2"
    if (q(3) /=  4_int8)   error stop "FAIL: Q8_K +3.5 must tie-to-even -> 4"
    if (q(4) /= -2_int8)   error stop "FAIL: Q8_K -2.5 must tie-to-even -> -2"
    if (q(5) /= -4_int8)   error stop "FAIL: Q8_K -3.5 must tie-to-even -> -4"
    if (q(6) /=  0_int8)   error stop "FAIL: Q8_K +0.5 must tie-to-even -> 0"
    if (q(7) /=  0_int8)   error stop "FAIL: Q8_K -0.5 must tie-to-even -> 0"

    do g = 1, 16
      ref_sum = 0_int32
      do j = 1, 16
        ref_sum = ref_sum + int(q((g - 1) * 16 + j), int32)
      end do
      if (bs(g) /= ref_sum) error stop "FAIL: Q8_K bsums mismatch"
    end do

    ! Positive extreme x_m = +127.0 -> iscale = -1.0, d = -1.0, q(1) = -127
    x = 0.0_real32
    x(1) = 127.0_real32
    x(2) = -10.0_real32
    call ft_quantize_q8_k_ref(x, 256, sc, q, bs)
    if (transfer(sc(1), 0_int32) /= transfer(-1.0_real32, 0_int32)) error stop "FAIL: Q8_K signed d=-1"
    if (q(1) /= -127_int8 .or. q(2) /= 10_int8) error stop "FAIL: Q8_K sign convention"
  end subroutine test_q8_k_ties_to_even_and_bsums

  ! Compare against the original IEEE intrinsic, independent of either production path.
  subroutine test_q8_k_rounding_boundaries()
    use, intrinsic :: ieee_arithmetic, only: ieee_rint
    use, intrinsic :: ieee_exceptions, only: ieee_overflow, ieee_get_flag, ieee_set_flag
    real(real32) :: x(FT_QK_K), sc(1), midpoint, inv, cutoff, scaled
    integer(int8) :: q(FT_QK_K)
    integer(int32) :: bs(16), expected(FT_QK_K)
    integer :: side, k, g, trial
    logical :: raised

    do trial = 1, 5
      select case (trial)
      case (1:3)
        x(1) = -127.0_real32
        side = trial - 2
        do k = 2, FT_QK_K
          midpoint = real(k - 129, real32) + 0.5_real32
          x(k) = midpoint
          if (side /= 0) x(k) = nearest(midpoint, real(side,real32))
        end do
        x(FT_QK_K) = 127.0_real32
      case (4:5)
        do k = 1, FT_QK_K
          x(k) = real(mod(113*k, 317) - 158,real32) / 51.0_real32
        end do
        x(1) = merge(3.7_real32, -4.625_real32, trial == 4)
      end select
      inv = -127.0_real32 / x(1)
      call ft_quantize_q8_k_ref(x, FT_QK_K, sc, q, bs)
      if (transfer(sc(1),0_int32) /= transfer(1.0_real32/inv,0_int32)) error stop "Q8_K signed scale"
      do k = 1, FT_QK_K
        scaled = inv * x(k)
        expected(k) = int(ieee_rint(scaled),int32)
      end do
      if (any(int(q,int32) /= expected)) error stop "Q8_K IEEE rounding mismatch"
      do g = 1, 16
        if (bs(g) /= sum(expected(16*g-15:16*g))) error stop "Q8_K rounded group sum"
      end do
    end do

    ! Exactly 2**128 cannot be represented. One step above the cutoff
    ! has a representable reciprocal and must retain the signed extreme.
    cutoff = 31.75_real32 * tiny(1.0_real32)
    call ieee_set_flag(ieee_overflow, .false.)
    x = cutoff
    call ft_quantize_q8_k_ref(x, FT_QK_K, sc, q, bs)
    if (transfer(sc(1),0_int32) /= 0 .or. any(q /= 0) .or. any(bs /= 0)) error stop "Q8_K scale overflow guard"
    x = nearest(cutoff, 1.0_real32)
    call ft_quantize_q8_k_ref(x, FT_QK_K, sc, q, bs)
    call ieee_get_flag(ieee_overflow, raised)
    if (raised .or. sc(1) >= 0.0_real32 .or. any(q /= -127_int8)) error stop "Q8_K finite boundary"
  end subroutine test_q8_k_rounding_boundaries

  !> Verify Q4_K, Q5_K, and Q6_K fused 8-lane K6 dots match independent real64
  !> dequantized dot products on 512-element (2-superblock) rows, LE == BE.
  subroutine test_kquant_dots_vs_dequant_f64()
    integer, parameter :: N = 512
    real(real32) :: w_f32(N), a_f32(N), w_dec(N), a_sc(2), dot_le, dot_be
    integer(int8) :: a_q(N)
    integer(int32) :: a_bs(32)
    integer(int8) :: r4_le(2 * FT_Q4_K_BYTES), r4_be(2 * FT_Q4_K_BYTES)
    integer(int8) :: r5_le(2 * FT_Q5_K_BYTES), r5_be(2 * FT_Q5_K_BYTES)
    integer(int8) :: r6_le(2 * FT_Q6_K_BYTES), r6_be(2 * FT_Q6_K_BYTES)
    real(real64) :: ref_dot, a_dec, rms4, rms5, rms6
    integer :: i, sb

    do i = 1, N
      w_f32(i) = sin(real(i * 13, real32)) * 1.25_real32 - 0.15_real32
      a_f32(i) = cos(real(i * 7, real32)) * 0.90_real32 + 0.10_real32
    end do
    call ft_quantize_q8_k_ref(a_f32, N, a_sc, a_q, a_bs)

    do sb = 0, 1
      call ft_pack_q4_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r4_le, &
                                  int(sb * FT_Q4_K_BYTES + 1, int64), .true.)
      call ft_pack_q4_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r4_be, &
                                  int(sb * FT_Q4_K_BYTES + 1, int64), .false.)
      call ft_pack_q5_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r5_le, &
                                  int(sb * FT_Q5_K_BYTES + 1, int64), .true.)
      call ft_pack_q5_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r5_be, &
                                  int(sb * FT_Q5_K_BYTES + 1, int64), .false.)
      call ft_pack_q6_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r6_le, &
                                  int(sb * FT_Q6_K_BYTES + 1, int64), .true.)
      call ft_pack_q6_k_block_ref(w_f32(sb * FT_QK_K + 1:(sb + 1) * FT_QK_K), r6_be, &
                                  int(sb * FT_Q6_K_BYTES + 1, int64), .false.)
    end do

    ! Q4_K
    call ft_dequant_q4_k_row_ref(w_dec, r4_le, 1_int64, N, .true.)
    rms4 = 0.0_real64
    ref_dot = 0.0_real64
    do i = 1, N
      rms4 = rms4 + (real(w_dec(i), real64) - real(w_f32(i), real64))**2
      a_dec = real(a_sc(ishft(i - 1, -8) + 1), real64) * real(int(a_q(i), int32), real64)
      ref_dot = ref_dot + real(w_dec(i), real64) * a_dec
    end do
    rms4 = sqrt(rms4 / real(N, real64))
    dot_le = ft_vec_dot_q4_k_q8_k_ref(r4_le, 1_int64, a_sc, a_q, a_bs, N, .true.)
    dot_be = ft_vec_dot_q4_k_q8_k_ref(r4_be, 1_int64, a_sc, a_q, a_bs, N, .false.)
    if (transfer(dot_le, 0_int32) /= transfer(dot_be, 0_int32)) error stop "FAIL: Q4_K LE != BE"
    if (abs(real(dot_le, real64) - ref_dot) > 1.0e-4_real64) error stop "FAIL: Q4_K dot vs dequant f64"

    ! Q5_K
    call ft_dequant_q5_k_row_ref(w_dec, r5_le, 1_int64, N, .true.)
    rms5 = 0.0_real64
    ref_dot = 0.0_real64
    do i = 1, N
      rms5 = rms5 + (real(w_dec(i), real64) - real(w_f32(i), real64))**2
      a_dec = real(a_sc(ishft(i - 1, -8) + 1), real64) * real(int(a_q(i), int32), real64)
      ref_dot = ref_dot + real(w_dec(i), real64) * a_dec
    end do
    rms5 = sqrt(rms5 / real(N, real64))
    dot_le = ft_vec_dot_q5_k_q8_k_ref(r5_le, 1_int64, a_sc, a_q, a_bs, N, .true.)
    dot_be = ft_vec_dot_q5_k_q8_k_ref(r5_be, 1_int64, a_sc, a_q, a_bs, N, .false.)
    if (transfer(dot_le, 0_int32) /= transfer(dot_be, 0_int32)) error stop "FAIL: Q5_K LE != BE"
    if (abs(real(dot_le, real64) - ref_dot) > 1.0e-4_real64) error stop "FAIL: Q5_K dot vs dequant f64"

    ! Q6_K
    call ft_dequant_q6_k_row_ref(w_dec, r6_le, 1_int64, N, .true.)
    rms6 = 0.0_real64
    ref_dot = 0.0_real64
    do i = 1, N
      rms6 = rms6 + (real(w_dec(i), real64) - real(w_f32(i), real64))**2
      a_dec = real(a_sc(ishft(i - 1, -8) + 1), real64) * real(int(a_q(i), int32), real64)
      ref_dot = ref_dot + real(w_dec(i), real64) * a_dec
    end do
    rms6 = sqrt(rms6 / real(N, real64))
    dot_le = ft_vec_dot_q6_k_q8_k_ref(r6_le, 1_int64, a_sc, a_q, N, .true.)
    dot_be = ft_vec_dot_q6_k_q8_k_ref(r6_be, 1_int64, a_sc, a_q, N, .false.)
    if (transfer(dot_le, 0_int32) /= transfer(dot_be, 0_int32)) error stop "FAIL: Q6_K LE != BE"
    if (abs(real(dot_le, real64) - ref_dot) > 1.0e-4_real64) error stop "FAIL: Q6_K dot vs dequant f64"

    print '(a,es10.3,a,es10.3,a,es10.3)', "K-quant weight recon RMS: Q4_K=", rms4, &
      "   Q5_K=", rms5, "   Q6_K=", rms6
    if (.not. (rms6 < 0.65_real64 * rms5 .and. rms5 < 0.65_real64 * rms4)) then
      error stop "FAIL: K-quant 6 dB/bit reconstruction RMS law"
    end if
  end subroutine test_kquant_dots_vs_dequant_f64

  !> Verify Q6_K extreme signed scales (-128 and +127), worst-case 8-lane int32
  !> exactness (128 * 32 * 127 * 32 = 16,646,144 < 2**24 per lane), trailing scale
  !> d at byte +208, and Q8_K non-finite activation hardening.
  subroutine test_q6_k_extreme_signed_scales()
    integer(int8) :: blk(FT_Q6_K_BYTES), aq(FT_QK_K)
    real(real32) :: dec(FT_QK_K), asc(1), x_nan(FT_QK_K), dot_val
    integer(int32) :: abs_s(16)

    ! All ql=0, qh=0 -> every q = 0 - 32 = -32; all scales = -128; trailing d = 1.0
    blk = 0_int8
    blk(193:208) = -127_int8 - 1_int8
    call ft_f16_encode_bytes(1.0_real32, blk, 209_int64, .true.)
    call ft_dequant_q6_k_row_ref(dec, blk, 1_int64, FT_QK_K, .true.)
    ! d * (-128) * (-32) = +4096.0 exact for every element!
    if (any(abs(dec - 4096.0_real32) > 0.0_real32)) error stop "FAIL: Q6_K sc=-128 decode"

    ! Worst-case Q6_K x Q8_K dot: every lane sums 32 * (-128)*(-32)*(+127) = 16,646,144 (exact!)
    ! Total across 8 lanes = 8 * 16,646,144 = 133,169,152 (exact in binary32 since 8 * exact)
    asc(1) = 1.0_real32
    aq = 127_int8
    dot_val = ft_vec_dot_q6_k_q8_k_ref(blk, 1_int64, asc, aq, FT_QK_K, .true.)
    if (abs(real(dot_val, real64) - 133169152.0_real64) > 0.0_real64) then
      error stop "FAIL: Q6_K worst-case -128*32*127 exactness"
    end if

    ! Positive extreme scale +127
    blk(193:208) = 127_int8
    call ft_dequant_q6_k_row_ref(dec, blk, 1_int64, FT_QK_K, .true.)
    if (any(abs(dec + 4064.0_real32) > 0.0_real32)) error stop "FAIL: Q6_K sc=+127 decode"

    ! Security hardening: NaN activation block must yield zero scale and finite quants
    x_nan = 0.0_real32
    x_nan(5) = ieee_value(0.0_real32, ieee_quiet_nan)
    x_nan(10) = 2.0_real32
    call ft_quantize_q8_k_ref(x_nan, FT_QK_K, asc, aq, abs_s)
    if (.not. ieee_is_finite(asc(1))) error stop "FAIL: Q8_K NaN non-finite scale"
    if (aq(5) /= 0_int8) error stop "FAIL: Q8_K NaN lane must zero"
  end subroutine test_q6_k_extreme_signed_scales

  !> End-to-end mixed Q4_K_M (Q4_K + Q6_K), Q5_K, and Q6_K Llama GGUF models (d=256).
  subroutine test_q4_k_m_and_q5_k_end_to_end()
    character(len=*), parameter :: P_F32  = "ft_tmp_w7_f32.gguf"
    character(len=*), parameter :: P_Q4KM = "ft_tmp_w7_q4km_le.gguf"
    character(len=*), parameter :: P_Q4KB = "ft_tmp_w7_q4km_be.gguf"
    character(len=*), parameter :: P_Q5K  = "ft_tmp_w7_q5k.gguf"
    character(len=*), parameter :: P_Q6K  = "ft_tmp_w7_q6k.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m32, m4l, m4b, m5, m6
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    real(real32), allocatable :: l32(:), l4(:), l5(:), l6(:)
    integer(int32) :: prompt(3)
    real(real64) :: d4, d5, d6, r4, r5, r6
    integer :: i

    call ft_gen_synthetic_llama_f32_gguf(P_F32, 1, 256, 8, 4, 256, 16, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_Q4KM, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_Q4KB, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .false., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_Q5K, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_Q6K, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, .true., .false., st)

    call ft_model_load(P_F32, m32, st);  if (.not. ft_is_ok(st)) error stop "FAIL: load F32"
    call ft_model_load(P_Q4KM, m4l, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q4_K_M LE"
    call ft_model_load(P_Q4KB, m4b, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q4_K_M BE"
    call ft_model_load(P_Q5K, m5, st);   if (.not. ft_is_ok(st)) error stop "FAIL: load Q5_K"
    call ft_model_load(P_Q6K, m6, st);   if (.not. ft_is_ok(st)) error stop "FAIL: load Q6_K"

    call ft_kv_cache_init(kv1, 1, 4, 32, 16, st)
    call ft_kv_cache_init(kv2, 1, 4, 32, 16, st)
    call ft_workspace_init(ws1, m32%hp, st)
    call ft_workspace_init(ws2, m32%hp, st)

    prompt = [1_int32, 271_int32, 276_int32]
    allocate (l32(m32%hp%n_vocab), l4(m32%hp%n_vocab), l5(m32%hp%n_vocab), l6(m32%hp%n_vocab))

    ! Single-token forward pass (pos=0, exact attention weight 1.0: pure matvec/SwiGLU SNR)
    call ft_kv_cache_reset(kv1); call ft_forward_token_ref(m32, kv1, ws1, prompt(1), 0, st); l32 = ws1%logits
    call ft_kv_cache_reset(kv1); call ft_forward_token_ref(m4l, kv1, ws1, prompt(1), 0, st); l4  = ws1%logits
    call ft_kv_cache_reset(kv1); call ft_forward_token_ref(m5,  kv1, ws1, prompt(1), 0, st); l5  = ws1%logits
    call ft_kv_cache_reset(kv1); call ft_forward_token_ref(m6,  kv1, ws1, prompt(1), 0, st); l6  = ws1%logits
    r4 = 0.0_real64; r5 = 0.0_real64; r6 = 0.0_real64
    do i = 1, m32%hp%n_vocab
      r4 = r4 + (real(l4(i), real64) - real(l32(i), real64))**2
      r5 = r5 + (real(l5(i), real64) - real(l32(i), real64))**2
      r6 = r6 + (real(l6(i), real64) - real(l32(i), real64))**2
    end do
    r4 = sqrt(r4 / real(m32%hp%n_vocab, real64))
    r5 = sqrt(r5 / real(m32%hp%n_vocab, real64))
    r6 = sqrt(r6 / real(m32%hp%n_vocab, real64))
    print '(a,es10.3,a,es10.3,a,es10.3)', "K-quants pos=0 RMS|dlogit|: Q4_K_M=", r4, &
      "   Q5_K=", r5, "   Q6_K=", r6
    if (.not. (r6 < r5 .and. r5 < r4 .and. r4 < 1.0_real64)) then
      error stop "FAIL: K-quant pos=0 RMS ordering Q6_K < Q5_K < Q4_K_M"
    end if

    ! Multi-token prefill + incremental decode check (LE inc == BE full bit-identical)
    call ft_kv_cache_reset(kv1)
    call ft_prefill_ref(m32, kv1, ws1, prompt, st)
    l32 = ws1%logits

    call ft_kv_cache_reset(kv1); call ft_kv_cache_reset(kv2)
    call ft_prefill_ref(m4l, kv1, ws1, prompt(1:2), st)
    call ft_forward_token_ref(m4l, kv1, ws1, prompt(3), 2, st)
    call ft_prefill_ref(m4b, kv2, ws2, prompt, st)
    do i = 1, m32%hp%n_vocab
      if (transfer(ws1%logits(i), 0_int32) /= transfer(ws2%logits(i), 0_int32)) then
        error stop "FAIL: Q4_K_M LE inc != BE full"
      end if
    end do
    l4 = ws1%logits

    call ft_kv_cache_reset(kv1); call ft_prefill_ref(m5, kv1, ws1, prompt, st); l5 = ws1%logits
    call ft_kv_cache_reset(kv1); call ft_prefill_ref(m6, kv1, ws1, prompt, st); l6 = ws1%logits

    d4 = 0.0_real64; d5 = 0.0_real64; d6 = 0.0_real64
    r4 = 0.0_real64; r5 = 0.0_real64; r6 = 0.0_real64
    do i = 1, m32%hp%n_vocab
      if (.not. (ieee_is_finite(l4(i)) .and. ieee_is_finite(l5(i)) .and. ieee_is_finite(l6(i)))) then
        error stop "FAIL: non-finite K-quant logits"
      end if
      d4 = max(d4, abs(real(l4(i), real64) - real(l32(i), real64)))
      d5 = max(d5, abs(real(l5(i), real64) - real(l32(i), real64)))
      d6 = max(d6, abs(real(l6(i), real64) - real(l32(i), real64)))
      r4 = r4 + (real(l4(i), real64) - real(l32(i), real64))**2
      r5 = r5 + (real(l5(i), real64) - real(l32(i), real64))**2
      r6 = r6 + (real(l6(i), real64) - real(l32(i), real64))**2
    end do
    r4 = sqrt(r4 / real(m32%hp%n_vocab, real64))
    r5 = sqrt(r5 / real(m32%hp%n_vocab, real64))
    r6 = sqrt(r6 / real(m32%hp%n_vocab, real64))
    print '(a,es10.3,a,es10.3,a,es10.3)', "K-quants pos=2 RMS|dlogit|: Q4_K_M=", r4, &
      "   Q5_K=", r5, "   Q6_K=", r6
    print '(a,es10.3,a,es10.3,a,es10.3)', "K-quants pos=2 max|dlogit|: Q4_K_M=", d4, &
      "   Q5_K=", d5, "   Q6_K=", d6
    if (.not. (r6 < r4 .and. d6 < d4 .and. d4 < 3.0_real64 .and. d5 < 3.0_real64)) then
      error stop "FAIL: K-quant pos=2 accuracy bounds"
    end if

    deallocate (l32, l4, l5, l6)
    call ft_workspace_free(ws1); call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1);  call ft_kv_cache_free(kv2)
    call ft_model_free(m32); call ft_model_free(m4l); call ft_model_free(m4b)
    call ft_model_free(m5);  call ft_model_free(m6)
    call remove_if_exists(P_F32);  call remove_if_exists(P_Q4KM); call remove_if_exists(P_Q4KB)
    call remove_if_exists(P_Q5K);  call remove_if_exists(P_Q6K)
  end subroutine test_q4_k_m_and_q5_k_end_to_end

  !> Security check: K-quant generator rejects non-multiple-of-256 dimensions cleanly.
  subroutine test_kquant_security_bounds()
    type(ft_status_t) :: st

    call ft_gen_synthetic_llama_quant_gguf("ft_tmp_bad_kquant.gguf", 1, 64, 4, 2, 128, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: K-quant non-256 dim must fail cleanly"
  end subroutine test_kquant_security_bounds

end program test_kquants

!> Wave 4 unit, property, security and end-to-end tests for Q8_0 and Q4_0
!> quantization (K2 decoders, K5 activation quantizer, K6 fused integer dots,
!> -128 corner, subnormal scale error, and quantized Llama GGUF inference, Issue #11).
program test_quant
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG
  use ft_bytes, only: ft_i8_from_u8, ft_encode_u32
  use ft_f16, only: ft_f16_encode_bytes
  use ft_gguf, only: GGML_TYPE_Q8_0, GGML_TYPE_Q4_0
  use ft_quant_ref, only: FT_Q8_0_BYTES, FT_Q4_0_BYTES, FT_Q5_0_BYTES, &
                          ft_dequant_q8_0_row_ref, ft_dequant_q4_0_row_ref, &
                          ft_dequant_q5_0_row_ref, &
                          ft_quantize_q8_0_ref, ft_quantize_q8_0_bytes_ref, &
                          ft_quantize_q4_0_bytes_ref, ft_quantize_q5_0_bytes_ref, &
                          ft_block_isum_q8_0_q8_0_ref, ft_block_isum_q4_0_q8_0_ref, &
                          ft_block_isum_q5_0_q8_0_ref, &
                          ft_vec_dot_q8_0_q8_0_ref, ft_vec_dot_q4_0_q8_0_ref, &
                          ft_vec_dot_q5_0_q8_0_ref
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_forward_token_ref, ft_prefill_ref, ft_generate_greedy_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_llama_quant_gguf
  implicit none

  call test_q8_0_ties_and_subnormal_scale()
  call test_q4_0_nibble_order()
  call test_q5_0_bit_layout_and_dot()
  call test_k6_exact_dots_and_neg128_corner()
  call test_end_to_end_quantized_models()

  print '(a)', "test_quant: all Wave 4 Q8_0/Q4_0/Q5_0 kernel and end-to-end checks passed"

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

  subroutine assert_bits_eq(a, b, msg)
    real(real32), intent(in) :: a, b
    character(len=*), intent(in) :: msg

    if (transfer(a, 0_int32) /= transfer(b, 0_int32)) then
      print '(a,a,a,es14.6,a,es14.6)', "FAIL (bits): ", msg, " got=", a, " exp=", b
      error stop 1
    end if
  end subroutine assert_bits_eq

  !> K5: exact .5 tie rule (nint / roundf, ties away from zero), zero block,
  !> normal-scale reconstruction bound <= 0.562*d, and subnormal-scale failure.
  subroutine test_q8_0_ties_and_subnormal_scale()
    real(real32) :: x(32), x_zero(32), x_sub(32), dec(32)
    real(real32) :: sc(1), sc_z(1), sc_s(1)
    integer(int8) :: q(32), qz(32), qs(32), raw(FT_Q8_0_BYTES)
    real(real64) :: d_exact, max_err, ratio
    integer :: k

    ! amax = 127.0 -> d = 1.0 exact, id = 1.0 exact -> exact .5 ties tested directly!
    x = 0.0_real32
    x(1) = 127.0_real32
    x(2) = 2.5_real32
    x(3) = -2.5_real32
    x(4) = 0.5_real32
    x(5) = -0.5_real32
    x(6) = 3.5_real32
    x(7) = -3.5_real32
    call ft_quantize_q8_0_ref(x, 32, sc, q)
    call assert_bits_eq(sc(1), 1.0_real32, "Q8_0 scale exact 1.0")
    if (q(1) /= 127_int8) error stop "FAIL: Q8_0 max element"
    if (q(2) /= 3_int8)   error stop "FAIL: Q8_0 +2.5 must tie away from zero to +3"
    if (q(3) /= -3_int8)  error stop "FAIL: Q8_0 -2.5 must tie away from zero to -3"
    if (q(4) /= 1_int8)   error stop "FAIL: Q8_0 +0.5 must tie away from zero to +1"
    if (q(5) /= -1_int8)  error stop "FAIL: Q8_0 -0.5 must tie away from zero to -1"
    if (q(6) /= 4_int8)   error stop "FAIL: Q8_0 +3.5 must tie away from zero to +4"
    if (q(7) /= -4_int8)  error stop "FAIL: Q8_0 -3.5 must tie away from zero to -4"

    ! Byte-level encode + decode round-trip
    call ft_quantize_q8_0_bytes_ref(x, 32, raw, 1_int64, .true.)
    call ft_dequant_q8_0_row_ref(dec, raw, 1_int64, 32, .true.)
    call assert_bits_eq(dec(2), 3.0_real32, "Q8_0 byte round-trip elem 2")
    call assert_bits_eq(dec(3), -3.0_real32, "Q8_0 byte round-trip elem 3")

    ! All-zero block
    x_zero = 0.0_real32
    call ft_quantize_q8_0_ref(x_zero, 32, sc_z, qz)
    call assert_bits_eq(sc_z(1), 0.0_real32, "Q8_0 zero block scale")
    if (any(qz /= 0_int8)) error stop "FAIL: Q8_0 zero block quants"

    ! Normal-scale reconstruction bound check: |x - d16*q| <= 0.5620117 * d
    do k = 1, 32
      x(k) = sin(real(k * 17, real32)) * 12.345_real32
    end do
    call ft_quantize_q8_0_ref(x, 32, sc, q)
    d_exact = real(maxval(abs(x)), real64) / 127.0_real64
    max_err = 0.0_real64
    do k = 1, 32
      max_err = max(max_err, abs(real(x(k), real64) - real(sc(1), real64) * real(int(q(k), int32), real64)))
    end do
    ratio = max_err / d_exact
    if (ratio > 0.5625_real64) error stop "FAIL: Q8_0 normal-scale bound exceeded"

    ! Subnormal binary16 scale block (d < 2^-14): bound 0.562 MUST fail (Issue #11)
    ! Choose amax so d = 1.5 * 2^-24 (subnormal halfway between 2^-24 and 2*2^-24 -> rounds to 2^-23)
    x_sub = 0.0_real32
    x_sub(1) = 127.0_real32 * scale(1.5_real32, -24)
    call ft_quantize_q8_0_ref(x_sub, 32, sc_s, qs)
    d_exact = real(x_sub(1), real64) / 127.0_real64
    max_err = abs(real(x_sub(1), real64) - real(sc_s(1), real64) * real(int(qs(1), int32), real64))
    ratio = max_err / d_exact
    if (.not. (ratio > 10.0_real64)) then
      print '(a,f10.4)', "FAIL: expected subnormal-scale ratio > 10, got=", ratio
      error stop 1
    end if
  end subroutine test_q8_0_ties_and_subnormal_scale

  !> K2: Verify exact Q4_0 nibble layout (low nibbles -> 1..16, high nibbles -> 17..32).
  subroutine test_q4_0_nibble_order()
    integer(int8) :: raw_le(FT_Q4_0_BYTES), raw_be(FT_Q4_0_BYTES)
    real(real32) :: out_le(32), out_be(32)
    integer :: j
    integer(int32) :: lo, hi, packed

    call ft_f16_encode_bytes(0.5_real32, raw_le, 1_int64, .true.)
    call ft_f16_encode_bytes(0.5_real32, raw_be, 1_int64, .false.)
    do j = 1, 16
      lo = int(j - 1, int32)       ! 0..15 -> -8..+7
      hi = int(16 - j, int32)      ! 15..0 -> +7..-8
      packed = ior(lo, ishft(hi, 4))
      raw_le(2 + j) = ft_i8_from_u8(packed)
      raw_be(2 + j) = ft_i8_from_u8(packed)
    end do

    call ft_dequant_q4_0_row_ref(out_le, raw_le, 1_int64, 32, .true.)
    call ft_dequant_q4_0_row_ref(out_be, raw_be, 1_int64, 32, .false.)

    do j = 1, 16
      call assert_bits_eq(out_le(j), 0.5_real32 * real(j - 9, real32), "Q4_0 low nibble")
      call assert_bits_eq(out_le(j + 16), 0.5_real32 * real(8 - j, real32), "Q4_0 high nibble")
      call assert_bits_eq(out_le(j), out_be(j), "Q4_0 LE == BE low")
      call assert_bits_eq(out_le(j + 16), out_be(j + 16), "Q4_0 LE == BE high")
    end do

    ! Q4_0 encode + decode preserves signed extreme value (-8 * d)
    out_le = 0.0_real32
    out_le(5) = -4.0_real32
    out_le(21) = 2.0_real32
    call ft_quantize_q4_0_bytes_ref(out_le, 32, raw_le, 1_int64, .true.)
    call ft_dequant_q4_0_row_ref(out_be, raw_le, 1_int64, 32, .true.)
    call assert_bits_eq(out_be(5), -4.0_real32, "Q4_0 extreme -4.0 exact round-trip")
    call assert_bits_eq(out_be(21), 2.0_real32, "Q4_0 +2.0 exact round-trip")
  end subroutine test_q4_0_nibble_order

  !> K2/K6: Verify exact Q5_0 5-bit layout (qh bit 0..15 -> elems 1..16, bit 16..31 -> 17..32),
  !> LE == BE decode, encode/decode round-trip, and exact T0 fused Q5_0 x Q8_0 dot product.
  subroutine test_q5_0_bit_layout_and_dot()
    integer(int8) :: raw_le(FT_Q5_0_BYTES), raw_be(FT_Q5_0_BYTES), act_q(32)
    real(real32) :: out_le(32), out_be(32), act_sc(1), got, expected
    integer :: j
    integer(int32) :: lo, hi, q0, q1, packed, isum, exp_isum
    integer(int64) :: qh

    call ft_f16_encode_bytes(0.25_real32, raw_le, 1_int64, .true.)
    call ft_f16_encode_bytes(0.25_real32, raw_be, 1_int64, .false.)
    qh = 0_int64
    exp_isum = 0_int32
    do j = 0, 15
      q0 = j          ! 0..15 -> signed -16..-1 (high bit 0)
      q1 = 16 + j     ! 16..31 -> signed 0..+15 (high bit 1, tests bit 31 too!)
      lo = iand(q0, 15_int32)
      hi = iand(q1, 15_int32)
      packed = ior(lo, ishft(hi, 4))
      raw_le(7 + j) = ft_i8_from_u8(packed)
      raw_be(7 + j) = ft_i8_from_u8(packed)
      qh = ior(qh, ishft(1_int64, j + 16))
      act_q(j + 1)  = 3_int8
      act_q(j + 17) = -2_int8
      exp_isum = exp_isum + (q0 - 16_int32) * 3_int32 + (q1 - 16_int32) * (-2_int32)
    end do
    call ft_encode_u32(qh, raw_le, 3_int64, .true.)
    call ft_encode_u32(qh, raw_be, 3_int64, .false.)

    call ft_dequant_q5_0_row_ref(out_le, raw_le, 1_int64, 32, .true.)
    call ft_dequant_q5_0_row_ref(out_be, raw_be, 1_int64, 32, .false.)
    do j = 1, 16
      call assert_bits_eq(out_le(j), 0.25_real32 * real(j - 17, real32), "Q5_0 low half")
      call assert_bits_eq(out_le(j + 16), 0.25_real32 * real(j - 1, real32), "Q5_0 high half")
      call assert_bits_eq(out_le(j), out_be(j), "Q5_0 LE == BE low")
      call assert_bits_eq(out_le(j + 16), out_be(j + 16), "Q5_0 LE == BE high")
    end do

    isum = ft_block_isum_q5_0_q8_0_ref(raw_le, 1_int64, act_q, 0, .true.)
    if (isum /= exp_isum) error stop "FAIL: Q5_0 exact integer block sum"
    act_sc(1) = 0.5_real32
    got = ft_vec_dot_q5_0_q8_0_ref(raw_le, 1_int64, act_sc, act_q, 32, .true.)
    expected = (0.25_real32 * 0.5_real32) * real(exp_isum, real32)
    call assert_bits_eq(got, expected, "Q5_0 fused dot")

    ! Encode + decode preserves extreme -16*d and +15*d
    out_le = 0.0_real32
    out_le(3)  = -8.0_real32
    out_le(32) = 7.5_real32
    call ft_quantize_q5_0_bytes_ref(out_le, 32, raw_le, 1_int64, .true.)
    call ft_dequant_q5_0_row_ref(out_be, raw_le, 1_int64, 32, .true.)
    call assert_bits_eq(out_be(3), -8.0_real32, "Q5_0 extreme -8.0 round-trip")
    call assert_bits_eq(out_be(32), 7.5_real32, "Q5_0 extreme +7.5 round-trip")
  end subroutine test_q5_0_bit_layout_and_dot

  !> K6: Exact T0 integer block sums, -128 * -128 corner (524,288), and exact float combine.
  subroutine test_k6_exact_dots_and_neg128_corner()
    integer(int8) :: w8(2 * FT_Q8_0_BYTES), w4(2 * FT_Q4_0_BYTES), act_q(64)
    real(real32) :: act_sc(2), got, expected
    integer(int32) :: isum1, isum2, neg128_i8
    integer :: k, j

    ! 1. Q8_0 -128 * -128 corner in block 1 + known mixed signs in block 2
    neg128_i8 = -127_int32 - 1_int32
    call ft_f16_encode_bytes(0.25_real32, w8, 1_int64, .true.)
    call ft_f16_encode_bytes(-0.5_real32, w8, int(FT_Q8_0_BYTES + 1, int64), .true.)
    act_sc = [0.5_real32, 0.25_real32]

    do k = 1, 32
      w8(2 + k) = int(neg128_i8, int8)
      act_q(k)  = int(neg128_i8, int8)
      w8(FT_Q8_0_BYTES + 2 + k) = int(k - 16, int8)
      act_q(32 + k) = 2_int8
    end do

    isum1 = ft_block_isum_q8_0_q8_0_ref(w8, 1_int64, act_q, 0)
    if (isum1 /= 524288_int32) error stop "FAIL: Q8_0 -128 * -128 block sum must equal 524288"
    ! sum_{k=1..32} (k - 16) = 16; * 2 = 32
    isum2 = ft_block_isum_q8_0_q8_0_ref(w8, int(FT_Q8_0_BYTES + 1, int64), act_q, 32)
    if (isum2 /= 32_int32) error stop "FAIL: Q8_0 block 2 integer sum must equal 32"

    got = ft_vec_dot_q8_0_q8_0_ref(w8, 1_int64, act_sc, act_q, 64, .true.)
    expected = real(524288_int32, real32) * (0.25_real32 * 0.5_real32) + &
               real(32_int32, real32) * (-0.5_real32 * 0.25_real32)
    call assert_bits_eq(got, expected, "Q8_0 fused 2-block dot")

    ! 2. Q4_0 x Q8_0 2-block exact dot
    call ft_f16_encode_bytes(0.5_real32, w4, 1_int64, .true.)
    call ft_f16_encode_bytes(0.25_real32, w4, int(FT_Q4_0_BYTES + 1, int64), .true.)
    do j = 1, 16
      ! Block 1: low=0 (-8), high=15 (+7); act_q(1..32) = -128 -> 16*(-8)*(-128) + 16*(7)*(-128) = +2048
      w4(2 + j) = ft_i8_from_u8(ior(0_int32, ishft(15_int32, 4)))
      ! Block 2: low=9 (+1), high=10 (+2); act_q(33..64) = 2 -> 16*1*2 + 16*2*2 = 96
      w4(FT_Q4_0_BYTES + 2 + j) = ft_i8_from_u8(ior(9_int32, ishft(10_int32, 4)))
    end do
    isum1 = ft_block_isum_q4_0_q8_0_ref(w4, 1_int64, act_q, 0)
    isum2 = ft_block_isum_q4_0_q8_0_ref(w4, int(FT_Q4_0_BYTES + 1, int64), act_q, 32)
    if (isum1 /= 2048_int32 .or. isum2 /= 96_int32) then
      error stop "FAIL: Q4_0 block integer sums"
    end if
    got = ft_vec_dot_q4_0_q8_0_ref(w4, 1_int64, act_sc, act_q, 64, .true.)
    expected = (real(2048_int32, real32) * 0.5_real32) * 0.5_real32 + &
               (real(96_int32, real32) * 0.25_real32) * 0.25_real32
    call assert_bits_eq(got, expected, "Q4_0 fused 2-block dot")
  end subroutine test_k6_exact_dots_and_neg128_corner

  !> End-to-end tests on synthetic Q8_0, Q4_0, and mixed Q4_0+Q8_0 Llama GGUFs:
  !> decode-after-prefill == full re-eval, LE == BE, 8:4 GQA == 8:8 dup KV,
  !> and F32 vs Q8_0 vs Q4_0 logit sanity check.
  subroutine test_end_to_end_quantized_models()
    character(len=*), parameter :: P_F32 = "ft_tmp_w4_f32.gguf"
    character(len=*), parameter :: P_Q8L = "ft_tmp_w4_q8_le.gguf"
    character(len=*), parameter :: P_Q8B = "ft_tmp_w4_q8_be.gguf"
    character(len=*), parameter :: P_Q4L = "ft_tmp_w4_q4_le.gguf"
    character(len=*), parameter :: P_Q4B = "ft_tmp_w4_q4_be.gguf"
    character(len=*), parameter :: P_Q4D = "ft_tmp_w4_q4_dup88.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m_f32, m_q8l, m_q8b, m_q4l, m_q4b, m_q4d
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    real(real32), allocatable :: log_f32(:), log_q8(:), log_q4(:)
    integer(int32), allocatable :: g1(:), g2(:)
    integer(int32) :: prompt(4)
    real(real64) :: max_q8, max_q4
    integer :: i

    call ft_gen_synthetic_llama_f32_gguf(P_F32, 2, 32, 8, 4, 64, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen F32 baseline"
    call ft_gen_synthetic_llama_quant_gguf(P_Q8L, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q8_0 LE"
    call ft_gen_synthetic_llama_quant_gguf(P_Q8B, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, .false., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q8_0 BE"
    ! Mixed Q4_0 weights + Q8_0 output.weight (mirrors stories15M Q4_0!)
    call ft_gen_synthetic_llama_quant_gguf(P_Q4L, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q4_0+Q8_0 LE"
    call ft_gen_synthetic_llama_quant_gguf(P_Q4B, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, .false., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q4_0+Q8_0 BE"
    call ft_gen_synthetic_llama_quant_gguf(P_Q4D, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, .true., .false., st, &
                                           expand_kv_g=2)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen Q4_0 dup 8:8"

    call ft_model_load(P_F32, m_f32, st); if (.not. ft_is_ok(st)) error stop "FAIL: load F32"
    call ft_model_load(P_Q8L, m_q8l, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q8L"
    call ft_model_load(P_Q8B, m_q8b, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q8B"
    call ft_model_load(P_Q4L, m_q4l, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q4L"
    call ft_model_load(P_Q4B, m_q4b, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q4B"
    call ft_model_load(P_Q4D, m_q4d, st); if (.not. ft_is_ok(st)) error stop "FAIL: load Q4D"

    call ft_kv_cache_init(kv1, 2, 4, 4, 32, st)
    call ft_kv_cache_init(kv2, 2, 4, 4, 32, st)
    call ft_workspace_init(ws1, m_f32%hp, st)
    call ft_workspace_init(ws2, m_f32%hp, st)

    prompt = [1_int32, 271_int32, 276_int32, 286_int32]

    ! F32 baseline logits
    call ft_prefill_ref(m_f32, kv1, ws1, prompt, st)
    allocate (log_f32(m_f32%hp%n_vocab), log_q8(m_f32%hp%n_vocab), log_q4(m_f32%hp%n_vocab))
    log_f32 = ws1%logits

    ! Q8_0 LE vs BE bit-identical + decode-after-prefill == full re-eval
    call ft_kv_cache_reset(kv1)
    call ft_kv_cache_reset(kv2)
    call ft_prefill_ref(m_q8l, kv1, ws1, prompt(1:3), st)
    call ft_forward_token_ref(m_q8l, kv1, ws1, prompt(4), 3, st)
    call ft_prefill_ref(m_q8b, kv2, ws2, prompt, st)
    do i = 1, m_f32%hp%n_vocab
      call assert_bits_eq(ws1%logits(i), ws2%logits(i), "Q8_0 inc LE == full BE")
    end do
    log_q8 = ws1%logits

    ! Q4_0+Q8_0 LE vs BE greedy & logits bit-identical
    call ft_kv_cache_reset(kv1)
    call ft_kv_cache_reset(kv2)
    call ft_generate_greedy_ref(m_q4l, kv1, ws1, prompt, 5, g1, st, stop_on_eos=.false.)
    call ft_generate_greedy_ref(m_q4b, kv2, ws2, prompt, 5, g2, st, stop_on_eos=.false.)
    if (any(g1 /= g2)) error stop "FAIL: Q4_0 LE vs BE greedy tokens differ"
    do i = 1, m_f32%hp%n_vocab
      call assert_bits_eq(ws1%logits(i), ws2%logits(i), "Q4_0 LE == BE logits")
    end do

    ! Q4_0 8:4 GQA vs 8:8 duplicated-KV bit-identical
    call ft_kv_cache_reset(kv1)
    call ft_prefill_ref(m_q4l, kv1, ws1, prompt, st)
    log_q4 = ws1%logits
    call ft_kv_cache_free(kv2)
    call ft_kv_cache_init(kv2, 2, 8, 4, 32, st)
    call ft_workspace_free(ws2)
    call ft_workspace_init(ws2, m_q4d%hp, st)
    call ft_prefill_ref(m_q4d, kv2, ws2, prompt, st)
    do i = 1, m_f32%hp%n_vocab
      call assert_bits_eq(log_q4(i), ws2%logits(i), "Q4_0 8:4 GQA == 8:8 dup KV")
    end do

    ! Sanity: Q8_0 closer to F32 than Q4_0, and both finite and bounded
    max_q8 = 0.0_real64
    max_q4 = 0.0_real64
    do i = 1, m_f32%hp%n_vocab
      if (.not. (ieee_is_finite(log_q8(i)) .and. ieee_is_finite(log_q4(i)))) then
        error stop "FAIL: non-finite quantized logits"
      end if
      max_q8 = max(max_q8, abs(real(log_q8(i), real64) - real(log_f32(i), real64)))
      max_q4 = max(max_q4, abs(real(log_q4(i), real64) - real(log_f32(i), real64)))
    end do
    print '(a,es10.3,a,es10.3)', "quantized vs F32 max|dlogit|: Q8_0=", max_q8, &
      "   Q4_0+Q8_0=", max_q4
    if (.not. (max_q8 < 0.25_real64 .and. max_q4 < 2.0_real64 .and. max_q8 < max_q4)) then
      error stop "FAIL: quantized vs F32 sanity ordering"
    end if

    ! Reject non-multiple-of-32 quantized model dimensions cleanly
    call ft_gen_synthetic_llama_quant_gguf("ft_tmp_bad_dim.gguf", 1, 16, 4, 2, 32, 16, &
                                           GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, .true., .false., st)
    if (st%code /= FT_ERR_INVALID_ARG) error stop "FAIL: non-multiple-of-32 quant dim must fail"

    deallocate (log_f32, log_q8, log_q4, g1, g2)
    call ft_workspace_free(ws1)
    call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1)
    call ft_kv_cache_free(kv2)
    call ft_model_free(m_f32)
    call ft_model_free(m_q8l)
    call ft_model_free(m_q8b)
    call ft_model_free(m_q4l)
    call ft_model_free(m_q4b)
    call ft_model_free(m_q4d)
    call remove_if_exists(P_F32)
    call remove_if_exists(P_Q8L)
    call remove_if_exists(P_Q8B)
    call remove_if_exists(P_Q4L)
    call remove_if_exists(P_Q4B)
    call remove_if_exists(P_Q4D)
  end subroutine test_end_to_end_quantized_models

end program test_quant

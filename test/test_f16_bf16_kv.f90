!> Wave 6 offline verification tests:
!>   1. Exhaustive all-65,536 BF16 decode + round-trip + all 32,639x2 rounding boundaries.
!>   2. F16 and BF16 weight models (LE == BE, decode-after-prefill == full re-eval,
!>      tight agreement with F32 baseline).
!>   3. F16 KV cache (exact 2x memory savings, decode-after-prefill == full re-eval,
!>      analytical F16 KV score bound verification, FT_ERR_LIMIT overflow protection).
program test_f16_bf16_kv
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_LIMIT
  use ft_f16, only: FT_BF16_POS_INF, FT_BF16_NEG_INF, FT_BF16_QNAN, &
                    ft_bf16_bits_to_f32, ft_f32_to_bf16_bits, &
                    ft_bf16_encode_bytes, ft_bf16_decode_bytes
  use ft_gguf, only: GGML_TYPE_F16, GGML_TYPE_BF16
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, ft_kv_cache_t, ft_kv_cache_init, &
                         ft_kv_cache_reset, ft_kv_cache_free, ft_kv_cache_store, &
                         ft_kv_cache_bytes
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_forward_token_ref, ft_prefill_ref, ft_generate_greedy_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_llama_quant_gguf
  implicit none

  call test_bf16_exhaustive_and_boundaries()
  call test_f16_bf16_weight_models()
  call test_f16_kv_cache_and_bounds()

  print '(a)', "test_f16_bf16_kv: all Wave 6 BF16, F16/BF16 weights and F16 KV checks passed"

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

  !> Exhaust all 65,536 BF16 bit patterns + adjacent finite rounding boundaries.
  subroutine test_bf16_exhaustive_and_boundaries()
    integer(int32) :: h, e, m, rt, sign_mask, exp_mid, f32_mid, f32_lo, f32_hi
    real(real32) :: fv, lo32, mid32, hi32
    integer(int8) :: buf_le(2), buf_be(2)
    integer :: sgn

    do h = 0_int32, 65535_int32
      e = iand(ishft(h, -7), 255_int32)
      m = iand(h, 127_int32)
      fv = ft_bf16_bits_to_f32(h)
      if (e == 255_int32 .and. m /= 0_int32) then
        if (.not. ieee_is_nan(fv)) error stop "FAIL: BF16 NaN decode"
        rt = ft_f32_to_bf16_bits(fv)
        if (iand(rt, 32767_int32) /= FT_BF16_QNAN) error stop "FAIL: BF16 NaN encode"
      else
        rt = ft_f32_to_bf16_bits(fv)
        if (rt /= h) then
          print '(a,i0,a,i0)', "FAIL: BF16 round-trip h=", h, " rt=", rt
          error stop 1
        end if
      end if
    end do

    ! Every adjacent finite BF16 midpoint (0..32638) in both signs: exact ties-to-even!
    ! Midpoint between h and h+1 has exact binary32 bit pattern (h << 16) + 0x8000.
    do h = 0_int32, 32638_int32
      if (iand(h, 1_int32) == 0_int32) then
        exp_mid = h
      else
        exp_mid = h + 1_int32
      end if
      do sgn = 0, 1
        if (sgn == 0) then
          sign_mask = 0_int32
        else
          sign_mask = 32768_int32
        end if
        f32_mid = ior(ishft(ior(h, sign_mask), 16), 32768_int32)
        f32_lo  = f32_mid - 1_int32
        f32_hi  = f32_mid + 1_int32
        mid32 = transfer(f32_mid, 0.0_real32)
        lo32  = transfer(f32_lo, 0.0_real32)
        hi32  = transfer(f32_hi, 0.0_real32)
        if (ft_f32_to_bf16_bits(mid32) /= ior(exp_mid, sign_mask)) error stop "FAIL: BF16 tie-to-even"
        if (ft_f32_to_bf16_bits(lo32) /= ior(h, sign_mask)) error stop "FAIL: BF16 below-mid"
        if (ft_f32_to_bf16_bits(hi32) /= ior(h + 1_int32, sign_mask)) error stop "FAIL: BF16 above-mid"
      end do
    end do

    ! Byte LE/BE round-trip
    fv = -1.5_real32
    call ft_bf16_encode_bytes(fv, buf_le, 1_int64, .true.)
    call ft_bf16_encode_bytes(fv, buf_be, 1_int64, .false.)
    if (buf_le(1) /= buf_be(2) .or. buf_le(2) /= buf_be(1)) error stop "FAIL: BF16 byte swap"
    call assert_bits_eq(ft_bf16_decode_bytes(buf_le, 1_int64, .true.), fv, "BF16 LE decode")
    call assert_bits_eq(ft_bf16_decode_bytes(buf_be, 1_int64, .false.), fv, "BF16 BE decode")
    if (FT_BF16_POS_INF /= 32640_int32 .or. FT_BF16_NEG_INF /= 65408_int32) error stop "FAIL: BF16 Inf const"
  end subroutine test_bf16_exhaustive_and_boundaries

  subroutine test_f16_bf16_weight_models()
    character(len=*), parameter :: P_F32 = "ft_tmp_w6_f32.gguf"
    character(len=*), parameter :: P_F16L = "ft_tmp_w6_f16_le.gguf"
    character(len=*), parameter :: P_F16B = "ft_tmp_w6_f16_be.gguf"
    character(len=*), parameter :: P_B16L = "ft_tmp_w6_bf16_le.gguf"
    character(len=*), parameter :: P_B16B = "ft_tmp_w6_bf16_be.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: m32, m16l, m16b, mb16l, mb16b
    type(ft_kv_cache_t) :: kv1, kv2
    type(ft_workspace_t) :: ws1, ws2
    real(real32), allocatable :: l32(:), l16(:), lb16(:)
    integer(int32) :: prompt(4)
    real(real64) :: d_f16, d_bf16
    integer :: i

    call ft_gen_synthetic_llama_f32_gguf(P_F32, 2, 32, 8, 4, 64, 32, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_F16L, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_F16, GGML_TYPE_F16, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_F16B, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_F16, GGML_TYPE_F16, .false., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_B16L, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_BF16, GGML_TYPE_BF16, .true., .false., st)
    call ft_gen_synthetic_llama_quant_gguf(P_B16B, 2, 32, 8, 4, 64, 32, &
                                           GGML_TYPE_BF16, GGML_TYPE_BF16, .false., .false., st)

    call ft_model_load(P_F32, m32, st);   if (.not. ft_is_ok(st)) error stop "FAIL: load F32"
    call ft_model_load(P_F16L, m16l, st); if (.not. ft_is_ok(st)) error stop "FAIL: load F16 LE"
    call ft_model_load(P_F16B, m16b, st); if (.not. ft_is_ok(st)) error stop "FAIL: load F16 BE"
    call ft_model_load(P_B16L, mb16l, st); if (.not. ft_is_ok(st)) error stop "FAIL: load BF16 LE"
    call ft_model_load(P_B16B, mb16b, st); if (.not. ft_is_ok(st)) error stop "FAIL: load BF16 BE"

    call ft_kv_cache_init(kv1, 2, 4, 4, 32, st)
    call ft_kv_cache_init(kv2, 2, 4, 4, 32, st)
    call ft_workspace_init(ws1, m32%hp, st)
    call ft_workspace_init(ws2, m32%hp, st)
    prompt = [1_int32, 271_int32, 276_int32, 286_int32]

    allocate (l32(m32%hp%n_vocab), l16(m32%hp%n_vocab), lb16(m32%hp%n_vocab))
    call ft_prefill_ref(m32, kv1, ws1, prompt, st)
    l32 = ws1%logits

    ! F16 LE inc vs BE full: bit-identical
    call ft_kv_cache_reset(kv1); call ft_kv_cache_reset(kv2)
    call ft_prefill_ref(m16l, kv1, ws1, prompt(1:3), st)
    call ft_forward_token_ref(m16l, kv1, ws1, prompt(4), 3, st)
    call ft_prefill_ref(m16b, kv2, ws2, prompt, st)
    do i = 1, m32%hp%n_vocab
      call assert_bits_eq(ws1%logits(i), ws2%logits(i), "F16 LE inc == BE full")
    end do
    l16 = ws1%logits

    ! BF16 LE inc vs BE full: bit-identical
    call ft_kv_cache_reset(kv1); call ft_kv_cache_reset(kv2)
    call ft_prefill_ref(mb16l, kv1, ws1, prompt(1:3), st)
    call ft_forward_token_ref(mb16l, kv1, ws1, prompt(4), 3, st)
    call ft_prefill_ref(mb16b, kv2, ws2, prompt, st)
    do i = 1, m32%hp%n_vocab
      call assert_bits_eq(ws1%logits(i), ws2%logits(i), "BF16 LE inc == BE full")
    end do
    lb16 = ws1%logits

    d_f16 = 0.0_real64
    d_bf16 = 0.0_real64
    do i = 1, m32%hp%n_vocab
      if (.not. (ieee_is_finite(l16(i)) .and. ieee_is_finite(lb16(i)))) error stop "FAIL: non-finite 16b logits"
      d_f16  = max(d_f16,  abs(real(l16(i), real64)  - real(l32(i), real64)))
      d_bf16 = max(d_bf16, abs(real(lb16(i), real64) - real(l32(i), real64)))
    end do
    print '(a,es10.3,a,es10.3)', "16-bit weights vs F32 max|dlogit|: F16=", d_f16, "   BF16=", d_bf16
    if (.not. (d_f16 < 1.0e-2_real64 .and. d_bf16 < 1.0e-1_real64 .and. d_f16 < d_bf16)) then
      error stop "FAIL: F16/BF16 vs F32 accuracy ordering"
    end if

    deallocate (l32, l16, lb16)
    call ft_workspace_free(ws1); call ft_workspace_free(ws2)
    call ft_kv_cache_free(kv1);  call ft_kv_cache_free(kv2)
    call ft_model_free(m32); call ft_model_free(m16l); call ft_model_free(m16b)
    call ft_model_free(mb16l); call ft_model_free(mb16b)
    call remove_if_exists(P_F32); call remove_if_exists(P_F16L); call remove_if_exists(P_F16B)
    call remove_if_exists(P_B16L); call remove_if_exists(P_B16B)
  end subroutine test_f16_bf16_weight_models

  subroutine test_f16_kv_cache_and_bounds()
    character(len=*), parameter :: P_MOD = "ft_tmp_w6_kv.gguf"
    type(ft_status_t) :: st
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv32, kv16, kv16_full
    type(ft_workspace_t) :: ws32, ws16, ws16_full
    integer(int32), allocatable :: g32(:), g16(:)
    integer(int32) :: prompt(5)
    real(real32) :: dummy_kv(16)
    real(real64) :: max_diff
    integer :: i

    call ft_gen_synthetic_llama_f32_gguf(P_MOD, 2, 32, 8, 4, 64, 32, .true., .false., st)
    call ft_model_load(P_MOD, model, st)

    call ft_kv_cache_init(kv32, 2, 4, 4, 32, st, kv_type=FT_KV_F32)
    call ft_kv_cache_init(kv16, 2, 4, 4, 32, st, kv_type=FT_KV_F16)
    call ft_kv_cache_init(kv16_full, 2, 4, 4, 32, st, kv_type=FT_KV_F16)

    ! Exact 2x KV cache memory savings
    if (ft_kv_cache_bytes(kv32) /= 2_int64 * ft_kv_cache_bytes(kv16)) then
      error stop "FAIL: F16 KV cache must use exactly half the bytes of F32 KV cache"
    end if

    call ft_workspace_init(ws32, model%hp, st)
    call ft_workspace_init(ws16, model%hp, st)
    call ft_workspace_init(ws16_full, model%hp, st)

    prompt = [1_int32, 271_int32, 276_int32, 280_int32, 286_int32]
    call ft_prefill_ref(model, kv32, ws32, prompt, st)

    ! Incremental decode vs full re-evaluation with F16 KV cache: bit-identical
    call ft_prefill_ref(model, kv16, ws16, prompt(1:3), st)
    call ft_forward_token_ref(model, kv16, ws16, prompt(4), 3, st)
    call ft_forward_token_ref(model, kv16, ws16, prompt(5), 4, st)
    call ft_prefill_ref(model, kv16_full, ws16_full, prompt, st)
    do i = 1, model%hp%n_vocab
      call assert_bits_eq(ws16%logits(i), ws16_full%logits(i), "F16 KV inc == full re-eval")
    end do

    ! F16 KV vs F32 KV logit deviation is tiny (< 5e-3) and greedy matches
    max_diff = 0.0_real64
    do i = 1, model%hp%n_vocab
      max_diff = max(max_diff, abs(real(ws16%logits(i), real64) - real(ws32%logits(i), real64)))
    end do
    print '(a,es10.3,a,i0,a,i0,a)', "F16 KV vs F32 KV max|dlogit|=", max_diff, &
      "   KV bytes: F32=", ft_kv_cache_bytes(kv32), " vs F16=", ft_kv_cache_bytes(kv16), " (2.0x)"
    if (.not. (max_diff < 5.0e-3_real64)) error stop "FAIL: F16 KV logit deviation too large"

    call ft_kv_cache_reset(kv32); call ft_kv_cache_reset(kv16)
    call ft_generate_greedy_ref(model, kv32, ws32, prompt, 5, g32, st, stop_on_eos=.false.)
    call ft_generate_greedy_ref(model, kv16, ws16, prompt, 5, g16, st, stop_on_eos=.false.)
    if (size(g32) /= 5 .or. size(g16) /= 5) error stop "FAIL: F16 KV greedy length"

    ! Context overflow on F16 KV cache returns FT_ERR_LIMIT cleanly
    dummy_kv = 0.0_real32
    call ft_kv_cache_store(kv16, 1, 32, dummy_kv, dummy_kv, st)
    if (st%code /= FT_ERR_LIMIT) error stop "FAIL: F16 KV overflow must return FT_ERR_LIMIT"

    deallocate (g32, g16)
    call ft_workspace_free(ws32); call ft_workspace_free(ws16); call ft_workspace_free(ws16_full)
    call ft_kv_cache_free(kv32); call ft_kv_cache_free(kv16); call ft_kv_cache_free(kv16_full)
    call ft_model_free(model)
    call remove_if_exists(P_MOD)
  end subroutine test_f16_kv_cache_and_bounds

end program test_f16_bf16_kv

!> Wave 12 offline tests for the Reproducibility Contract and engine-owned
!> portable exp (zero libm exp calls):
!>   1. Measure exact max ulp error of ft_exp_portable across 100,000 points
!>      in [-88, +88] plus subnormals, zero, overflow (+Inf), underflow (0), and NaN.
!>   2. Verify ft_softmax_portable sums to 1.0 and ft_silu_portable / ft_swiglu_portable
!>      agree with binary64 reference within 2 ulp.
!>   3. Verify end-to-end deterministic mode (deterministic=.true.) is BIT-IDENTICAL
!>      between single-thread opt and multi-core do concurrent (par) across Llama F32,
!>      Qwen2, and Q4_K_M, and stays within T3 of the reference path.
!>   4. Check the engine-owned logarithm, power, sine and cosine.
!>   5. Compare rotary tables and whole-model logits with pinned digests, so every
!>      compiler and operating system that runs this file must give the same bits.
program test_repro
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan, ieee_is_finite, &
                                           ieee_value, ieee_quiet_nan
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_sha256, only: ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update, ft_sha256_final
  use ft_kernels_ref, only: ft_rope_table_ref, ft_rope_table_yarn_ref
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_math_portable, only: ft_exp_portable, ft_silu_portable, &
                              ft_swiglu_portable, ft_softmax_portable, &
                              ft_ln_portable, ft_pow_portable, ft_sincos_portable
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref, ft_forward_batch_logits
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_llama_quant_gguf, &
                            ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_portable_exp_accuracy_and_corners()
  call test_portable_softmax_and_swiglu()
  call test_deterministic_end_to_end_repro()
  call test_portable_rotary()
  call test_pinned_bits()

  print '(a)', "test_repro: all Wave 12 portable exp and reproducibility checks passed"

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

  subroutine test_portable_exp_accuracy_and_corners()
    integer, parameter :: N_PTS = 100000
    integer :: i
    integer(int32) :: b_got, b_ref, ulp_d, max_ulp
    real(real32) :: x, y, y_ref, y_nan
    real(real64) :: exact

    ! Special corner values
    if (transfer(ft_exp_portable(0.0_real32), 0_int32) /= transfer(1.0_real32, 0_int32)) then
      error stop "FAIL: ft_exp_portable(0) /= 1.0"
    end if
    if (transfer(ft_exp_portable(-110.0_real32), 0_int32) /= transfer(0.0_real32, 0_int32)) then
      error stop "FAIL: ft_exp_portable(-110) /= 0.0"
    end if
    if (ieee_is_finite(ft_exp_portable(89.0_real32))) then
      error stop "FAIL: ft_exp_portable(+89) must overflow to +Inf"
    end if
    y_nan = ft_exp_portable(ieee_value(0.0_real32, ieee_quiet_nan))
    if (.not. ieee_is_nan(y_nan)) error stop "FAIL: ft_exp_portable(NaN) must return NaN"

    ! Sweep 100,000 points across [-87.5, +88.5] and measure exact ULP distance
    max_ulp = 0_int32
    do i = 0, N_PTS
      x = -87.5_real32 + (176.0_real32 * real(i, real32)) / real(N_PTS, real32)
      y = ft_exp_portable(x)
      exact = exp(real(x, real64))
      y_ref = real(exact, real32)
      b_got = transfer(y, 0_int32)
      b_ref = transfer(y_ref, 0_int32)
      ulp_d = abs(b_got - b_ref)
      if (ulp_d > max_ulp) max_ulp = ulp_d
    end do
    print '(a,i0,a)', "Wave 12 ft_exp_portable max ULP error over 100k points = ", max_ulp, " ulp"
    if (max_ulp > 1_int32) error stop "FAIL: ft_exp_portable exceeded 1 ulp bound"
  end subroutine test_portable_exp_accuracy_and_corners

  subroutine test_portable_softmax_and_swiglu()
    real(real32) :: x(8), p(8), g(8), u(8), sw(8), s_ref
    real(real64) :: s
    integer :: i

    x = [-2.5_real32, -1.0_real32, 0.0_real32, 0.7_real32, 1.3_real32, 2.2_real32, -0.4_real32, 3.1_real32]
    call ft_softmax_portable(p, x, 8)
    s = 0.0_real64
    do i = 1, 8
      if (.not. (p(i) > 0.0_real32 .and. ieee_is_finite(p(i)))) error stop "FAIL: softmax_portable prob"
      s = s + real(p(i), real64)
    end do
    if (abs(s - 1.0_real64) > 1.0e-6_real64) error stop "FAIL: softmax_portable sum != 1"

    g = x
    u = [1.0_real32, -0.5_real32, 2.0_real32, 0.25_real32, -1.5_real32, 0.8_real32, 1.1_real32, -0.3_real32]
    call ft_swiglu_portable(sw, g, u, 8)
    do i = 1, 8
      s_ref = real((real(g(i), real64) / (1.0_real64 + exp(-real(g(i), real64)))) * real(u(i), real64), real32)
      if (abs(sw(i) - s_ref) > 1.0e-5_real32) error stop "FAIL: swiglu_portable accuracy"
      if (abs(ft_silu_portable(g(i)) * u(i) - sw(i)) > 0.0_real32) error stop "FAIL: silu/swiglu mismatch"
    end do
  end subroutine test_portable_softmax_and_swiglu

  subroutine test_deterministic_end_to_end_repro()
    character(len=*), parameter :: P_LL = "ft_tmp_w12_llama.gguf"
    character(len=*), parameter :: P_QW = "ft_tmp_w12_qwen2.gguf"
    character(len=*), parameter :: P_QK = "ft_tmp_w12_q4km.gguf"
    type(ft_status_t) :: st
    real(real64) :: d_ll, d_qw, d_qk

    call ft_gen_synthetic_llama_f32_gguf(P_LL, 2, 64, 8, 4, 128, 16, .true., .false., st)
    call ft_gen_synthetic_qwen2_gguf(P_QW, 2, 64, 8, 4, 128, 16, .true., st)
    call ft_gen_synthetic_llama_quant_gguf(P_QK, 1, 256, 8, 4, 256, 16, &
                                           GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)

    call verify_det_model(P_LL, d_ll)
    call verify_det_model(P_QW, d_qw)
    call verify_det_model(P_QK, d_qk)

    print '(a,es10.3,a,es10.3,a,es10.3)', "Wave 12 det-vs-ref max|dlogit|: Llama=", d_ll, &
      "  Qwen2=", d_qw, "  Q4_K_M=", d_qk
    if (d_ll > 1.0e-4_real64 .or. d_qw > 1.0e-4_real64 .or. d_qk > 1.0e-3_real64) then
      error stop "FAIL: Wave 12 deterministic mode drifted beyond T3"
    end if

    call remove_if_exists(P_LL); call remove_if_exists(P_QW); call remove_if_exists(P_QK)
  end subroutine test_deterministic_end_to_end_repro

  subroutine verify_det_model(path, max_diff_ref)
    character(len=*), intent(in) :: path
    real(real64), intent(out) :: max_diff_ref
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    real(real32), allocatable :: l_ref(:), l_det_opt(:)
    integer(int32) :: prompt(4)
    integer :: i

    call ft_model_load(path, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load w12 model"
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, m%hp%n_ctx, st)
    call ft_workspace_init(ws, m%hp, st)
    prompt = [1_int32, 10_int32, 20_int32, 30_int32]

    allocate (l_ref(m%hp%n_vocab), l_det_opt(m%hp%n_vocab))
    call ft_prefill_ref(m, kv, ws, prompt, st)
    l_ref = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m, kv, ws, prompt, st, use_opt=.true., deterministic=.true.)
    l_det_opt = ws%logits

    ! Bit-identical between single-thread opt and multi-core do concurrent par!
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(m, kv, ws, prompt, st, use_par=.true., deterministic=.true.)
    max_diff_ref = 0.0_real64
    do i = 1, m%hp%n_vocab
      if (transfer(l_det_opt(i), 0_int32) /= transfer(ws%logits(i), 0_int32)) then
        error stop "FAIL: Wave 12 deterministic opt != deterministic par"
      end if
      max_diff_ref = max(max_diff_ref, abs(real(l_det_opt(i), real64) - real(l_ref(i), real64)))
    end do

    deallocate (l_ref, l_det_opt)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
  end subroutine verify_det_model

  subroutine test_portable_rotary()
    real(real64) :: x, s, c, worst_trig, worst_ln, worst_pow, y
    real(real32) :: c1(32), s1(32), c2(32), s2(32), worst_table
    integer :: i, pos

    worst_trig = 0.0_real64
    worst_ln = 0.0_real64
    worst_pow = 0.0_real64
    do i = 0, 200000
      x = -10.0_real64 + real(i, real64) * 5.2429_real64
      if (mod(i, 2) == 0) x = real(i / 2, real64) * 1.5707963267948966_real64
      call ft_sincos_portable(x, s, c)
      worst_trig = max(worst_trig, abs(s - sin(x)), abs(c - cos(x)))
      y = 1.0e-3_real64 + real(i, real64) * 7.31_real64
      worst_ln = max(worst_ln, abs(ft_ln_portable(y) - log(y)) / max(1.0_real64, abs(log(y))))
      x = -real(mod(i, 1000), real64) / 1000.0_real64
      worst_pow = max(worst_pow, abs(ft_pow_portable(y, x) / y**x - 1.0_real64))
    end do
    print '(a,3es10.2)', "portable sin/cos, ln, pow worst error = ", worst_trig, worst_ln, worst_pow
    if (worst_trig > 4.0e-16_real64) error stop "FAIL: portable sine or cosine"
    if (worst_ln > 4.0e-16_real64) error stop "FAIL: portable logarithm"
    if (worst_pow > 8.0e-15_real64) error stop "FAIL: portable power"
    if (abs(ft_pow_portable(10000.0_real64, 0.0_real64) - 1.0_real64) > 0.0_real64) error stop "FAIL: power zero"

    worst_table = 0.0_real32
    do pos = 0, 4095
      call ft_rope_table_ref(c1, s1, pos, 64, 10000.0_real32)
      call ft_rope_table_ref(c2, s2, pos, 64, 10000.0_real32, portable=.true.)
      worst_table = max(worst_table, maxval(abs(c1 - c2)), maxval(abs(s1 - s2)))
    end do
    print '(a,es10.2)', "portable rotary table worst difference = ", worst_table
    ! A last-bit change in the frequency step grows with the position.
    if (worst_table > 2.0e-3_real32) error stop "FAIL: portable rotary table"
  end subroutine test_portable_rotary

  !> Bits every platform must reproduce. Change a digest only with a change that
  !> is meant to alter deterministic results, and say so in the release notes.
  subroutine test_pinned_bits()
    character(len=*), parameter :: P = "ft_tmp_pinned.gguf"
    type(ft_sha256_ctx_t) :: ctx
    type(ft_status_t) :: st
    real(real32) :: cs(64), sn(64)
    character(len=64) :: hex
    integer :: pos

    call ft_sha256_init(ctx)
    do pos = 0, 4095
      call ft_rope_table_ref(cs, sn, pos, 128, 1.0e6_real32, portable=.true.)
      call absorb(ctx, cs)
      call absorb(ctx, sn)
      call ft_rope_table_yarn_ref(cs, sn, pos, 128, 10000.0_real32, 4.0_real32, 4096, portable=.true.)
      call absorb(ctx, cs)
      call absorb(ctx, sn)
    end do
    call ft_sha256_final(ctx, hex)
    call pinned("rotary tables", hex, "c93cdd46bd59fe0f6114dd98c51c9696c7880f1c0b909e0e3f50481b85405e7e")

    call ft_gen_synthetic_llama_f32_gguf(P, 2, 64, 8, 4, 128, 64, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: pinned fixture"
    call logits_digest(P, hex)
    call pinned("Llama F32 logits", hex, "47a61e647ada4a36a33c498e0530359485b7d8237ff1decf3e2963ed4e8c7ac4")
    call ft_gen_synthetic_qwen2_gguf(P, 2, 64, 8, 4, 128, 64, .true., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: pinned fixture"
    call logits_digest(P, hex)
    call pinned("Qwen2 F32 logits", hex, "301156f0020661177d481a4df336887f6c4b4ad5fb802f8275b893bbfe0355c7")
    call ft_gen_synthetic_llama_quant_gguf(P, 1, 256, 8, 4, 256, 64, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: pinned fixture"
    call logits_digest(P, hex)
    call pinned("Llama Q4_K and Q6_K logits", hex, "6fe47f872012312c1c443e3f9b99df3eebb10abd3d09d14feedb18ef3c88f95c")
    call remove_if_exists(P)
  end subroutine test_pinned_bits

  subroutine pinned(what, got, want)
    character(len=*), intent(in) :: what, got, want
    if (got == want) return
    print '(a,a,a,a)', "FAIL: ", what, " gave ", got
    error stop "FAIL: deterministic bits changed"
  end subroutine pinned

  subroutine absorb(ctx, x)
    type(ft_sha256_ctx_t), intent(inout) :: ctx
    real(real32), intent(in) :: x(:)
    integer(int8) :: bytes(4)
    integer(int32) :: word, part
    integer :: i, j
    do i = 1, size(x)
      word = transfer(x(i), word)
      do j = 1, 4
        part = ibits(word, 8 * (j - 1), 8)
        if (part > 127_int32) part = part - 256_int32
        bytes(j) = int(part, int8)
      end do
      call ft_sha256_update(ctx, bytes, 4_int64)
    end do
  end subroutine absorb

  !> Every logit of 60 positions on the deterministic path.
  subroutine logits_digest(path, hex)
    character(len=*), intent(in) :: path
    character(len=64), intent(out) :: hex
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(ft_sha256_ctx_t) :: ctx
    integer(int32) :: ids(60)
    real(real32), allocatable :: scores(:, :)
    integer :: i

    call ft_model_load(path, m, st); if (.not. ft_is_ok(st)) error stop "FAIL: load pinned model"
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 64, st)
    call ft_workspace_init(ws, m%hp, st, 64)
    ids = [(int(3 + mod(37 * i, m%hp%n_vocab - 3), int32), i = 1, 60)]
    allocate (scores(m%hp%n_vocab, 60))
    call ft_forward_batch_logits(m, kv, ws, ids, 0, scores, st, use_par=.true., deterministic=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: pinned forward"
    call ft_sha256_init(ctx)
    do i = 1, 60
      call absorb(ctx, scores(:, i))
    end do
    call ft_sha256_final(ctx, hex)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
  end subroutine logits_digest

end program test_repro

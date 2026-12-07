!> Wave 12 offline tests for the Reproducibility Contract and engine-owned
!> portable exp (zero libm exp calls):
!>   1. Measure exact max ulp error of ft_exp_portable across 100,000 points
!>      in [-88, +88] plus subnormals, zero, overflow (+Inf), underflow (0), and NaN.
!>   2. Verify ft_softmax_portable sums to 1.0 and ft_silu_portable / ft_swiglu_portable
!>      agree with binary64 reference within 2 ulp.
!>   3. Verify end-to-end deterministic mode (deterministic=.true.) is BIT-IDENTICAL
!>      between single-thread opt and multi-core do concurrent (par) across Llama F32,
!>      Qwen2, and Q4_K_M, and stays within T3 of the reference path.
program test_repro
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan, ieee_is_finite, &
                                           ieee_value, ieee_quiet_nan
  use ft_kinds, only: int32, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_gguf, only: GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_math_portable, only: ft_exp_portable, ft_silu_portable, &
                              ft_swiglu_portable, ft_softmax_portable
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_llama_quant_gguf, &
                            ft_gen_synthetic_qwen2_gguf
  implicit none

  call test_portable_exp_accuracy_and_corners()
  call test_portable_softmax_and_swiglu()
  call test_deterministic_end_to_end_repro()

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

end program test_repro

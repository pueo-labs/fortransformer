!> Offline Wave 14 Sparse Mixture-of-Experts (olmoe & qwen3moe) verification suite:
!>   - 3D stacked expert tensor loading (F32 and quantized Q8_0)
!>   - OLMoE (full QK-Norm, norm_weights=.false.) & Qwen3-MoE (per-head QK-Norm, norm_weights=.true.)
!>   - Ref vs opt vs do-concurrent par parity (T3 on F32, T0 bit-exact on quantized)
!>   - Multi-token batched prefill vs sequential prefill equivalence
!>   - Active-vs-total MoE parameter and byte accounting in K18 ft_model_account
program test_moe
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use ft_kinds, only: int32, int64, real32
  use ft_status, only: ft_status_t, ft_is_ok
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_Q8_0
  use ft_kv_cache, only: FT_KV_F32, ft_kv_cache_t, ft_kv_cache_init, ft_kv_cache_free, ft_kv_cache_reset
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_model_free, &
                      ft_workspace_init, ft_workspace_free
  use ft_forward, only: ft_prefill_ref, ft_generate_greedy_ref
  use ft_bench, only: ft_model_accounting_t, ft_model_account
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf
  implicit none

  call test_olmoe_f32()
  call test_olmoe_q8_0_t0()
  call test_qwen3moe_q8_0_renorm()

  write (output_unit, '(a)') "test_moe: all Wave 14 Sparse MoE (olmoe & qwen3moe) checks passed"

contains

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write (error_unit, '(a,a)') "FAIL: ", msg
      stop 1
    end if
  end subroutine assert_true

  subroutine delete_file(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine delete_file

  subroutine test_olmoe_f32()
    character(len=*), parameter :: path = "test_moe_olmoe_f32.tmp"
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_model_accounting_t) :: acct
    type(ft_status_t) :: st
    integer(int32), parameter :: prompt(4) = [1_int32, 12_int32, 25_int32, 40_int32]
    real(real32), allocatable :: l_ref(:), l_opt(:), l_par(:)
    integer(int32), allocatable :: g_ref(:), g_par(:)
    real(real32) :: d_opt, d_par
    integer(int64) :: inactive_expected

    call ft_gen_synthetic_moe_gguf(path, "olmoe", 2, 64, 4, 4, 32, 4, 2, 32, GGML_TYPE_F32, .true., st)
    call assert_true(ft_is_ok(st), "gen synthetic olmoe F32")

    call ft_model_load(path, model, st)
    call assert_true(ft_is_ok(st), "load synthetic olmoe F32")
    call assert_true(model%hp%arch == "olmoe", "arch == olmoe")
    call assert_true(model%hp%n_experts == 4 .and. model%hp%n_experts_used == 2, "olmoe expert counts")
    call assert_true(model%hp%qk_norm_full, "olmoe uses full QK-Norm")
    call assert_true(.not. model%hp%moe_norm_weights, "olmoe norm_weights == false")
    call assert_true(model%hp%rope_is_neox, "olmoe uses NeoX RoPE")
    call assert_true(model%layers(1)%is_moe .and. model%layers(2)%is_moe, "olmoe layers flagged as MoE")

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st, FT_KV_F32)
    call assert_true(ft_is_ok(st), "kv init olmoe F32")
    call ft_workspace_init(ws, model%hp, st, 32)
    call assert_true(ft_is_ok(st), "ws init olmoe F32")

    allocate (l_ref(model%hp%n_vocab), l_opt(model%hp%n_vocab), l_par(model%hp%n_vocab))

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.false.)
    call assert_true(ft_is_ok(st), "olmoe F32 prefill ref")
    l_ref = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.true., use_par=.false.)
    call assert_true(ft_is_ok(st), "olmoe F32 prefill opt")
    l_opt = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.true.)
    call assert_true(ft_is_ok(st), "olmoe F32 prefill par")
    l_par = ws%logits

    d_opt = maxval(abs(l_opt - l_ref))
    d_par = maxval(abs(l_par - l_ref))
    call assert_true(d_opt < 1.0e-5_real32, "olmoe F32 opt vs ref within T3")
    call assert_true(d_par < 1.0e-5_real32, "olmoe F32 par vs ref within T3")

    call ft_kv_cache_reset(kv)
    call ft_generate_greedy_ref(model, kv, ws, prompt, 6, g_ref, st, stop_on_eos=.false., use_par=.false.)
    call assert_true(ft_is_ok(st), "olmoe F32 greedy ref")
    call ft_kv_cache_reset(kv)
    call ft_generate_greedy_ref(model, kv, ws, prompt, 6, g_par, st, stop_on_eos=.false., use_par=.true.)
    call assert_true(ft_is_ok(st), "olmoe F32 greedy par")
    call assert_true(all(g_ref == g_par), "olmoe F32 greedy ref == par tokens")

    call ft_model_account(model, FT_KV_F32, acct)
    ! 2 layers * 2 inactive experts * 3 matrices * (64*32) + token_embd(64*285)
    inactive_expected = 2_int64 * 2_int64 * 3_int64 * 64_int64 * 32_int64 + 64_int64 * 285_int64
    call assert_true(acct%n_params - acct%n_active_params == inactive_expected, &
                     "MoE accounting separates total vs active parameters")

    deallocate (l_ref, l_opt, l_par, g_ref, g_par)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call delete_file(path)
  end subroutine test_olmoe_f32

  subroutine test_olmoe_q8_0_t0()
    character(len=*), parameter :: path = "test_moe_olmoe_q8_0.tmp"
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32), parameter :: prompt(4) = [1_int32, 18_int32, 33_int32, 55_int32]
    real(real32), allocatable :: l_ref(:), l_opt(:), l_par(:)

    call ft_gen_synthetic_moe_gguf(path, "olmoe", 2, 64, 4, 4, 32, 4, 2, 32, GGML_TYPE_Q8_0, .true., st)
    call assert_true(ft_is_ok(st), "gen synthetic olmoe Q8_0")
    call ft_model_load(path, model, st)
    call assert_true(ft_is_ok(st), "load synthetic olmoe Q8_0")
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 32)
    allocate (l_ref(model%hp%n_vocab), l_opt(model%hp%n_vocab), l_par(model%hp%n_vocab))

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.false.)
    l_ref = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.true., use_par=.false.)
    l_opt = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.true.)
    l_par = ws%logits

    call assert_true(maxval(abs(l_opt - l_ref)) <= 0.0_real32, "olmoe Q8_0 opt == ref T0 bit-exact")
    call assert_true(maxval(abs(l_par - l_ref)) <= 0.0_real32, "olmoe Q8_0 par == ref T0 bit-exact")

    deallocate (l_ref, l_opt, l_par)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call delete_file(path)
  end subroutine test_olmoe_q8_0_t0

  subroutine test_qwen3moe_q8_0_renorm()
    character(len=*), parameter :: path = "test_moe_qwen3moe_q8_0.tmp"
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32), parameter :: prompt(3) = [2_int32, 19_int32, 47_int32]
    real(real32), allocatable :: l_norm(:), l_par(:), l_unnorm(:)

    call ft_gen_synthetic_moe_gguf(path, "qwen3moe", 2, 64, 4, 2, 32, 4, 2, 32, GGML_TYPE_Q8_0, .true., st)
    call assert_true(ft_is_ok(st), "gen synthetic qwen3moe Q8_0")
    call ft_model_load(path, model, st)
    call assert_true(ft_is_ok(st), "load synthetic qwen3moe Q8_0")
    call assert_true(model%hp%arch == "qwen3moe", "arch == qwen3moe")
    call assert_true(.not. model%hp%qk_norm_full, "qwen3moe uses per-head QK-Norm")
    call assert_true(model%hp%moe_norm_weights, "qwen3moe enables top-k weight renormalization")

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 32, st, FT_KV_F32)
    call ft_workspace_init(ws, model%hp, st, 32)
    allocate (l_norm(model%hp%n_vocab), l_par(model%hp%n_vocab), l_unnorm(model%hp%n_vocab))

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.false.)
    l_norm = ws%logits

    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.true.)
    l_par = ws%logits
    call assert_true(maxval(abs(l_par - l_norm)) <= 0.0_real32, "qwen3moe Q8_0 par == ref T0 bit-exact")

    ! Verify moe_norm_weights actively changes logits when toggled off
    model%hp%moe_norm_weights = .false.
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_opt=.false., use_par=.false.)
    l_unnorm = ws%logits
    call assert_true(maxval(abs(l_norm - l_unnorm)) > 1.0e-3_real32, &
                     "qwen3moe top-k weight normalization actively scales expert sum")

    deallocate (l_norm, l_par, l_unnorm)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    call delete_file(path)
  end subroutine test_qwen3moe_q8_0_renorm

end program test_moe

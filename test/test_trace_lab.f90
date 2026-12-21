!> Offline checks for the causal trace lab: baseline agreement with
!> ft_prefill_ref, sites with a known answer, controls and rejected inputs.
program test_trace_lab
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf
  use ft_kinds, only: int32, real32, real64
  use ft_status, only: ft_status_t, ft_is_ok, FT_ERR_INVALID_ARG, FT_ERR_LIMIT, FT_ERR_UNSUPPORTED
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_init
  use ft_model, only: ft_model_t, ft_workspace_t, ft_model_load, ft_workspace_init
  use ft_forward, only: ft_forward_token_ref
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf, ft_gen_synthetic_qwen2_gguf, &
                            ft_gen_synthetic_moe_gguf, ft_gen_synthetic_llama_quant_gguf
  use ft_trace_lab, only: ft_trace_result_t, ft_trace_replay, ft_trace_check_baseline, &
                          ft_trace_patch_pair, ft_trace_classify, ft_trace_same_bits, &
                          FT_TRACE_UNDEFINED, FT_TRACE_NO_EFFECT, FT_TRACE_PARTIAL, &
                          FT_TRACE_FULL, FT_TRACE_OVERSHOOT, FT_TRACE_CONTRADICTORY
  implicit none

  character(len=*), parameter :: PATH = "ft_tmp_trace_lab_test.gguf"
  integer, parameter :: N_LAYERS = 3, N_EMBD = 32, N_CTX = 16, N_TOK = 6
  integer(int32), parameter :: TARGET_ID = 276_int32, FOIL_ID = 280_int32
  !> Two pairs that differ in one token, at positions 2 and 4.
  integer(int32), parameter :: CLEAN(N_TOK, 2) = reshape( &
    [1_int32, 271_int32, 276_int32, 286_int32, 280_int32, 284_int32, &
     1_int32, 265_int32, 270_int32, 275_int32, 282_int32, 268_int32], [N_TOK, 2])
  integer(int32), parameter :: CORRUPT(N_TOK, 2) = reshape( &
    [1_int32, 271_int32, 279_int32, 286_int32, 280_int32, 284_int32, &
     1_int32, 265_int32, 270_int32, 275_int32, 273_int32, 268_int32], [N_TOK, 2])
  integer, parameter :: CHANGED_POS0(2) = [2, 4]

  type(ft_model_t) :: model
  type(ft_status_t) :: st
  integer :: p

  call ft_gen_synthetic_llama_f32_gguf(PATH, N_LAYERS, N_EMBD, 8, 4, 64, N_CTX, .true., .false., st)
  call load_and_delete()
  do p = 1, 2
    call check_baseline(CLEAN(:, p))
    call check_baseline(CORRUPT(:, p))
    call check_recorded_states(CLEAN(:, p))
    call check_pair(p)
  end do
  call check_last_token_pair()
  call check_undefined_recovery()
  call check_classify()
  call check_rejections()
  call check_other_models()
  print '(a)', "test_trace_lab: all causal trace checks passed"

contains

  subroutine require(ok, msg)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: msg

    if (.not. ok) then
      print '(a,a)', "FAIL: ", msg
      error stop 1
    end if
  end subroutine require

  !> Load the fixture st describes, then delete it whether or not it loaded.
  subroutine load_and_delete()
    integer :: u, ios

    call require(ft_is_ok(st), "generate fixture")
    call ft_model_load(PATH, model, st)
    open (newunit=u, file=PATH, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
    call require(ft_is_ok(st), "load fixture")
  end subroutine load_and_delete

  subroutine check_baseline(ids)
    integer(int32), intent(in) :: ids(:)
    real(real64) :: diff
    logical :: same

    call ft_trace_check_baseline(model, ids, diff, same, st)
    call require(ft_is_ok(st), "unpatched replay vs ft_prefill_ref: " // st%message)
    print '(a,es10.3,a,l1)', "baseline max |diff|=", diff, "  bit_identical=", same
  end subroutine check_baseline

  !> Every recorded residual must match the engine's own layer_states capture.
  subroutine check_recorded_states(ids)
    integer(int32), intent(in) :: ids(:)
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32) :: states(N_EMBD, N_LAYERS)
    real(real32), allocatable :: logits(:), act(:)
    integer :: i, l

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, N_CTX, st)
    call require(ft_is_ok(st), "kv init")
    call ft_workspace_init(ws, model%hp, st)
    call require(ft_is_ok(st), "workspace init")
    do i = 1, size(ids)
      call ft_forward_token_ref(model, kv, ws, ids(i), i - 1, st, layer_states=states)
      call require(ft_is_ok(st), "engine forward")
      do l = 1, N_LAYERS
        call ft_trace_replay(model, ids, logits, st, l, i - 1, record=act)
        call require(ft_is_ok(st), "recording replay")
        call require(maxval(abs(act - states(:, l))) <= 1.0e-5_real32, "recorded state vs layer_states")
      end do
    end do
  end subroutine check_recorded_states

  subroutine check_pair(ip)
    integer, intent(in) :: ip
    type(ft_trace_result_t) :: r
    integer :: l, pos0
    logical :: saw_effect

    saw_effect = .false.
    do l = 1, N_LAYERS
      do pos0 = 0, N_TOK - 1
        call ft_trace_patch_pair(model, CLEAN(:, ip), CORRUPT(:, ip), TARGET_ID, FOIL_ID, l, pos0, r, st)
        call require(ft_is_ok(st), "patch pair")
        call require(r%recovery_defined, "the fixture pair has a usable margin gap")
        call require(r%noop_identical, "same-activation patch is bit-identical")
        call require(r%rerun_identical, "unpatched rerun is bit-identical")
        ! Causality: positions before the changed token are equal in both runs.
        call require(r%site_matches .eqv. (pos0 < CHANGED_POS0(ip)), "activation differs only from the change on")
        if (pos0 < CHANGED_POS0(ip)) then
          call require(r%logits_unchanged .and. r%verdict == FT_TRACE_NO_EFFECT, "untouched position")
        else if (l == N_LAYERS .and. pos0 < N_TOK - 1) then
          call require(r%logits_unchanged .and. r%verdict == FT_TRACE_NO_EFFECT, &
            "last layer, earlier position: nothing downstream reads it")
        else if (l == N_LAYERS) then
          call require(same_real64(r%patched_margin, r%clean_margin) .and. r%verdict == FT_TRACE_FULL, &
            "last layer, last position: exact recovery")
        else
          if (.not. r%logits_unchanged) saw_effect = .true.
        end if
      end do
    end do
    call require(saw_effect, "a patch below the last layer reaches the logits")
  end subroutine check_pair

  !> Only the last token differs, so its residual carries the whole change and
  !> a patch there must recover the clean logits at every layer.
  subroutine check_last_token_pair()
    integer(int32) :: other(N_TOK)
    real(real32), allocatable :: clean_logits(:), logits(:), act(:)
    type(ft_trace_result_t) :: r
    integer :: l

    other = CLEAN(:, 1)
    other(N_TOK) = 270_int32
    do l = 1, N_LAYERS
      call ft_trace_patch_pair(model, CLEAN(:, 1), other, TARGET_ID, FOIL_ID, l, N_TOK - 1, r, st)
      call require(ft_is_ok(st), "last-token pair")
      call require(same_real64(r%patched_margin, r%clean_margin), "last-token pair recovers at every layer")
      call ft_trace_replay(model, CLEAN(:, 1), clean_logits, st, l, N_TOK - 1, record=act)
      call require(ft_is_ok(st), "last-token clean run")
      call ft_trace_replay(model, other, logits, st, l, N_TOK - 1, patch=act)
      call require(ft_is_ok(st), "last-token patched run")
      call require(ft_trace_same_bits(logits, clean_logits), "last-token pair recovers every logit bit")
    end do
  end subroutine check_last_token_pair

  subroutine check_undefined_recovery()
    type(ft_trace_result_t) :: r

    call ft_trace_patch_pair(model, CLEAN(:, 1), CLEAN(:, 1), TARGET_ID, FOIL_ID, 1, 0, r, st)
    call require(ft_is_ok(st), "identical prompts run")
    call require(.not. r%recovery_defined .and. r%verdict == FT_TRACE_UNDEFINED, &
      "zero margin gap gives undefined recovery")
  end subroutine check_undefined_recovery

  subroutine check_classify()
    call expect_class(3.0_real64, 1.0_real64, 1.0_real64, .true., 0.0_real64, FT_TRACE_NO_EFFECT)
    call expect_class(3.0_real64, 1.0_real64, 2.0_real64, .true., 0.5_real64, FT_TRACE_PARTIAL)
    call expect_class(3.0_real64, 1.0_real64, 3.0_real64, .true., 1.0_real64, FT_TRACE_FULL)
    call expect_class(3.0_real64, 1.0_real64, 4.0_real64, .true., 1.5_real64, FT_TRACE_OVERSHOOT)
    call expect_class(3.0_real64, 1.0_real64, 0.0_real64, .true., -0.5_real64, FT_TRACE_CONTRADICTORY)
    ! The sign of the gap must not matter.
    call expect_class(-3.0_real64, -1.0_real64, -2.0_real64, .true., 0.5_real64, FT_TRACE_PARTIAL)
    call expect_class(1.0_real64, 1.00001_real64, 5.0_real64, .false., 0.0_real64, FT_TRACE_UNDEFINED)
  end subroutine check_classify

  subroutine expect_class(c, x, y, want_defined, want_recovery, want_verdict)
    real(real64), intent(in) :: c, x, y, want_recovery
    logical, intent(in) :: want_defined
    integer, intent(in) :: want_verdict
    real(real64) :: recovery
    logical :: defined
    integer :: verdict

    call ft_trace_classify(c, x, y, recovery, defined, verdict)
    call require((defined .eqv. want_defined) .and. verdict == want_verdict .and. &
                 abs(recovery - want_recovery) <= 1.0e-12_real64, "recovery classification")
  end subroutine expect_class

  subroutine check_rejections()
    type(ft_model_t) :: empty_model
    real(real32), allocatable :: logits(:)
    real(real32) :: patch(N_EMBD)
    integer(int32) :: bad(N_TOK), long_ids(N_CTX + 1)
    integer(int32) :: none(0)

    call expect_pair_error(CLEAN(:, 1), CORRUPT(1:N_TOK - 1, 1), TARGET_ID, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "length")
    call expect_pair_error(none, none, TARGET_ID, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "empty prompts")
    long_ids = 1_int32
    call expect_pair_error(long_ids, long_ids, TARGET_ID, FOIL_ID, 1, 0, FT_ERR_LIMIT, "prompt over context")
    bad = CORRUPT(:, 1)
    bad(3) = -1_int32
    call expect_pair_error(CLEAN(:, 1), bad, TARGET_ID, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "negative id")
    bad(3) = int(model%hp%n_vocab, int32)
    call expect_pair_error(CLEAN(:, 1), bad, TARGET_ID, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "id past vocab")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), -1_int32, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "target id")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), TARGET_ID, bad(3), 1, 0, FT_ERR_INVALID_ARG, "foil id")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), FOIL_ID, FOIL_ID, 1, 0, FT_ERR_INVALID_ARG, "target is foil")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), TARGET_ID, FOIL_ID, 0, 0, FT_ERR_INVALID_ARG, "layer 0")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), TARGET_ID, FOIL_ID, N_LAYERS + 1, 0, &
                           FT_ERR_INVALID_ARG, "layer past end")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), TARGET_ID, FOIL_ID, 1, -1, FT_ERR_INVALID_ARG, "position -1")
    call expect_pair_error(CLEAN(:, 1), CORRUPT(:, 1), TARGET_ID, FOIL_ID, 1, N_TOK, &
                           FT_ERR_INVALID_ARG, "position past end")

    patch = 0.0_real32
    call ft_trace_replay(model, CLEAN(:, 1), logits, st, 1, 0, patch=patch(1:N_EMBD - 1))
    call require(st%code == FT_ERR_INVALID_ARG, "reject short patch")
    patch(5) = ieee_value(1.0_real32, ieee_quiet_nan)
    call ft_trace_replay(model, CLEAN(:, 1), logits, st, 1, 0, patch=patch)
    call require(st%code == FT_ERR_INVALID_ARG, "reject NaN patch")
    patch(5) = ieee_value(1.0_real32, ieee_positive_inf)
    call ft_trace_replay(model, CLEAN(:, 1), logits, st, 1, 0, patch=patch)
    call require(st%code == FT_ERR_INVALID_ARG, "reject infinite patch")
    patch = 0.0_real32
    call ft_trace_replay(model, CLEAN(:, 1), logits, st, patch=patch)
    call require(st%code == FT_ERR_INVALID_ARG, "reject patch without a site")
    call ft_trace_replay(empty_model, CLEAN(:, 1), logits, st)
    call require(st%code == FT_ERR_INVALID_ARG, "reject unloaded model")
  end subroutine check_rejections

  subroutine expect_pair_error(clean_ids, corrupt_ids, target_tok, foil_tok, layer, pos0, code, what)
    integer(int32), intent(in) :: clean_ids(:), corrupt_ids(:), target_tok, foil_tok, code
    integer, intent(in) :: layer, pos0
    character(len=*), intent(in) :: what
    type(ft_trace_result_t) :: r

    call ft_trace_patch_pair(model, clean_ids, corrupt_ids, target_tok, foil_tok, layer, pos0, r, st)
    call require(st%code == code, "reject " // what)
  end subroutine expect_pair_error

  pure logical function same_real64(a, b)
    real(real64), intent(in) :: a, b

    same_real64 = .not. abs(a - b) > 0.0_real64
  end function same_real64

  !> The replay must also match the engine for biased Qwen2 blocks and packed
  !> weights, and must refuse a block type it does not implement.
  subroutine check_other_models()
    integer(int32), parameter :: TYPES(5) = [GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                                             GGML_TYPE_Q4_K, GGML_TYPE_Q6_K]
    real(real32), allocatable :: logits(:)
    integer :: i

    call ft_gen_synthetic_qwen2_gguf(PATH, 2, 32, 8, 4, 64, N_CTX, .true., st)
    call load_and_delete()
    call check_baseline(CLEAN(:, 2))
    do i = 1, size(TYPES)
      call ft_gen_synthetic_llama_quant_gguf(PATH, 1, 256, 8, 4, 256, N_CTX, TYPES(i), TYPES(i), &
                                             .true., .false., st)
      call load_and_delete()
      call check_baseline(CLEAN(:, 2))
    end do
    call ft_gen_synthetic_moe_gguf(PATH, "olmoe", 1, 32, 4, 2, 64, 4, 2, N_CTX, GGML_TYPE_F32, .true., st)
    call load_and_delete()
    call ft_trace_replay(model, CLEAN(:, 2), logits, st)
    call require(st%code == FT_ERR_UNSUPPORTED, "refuse a mixture-of-experts model")
  end subroutine check_other_models

end program test_trace_lab

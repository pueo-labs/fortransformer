!> Offline strict Fortran 2018 verification suite for model_foundry (Issue #54).
!> Verifies:
!>   1. Known-weight F32 GGUF round-trip parity vs fortransformer BEFORE training
!>   2. F64 central finite-difference gradient check across all 12 parameter tensors
!>   3. Causal masking invariance (future tokens cannot affect past logits)
!>   4. Single-batch overfit & genuine weight-movement proof
!>   5. Versioned FTFND001 checkpoint stop/resume exact equivalence + corruption rejection
!>   6. Held-out split hygiene & trained GGUF export reload parity in fortransformer
program test_foundry
  use fortransformer, only: int32, int64, real64, ft_status_t, ft_is_ok
  use mf_model, only: mf_config_t, mf_weights_t, mf_state_t, &
                      mf_state_init, mf_state_free, mf_weights_alloc, mf_weights_free, &
                      mf_weights_zero, mf_param_l2_diff, mf_forward_logits, &
                      mf_forward_backward, mf_adamw_step, mf_gradient_check_f64
  use mf_io, only: mf_ckpt_save, mf_ckpt_load
  use mf_task, only: MF_MAX_SEQ_LEN, mf_dataset_t, mf_eval_metrics_t, mf_parity_receipt_t, &
                     mf_build_weather_dataset, mf_train_epochs, mf_eval_model_on_split, &
                     mf_eval_unigram_control, mf_eval_rules_control, mf_verify_gguf_roundtrip
  implicit none

  call test_1_known_weight_gguf_parity()
  call test_2_f64_gradients_and_causal_mask()
  call test_3_single_batch_overfit_and_weight_move()
  call test_4_checkpoint_resume_and_corruption()
  call test_5_trained_export_and_controls()
  print '(a)', "test_foundry: all Issue #54 gradient, overfit, resume, split & GGUF parity checks passed"

contains

  subroutine del_quiet(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete", iostat=ios)
  end subroutine del_quiet

  !> 1. Known-weight F32 GGUF round-trip parity against fortransformer BEFORE training.
  subroutine test_1_known_weight_gguf_parity()
    type(mf_config_t) :: cfg
    type(mf_state_t) :: st
    type(mf_dataset_t) :: ds
    type(mf_parity_receipt_t) :: pr
    type(ft_status_t) :: status

    call mf_build_weather_dataset(ds, status)
    if (.not. ft_is_ok(status) .or. .not. ds%zero_overlap_verified) error stop "dataset build failed"

    call mf_state_init(st, cfg, 4242_int64)
    call mf_verify_gguf_roundtrip("mf_t1_init.gguf", cfg, st%w, ds%test, 4, pr, status)
    call del_quiet("mf_t1_init.gguf")
    if (.not. ft_is_ok(status) .or. .not. pr%loaded_ok) error stop "initial GGUF round-trip load failed"
    ! Pre-stated numeric tolerance: F64 trainer vs F32 fortransformer <= 5e-5 max abs logit diff
    if (pr%max_abs_logit_diff > 5.0e-5_real64) then
      print '(a,es12.4)', "FAIL initial GGUF max_abs_logit_diff=", pr%max_abs_logit_diff
      error stop "initial GGUF logit diff exceeded pre-stated 5e-5 tolerance"
    end if
    if (.not. pr%greedy_all_match) error stop "initial GGUF greedy token mismatch vs fortransformer"
    call mf_state_free(st)
  end subroutine test_1_known_weight_gguf_parity

  !> 2. Central finite-difference F64 gradient check across all 12 tensors + causal mask proof.
  subroutine test_2_f64_gradients_and_causal_mask()
    type(mf_config_t) :: cfg
    type(mf_state_t) :: st
    type(mf_dataset_t) :: ds
    type(ft_status_t) :: status
    real(real64) :: max_rel_err, causal_diff
    logical :: mask(MF_MAX_SEQ_LEN - 1)
    integer(int32) :: tseq1(8), tseq2(8)
    real(real64), allocatable :: l1(:,:), l2(:,:)

    ! Tiny fast F64 fixture for tight finite-difference verification
    cfg%n_embd = 8; cfg%n_heads = 2; cfg%n_kv_heads = 1; cfg%d_head = 4; cfg%n_ff = 16
    call mf_build_weather_dataset(ds, status)
    if (.not. ft_is_ok(status)) error stop "dataset build failed"
    call mf_state_init(st, cfg, 777_int64)

    mask = .false.
    mask(2:6) = .true.
    call mf_gradient_check_f64(cfg, st%w, ds%train(1)%toks(1:7), mask(1:6), max_rel_err)
    if (max_rel_err > 1.0e-5_real64) then
      print '(a,es12.4)', "FAIL F64 gradient check max_rel_err=", max_rel_err
      error stop "F64 finite-difference gradient check failed"
    end if

    ! Causal masking check: mutating future tokens (pos 6..8) must NOT affect logits at pos 1..5
    tseq1 = ds%train(1)%toks(1:8)
    tseq2 = tseq1
    tseq2(6) = 280_int32; tseq2(7) = 281_int32; tseq2(8) = 282_int32
    allocate (l1(cfg%n_vocab, 8), l2(cfg%n_vocab, 8))
    call mf_forward_logits(cfg, st%w, tseq1, l1)
    call mf_forward_logits(cfg, st%w, tseq2, l2)
    causal_diff = maxval(abs(l1(:, 1:5) - l2(:, 1:5)))
    deallocate (l1, l2)
    if (causal_diff > 1.0e-14_real64) error stop "causal mask leakage detected from future tokens"
    call mf_state_free(st)
  end subroutine test_2_f64_gradients_and_causal_mask

  !> 3. Single-batch overfit smoke test proving loss drops and weights genuinely move.
  subroutine test_3_single_batch_overfit_and_weight_move()
    type(mf_config_t) :: cfg
    type(mf_state_t) :: st
    type(mf_weights_t) :: w_init
    type(mf_dataset_t) :: ds
    type(ft_status_t) :: status
    logical :: mask(MF_MAX_SEQ_LEN - 1)
    real(real64) :: nll_start, nll_end, nll_cur, w_move
    integer :: s, ns

    call mf_build_weather_dataset(ds, status)
    if (.not. ft_is_ok(status)) error stop "dataset build failed"
    cfg%lr = 2.0e-2_real64
    call mf_state_init(st, cfg, 1957_int64)
    call mf_weights_alloc(cfg, w_init)
    w_init = st%w

    mask = .false.
    mask(ds%train(1)%intent_pos) = .true.
    mask(ds%train(1)%intent_pos + 1) = .true.
    call mf_forward_backward(cfg, st%w, ds%train(1)%toks(1:ds%train(1)%n_tok), &
                             mask(1:ds%train(1)%n_tok - 1), nll_start, ns, st%g, do_backward=.false.)

    do s = 1, 25
      call mf_weights_zero(st%g)
      call mf_forward_backward(cfg, st%w, ds%train(1)%toks(1:ds%train(1)%n_tok), &
                               mask(1:ds%train(1)%n_tok - 1), nll_cur, ns, st%g, do_backward=.true.)
      call mf_adamw_step(st, 1.0_real64)
    end do
    call mf_forward_backward(cfg, st%w, ds%train(1)%toks(1:ds%train(1)%n_tok), &
                             mask(1:ds%train(1)%n_tok - 1), nll_end, ns, st%g, do_backward=.false.)

    w_move = mf_param_l2_diff(st%w, w_init)
    if (nll_end >= 0.2_real64 * nll_start) error stop "single-batch overfit did not reduce loss >= 5x"
    if (w_move < 0.05_real64) error stop "weights did not genuinely move from initialization"

    call mf_weights_free(w_init)
    call mf_state_free(st)
  end subroutine test_3_single_batch_overfit_and_weight_move

  !> 4. Versioned FTFND001 checkpoint save/resume exact equivalence + corruption/mismatch checks.
  subroutine test_4_checkpoint_resume_and_corruption()
    type(mf_config_t) :: cfg, bad_cfg
    type(mf_state_t) :: st_full, st_part, st_res
    type(mf_dataset_t) :: ds
    type(ft_status_t) :: status
    integer(int64) :: tok1, tok2
    real(real64) :: l_full, l_part, l_res, w_diff
    integer :: u

    call mf_build_weather_dataset(ds, status)
    if (.not. ft_is_ok(status)) error stop "dataset build failed"

    ! Uninterrupted 6-step run
    call mf_state_init(st_full, cfg, 9999_int64)
    call mf_train_epochs(st_full, ds, 6, tok1, l_full)

    ! Split 3 + checkpoint + resume + 3
    call mf_state_init(st_part, cfg, 9999_int64)
    call mf_train_epochs(st_part, ds, 3, tok1, l_part)
    call mf_ckpt_save("mf_test.ckpt", st_part, ds%train_digest, ds%test_digest, status)
    if (.not. ft_is_ok(status)) error stop "checkpoint save failed"

    call mf_ckpt_load("mf_test.ckpt", cfg, ds%train_digest, ds%test_digest, st_res, status)
    if (.not. ft_is_ok(status)) error stop "checkpoint load failed: " // trim(status%message)
    if (st_res%step /= 3 .or. st_res%cursor /= st_part%cursor) error stop "checkpoint step/cursor mismatch"
    call mf_train_epochs(st_res, ds, 3, tok2, l_res)

    w_diff = mf_param_l2_diff(st_full%w, st_res%w)
    if (w_diff > 1.0e-12_real64 .or. abs(l_full - l_res) > 1.0e-12_real64) then
      error stop "resumed training diverged from uninterrupted run"
    end if

    ! Mismatched split digest must be rejected
    call mf_ckpt_load("mf_test.ckpt", cfg, repeat("0", 64), ds%test_digest, st_res, status)
    if (ft_is_ok(status)) error stop "split-digest mismatched checkpoint must fail"

    ! Mismatched model dimensions must be rejected
    bad_cfg = cfg; bad_cfg%n_embd = 16
    call mf_ckpt_load("mf_test.ckpt", bad_cfg, ds%train_digest, ds%test_digest, st_res, status)
    if (ft_is_ok(status)) error stop "dimension-mismatched checkpoint must fail"

    ! Corrupt/truncated checkpoint must be rejected
    open (newunit=u, file="mf_corrupt.ckpt", access="stream", form="unformatted", status="replace")
    write (u) "BADMAGIC"
    close (u)
    call mf_ckpt_load("mf_corrupt.ckpt", cfg, ds%train_digest, ds%test_digest, st_res, status)
    if (ft_is_ok(status)) error stop "corrupt checkpoint must fail"

    call del_quiet("mf_test.ckpt")
    call del_quiet("mf_corrupt.ckpt")
    call mf_state_free(st_full)
    call mf_state_free(st_part)
    call mf_state_free(st_res)
  end subroutine test_4_checkpoint_resume_and_corruption

  !> 5. Trained GGUF export loaded in a fresh fortransformer runtime matches trainer & beats controls.
  subroutine test_5_trained_export_and_controls()
    type(mf_config_t) :: cfg
    type(mf_state_t) :: st
    type(mf_dataset_t) :: ds
    type(mf_eval_metrics_t) :: m_untr, m_uni, m_rules, m_tr
    type(mf_parity_receipt_t) :: pr
    type(ft_status_t) :: status
    integer(int64) :: tok_seen
    real(real64) :: last_nll

    call mf_build_weather_dataset(ds, status)
    if (.not. ft_is_ok(status)) error stop "dataset build failed"

    call mf_state_init(st, cfg, 1957054_int64)
    call mf_eval_model_on_split(cfg, st%w, ds%test, ds%n_test, "untrained_init", m_untr)
    call mf_eval_unigram_control(ds, m_uni)
    call mf_eval_rules_control(ds, m_rules)

    call mf_train_epochs(st, ds, 40, tok_seen, last_nll)
    call mf_eval_model_on_split(cfg, st%w, ds%test, ds%n_test, "fortran_trained_f64", m_tr)
    call mf_verify_gguf_roundtrip("mf_t5_trained.gguf", cfg, st%w, ds%test, ds%n_test, pr, status)
    call del_quiet("mf_t5_trained.gguf")

    if (.not. ft_is_ok(status) .or. .not. pr%loaded_ok) error stop "trained GGUF reload failed"
    if (pr%max_abs_logit_diff > 5.0e-5_real64) error stop "trained GGUF logit parity failed"
    if (.not. pr%greedy_all_match) error stop "trained GGUF greedy predictions diverged from trainer"
    if (m_tr%weighted_ppl >= 0.1_real64 * m_untr%weighted_ppl) error stop "held-out PPL did not drop substantially"
    if (m_tr%accuracy <= m_uni%accuracy) error stop "trained model did not beat unigram control on held-out split"
    if (m_rules%accuracy < 0.99_real64) error stop "rules baseline sanity check failed"

    call mf_state_free(st)
  end subroutine test_5_trained_export_and_controls

end program test_foundry

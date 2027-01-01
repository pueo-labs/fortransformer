!> Offline unit, numerical, adversarial, and integration test suite for the
!> Issue #183 soft-target decision distillation experiment.
program test_distill
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
                                           ieee_positive_inf, ieee_negative_inf, &
                                           ieee_is_finite
  use fortransformer, only: real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_decision_head_t, ft_decision_result_t, &
                            ft_decision_fit, ft_decision_predict
  use ft_fixture_gen, only: ft_gen_synthetic_qwen2_gguf
  use dd_head, only: dd_head_t, dd_result_t, dd_fit_config_t, dd_fit_stats_t, &
                     dd_grad_check_t, dd_snapshot_t, &
                     dd_align_soft_targets, dd_one_hot_targets, &
                     dd_check_gradients, dd_head_fit_soft, dd_head_predict, &
                     dd_head_digest, dd_snapshot_capture, dd_snapshot_rollback
  use dd_experiment, only: dd_arm_metrics_t, dd_exp_report_t, &
                           dd_classify_verdict, dd_run_frozen_experiment, &
                           dd_run_gguf_experiment, DD_CLASS_NAMES, DD_TEACHER_NAMES
  implicit none

  call test_hard_parity_with_core()
  call test_explicit_class_alignment()
  call test_invalid_inputs_and_caps()
  call test_finite_difference_gradients()
  call test_snapshot_and_rollback()
  call test_verdict_branches()
  call test_gradient_rejections()
  call test_frozen_continual_experiment()
  call test_fixture_gguf_integration()

  print '(a)', "test_distill: parity, alignment, gradients, controls, rollback, continual arms, and fixture GGUF passed"

contains

  !> Verify one-hot soft targets match core ft_decision_fit bit-for-bit within 1e-14.
  subroutine test_hard_parity_with_core()
    type(ft_decision_head_t) :: core_head
    type(dd_head_t) :: soft_head
    type(ft_decision_result_t), allocatable :: r_core
    type(dd_result_t) :: r_soft
    type(ft_status_t) :: st
    type(dd_fit_config_t) :: cfg
    real(real32) :: x(3, 8), probe(3, 4)
    integer, parameter :: targets(8) = [1, 1, 2, 2, 3, 3, 4, 4]
    real(real64), allocatable :: q(:,:)
    integer :: i, c

    allocate(r_core)

    x = reshape([ &
      1.0_real32,  0.1_real32, -0.2_real32, &
      1.4_real32, -0.1_real32,  0.1_real32, &
     -0.2_real32,  1.2_real32,  0.1_real32, &
      0.1_real32,  1.5_real32, -0.2_real32, &
     -0.1_real32, -0.2_real32,  1.3_real32, &
      0.2_real32,  0.1_real32,  1.6_real32, &
     -1.2_real32, -1.0_real32, -0.9_real32, &
     -1.5_real32, -0.8_real32, -1.1_real32], shape(x))

    probe = reshape([ &
      1.1_real32,  0.0_real32,  0.0_real32, &
      0.0_real32,  1.3_real32,  0.0_real32, &
      0.0_real32,  0.0_real32,  1.4_real32, &
     -1.0_real32, -1.0_real32, -1.0_real32], shape(probe))

    call ft_decision_fit(core_head, x, targets, DD_CLASS_NAMES, st)
    if (.not. ft_is_ok(st)) error stop "core fit failed: " // trim(st%message)

    call dd_one_hot_targets(targets, 4, q, st, require_all=.true.)
    if (.not. ft_is_ok(st)) error stop "one-hot failed: " // trim(st%message)

    cfg = dd_fit_config_t(steps=160, lr=1.0_real64, l2=0.001_real64, &
                          anchor_l2=0.0_real64, keep_center=.false.)
    call dd_head_fit_soft(soft_head, x, q, DD_CLASS_NAMES, st, cfg=cfg)
    if (.not. ft_is_ok(st)) error stop "soft one-hot fit failed: " // trim(st%message)

    do i = 1, 4
      call ft_decision_predict(core_head, probe(:, i), r_core, st)
      if (.not. ft_is_ok(st)) error stop "core predict failed"
      call dd_head_predict(soft_head, probe(:, i), r_soft, st)
      if (.not. ft_is_ok(st)) error stop "soft predict failed"
      if (r_core%selected /= r_soft%selected .or. r_core%winner /= r_soft%winner) then
        error stop "parity class mismatch"
      end if
      if (trim(r_core%label) /= trim(r_soft%label) .or. trim(r_core%reason) /= trim(r_soft%reason)) then
        error stop "parity label/reason mismatch"
      end if
      do c = 1, 4
        if (abs(r_core%probabilities(c) - r_soft%probabilities(c)) > 1.0e-14_real64) then
          error stop "parity probability drift"
        end if
      end do
    end do
  end subroutine test_hard_parity_with_core

  !> Verify explicit class alignment across permuted teacher names and invalid alignments.
  subroutine test_explicit_class_alignment()
    type(ft_status_t) :: st
    real(real64) :: raw_rev(4, 2), expected(4, 2)
    real(real64), allocatable :: aligned(:,:)
    character(len=8) :: bad_names(4), dup_names(4)
    integer :: i, j

    ! DD_TEACHER_NAMES = ["decline", "peak", "rms", "mean"]
    ! DD_CLASS_NAMES   = ["mean", "rms", "peak", "decline"]
    raw_rev(:, 1) = [0.10_real64, 0.20_real64, 0.30_real64, 0.40_real64]
    raw_rev(:, 2) = [0.00_real64, 0.50_real64, 0.00_real64, 0.50_real64]
    expected(:, 1) = [0.40_real64, 0.30_real64, 0.20_real64, 0.10_real64]
    expected(:, 2) = [0.50_real64, 0.00_real64, 0.50_real64, 0.00_real64]

    call dd_align_soft_targets(raw_rev, DD_TEACHER_NAMES, DD_CLASS_NAMES, aligned, st)
    if (.not. ft_is_ok(st)) error stop "valid permutation alignment failed"
    do i = 1, 2
      do j = 1, 4
        if (abs(aligned(j, i) - expected(j, i)) > 1.0e-15_real64) then
          error stop "aligned probability value mismatch"
        end if
      end do
    end do

    ! Missing / mismatched class name must fail.
    bad_names = [character(len=8) :: "decline", "peak", "rms", "other"]
    call dd_align_soft_targets(raw_rev, bad_names, DD_CLASS_NAMES, aligned, st)
    if (ft_is_ok(st)) error stop "mismatched class name was not rejected"

    ! Duplicate class name must fail.
    dup_names = [character(len=8) :: "mean", "rms", "peak", "mean"]
    call dd_align_soft_targets(raw_rev, dup_names, DD_CLASS_NAMES, aligned, st)
    if (ft_is_ok(st)) error stop "duplicate class name was not rejected"
  end subroutine test_explicit_class_alignment

  !> Verify zero-probability safety, non-finite/invalid distribution rejection, and caps.
  subroutine test_invalid_inputs_and_caps()
    type(dd_head_t) :: head
    type(dd_result_t) :: res
    type(ft_status_t) :: st
    type(dd_fit_config_t) :: cfg
    real(real32) :: x(2, 4), x_nan(2, 4), x_huge(2, 4)
    real(real32), allocatable :: x_oversized(:,:)
    real(real64) :: q_ok(2, 4), q_bad(2, 4), q_ov(2, 2), nan64, inf64
    character(len=8), parameter :: two_names(2) = [character(len=8) :: "left", "right"]

    nan64 = ieee_value(0.0_real64, ieee_quiet_nan)
    inf64 = ieee_value(0.0_real64, ieee_positive_inf)

    x = reshape([-1.0_real32, 0.0_real32, -2.0_real32, 0.0_real32, &
                  1.0_real32, 0.0_real32,  2.0_real32, 0.0_real32], shape(x))
    ! Exact zeros in soft targets must succeed without FPE traps.
    q_ok = reshape([1.0_real64, 0.0_real64, 0.8_real64, 0.2_real64, &
                    0.0_real64, 1.0_real64, 0.1_real64, 0.9_real64], shape(q_ok))

    call dd_head_fit_soft(head, x, q_ok, two_names, st)
    if (.not. ft_is_ok(st)) error stop "zero-entry soft target fit failed"

    ! Negative probability must fail and leave head unavailable.
    q_bad = q_ok
    q_bad(1, 1) = -0.1_real64
    q_bad(2, 1) = 1.1_real64
    call dd_head_fit_soft(head, x, q_bad, two_names, st)
    if (ft_is_ok(st) .or. head%ready) error stop "negative probability not rejected"

    ! Zero-sum column must fail.
    q_bad = q_ok
    q_bad(:, 2) = 0.0_real64
    call dd_head_fit_soft(head, x, q_bad, two_names, st)
    if (ft_is_ok(st) .or. head%ready) error stop "zero-sum column not rejected"

    ! Unnormalized column (sum != 1) must fail.
    q_bad = q_ok
    q_bad(:, 3) = [0.4_real64, 0.4_real64]
    call dd_head_fit_soft(head, x, q_bad, two_names, st)
    if (ft_is_ok(st)) error stop "unnormalized column not rejected"

    ! NaN / Inf in soft targets must fail.
    q_bad = q_ok
    q_bad(1, 1) = nan64
    call dd_head_fit_soft(head, x, q_bad, two_names, st)
    if (ft_is_ok(st)) error stop "NaN soft target not rejected"

    q_bad = q_ok
    q_bad(2, 1) = inf64
    call dd_head_fit_soft(head, x, q_bad, two_names, st)
    if (ft_is_ok(st)) error stop "Inf soft target not rejected"

    ! NaN / -Inf in features must fail.
    x_nan = x
    x_nan(2, 1) = ieee_value(0.0_real32, ieee_quiet_nan)
    call dd_head_fit_soft(head, x_nan, q_ok, two_names, st)
    if (ft_is_ok(st)) error stop "NaN feature not rejected"

    x_nan = x
    x_nan(1, 2) = ieee_value(0.0_real32, ieee_negative_inf)
    call dd_head_fit_soft(head, x_nan, q_ok, two_names, st)
    if (ft_is_ok(st)) error stop "-Inf feature not rejected"

    ! Hyperparameter bounds.
    cfg = dd_fit_config_t(steps=0)
    call dd_head_fit_soft(head, x, q_ok, two_names, st, cfg=cfg)
    if (ft_is_ok(st)) error stop "zero steps not rejected"

    cfg = dd_fit_config_t(steps=2001)
    call dd_head_fit_soft(head, x, q_ok, two_names, st, cfg=cfg)
    if (ft_is_ok(st)) error stop "oversized steps not rejected"

    cfg = dd_fit_config_t(lr=-0.5_real64)
    call dd_head_fit_soft(head, x, q_ok, two_names, st, cfg=cfg)
    if (ft_is_ok(st)) error stop "negative lr not rejected"

    ! Feature dimension cap guard (> 16384).
    allocate(x_oversized(16385, 2))
    x_oversized = 0.0_real32
    q_ov = reshape([1.0_real64, 0.0_real64, 0.0_real64, 1.0_real64], shape(q_ov))
    call dd_head_fit_soft(head, x_oversized, q_ov, two_names, st)
    if (ft_is_ok(st)) error stop "oversized feature dim not rejected"
    deallocate(x_oversized)

    ! Extreme binary32 magnitudes must stay finite via binary64 centering/normalization.
    x_huge(2, :) = 0.0_real32
    x_huge(1, :) = [huge(1.0_real32), huge(1.0_real32), -huge(1.0_real32), -huge(1.0_real32)]
    call dd_head_fit_soft(head, x_huge, q_ok, two_names, st)
    if (.not. ft_is_ok(st)) error stop "huge finite feature failed"
    call dd_head_predict(head, x_huge(:, 1), res, st)
    if (.not. ft_is_ok(st) .or. res%selected /= 1 .or. .not. all(ieee_is_finite(res%probabilities))) then
      error stop "huge finite prediction failed"
    end if
  end subroutine test_invalid_inputs_and_caps

  !> Check analytic gradients against central finite differences across dense,
  !> sparse-zero, and anchor-regularized soft targets.
  subroutine test_finite_difference_gradients()
    type(dd_grad_check_t) :: rep
    type(ft_status_t) :: st
    real(real64) :: f(4, 5), q_dense(3, 5), q_sparse(3, 5)
    real(real64) :: w(4, 3), b(3), aw(4, 3), ab(3)

    f = reshape([ &
       0.5_real64, -0.3_real64,  0.2_real64,  0.8_real64, &
      -0.4_real64,  0.7_real64, -0.1_real64,  0.2_real64, &
       0.1_real64,  0.2_real64,  0.9_real64, -0.5_real64, &
      -0.6_real64, -0.4_real64,  0.3_real64,  0.1_real64, &
       0.3_real64,  0.5_real64, -0.7_real64,  0.4_real64], shape(f))

    q_dense = reshape([ &
      0.70_real64, 0.20_real64, 0.10_real64, &
      0.15_real64, 0.65_real64, 0.20_real64, &
      0.10_real64, 0.15_real64, 0.75_real64, &
      0.34_real64, 0.33_real64, 0.33_real64, &
      0.25_real64, 0.50_real64, 0.25_real64], shape(q_dense))

    q_sparse = reshape([ &
      1.00_real64, 0.00_real64, 0.00_real64, &
      0.00_real64, 0.60_real64, 0.40_real64, &
      0.00_real64, 0.00_real64, 1.00_real64, &
      0.50_real64, 0.50_real64, 0.00_real64, &
      0.00_real64, 1.00_real64, 0.00_real64], shape(q_sparse))

    w = reshape([ &
       0.3_real64, -0.2_real64,  0.1_real64,  0.4_real64, &
      -0.1_real64,  0.5_real64, -0.3_real64,  0.2_real64, &
       0.2_real64, -0.4_real64,  0.6_real64, -0.1_real64], shape(w))
    b = [0.15_real64, -0.25_real64, 0.10_real64]
    aw = 0.5_real64 * w
    ab = -0.5_real64 * b

    call dd_check_gradients(f, q_dense, w, b, 0.005_real64, 1.0e-6_real64, rep, st)
    if (.not. ft_is_ok(st) .or. .not. rep%passed .or. rep%n_checked /= 15) then
      error stop "dense soft-target finite-difference gradient check failed"
    end if

    call dd_check_gradients(f, q_sparse, w, b, 0.002_real64, 1.0e-6_real64, rep, st)
    if (.not. ft_is_ok(st) .or. .not. rep%passed) then
      error stop "sparse-zero soft-target finite-difference gradient check failed"
    end if

    call dd_check_gradients(f, q_dense, w, b, 0.001_real64, 1.0e-6_real64, rep, st, &
                            anchor_w=aw, anchor_b=ab, anchor_l2=0.05_real64)
    if (.not. ft_is_ok(st) .or. .not. rep%passed) then
      error stop "anchor-regularized finite-difference gradient check failed"
    end if
  end subroutine test_finite_difference_gradients

  !> Verify versioned snapshot capture, rollback bit-identity, and base-digest mismatch refusal.
  subroutine test_snapshot_and_rollback()
    type(dd_head_t) :: h0, h1, restored
    type(dd_snapshot_t) :: snap
    type(dd_fit_config_t) :: cfg
    type(ft_status_t) :: st
    real(real32) :: x(2, 4)
    real(real64) :: q0(2, 4), q1(2, 4)
    character(len=8), parameter :: two_names(2) = [character(len=8) :: "left", "right"]
    character(len=64) :: d0, d1, d_rest

    x = reshape([-1.0_real32, 0.0_real32, -2.0_real32, 0.0_real32, &
                  1.0_real32, 0.0_real32,  2.0_real32, 0.0_real32], shape(x))
    q0 = reshape([1.0_real64, 0.0_real64, 1.0_real64, 0.0_real64, &
                  0.0_real64, 1.0_real64, 0.0_real64, 1.0_real64], shape(q0))
    q1 = reshape([0.2_real64, 0.8_real64, 0.2_real64, 0.8_real64, &
                  0.8_real64, 0.2_real64, 0.8_real64, 0.2_real64], shape(q1))

    call dd_head_fit_soft(h0, x, q0, two_names, st, base_digest="base_sha256_aaa")
    if (.not. ft_is_ok(st)) error stop "h0 fit failed"
    d0 = dd_head_digest(h0)

    call dd_snapshot_capture(h0, snap, st)
    if (.not. ft_is_ok(st)) error stop "snapshot capture failed"

    cfg = dd_fit_config_t(steps=40, lr=0.8_real64, l2=0.001_real64, keep_center=.true.)
    call dd_head_fit_soft(h1, x, q1, two_names, st, cfg=cfg, init_head=h0, base_digest="base_sha256_aaa")
    if (.not. ft_is_ok(st)) error stop "h1 update failed"
    d1 = dd_head_digest(h1)
    if (d1 == d0) error stop "update did not change head digest"

    ! Warm-start with wrong base digest must fail.
    call dd_head_fit_soft(h1, x, q1, two_names, st, cfg=cfg, init_head=h0, base_digest="base_sha256_wrong")
    if (ft_is_ok(st)) error stop "mismatched base digest on warm-start was not rejected"

    ! Rollback with wrong base digest must fail.
    call dd_snapshot_rollback(snap, "base_sha256_wrong", restored, st)
    if (ft_is_ok(st)) error stop "mismatched base digest on rollback was not rejected"

    ! Rollback with matching base digest must restore bit-identical head.
    call dd_snapshot_rollback(snap, "base_sha256_aaa", restored, st)
    if (.not. ft_is_ok(st)) error stop "valid rollback failed"
    d_rest = dd_head_digest(restored)
    if (d_rest /= d0 .or. restored%version /= h0%version) then
      error stop "rollback did not restore original head digest"
    end if
  end subroutine test_snapshot_and_rollback

  subroutine test_gradient_rejections()
    type(dd_grad_check_t) :: rep
    type(ft_status_t) :: st
    real(real64), parameter :: eps = 1.0e-6_real64
    real(real64) :: x(1,1), w(1,2), b(2), q(2,1)
    real(real64) :: wide(1,65), many(65), target(65,1)

    x = 1
    w = 0
    b = 0
    q = 0.5_real64
    call dd_check_gradients(x,q,w,b,0.0_real64,eps,rep,st)
    if (.not. ft_is_ok(st) .or. .not. rep%passed .or. rep%n_checked /= 4) error stop "valid gradient case"

    call dd_check_gradients(x(:,:0),q(:,:0),w,b,0.0_real64,eps,rep,st)
    if (ft_is_ok(st) .or. rep%passed) error stop "empty gradient check"
    wide = 0
    many = 0
    target = 1.0_real64 / 65.0_real64
    call dd_check_gradients(x,target,wide,many,0.0_real64,eps,rep,st)
    if (ft_is_ok(st) .or. rep%passed) error stop "oversized gradient class table"
    call dd_check_gradients(x,q,w,b,0.0_real64,eps,rep,st,w(:,:1),b,0.1_real64)
    if (ft_is_ok(st) .or. rep%passed) error stop "gradient anchor shape mismatch"
    call dd_check_gradients(x,q,w,b,0.0_real64,eps,rep,st,anchor_l2=0.1_real64)
    if (ft_is_ok(st) .or. rep%passed) error stop "missing gradient anchors"

    q(1,1) = ieee_value(0.0_real64,ieee_quiet_nan)
    call dd_check_gradients(x,q,w,b,0.0_real64,eps,rep,st)
    if (ft_is_ok(st) .or. rep%passed) error stop "nonfinite gradient target"
    q = 0.5_real64
    x = ieee_value(0.0_real64,ieee_positive_inf)
    call dd_check_gradients(x,q,w,b,0.0_real64,eps,rep,st)
    if (ft_is_ok(st) .or. rep%passed) error stop "nonfinite gradient feature"
    x = 1
    w = 1
    call dd_check_gradients(x,q,w,b,0.0_real64,tiny(1.0_real64),rep,st)
    if (ft_is_ok(st) .or. rep%passed) error stop "unrepresentable finite difference"
  end subroutine test_gradient_rejections

  !> Verify all four verdict branches of dd_classify_verdict.
  subroutine test_verdict_branches()
    type(dd_arm_metrics_t) :: nc, h, s, m
    character(len=32) :: v

    nc = dd_arm_metrics_t(conflict_acc=0.20_real64, past_regression=0.00_real64)
    h  = dd_arm_metrics_t(conflict_acc=0.80_real64, past_regression=0.25_real64, &
                          transfer_acc=0.70_real64, first_attempt_acc=0.75_real64, &
                          wrong_call_rate=0.10_real64)
    s  = dd_arm_metrics_t(conflict_acc=0.85_real64, past_regression=0.03_real64, &
                          transfer_acc=0.80_real64, first_attempt_acc=0.85_real64, &
                          wrong_call_rate=0.02_real64)
    m  = s
    v = dd_classify_verdict(nc, h, s, m)
    if (trim(v) /= "SOFT_IMPROVES") error stop "expected SOFT_IMPROVES"

    s%past_regression = 0.12_real64
    m%past_regression = 0.04_real64
    m%first_attempt_acc = 0.88_real64
    v = dd_classify_verdict(nc, h, s, m)
    if (trim(v) /= "MIXED_RETENTION_REQUIRED") error stop "expected MIXED_RETENTION_REQUIRED"

    m%past_regression = 0.10_real64
    v = dd_classify_verdict(nc, h, s, m)
    if (trim(v) /= "PARTIAL_GAIN_STILL_FORGETS") error stop "expected PARTIAL_GAIN_STILL_FORGETS"

    s%past_regression = 0.30_real64
    m%past_regression = 0.30_real64
    v = dd_classify_verdict(nc, h, s, m)
    if (trim(v) /= "STOP_NO_ADVANTAGE") error stop "expected STOP_NO_ADVANTAGE"
  end subroutine test_verdict_branches

  !> Verify the full frozen continual-retention experiment, negative controls, and reproducibility.
  subroutine test_frozen_continual_experiment()
    type(dd_exp_report_t) :: rep
    type(ft_status_t) :: st

    call dd_run_frozen_experiment(rep, st)
    if (.not. ft_is_ok(st)) error stop "frozen experiment failed: " // trim(st%message)
    if (.not. rep%base_unchanged) error stop "frozen base_unchanged false"
    if (.not. rep%grad_check%passed) error stop "frozen grad_check failed"
    if (.not. rep%rollback_verified) error stop "frozen rollback failed"
    if (.not. rep%reproducible) error stop "frozen experiment not reproducible"
    if (abs(rep%no_change%past_regression) > 1.0e-15_real64) error stop "no_change had nonzero past regression"
    if (.not. rep%drift_detected) error stop "planted teacher_drift negative control was not detected"
    if (trim(rep%verdict) /= "PARTIAL_GAIN_STILL_FORGETS") error stop "unexpected frozen verdict: " // trim(rep%verdict)
    if (rep%mixed_retention%past_regression > rep%hard_labels%past_regression) then
      error stop "mixed_retention regressed past tasks more than hard_labels"
    end if
    if (rep%mixed_retention%conflict_acc <= rep%no_change%conflict_acc) then
      error stop "mixed_retention failed to adapt to Family C"
    end if
  end subroutine test_frozen_continual_experiment

  !> Verify end-to-end frozen GGUF feature extraction, teacher alignment, and
  !> untouched base weights on a temporary synthetic Qwen2 GGUF fixture.
  subroutine test_fixture_gguf_integration()
    type(dd_exp_report_t) :: rep
    type(ft_status_t) :: st
    character(len=*), parameter :: TMP_PATH = "dd_test_fixture.gguf"
    integer :: u, rc
    logical :: exists

    inquire(file=TMP_PATH, exist=exists)
    if (exists) then
      open(newunit=u, file=TMP_PATH, status="old", iostat=rc)
      if (rc == 0) close(u, status="delete", iostat=rc)
    end if

    call ft_gen_synthetic_qwen2_gguf(TMP_PATH, 2, 32, 4, 2, 64, 512, .true., st)
    if (.not. ft_is_ok(st)) error stop "fixture generation failed: " // trim(st%message)

    call dd_run_gguf_experiment(TMP_PATH, .true., rep, st)

    open(newunit=u, file=TMP_PATH, status="old", iostat=rc)
    if (rc == 0) close(u, status="delete", iostat=rc)

    if (.not. ft_is_ok(st)) error stop "fixture GGUF experiment failed: " // trim(st%message)
    if (.not. rep%base_unchanged) error stop "fixture GGUF SHA-256 changed"
    if (.not. rep%grad_check%passed) error stop "fixture GGUF gradient check failed"
    if (.not. rep%rollback_verified) error stop "fixture GGUF rollback failed"
    if (.not. rep%reproducible) error stop "fixture GGUF run not reproducible"
    if (len_trim(rep%base_digest) /= 64) error stop "missing fixture base digest"
  end subroutine test_fixture_gguf_integration

end program test_distill

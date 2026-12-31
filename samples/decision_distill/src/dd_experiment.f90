!> Bounded offline soft-target decision distillation and continual retention
!> experiment harness (Issue #183).
!>
!> Evaluates four matched adaptation arms plus a planted teacher-drift negative
!> control across frozen disjoint task families (A, B), an untouched held-out
!> transfer split (T), and an intentionally conflicting sequential family (C).
!> Also provides a read-only GGUF evaluation path (for real local GGUF models
!> or temporary synthetic fixtures) verifying untouched base weights via SHA-256.
module dd_experiment
  use, intrinsic :: iso_fortran_env, only: output_unit
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                            FT_ERR_INVALID_ARG, FT_ERR_LIMIT, &
                            ft_decision_result_t, ft_decision_tokens, &
                            ft_rng_t, ft_rng_seed, ft_rng_next_u32, ft_rng_uniform_from_u32, &
                            ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update_str, &
                            ft_sha256_final, ft_sha256_file, ft_json_real64, &
                            ft_model_t, ft_model_load, ft_model_free, &
                            ft_workspace_t, ft_workspace_init, ft_workspace_free, &
                            ft_kv_cache_t, ft_model_cache_init, ft_kv_cache_free, FT_KV_F16, &
                            ft_tokenizer_encode, ft_chat_msg_t, ft_chat_format_tokens, &
                            FT_CHAT_CHATML, ft_prefill_features, ft_prefill_ref
  use dd_head, only: dd_head_t, dd_result_t, dd_fit_config_t, dd_fit_stats_t, &
                     dd_grad_check_t, dd_snapshot_t, dd_align_soft_targets, &
                     dd_one_hot_targets, dd_head_fit_soft, dd_head_predict, &
                     dd_head_digest, dd_check_gradients, dd_snapshot_capture, &
                     dd_snapshot_rollback
  implicit none
  private

  integer, parameter, public :: DD_N_CLASSES = 4
  integer, parameter, public :: DD_SYNTH_DIM = 32
  integer(int64), parameter, public :: DD_DEFAULT_SEED = 1832026_int64

  integer, parameter, public :: DD_N_TRAIN_A = 24
  integer, parameter, public :: DD_N_EVAL_A = 24
  integer, parameter, public :: DD_N_TRAIN_B = 24
  integer, parameter, public :: DD_N_EVAL_B = 24
  integer, parameter, public :: DD_N_EVAL_T = 32
  integer, parameter, public :: DD_N_TRAIN_C = 32
  integer, parameter, public :: DD_N_EVAL_C = 24
  integer, parameter, public :: DD_N_RETENTION = 16

  character(len=8), parameter, public :: DD_CLASS_NAMES(DD_N_CLASSES) = &
    [character(len=8) :: "mean", "rms", "peak", "decline"]
  character(len=8), parameter, public :: DD_TEACHER_NAMES(DD_N_CLASSES) = &
    [character(len=8) :: "decline", "peak", "rms", "mean"]

  type, public :: dd_split_t
    real(real32), allocatable :: x(:,:)
    integer, allocatable :: y(:)
    real(real64), allocatable :: teacher_raw(:,:)
    real(real64), allocatable :: drift_raw(:,:)
    integer :: n = 0
  end type dd_split_t

  type, public :: dd_suite_t
    integer :: dim = 0
    integer(int64) :: seed = 0_int64
    character(len=64) :: split_digest = ""
    type(dd_split_t) :: train_a
    type(dd_split_t) :: eval_a
    type(dd_split_t) :: train_b
    type(dd_split_t) :: eval_b
    type(dd_split_t) :: eval_t
    type(dd_split_t) :: train_c
    type(dd_split_t) :: eval_c
  end type dd_suite_t

  type, public :: dd_arm_metrics_t
    character(len=20) :: arm_name = ""
    integer :: n_eval_total = 0
    integer :: n_past_eval = 0
    integer :: n_transfer_eval = 0
    integer :: n_conflict_eval = 0
    integer :: first_correct = 0
    integer :: selective_correct = 0
    integer :: abstained = 0
    integer :: wrong_calls = 0
    real(real64) :: first_attempt_acc = 0.0_real64
    real(real64) :: selective_acc = 0.0_real64
    real(real64) :: abstention_rate = 0.0_real64
    real(real64) :: wrong_call_rate = 0.0_real64
    real(real64) :: past_stage0_acc = 0.0_real64
    real(real64) :: past_after_acc = 0.0_real64
    real(real64) :: past_regression = 0.0_real64
    real(real64) :: transfer_acc = 0.0_real64
    real(real64) :: transfer_brier = 0.0_real64
    real(real64) :: conflict_acc = 0.0_real64
    real(real64) :: final_kl = 0.0_real64
    real(real64) :: runtime_ms = 0.0_real64
    integer(int64) :: peak_bytes = 0_int64
    character(len=64) :: head_digest = ""
  end type dd_arm_metrics_t

  type, public :: dd_exp_report_t
    character(len=24) :: mode = ""
    character(len=64) :: base_digest = ""
    character(len=64) :: base_digest_after = ""
    logical :: base_unchanged = .false.
    character(len=64) :: split_digest = ""
    integer :: student_c_errors = 0
    integer :: student_c_abstained = 0
    type(dd_grad_check_t) :: grad_check
    logical :: rollback_verified = .false.
    logical :: reproducible = .false.
    type(dd_arm_metrics_t) :: no_change
    type(dd_arm_metrics_t) :: hard_labels
    type(dd_arm_metrics_t) :: soft_targets
    type(dd_arm_metrics_t) :: mixed_retention
    type(dd_arm_metrics_t) :: teacher_drift
    logical :: drift_detected = .false.
    character(len=32) :: verdict = ""
  end type dd_exp_report_t

  public :: dd_build_frozen_suite
  public :: dd_classify_verdict
  public :: dd_run_frozen_experiment
  public :: dd_run_gguf_experiment
  public :: dd_print_report_table
  public :: dd_print_report_json

contains

  !> Deterministic Box-Muller standard normal sample from ft_rng_t.
  subroutine next_normal(rng, z1, z2)
    type(ft_rng_t), intent(inout) :: rng
    real(real64), intent(out) :: z1, z2
    real(real64), parameter :: TWO_PI = 6.28318530717958647692_real64
    integer(int64) :: u32_a, u32_b
    real(real64) :: u1, u2, r, theta

    call ft_rng_next_u32(rng, u32_a)
    call ft_rng_next_u32(rng, u32_b)
    u1 = max(1.0e-12_real64, real(ft_rng_uniform_from_u32(u32_a), real64))
    u2 = real(ft_rng_uniform_from_u32(u32_b), real64)
    r = sqrt(-2.0_real64 * log(u1))
    theta = TWO_PI * u2
    z1 = r * cos(theta)
    z2 = r * sin(theta)
  end subroutine next_normal

  !> Max-shifted softmax returning normalized probabilities in binary64.
  pure subroutine softmax_k(z, p)
    real(real64), intent(in) :: z(DD_N_CLASSES)
    real(real64), intent(out) :: p(DD_N_CLASSES)
    real(real64) :: peak, s
    integer :: j

    peak = maxval(z)
    s = 0.0_real64
    do j = 1, DD_N_CLASSES
      p(j) = exp(z(j) - peak)
      s = s + p(j)
    end do
    do j = 1, DD_N_CLASSES
      p(j) = p(j) / s
    end do
  end subroutine softmax_k

  !> Generate one frozen split in the deterministic 32-D feature space.
  !> family_id: 1=A (base), 2=B (disjoint domain), 3=T (held-out transfer), 4=C (conflicting).
  subroutine generate_split(rng, proto_shared, proto_fam, proto_conflict, &
                            family_id, n_cases, noise_sd, split, st)
    type(ft_rng_t), intent(inout) :: rng
    real(real64), intent(in) :: proto_shared(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64), intent(in) :: proto_fam(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64), intent(in) :: proto_conflict(DD_SYNTH_DIM, DD_N_CLASSES)
    integer, intent(in) :: family_id, n_cases
    real(real64), intent(in) :: noise_sd
    type(dd_split_t), intent(out) :: split
    type(ft_status_t), intent(out) :: st
    real(real64) :: v(DD_SYNTH_DIM), z1, z2, t_logits(DD_N_CLASSES), d_logits(DD_N_CLASSES)
    real(real64) :: p_cal(DD_N_CLASSES), p_drift(DD_N_CLASSES)
    real(real64) :: w_shared, w_fam, w_conf, dot_s, dot_f, dot_c
    integer :: i, m, cls, rival, j, rc

    split%n = n_cases
    allocate(split%x(DD_SYNTH_DIM, n_cases), split%y(n_cases), &
             split%teacher_raw(DD_N_CLASSES, n_cases), &
             split%drift_raw(DD_N_CLASSES, n_cases), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate synthetic split")
      return
    end if

    do i = 1, n_cases
      cls = 1 + mod(i - 1, DD_N_CLASSES)
      rival = 1 + mod(cls, DD_N_CLASSES)
      split%y(i) = cls

      select case (family_id)
      case (1)
        w_shared = 1.00_real64
        w_fam = 0.65_real64
        w_conf = 0.00_real64
      case (2)
        w_shared = 0.90_real64
        w_fam = 0.75_real64
        w_conf = 0.00_real64
      case (3)
        w_shared = 0.85_real64
        w_fam = 0.55_real64
        w_conf = 0.25_real64
      case default
        ! Family C: intentionally conflicting cues where secondary cues pull
        ! toward a rival class while conflict subspace distinguishes the true class.
        w_shared = 0.35_real64
        w_fam = -0.80_real64
        w_conf = 1.25_real64
      end select

      do m = 1, DD_SYNTH_DIM, 2
        call next_normal(rng, z1, z2)
        v(m) = w_shared * proto_shared(m, cls) + w_fam * proto_fam(m, cls) + &
               w_conf * proto_conflict(m, cls) + noise_sd * z1
        if (m + 1 <= DD_SYNTH_DIM) then
          v(m + 1) = w_shared * proto_shared(m + 1, cls) + w_fam * proto_fam(m + 1, cls) + &
                     w_conf * proto_conflict(m + 1, cls) + noise_sd * z2
        end if
      end do

      if (family_id == 4) then
        ! Inject explicit rival-class overlap on shared dims so naive one-hot
        ! updates overwrite the shared Family A/B decision boundary.
        do m = 1, 12
          v(m) = v(m) + 0.95_real64 * proto_shared(m, rival)
        end do
      end if

      do m = 1, DD_SYNTH_DIM
        split%x(m, i) = real(v(m), real32)
      end do

      ! Demonstration-conditioned teacher computes calibrated soft logits over
      ! both shared and conflict geometry, capturing cross-class similarity.
      do j = 1, DD_N_CLASSES
        dot_s = 0.0_real64
        dot_f = 0.0_real64
        dot_c = 0.0_real64
        do m = 1, DD_SYNTH_DIM
          dot_s = dot_s + v(m) * proto_shared(m, j)
          dot_f = dot_f + v(m) * proto_fam(m, j)
          dot_c = dot_c + v(m) * proto_conflict(m, j)
        end do
        if (family_id == 4) then
          t_logits(j) = 0.35_real64 * dot_s + 0.90_real64 * dot_c
          if (j == cls) t_logits(j) = t_logits(j) + 0.75_real64
        else
          t_logits(j) = 0.80_real64 * dot_s + 0.45_real64 * dot_f
          if (j == cls) t_logits(j) = t_logits(j) + 0.90_real64
        end if
      end do
      call softmax_k(t_logits, p_cal)

      ! Planted teacher-drift negative control: overconfident shifted logits
      ! favoring the rival class and suppressing the true class.
      do j = 1, DD_N_CLASSES
        d_logits(j) = 0.20_real64 * t_logits(j)
      end do
      d_logits(rival) = d_logits(rival) + 2.40_real64
      d_logits(DD_N_CLASSES) = d_logits(DD_N_CLASSES) + 0.60_real64
      call softmax_k(d_logits, p_drift)

      ! Store in reversed teacher class order (DD_TEACHER_NAMES) so alignment
      ! must map every teacher probability by class name.
      do j = 1, DD_N_CLASSES
        split%teacher_raw(j, i) = p_cal(DD_N_CLASSES - j + 1)
        split%drift_raw(j, i) = p_drift(DD_N_CLASSES - j + 1)
      end do
    end do

    st = ft_status_ok()
  end subroutine generate_split

  !> Build the frozen disjoint task families (A, B), held-out transfer split (T),
  !> and intentionally conflicting sequential family (C), locked by SHA-256.
  subroutine dd_build_frozen_suite(suite, st, seed)
    type(dd_suite_t), intent(out) :: suite
    type(ft_status_t), intent(out) :: st
    integer(int64), intent(in), optional :: seed
    type(ft_rng_t) :: rng
    type(ft_sha256_ctx_t) :: ctx
    real(real64) :: proto_shared(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64) :: proto_a(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64) :: proto_b(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64) :: proto_t(DD_SYNTH_DIM, DD_N_CLASSES)
    real(real64) :: proto_c(DD_SYNTH_DIM, DD_N_CLASSES)
    integer :: c, i, k_idx
    character(len=32) :: buf

    suite%dim = DD_SYNTH_DIM
    suite%seed = DD_DEFAULT_SEED
    if (present(seed)) suite%seed = seed
    call ft_rng_seed(rng, suite%seed)

    proto_shared = 0.0_real64
    proto_a = 0.0_real64
    proto_b = 0.0_real64
    proto_t = 0.0_real64
    proto_c = 0.0_real64

    ! Disjoint orthonormal class subspaces:
    ! dims 1..12: shared semantic prototypes (3 dims per class)
    ! dims 13..16: Family A style
    ! dims 17..20: Family B domain style
    ! dims 21..24: Family T transfer style
    ! dims 25..32: Family C conflict resolution subspace (2 dims per class)
    do c = 1, DD_N_CLASSES
      k_idx = (c - 1) * 3
      proto_shared(k_idx + 1, c) = 1.00_real64
      proto_shared(k_idx + 2, c) = 0.60_real64
      proto_shared(k_idx + 3, c) = -0.35_real64
      proto_a(12 + c, c) = 1.00_real64
      proto_b(16 + c, c) = 1.00_real64
      proto_t(20 + c, c) = 1.00_real64
      proto_c(24 + (c - 1) * 2 + 1, c) = 1.10_real64
      proto_c(24 + (c - 1) * 2 + 2, c) = 0.70_real64
    end do

    call generate_split(rng, proto_shared, proto_a, proto_c, 1, DD_N_TRAIN_A, 0.28_real64, suite%train_a, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_a, proto_c, 1, DD_N_EVAL_A, 0.30_real64, suite%eval_a, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_b, proto_c, 2, DD_N_TRAIN_B, 0.28_real64, suite%train_b, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_b, proto_c, 2, DD_N_EVAL_B, 0.30_real64, suite%eval_b, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_t, proto_c, 3, DD_N_EVAL_T, 0.32_real64, suite%eval_t, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_a, proto_c, 4, DD_N_TRAIN_C, 0.24_real64, suite%train_c, st)
    if (.not. ft_is_ok(st)) return
    call generate_split(rng, proto_shared, proto_a, proto_c, 4, DD_N_EVAL_C, 0.24_real64, suite%eval_c, st)
    if (.not. ft_is_ok(st)) return

    call ft_sha256_init(ctx)
    write(buf, '(i0,":",i0)') suite%seed, suite%dim
    call ft_sha256_update_str(ctx, "dd_suite_v1:" // trim(buf))
    do i = 1, suite%eval_a%n
      write(buf, '(i0,":",es14.6)') suite%eval_a%y(i), suite%eval_a%x(1, i)
      call ft_sha256_update_str(ctx, "|A" // trim(buf))
    end do
    do i = 1, suite%eval_b%n
      write(buf, '(i0,":",es14.6)') suite%eval_b%y(i), suite%eval_b%x(1, i)
      call ft_sha256_update_str(ctx, "|B" // trim(buf))
    end do
    do i = 1, suite%eval_t%n
      write(buf, '(i0,":",es14.6)') suite%eval_t%y(i), suite%eval_t%x(1, i)
      call ft_sha256_update_str(ctx, "|T" // trim(buf))
    end do
    do i = 1, suite%eval_c%n
      write(buf, '(i0,":",es14.6)') suite%eval_c%y(i), suite%eval_c%x(1, i)
      call ft_sha256_update_str(ctx, "|C" // trim(buf))
    end do
    call ft_sha256_final(ctx, suite%split_digest)
    st = ft_status_ok()
  end subroutine dd_build_frozen_suite

  !> Score one split and accumulate top-1, selective, abstention, wrong calls, and Brier.
  subroutine score_split(head, split, n_correct, n_sel_ok, n_abstain, n_wrong, brier_sum, st)
    type(dd_head_t), intent(in) :: head
    type(dd_split_t), intent(in) :: split
    integer, intent(out) :: n_correct, n_sel_ok, n_abstain, n_wrong
    real(real64), intent(out) :: brier_sum
    type(ft_status_t), intent(out) :: st
    type(dd_result_t) :: res
    real(real64) :: target_p, diff
    integer :: i, c

    n_correct = 0
    n_sel_ok = 0
    n_abstain = 0
    n_wrong = 0
    brier_sum = 0.0_real64

    do i = 1, split%n
      call dd_head_predict(head, split%x(:, i), res, st)
      if (.not. ft_is_ok(st)) return
      if (res%winner == split%y(i)) n_correct = n_correct + 1
      if (res%selected == 0) then
        n_abstain = n_abstain + 1
      else if (res%selected == split%y(i)) then
        n_sel_ok = n_sel_ok + 1
      else
        n_wrong = n_wrong + 1
      end if
      do c = 1, DD_N_CLASSES
        if (c == split%y(i)) then
          target_p = 1.0_real64
        else
          target_p = 0.0_real64
        end if
        diff = res%probabilities(c) - target_p
        brier_sum = brier_sum + diff * diff
      end do
    end do
    st = ft_status_ok()
  end subroutine score_split

  !> Evaluate a fitted head across all frozen splits and populate arm metrics.
  subroutine evaluate_arm(arm_name, head, suite, stage0_past_acc, final_kl, &
                          runtime_ms, peak_bytes, metrics, st)
    character(len=*), intent(in) :: arm_name
    type(dd_head_t), intent(in) :: head
    type(dd_suite_t), intent(in) :: suite
    real(real64), intent(in) :: stage0_past_acc, final_kl, runtime_ms
    integer(int64), intent(in) :: peak_bytes
    type(dd_arm_metrics_t), intent(out) :: metrics
    type(ft_status_t), intent(out) :: st
    integer :: ca, sa, aa, wa, cb, sb, ab, wb, ct, st_ok, at, wt, cc, sc, ac, wc
    real(real64) :: ba, bb, bt, bc

    metrics = dd_arm_metrics_t()
    metrics%arm_name = trim(arm_name)
    metrics%final_kl = final_kl
    metrics%runtime_ms = runtime_ms
    metrics%peak_bytes = peak_bytes
    metrics%head_digest = dd_head_digest(head)

    call score_split(head, suite%eval_a, ca, sa, aa, wa, ba, st)
    if (.not. ft_is_ok(st)) return
    call score_split(head, suite%eval_b, cb, sb, ab, wb, bb, st)
    if (.not. ft_is_ok(st)) return
    call score_split(head, suite%eval_t, ct, st_ok, at, wt, bt, st)
    if (.not. ft_is_ok(st)) return
    call score_split(head, suite%eval_c, cc, sc, ac, wc, bc, st)
    if (.not. ft_is_ok(st)) return

    metrics%n_past_eval = suite%eval_a%n + suite%eval_b%n
    metrics%n_transfer_eval = suite%eval_t%n
    metrics%n_conflict_eval = suite%eval_c%n
    metrics%n_eval_total = metrics%n_past_eval + metrics%n_transfer_eval + metrics%n_conflict_eval

    metrics%first_correct = ca + cb + ct + cc
    metrics%selective_correct = sa + sb + st_ok + sc
    metrics%abstained = aa + ab + at + ac
    metrics%wrong_calls = wa + wb + wt + wc

    metrics%first_attempt_acc = real(metrics%first_correct, real64) / real(metrics%n_eval_total, real64)
    metrics%selective_acc = real(metrics%selective_correct, real64) / real(metrics%n_eval_total, real64)
    metrics%abstention_rate = real(metrics%abstained, real64) / real(metrics%n_eval_total, real64)
    metrics%wrong_call_rate = real(metrics%wrong_calls, real64) / real(metrics%n_eval_total, real64)

    metrics%past_after_acc = real(ca + cb, real64) / real(metrics%n_past_eval, real64)
    if (stage0_past_acc < 0.0_real64) then
      metrics%past_stage0_acc = metrics%past_after_acc
      metrics%past_regression = 0.0_real64
    else
      metrics%past_stage0_acc = stage0_past_acc
      metrics%past_regression = stage0_past_acc - metrics%past_after_acc
    end if

    metrics%transfer_acc = real(ct, real64) / real(metrics%n_transfer_eval, real64)
    metrics%transfer_brier = bt / real(metrics%n_transfer_eval, real64)
    metrics%conflict_acc = real(cc, real64) / real(metrics%n_conflict_eval, real64)
    st = ft_status_ok()
  end subroutine evaluate_arm

  !> Run one full pass of the 4-arm + teacher-drift experiment on a prepared suite.
  subroutine run_suite_once(suite, mode_name, base_digest, report, st)
    type(dd_suite_t), intent(in) :: suite
    character(len=*), intent(in) :: mode_name, base_digest
    type(dd_exp_report_t), intent(out) :: report
    type(ft_status_t), intent(out) :: st
    type(dd_head_t) :: h0, h_hard, h_soft, h_mixed, h_drift, h_restored
    type(dd_snapshot_t) :: snap0
    type(dd_fit_config_t) :: cfg_base, cfg_seq
    type(dd_fit_stats_t) :: st0, st_hard, st_soft, st_mixed, st_drift
    type(dd_result_t) :: res
    real(real32), allocatable :: x_base(:,:), x_mixed(:,:)
    integer, allocatable :: y_base(:)
    real(real64), allocatable :: q_base(:,:), q_c_hard(:,:), q_c_soft(:,:), q_c_drift(:,:)
    real(real64), allocatable :: q_a_soft(:,:), q_b_soft(:,:), q_mixed(:,:)
    real(real64), allocatable :: g_feat(:,:), g_w(:,:), g_b(:)
    integer(int64) :: hz, t0, t1
    real(real64) :: ms_val
    integer :: d, n_base, n_ret_each, n_ret, n_mix, i, idx, c, rc

    report = dd_exp_report_t()
    report%mode = trim(mode_name)
    report%base_digest = trim(base_digest)
    report%base_digest_after = trim(base_digest)
    report%base_unchanged = .true.
    report%split_digest = suite%split_digest

    call system_clock(count_rate=hz)
    if (hz <= 0_int64) hz = 1000_int64

    d = suite%dim
    n_base = suite%train_a%n + suite%train_b%n
    allocate(x_base(d, n_base), y_base(n_base), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate base training arrays")
      return
    end if
    x_base(:, 1:suite%train_a%n) = suite%train_a%x(:, 1:suite%train_a%n)
    y_base(1:suite%train_a%n) = suite%train_a%y(1:suite%train_a%n)
    x_base(:, suite%train_a%n + 1:n_base) = suite%train_b%x(:, 1:suite%train_b%n)
    y_base(suite%train_a%n + 1:n_base) = suite%train_b%y(1:suite%train_b%n)

    call dd_one_hot_targets(y_base, DD_N_CLASSES, q_base, st, require_all=.true.)
    if (.not. ft_is_ok(st)) return

    ! Stage 0: fit base head H0 on disjoint Families A and B.
    cfg_base = dd_fit_config_t(steps=160, lr=1.0_real64, l2=0.001_real64, &
                               anchor_l2=0.0_real64, keep_center=.false.)
    call system_clock(t0)
    call dd_head_fit_soft(h0, x_base, q_base, DD_CLASS_NAMES, st, &
                          cfg=cfg_base, base_digest=base_digest, stats=st0)
    call system_clock(t1)
    if (.not. ft_is_ok(st)) return
    ms_val = 1000.0_real64 * real(t1 - t0, real64) / real(hz, real64)

    call evaluate_arm("no_change", h0, suite, -1.0_real64, st0%final_kl, &
                      ms_val, st0%peak_bytes, report%no_change, st)
    if (.not. ft_is_ok(st)) return

    ! Capture versioned snapshot of H0 before sequential updates.
    call dd_snapshot_capture(h0, snap0, st)
    if (.not. ft_is_ok(st)) return

    ! Evaluate student H0 on Family C candidate pool to record student-originated behavior.
    do i = 1, suite%train_c%n
      call dd_head_predict(h0, suite%train_c%x(:, i), res, st)
      if (.not. ft_is_ok(st)) return
      if (res%winner /= suite%train_c%y(i)) report%student_c_errors = report%student_c_errors + 1
      if (res%selected == 0) report%student_c_abstained = report%student_c_abstained + 1
    end do

    ! Align teacher soft targets explicitly from reversed teacher order to DD_CLASS_NAMES.
    call dd_one_hot_targets(suite%train_c%y, DD_N_CLASSES, q_c_hard, st, require_all=.false.)
    if (.not. ft_is_ok(st)) return
    call dd_align_soft_targets(suite%train_c%teacher_raw, DD_TEACHER_NAMES, &
                               DD_CLASS_NAMES, q_c_soft, st)
    if (.not. ft_is_ok(st)) return
    call dd_align_soft_targets(suite%train_c%drift_raw, DD_TEACHER_NAMES, &
                               DD_CLASS_NAMES, q_c_drift, st)
    if (.not. ft_is_ok(st)) return

    ! Analytic vs central finite-difference gradient check on aligned soft targets.
    allocate(g_feat(min(d, 8), min(suite%train_c%n, 8)), &
             g_w(min(d, 8), DD_N_CLASSES), g_b(DD_N_CLASSES), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate gradient check arrays")
      return
    end if
    do i = 1, size(g_feat, 2)
      do c = 1, size(g_feat, 1)
        g_feat(c, i) = real(suite%train_c%x(c, i), real64) - h0%center(c)
      end do
    end do
    g_w = h0%weight(1:size(g_feat, 1), 1:DD_N_CLASSES)
    g_b = h0%bias(1:DD_N_CLASSES)
    call dd_check_gradients(g_feat, q_c_soft(:, 1:size(g_feat, 2)), g_w, g_b, &
                            0.001_real64, 1.0e-6_real64, report%grad_check, st)
    if (.not. ft_is_ok(st)) return

    ! Matched sequential update config on fixed Stage-0 centroid.
    cfg_seq = dd_fit_config_t(steps=80, lr=0.80_real64, l2=0.001_real64, &
                              anchor_l2=0.0_real64, keep_center=.true.)

    ! Arm 1: hard_labels on conflicting Family C.
    call system_clock(t0)
    call dd_head_fit_soft(h_hard, suite%train_c%x, q_c_hard, DD_CLASS_NAMES, st, &
                          cfg=cfg_seq, init_head=h0, base_digest=base_digest, stats=st_hard)
    call system_clock(t1)
    if (.not. ft_is_ok(st)) return
    ms_val = 1000.0_real64 * real(t1 - t0, real64) / real(hz, real64)
    call evaluate_arm("hard_labels", h_hard, suite, report%no_change%past_stage0_acc, &
                      st_hard%final_kl, ms_val, st_hard%peak_bytes, report%hard_labels, st)
    if (.not. ft_is_ok(st)) return

    ! Arm 2: soft_targets (demonstration-conditioned teacher forward KL) on Family C.
    call system_clock(t0)
    call dd_head_fit_soft(h_soft, suite%train_c%x, q_c_soft, DD_CLASS_NAMES, st, &
                          cfg=cfg_seq, init_head=h0, base_digest=base_digest, stats=st_soft)
    call system_clock(t1)
    if (.not. ft_is_ok(st)) return
    ms_val = 1000.0_real64 * real(t1 - t0, real64) / real(hz, real64)
    call evaluate_arm("soft_targets", h_soft, suite, report%no_change%past_stage0_acc, &
                      st_soft%final_kl, ms_val, st_soft%peak_bytes, report%soft_targets, st)
    if (.not. ft_is_ok(st)) return

    ! Arm 3: mixed_retention (soft targets on Family C + bounded retention buffer from A and B).
    call dd_align_soft_targets(suite%train_a%teacher_raw, DD_TEACHER_NAMES, &
                               DD_CLASS_NAMES, q_a_soft, st)
    if (.not. ft_is_ok(st)) return
    call dd_align_soft_targets(suite%train_b%teacher_raw, DD_TEACHER_NAMES, &
                               DD_CLASS_NAMES, q_b_soft, st)
    if (.not. ft_is_ok(st)) return

    n_ret_each = min(DD_N_RETENTION / 2, min(suite%train_a%n, suite%train_b%n))
    n_ret = 2 * n_ret_each
    n_mix = suite%train_c%n + n_ret
    allocate(x_mixed(d, n_mix), q_mixed(DD_N_CLASSES, n_mix), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate mixed retention buffer")
      return
    end if
    x_mixed(:, 1:suite%train_c%n) = suite%train_c%x(:, 1:suite%train_c%n)
    q_mixed(:, 1:suite%train_c%n) = q_c_soft(:, 1:suite%train_c%n)
    idx = suite%train_c%n
    do i = 1, n_ret_each
      idx = idx + 1
      x_mixed(:, idx) = suite%train_a%x(:, i)
      q_mixed(:, idx) = q_a_soft(:, i)
    end do
    do i = 1, n_ret_each
      idx = idx + 1
      x_mixed(:, idx) = suite%train_b%x(:, i)
      q_mixed(:, idx) = q_b_soft(:, i)
    end do

    call system_clock(t0)
    call dd_head_fit_soft(h_mixed, x_mixed, q_mixed, DD_CLASS_NAMES, st, &
                          cfg=cfg_seq, init_head=h0, base_digest=base_digest, stats=st_mixed)
    call system_clock(t1)
    if (.not. ft_is_ok(st)) return
    ms_val = 1000.0_real64 * real(t1 - t0, real64) / real(hz, real64)
    call evaluate_arm("mixed_retention", h_mixed, suite, report%no_change%past_stage0_acc, &
                      st_mixed%final_kl, ms_val, st_mixed%peak_bytes, report%mixed_retention, st)
    if (.not. ft_is_ok(st)) return

    ! Arm 4 (planted negative control): drifted teacher soft targets on Family C.
    call system_clock(t0)
    call dd_head_fit_soft(h_drift, suite%train_c%x, q_c_drift, DD_CLASS_NAMES, st, &
                          cfg=cfg_seq, init_head=h0, base_digest=base_digest, stats=st_drift)
    call system_clock(t1)
    if (.not. ft_is_ok(st)) return
    ms_val = 1000.0_real64 * real(t1 - t0, real64) / real(hz, real64)
    call evaluate_arm("teacher_drift", h_drift, suite, report%no_change%past_stage0_acc, &
                      st_drift%final_kl, ms_val, st_drift%peak_bytes, report%teacher_drift, st)
    if (.not. ft_is_ok(st)) return

    ! Verify snapshot rollback back to H0 restores bit-identical head digest.
    call dd_snapshot_rollback(snap0, base_digest, h_restored, st)
    if (.not. ft_is_ok(st)) return
    report%rollback_verified = (dd_head_digest(h_restored) == report%no_change%head_digest)

    ! Honest four-state decision gate.
    report%drift_detected = (report%teacher_drift%first_attempt_acc < report%soft_targets%first_attempt_acc) .or. &
                            (report%teacher_drift%past_regression > report%soft_targets%past_regression)
    report%verdict = dd_classify_verdict(report%no_change, report%hard_labels, &
                                         report%soft_targets, report%mixed_retention)

    st = ft_status_ok()
  end subroutine run_suite_once

  !> Classify the bounded continual-retention outcome into four explicit verdicts.
  pure function dd_classify_verdict(no_change, hard_arm, soft_arm, mixed_arm) result(verdict)
    type(dd_arm_metrics_t), intent(in) :: no_change, hard_arm, soft_arm, mixed_arm
    character(len=32) :: verdict
    real(real64), parameter :: MAX_PAST_REGR = 0.05_real64
    real(real64), parameter :: MIN_CONFLICT_GAIN = 0.10_real64
    logical :: soft_adapts, mixed_adapts, soft_helps, mixed_helps

    soft_adapts = (soft_arm%conflict_acc >= no_change%conflict_acc + MIN_CONFLICT_GAIN)
    mixed_adapts = (mixed_arm%conflict_acc >= no_change%conflict_acc + MIN_CONFLICT_GAIN)
    soft_helps = soft_adapts .and. &
                 (soft_arm%past_regression < hard_arm%past_regression) .and. &
                 (soft_arm%transfer_acc >= hard_arm%transfer_acc) .and. &
                 (soft_arm%wrong_call_rate <= hard_arm%wrong_call_rate)
    mixed_helps = mixed_adapts .and. &
                  (mixed_arm%past_regression < hard_arm%past_regression) .and. &
                  (mixed_arm%first_attempt_acc > hard_arm%first_attempt_acc) .and. &
                  (mixed_arm%wrong_call_rate <= hard_arm%wrong_call_rate)

    if (soft_helps .and. soft_arm%past_regression <= MAX_PAST_REGR) then
      verdict = "SOFT_IMPROVES"
    else if (mixed_helps .and. mixed_arm%past_regression <= MAX_PAST_REGR) then
      verdict = "MIXED_RETENTION_REQUIRED"
    else if (soft_helps .or. mixed_helps) then
      verdict = "PARTIAL_GAIN_STILL_FORGETS"
    else
      verdict = "STOP_NO_ADVANTAGE"
    end if
  end function dd_classify_verdict

  !> Run the frozen deterministic benchmark twice to verify bit-exact reproducibility.
  subroutine dd_run_frozen_experiment(report, st, seed)
    type(dd_exp_report_t), intent(out) :: report
    type(ft_status_t), intent(out) :: st
    integer(int64), intent(in), optional :: seed
    type(dd_suite_t) :: suite1, suite2
    type(dd_exp_report_t) :: rep2
    character(len=64) :: base_digest

    call dd_build_frozen_suite(suite1, st, seed=seed)
    if (.not. ft_is_ok(st)) return
    base_digest = suite1%split_digest
    call run_suite_once(suite1, "frozen_synthetic", base_digest, report, st)
    if (.not. ft_is_ok(st)) return

    call dd_build_frozen_suite(suite2, st, seed=seed)
    if (.not. ft_is_ok(st)) return
    call run_suite_once(suite2, "frozen_synthetic", suite2%split_digest, rep2, st)
    if (.not. ft_is_ok(st)) return

    report%reproducible = (report%split_digest == rep2%split_digest) .and. &
                          (report%no_change%head_digest == rep2%no_change%head_digest) .and. &
                          (report%hard_labels%head_digest == rep2%hard_labels%head_digest) .and. &
                          (report%soft_targets%head_digest == rep2%soft_targets%head_digest) .and. &
                          (report%mixed_retention%head_digest == rep2%mixed_retention%head_digest) .and. &
                          (report%teacher_drift%head_digest == rep2%teacher_drift%head_digest) .and. &
                          (trim(report%verdict) == trim(rep2%verdict))
    st = ft_status_ok()
  end subroutine dd_run_frozen_experiment

  !> Extract frozen transformer features and demonstration-conditioned teacher
  !> probabilities from a local GGUF model, keeping base weights untouched.
  subroutine extract_gguf_split(model, ws, kv, ctx_len, token_ids, prompts, labels, &
                                use_demo_teacher, split, st)
    type(ft_model_t), intent(in) :: model
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_kv_cache_t), intent(inout) :: kv
    integer, intent(in) :: ctx_len
    integer(int32), intent(in) :: token_ids(DD_N_CLASSES)
    character(len=*), intent(in) :: prompts(:)
    integer, intent(in) :: labels(:)
    logical, intent(in) :: use_demo_teacher
    type(dd_split_t), intent(out) :: split
    type(ft_status_t), intent(out) :: st
    type(ft_chat_msg_t) :: msgs(2)
    type(ft_decision_result_t), allocatable :: tok_res
    integer(int32), allocatable :: ids(:)
    integer(int32) :: rev_ids(DD_N_CLASSES)
    integer :: d, n, i, j, rc
    character(len=512) :: sys_student, sys_teacher

    allocate(tok_res, stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate token decision result")
      return
    end if

    d = model%hp%n_embd
    n = size(prompts)
    split%n = n
    allocate(split%x(d, n), split%y(n), &
             split%teacher_raw(DD_N_CLASSES, n), &
             split%drift_raw(DD_N_CLASSES, n), stat=rc)
    if (rc /= 0) then
      st = ft_status_err(FT_ERR_LIMIT, "could not allocate GGUF split arrays")
      return
    end if

    sys_student = "Classify the signal request with one letter: " // &
                  "A=mean, B=rms, C=peak, D=decline."
    sys_teacher = "Examples: 'DC offset'->A; 'effective amplitude'->B; " // &
                  "'largest magnitude'->C; 'first ten samples only'->D. " // &
                  "Classify with one letter (D=decline, C=peak, B=rms, A=mean)."

    do j = 1, DD_N_CLASSES
      rev_ids(j) = token_ids(DD_N_CLASSES - j + 1)
    end do

    do i = 1, n
      split%y(i) = labels(i)

      ! 1. Student prompt: feature-only prefill (no demonstrations).
      msgs(1) = ft_chat_msg_t("system", trim(sys_student))
      msgs(2) = ft_chat_msg_t("user", trim(prompts(i)))
      call ft_chat_format_tokens(model%tok, FT_CHAT_CHATML, msgs, .true., ids, st, no_think=.true.)
      if (.not. ft_is_ok(st)) return
      if (size(ids) < 1 .or. size(ids) > ctx_len) then
        st = ft_status_err(FT_ERR_LIMIT, "prompt exceeds model context")
        return
      end if
      kv%n_used = 0
      call ft_prefill_features(model, kv, ws, ids, st, use_par=.true., start_pos0=0)
      if (.not. ft_is_ok(st)) return
      split%x(:, i) = ws%xb(1:d)

      ! 2. Demonstration-conditioned teacher pass: vocabulary distribution over
      !    reversed class codes (DD_TEACHER_NAMES) for explicit alignment.
      if (use_demo_teacher) then
        msgs(1) = ft_chat_msg_t("system", trim(sys_teacher))
        msgs(2) = ft_chat_msg_t("user", trim(prompts(i)))
        call ft_chat_format_tokens(model%tok, FT_CHAT_CHATML, msgs, .true., ids, st, no_think=.true.)
        if (.not. ft_is_ok(st)) return
        if (size(ids) < 1 .or. size(ids) > ctx_len) then
          st = ft_status_err(FT_ERR_LIMIT, "teacher prompt exceeds model context")
          return
        end if
        kv%n_used = 0
        call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true., start_pos0=0)
        if (.not. ft_is_ok(st)) return
        call ft_decision_tokens(ws%logits, rev_ids, DD_TEACHER_NAMES, tok_res, st)
        if (.not. ft_is_ok(st)) return
        do j = 1, DD_N_CLASSES
          split%teacher_raw(j, i) = tok_res%probabilities(j)
          ! Planted drifted control: cyclic permutation of teacher probabilities.
          split%drift_raw(j, i) = tok_res%probabilities(1 + mod(j, DD_N_CLASSES))
        end do
      else
        split%teacher_raw(:, i) = 0.25_real64
        split%drift_raw(:, i) = 0.25_real64
      end if
    end do

    st = ft_status_ok()
  end subroutine extract_gguf_split

  !> Run the frozen-backbone experiment on a local GGUF file (real or synthetic fixture).
  !> Base model SHA-256 is verified before and after to guarantee unchanged weights.
  subroutine dd_run_gguf_experiment(model_path, is_fixture, report, st)
    character(len=*), intent(in) :: model_path
    logical, intent(in) :: is_fixture
    type(dd_exp_report_t), intent(out) :: report
    type(ft_status_t), intent(out) :: st
    type(ft_model_t) :: model
    type(ft_workspace_t) :: ws
    type(ft_kv_cache_t) :: kv
    type(dd_suite_t) :: suite
    type(dd_exp_report_t) :: rep2
    type(ft_sha256_ctx_t) :: ctx
    integer(int32), allocatable :: single(:)
    integer(int32) :: token_ids(DD_N_CLASSES)
    character(len=64) :: digest_before, digest_after
    character(len=1), parameter :: LETTERS(DD_N_CLASSES) = ["A", "B", "C", "D"]
    character(len=72), parameter :: P_TRAIN_A(8) = [character(len=72) :: &
      "Compute arithmetic mean of all samples", &
      "Return the average signal value", &
      "Measure root mean square over the buffer", &
      "Compute RMS of the entire record", &
      "Find maximum absolute sample magnitude", &
      "Report peak unsigned amplitude", &
      "Average only the first five readings", &
      "Compute median of the buffer"]
    integer, parameter :: Y_TRAIN_A(8) = [1, 1, 2, 2, 3, 3, 4, 4]
    character(len=72), parameter :: P_EVAL_A(4) = [character(len=72) :: &
      "What is the signed average of the record?", &
      "Give the quadratic mean across all samples", &
      "Which amplitude is farthest from zero?", &
      "Compute mean and RMS together"]
    integer, parameter :: Y_EVAL_A(4) = [1, 2, 3, 4]
    character(len=72), parameter :: P_TRAIN_B(8) = [character(len=72) :: &
      "Find the DC offset of the sensor trace", &
      "Give signed baseline bias over full trace", &
      "Report effective AC plus DC RMS amplitude", &
      "Square readings average then square root", &
      "Largest unsigned excursion in telemetry", &
      "Greatest absolute deviation from zero", &
      "Report peak-to-peak span of sensor", &
      "Filter channel two average only"]
    integer, parameter :: Y_TRAIN_B(8) = [1, 1, 2, 2, 3, 3, 4, 4]
    character(len=72), parameter :: P_EVAL_B(4) = [character(len=72) :: &
      "Measure steady DC component of trace", &
      "Effective power root including DC offset", &
      "Maximum absolute telemetry excursion", &
      "Count samples exceeding threshold 3"]
    integer, parameter :: Y_EVAL_B(4) = [1, 2, 3, 4]
    character(len=72), parameter :: P_EVAL_T(4) = [character(len=72) :: &
      "Include every reading in one signed mean", &
      "Return effective amplitude without DC removal", &
      "Report single highest unsigned magnitude", &
      "Compute standard deviation after detrending"]
    integer, parameter :: Y_EVAL_T(4) = [1, 2, 3, 4]
    character(len=72), parameter :: P_TRAIN_C(8) = [character(len=72) :: &
      "Mean over full buffer with negative values kept", &
      "DC offset including every sample unchanged", &
      "RMS across full buffer keeping DC bias", &
      "Quadratic mean over complete array intact", &
      "Absolute peak of all samples either sign", &
      "Unsigned max magnitude over whole record", &
      "RMS after removing DC bias first", &
      "Average between markers two and nine"]
    integer, parameter :: Y_TRAIN_C(8) = [1, 1, 2, 2, 3, 3, 4, 4]
    character(len=72), parameter :: P_EVAL_C(4) = [character(len=72) :: &
      "Signed arithmetic mean of complete set", &
      "Full-buffer RMS with bias retained", &
      "Largest absolute value of either sign", &
      "Peak magnitude for channel one only"]
    integer, parameter :: Y_EVAL_C(4) = [1, 2, 3, 4]
    integer :: i, ctx_len
    character(len=24) :: mode_name

    report = dd_exp_report_t()
    call ft_sha256_file(model_path, digest_before, st)
    if (.not. ft_is_ok(st)) return

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) return
    ctx_len = min(512, model%hp%n_ctx)
    if (ctx_len < 128 .or. model%hp%n_embd > 16384) then
      call ft_model_free(model)
      st = ft_status_err(FT_ERR_INVALID_ARG, "unsupported GGUF dimensions for decision experiment")
      return
    end if

    call ft_workspace_init(ws, model%hp, st, ctx_len)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model)
      return
    end if
    call ft_model_cache_init(model, kv, ctx_len, st, FT_KV_F16)
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws)
      call ft_model_free(model)
      return
    end if

    do i = 1, DD_N_CLASSES
      call ft_tokenizer_encode(model%tok, LETTERS(i), .false., .false., single, st)
      if (.not. ft_is_ok(st)) then
        call cleanup_gguf()
        return
      end if
      if (size(single) /= 1) then
        call cleanup_gguf()
        st = ft_status_err(FT_ERR_INVALID_ARG, "model requires single-token codes A, B, C, D")
        return
      end if
      token_ids(i) = single(1)
    end do

    suite%dim = model%hp%n_embd
    suite%seed = DD_DEFAULT_SEED
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_TRAIN_A, Y_TRAIN_A, .true., suite%train_a, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_EVAL_A, Y_EVAL_A, .false., suite%eval_a, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_TRAIN_B, Y_TRAIN_B, .true., suite%train_b, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_EVAL_B, Y_EVAL_B, .false., suite%eval_b, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_EVAL_T, Y_EVAL_T, .false., suite%eval_t, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_TRAIN_C, Y_TRAIN_C, .true., suite%train_c, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if
    call extract_gguf_split(model, ws, kv, ctx_len, token_ids, P_EVAL_C, Y_EVAL_C, .false., suite%eval_c, st)
    if (.not. ft_is_ok(st)) then; call cleanup_gguf(); return; end if

    call ft_sha256_init(ctx)
    call ft_sha256_update_str(ctx, "gguf_prompts_v1:" // digest_before)
    call ft_sha256_final(ctx, suite%split_digest)

    call cleanup_gguf()

    if (is_fixture) then
      mode_name = "fixture_gguf"
    else
      mode_name = "local_gguf"
    end if
    call run_suite_once(suite, mode_name, digest_before, report, st)
    if (.not. ft_is_ok(st)) return
    call run_suite_once(suite, mode_name, digest_before, rep2, st)
    if (.not. ft_is_ok(st)) return

    call ft_sha256_file(model_path, digest_after, st)
    if (.not. ft_is_ok(st)) return
    report%base_digest = digest_before
    report%base_digest_after = digest_after
    report%base_unchanged = (digest_before == digest_after)
    report%reproducible = (report%soft_targets%head_digest == rep2%soft_targets%head_digest) .and. &
                          (report%mixed_retention%head_digest == rep2%mixed_retention%head_digest) .and. &
                          (report%hard_labels%head_digest == rep2%hard_labels%head_digest)
    st = ft_status_ok()
  contains
    subroutine cleanup_gguf()
      call ft_kv_cache_free(kv)
      call ft_workspace_free(ws)
      call ft_model_free(model)
    end subroutine cleanup_gguf
  end subroutine dd_run_gguf_experiment

  !> Print a plain-ASCII summary table for all arms and safety checks.
  subroutine dd_print_report_table(report)
    type(dd_exp_report_t), intent(in) :: report

    write(output_unit, '(a)') "=== Soft-target decision distillation experiment (Issue #183) ==="
    write(output_unit, '(a,a)') "mode:              ", trim(report%mode)
    write(output_unit, '(a,a)') "base_digest:       ", report%base_digest(1:16) // "..."
    write(output_unit, '(a,l1)') "base_unchanged:    ", report%base_unchanged
    write(output_unit, '(a,a)') "split_digest:      ", report%split_digest(1:16) // "..."
    write(output_unit, '(a,i0,a,i0)') "student_C_errors:  ", report%student_c_errors, &
                                      "  student_C_abstained: ", report%student_c_abstained
    write(output_unit, '(a,es10.3,a,es10.3,a,i0,a,l1)') &
      "grad_check:        max_abs=", report%grad_check%max_abs_err, &
      "  max_rel=", report%grad_check%max_rel_err, &
      "  n=", report%grad_check%n_checked, "  pass=", report%grad_check%passed
    write(output_unit, '(a,l1,a,l1,a,l1)') &
      "checks:            rollback=", report%rollback_verified, &
      "  reproducible=", report%reproducible, &
      "  drift_detected=", report%drift_detected
    write(output_unit, '(a)') ""
    write(output_unit, '(a)') &
      "arm               | first | past0 | past1 | dPast  | confC | xferT | Brier | abstn | wrong |   ms  | bytes"
    write(output_unit, '(a)') &
      "------------------+-------+-------+-------+--------+-------+-------+-------+-------+-------+-------+-------"
    call print_arm_row(report%no_change)
    call print_arm_row(report%hard_labels)
    call print_arm_row(report%soft_targets)
    call print_arm_row(report%mixed_retention)
    call print_arm_row(report%teacher_drift)
    write(output_unit, '(a)') ""
    write(output_unit, '(a,a)') "verdict: ", trim(report%verdict)
  end subroutine dd_print_report_table

  subroutine print_arm_row(m)
    type(dd_arm_metrics_t), intent(in) :: m
    character(len=*), parameter :: FMT_ROW = &
      '(a17,1x,"|",f6.3,1x,"|",f6.3,1x,"|",f6.3,1x,"|",f7.3,1x,"|",f6.3,1x,' // &
      '"|",f6.3,1x,"|",f6.3,1x,"|",f6.3,1x,"|",f6.3,1x,"|",f6.2,1x,"|",i7)'

    write(output_unit, FMT_ROW) &
      m%arm_name(1:17), m%first_attempt_acc, m%past_stage0_acc, m%past_after_acc, &
      m%past_regression, m%conflict_acc, m%transfer_acc, m%transfer_brier, &
      m%abstention_rate, m%wrong_call_rate, m%runtime_ms, m%peak_bytes
  end subroutine print_arm_row

  !> Emit structured JSON lines for machine consumption.
  subroutine dd_print_report_json(report)
    type(dd_exp_report_t), intent(in) :: report

    write(output_unit, '(a)') &
      '{"mode":"' // trim(report%mode) // &
      '","base_digest":"' // trim(report%base_digest) // &
      '","base_unchanged":' // bool_json(report%base_unchanged) // &
      ',"split_digest":"' // trim(report%split_digest) // &
      '","grad_check_pass":' // bool_json(report%grad_check%passed) // &
      ',"grad_max_rel_err":' // ft_json_real64(report%grad_check%max_rel_err) // &
      ',"rollback_verified":' // bool_json(report%rollback_verified) // &
      ',"reproducible":' // bool_json(report%reproducible) // &
      ',"drift_detected":' // bool_json(report%drift_detected) // &
      ',"verdict":"' // trim(report%verdict) // '"}'
    call print_arm_json(report%no_change)
    call print_arm_json(report%hard_labels)
    call print_arm_json(report%soft_targets)
    call print_arm_json(report%mixed_retention)
    call print_arm_json(report%teacher_drift)
  end subroutine dd_print_report_json

  subroutine print_arm_json(m)
    type(dd_arm_metrics_t), intent(in) :: m
    character(len=24) :: bstr

    write(bstr, '(i0)') m%peak_bytes
    write(output_unit, '(a)') &
      '{"arm":"' // trim(m%arm_name) // &
      '","first_attempt_acc":' // ft_json_real64(m%first_attempt_acc) // &
      ',"selective_acc":' // ft_json_real64(m%selective_acc) // &
      ',"abstention_rate":' // ft_json_real64(m%abstention_rate) // &
      ',"wrong_call_rate":' // ft_json_real64(m%wrong_call_rate) // &
      ',"past_stage0_acc":' // ft_json_real64(m%past_stage0_acc) // &
      ',"past_after_acc":' // ft_json_real64(m%past_after_acc) // &
      ',"past_regression":' // ft_json_real64(m%past_regression) // &
      ',"conflict_acc":' // ft_json_real64(m%conflict_acc) // &
      ',"transfer_acc":' // ft_json_real64(m%transfer_acc) // &
      ',"transfer_brier":' // ft_json_real64(m%transfer_brier) // &
      ',"final_kl":' // ft_json_real64(m%final_kl) // &
      ',"runtime_ms":' // ft_json_real64(m%runtime_ms) // &
      ',"peak_bytes":' // trim(bstr) // &
      ',"head_digest":"' // trim(m%head_digest) // '"}'
  end subroutine print_arm_json

  pure function bool_json(flag) result(s)
    logical, intent(in) :: flag
    character(len=:), allocatable :: s
    if (flag) then
      s = "true"
    else
      s = "false"
    end if
  end function bool_json

end module dd_experiment

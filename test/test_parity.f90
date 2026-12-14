!> Unit tests for ft_parity: tensor comparison, first-drift detection,
!> full vs -16 truncated KL divergence (#20), flip-lemma tie classifier,
!> analytical T2 matvec bound, and 80-column parity report receipt (#7).
program test_parity
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf, ieee_is_finite
  use ft_kinds, only: real32, real64
  use ft_parity, only: FT_TIE_MATCH, FT_TIE_CERTIFIED, FT_TIE_FAILURE, &
                       ft_op_diff_t, ft_logit_stats_t, ft_parity_report_t, &
                       ft_compare_tensors, ft_find_first_drift, &
                       ft_compare_logits, ft_t2_matvec_bound, &
                       ft_tie_class_name, ft_parity_print_report
  implicit none

  call test_tensor_diffs_and_drift()
  call test_logits_and_flip_lemma()
  call test_kl_truncation_16()
  call test_shift_and_extremes()
  call test_t2_bound_and_report()

  print '(a)', "test_parity: all parity metrics, tie-rule and report checks passed"

contains

  subroutine test_tensor_diffs_and_drift()
    real(real32) :: a(4), b(4), c(4)
    type(ft_op_diff_t) :: diffs(3)
    integer :: first

    a = [1.0_real32, -2.0_real32, 3.0_real32, 4.0_real32]
    b = a
    c = [1.0_real32, -2.0_real32, 3.01_real32, 4.0_real32]

    call ft_compare_tensors("inp_embd", -1, a, b, 0.0_real64, diffs(1))
    call ft_compare_tensors("attn_norm", 0, a, b, 0.0_real64, diffs(2))
    call ft_compare_tensors("Qcur", 0, c, a, 1.0e-4_real64, diffs(3))

    if (.not. diffs(1)%passed .or. .not. diffs(2)%passed) then
      error stop "FAIL: exact tensors must pass T0"
    end if
    if (diffs(3)%passed) error stop "FAIL: drifting tensor must fail"
    if (diffs(3)%worst_idx /= 3) error stop "FAIL: worst_idx must be 3"

    first = ft_find_first_drift(diffs)
    if (first /= 3) error stop "FAIL: first_drift must identify op 3"

    ! NaN inside tensor must fail even with huge tolerance and report exact worst_idx
    c = a
    c(2) = ieee_value(0.0_real32, ieee_quiet_nan)
    call ft_compare_tensors("nan_check", 0, c, a, 1.0e6_real64, diffs(3))
    if (diffs(3)%passed .or. diffs(3)%worst_idx /= 2) then
      error stop "FAIL: NaN in tensor must fail with worst_idx=2"
    end if
  end subroutine test_tensor_diffs_and_drift

  subroutine test_logits_and_flip_lemma()
    real(real32) :: ref(4), ours(4)
    type(ft_logit_stats_t) :: st

    ! 1. Exact match -> MATCH, KL = 0
    ref = [2.0_real32, 1.5_real32, -0.5_real32, 0.2_real32]
    ours = ref
    call ft_compare_logits(ours, ref, 0.0_real64, st)
    if (st%tie_class /= FT_TIE_MATCH .or. .not. st%top1_agree .or. .not. st%logit_gate_pass) then
      error stop "FAIL: exact logits must be MATCH"
    end if
    if (abs(st%kl_full) > 1.0e-12_real64 .or. abs(st%kl_trunc16) > 1.0e-12_real64) then
      error stop "FAIL: exact logits KL must be 0"
    end if

    ! 2. Flip inside flip-lemma band: margin = 0.001, eps_T3 = 0.001, max_abs = 0.0006
    ref  = [2.0000_real32, 1.9990_real32, 0.0_real32, -1.0_real32]
    ours = [1.9994_real32, 1.9996_real32, 0.0_real32, -1.0_real32]
    call ft_compare_logits(ours, ref, 1.0e-3_real64, st)
    if (st%tie_class /= FT_TIE_CERTIFIED) then
      error stop "FAIL: small-margin flip inside eps_T3 must be CERTIFIED_TIE"
    end if
    if (ft_tie_class_name(st%tie_class) /= "CERTIFIED_TIE") then
      error stop "FAIL: tie class name mismatch"
    end if

    ! 3. Same flip with eps_T3 = 0 -> FAILURE (bit-exact reference allows no ties)
    call ft_compare_logits(ours, ref, 0.0_real64, st)
    if (st%tie_class /= FT_TIE_FAILURE) then
      error stop "FAIL: flip with eps_T3=0 must be FAILURE"
    end if

    ! 4. Flip with large perturbation exceeding eps_T3 -> FAILURE
    ours = [1.9900_real32, 2.0100_real32, 0.0_real32, -1.0_real32]
    call ft_compare_logits(ours, ref, 1.0e-3_real64, st)
    if (st%tie_class /= FT_TIE_FAILURE .or. st%logit_gate_pass) then
      error stop "FAIL: perturbation > eps_T3 must be FAILURE"
    end if

    ! 5. NaN in ours must NEVER silently pass tensor or logit gates
    ours = ref
    ours(3) = ieee_value(0.0_real32, ieee_quiet_nan)
    call ft_compare_logits(ours, ref, 100.0_real64, st)
    if (st%tie_class /= FT_TIE_FAILURE .or. st%logit_gate_pass) then
      error stop "FAIL: NaN in logits must be FAILURE"
    end if
  end subroutine test_logits_and_flip_lemma

  !> Verify Issue #20: tokens with base log-prob <= -16 are dropped from kl_trunc16
  !> while still counted in full-vocabulary kl_full.
  subroutine test_kl_truncation_16()
    real(real32) :: ref(4), ours(4)
    type(ft_logit_stats_t) :: st

    ! Token 4 has logit -20 relative to max 0 -> log_p < -20 < -16
    ref  = [0.0_real32, -1.0_real32, -2.0_real32, -20.0_real32]
    ours = [0.0_real32, -1.0_real32, -2.0_real32, -30.0_real32]
    call ft_compare_logits(ours, ref, 100.0_real64, st)
    ! Changing only a token below -16 changes full KL more than truncated KL
    if (.not. (st%kl_full > st%kl_trunc16)) then
      error stop "FAIL: full KL should exceed -16 truncated KL when tail token shifts"
    end if
  end subroutine test_kl_truncation_16

  subroutine test_shift_and_extremes()
    type(ft_logit_stats_t) :: st
    type(ft_op_diff_t) :: diff
    real(real32) :: x(4), y(4), inf
    real(real64) :: tol, expected
    real(real32), parameter :: largest = huge(1.0_real32)

    x = 2.0_real32**80
    y = 0.0_real32
    call ft_compare_logits(y,x,0.0_real64,st)
    if (st%logit_gate_pass .or. st%tie_class /= FT_TIE_FAILURE) error stop "raw shift must fail"
    if (abs(st%kl_full)>1.e-12_real64 .or. abs(st%kl_trunc16)>1.e-12_real64) error stop "uniform shift"
    y(1) = 1.0_real32
    expected = log((3.0_real64+exp(1.0_real64))/4.0_real64)-0.25_real64
    call ft_compare_logits(y,x,0.0_real64,st)
    if (abs(st%kl_full-expected)>1.e-12_real64) error stop "shifted KL"
    x = [largest,-largest,-largest,-largest]
    y = -x
    call ft_compare_logits(y,x,huge(tol),st)
    if (.not.ieee_is_finite(st%ref_margin) .or. .not.ieee_is_finite(st%kl_full)) error stop "extreme finite logits"
    if (st%tie_class/=FT_TIE_CERTIFIED .or. st%kl_full < real(largest,real64)) error stop "wide raw margin"
    inf = ieee_value(0.0_real32,ieee_positive_inf)
    x(2) = inf
    call ft_compare_logits(x,x,0.0_real64,st)
    if (st%logit_gate_pass .or. st%tie_class/=FT_TIE_FAILURE) error stop "nonfinite logits"
    call ft_compare_tensors("inf",0,x,x,huge(tol),diff)
    if (diff%passed .or. diff%worst_idx/=2) error stop "infinite tensor"
    tol = ieee_value(0.0_real64,ieee_positive_inf)
    call ft_compare_logits(y,y,tol,st)
    if (st%logit_gate_pass) error stop "infinite tolerance"
    call ft_compare_tensors("inf",0,y,y,tol,diff)
    if (diff%passed) error stop "infinite tensor tolerance"
    call ft_compare_logits(y(1:2),y(1:3),0.0_real64,st)
    if (st%logit_gate_pass .or. st%kl_full < 1.e30_real64) error stop "different lengths"
    call ft_compare_logits(y(:0),y(:0),0.0_real64,st)
    if (st%logit_gate_pass) error stop "empty logits"
    call ft_compare_logits(y(:1),y(:1),0.0_real64,st)
    if (.not.st%logit_gate_pass .or. st%ref_margin<largest) error stop "singleton"
  end subroutine test_shift_and_extremes

  subroutine test_t2_bound_and_report()
    character(len=*), parameter :: P_REP = "ft_tmp_w3_parity_report.txt"
    real(real64) :: b
    type(ft_parity_report_t) :: rep
    integer :: u, ios
    logical :: saw_hdr, saw_pass
    character(len=256) :: line

    b = ft_t2_matvec_bound(64, 64, 10.0_real64)
    if (.not. (b > 3.5e-5_real64 .and. b < 4.5e-5_real64)) then
      error stop "FAIL: T2 matvec bound out of expected range for n=64"
    end if

    rep%model_name      = "synthetic-mini-llama-8x4.gguf"
    rep%model_sha256    = "offline-synthetic"
    rep%reference_desc  = "llama.cpp 6606b17d (b13043) config -t 1 -fa off kv=f32"
    rep%build_desc      = "gfortran -std=f2018 -O2 -ffp-contract=off"
    rep%mode_desc       = "reference"
    rep%step1_pass      = .true.
    rep%tok_cases       = 42
    rep%tok_mismatches  = 0
    rep%step2_pass      = .true.
    rep%ops_checked     = 30
    rep%ops_max_abs     = 0.0_real64
    rep%first_drift     = "none"
    rep%step3_pass      = .true.
    rep%logit_positions = 12
    rep%logit_max_abs   = 0.0_real64
    rep%logit_rel_l2    = 0.0_real64
    rep%logit_kl_full   = 0.0_real64
    rep%logit_kl_trunc16 = 0.0_real64
    rep%step4_pass      = .true.
    rep%greedy_prompts  = 4
    rep%greedy_tokens   = 24
    rep%greedy_ties     = 0
    rep%greedy_failures = 0

    open (newunit=u, file=P_REP, status="replace", action="write")
    call ft_parity_print_report(rep, u)
    close (u)

    saw_hdr = .false.
    saw_pass = .false.
    open (newunit=u, file=P_REP, status="old", action="read")
    do
      read (u, '(a)', iostat=ios) line
      if (ios /= 0) exit
      if (index(line, "FORTRANSFORMER PARITY REPORT") > 0) saw_hdr = .true.
      if (index(line, "verdict        PASS   (ladder step 4)") > 0) saw_pass = .true.
    end do
    close (u, status="delete")

    if (.not. (saw_hdr .and. saw_pass)) then
      error stop "FAIL: parity report output missing expected lines"
    end if
  end subroutine test_t2_bound_and_report

end program test_parity

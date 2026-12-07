!> Parity verification metrics, flip-lemma tie classifier, analytical T2 bounds,
!> and standard 80-column parity report receipt (docs/parity.md, Issues #7 and #8).
module ft_parity
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use ft_kinds, only: int32, real32, real64
  use ft_kernels_ref, only: ft_argmax_f32_ref
  implicit none
  private

  public :: FT_TIE_MATCH, FT_TIE_CERTIFIED, FT_TIE_FAILURE
  public :: ft_op_diff_t, ft_logit_stats_t, ft_parity_report_t
  public :: ft_compare_tensors, ft_find_first_drift, ft_compare_logits, &
            ft_t2_matvec_bound, ft_tie_class_name, ft_parity_print_report

  integer(int32), parameter :: FT_TIE_MATCH     = 0_int32
  integer(int32), parameter :: FT_TIE_CERTIFIED = 1_int32
  integer(int32), parameter :: FT_TIE_FAILURE   = 2_int32

  real(real64), parameter :: U_F32 = 2.0_real64 ** (-24)
  real(real64), parameter :: U_F64 = 2.0_real64 ** (-53)

  type :: ft_op_diff_t
    character(len=:), allocatable :: name
    integer :: layer = -1
    integer :: n = 0
    real(real64) :: max_abs = 0.0_real64
    real(real64) :: rel_l2 = 0.0_real64
    integer :: worst_idx = 0
    real(real64) :: tol = 0.0_real64
    logical :: passed = .false.
  end type ft_op_diff_t

  type :: ft_logit_stats_t
    integer :: n_vocab = 0
    real(real64) :: max_abs = 0.0_real64
    real(real64) :: rel_l2 = 0.0_real64
    real(real64) :: kl_full = 0.0_real64
    real(real64) :: kl_trunc16 = 0.0_real64
    integer(int32) :: ref_top1 = -1_int32
    integer(int32) :: ours_top1 = -1_int32
    real(real32) :: ref_margin = 0.0_real32
    logical :: top1_agree = .false.
    logical :: logit_gate_pass = .false.
    integer(int32) :: tie_class = FT_TIE_FAILURE
  end type ft_logit_stats_t

  type :: ft_parity_report_t
    character(len=:), allocatable :: model_name
    character(len=:), allocatable :: model_sha256
    character(len=:), allocatable :: reference_desc
    character(len=:), allocatable :: build_desc
    character(len=:), allocatable :: mode_desc
    logical :: step1_pass = .false.
    integer :: tok_cases = 0
    integer :: tok_mismatches = 0
    logical :: step2_pass = .false.
    integer :: ops_checked = 0
    real(real64) :: ops_max_abs = 0.0_real64
    character(len=:), allocatable :: first_drift
    logical :: step3_pass = .false.
    integer :: logit_positions = 0
    real(real64) :: logit_max_abs = 0.0_real64
    real(real64) :: logit_rel_l2 = 0.0_real64
    real(real64) :: logit_kl_full = 0.0_real64
    real(real64) :: logit_kl_trunc16 = 0.0_real64
    logical :: step4_pass = .false.
    integer :: greedy_prompts = 0
    integer :: greedy_tokens = 0
    integer :: greedy_ties = 0
    integer :: greedy_failures = 0
  end type ft_parity_report_t

contains

  pure function ft_tie_class_name(cls) result(name)
    integer(int32), intent(in) :: cls
    character(len=:), allocatable :: name

    select case (cls)
    case (FT_TIE_MATCH)
      name = "MATCH"
    case (FT_TIE_CERTIFIED)
      name = "CERTIFIED_TIE"
    case (FT_TIE_FAILURE)
      name = "FAILURE"
    case default
      name = "UNKNOWN"
    end select
  end function ft_tie_class_name

  !> Analytical T2 bound from docs/math/01-numbers.md section 1.2:
  !>   (gamma_m + 2*u + gamma64_n) * abs_dot
  !> where m_order is the summation-order subscript and abs_dot = sum |w_i * x_i|.
  pure function ft_t2_matvec_bound(n, m_order, abs_dot) result(bound)
    integer, intent(in) :: n, m_order
    real(real64), intent(in) :: abs_dot
    real(real64) :: bound, gam_m, gam64_n

    gam_m   = (real(m_order, real64) * U_F32) / (1.0_real64 - real(m_order, real64) * U_F32)
    gam64_n = (real(n, real64) * U_F64) / (1.0_real64 - real(n, real64) * U_F64)
    bound   = (gam_m + 2.0_real64 * U_F32 + gam64_n) * abs_dot
  end function ft_t2_matvec_bound

  !> Compare two F32 tensors for Ladder Step 2 (per-op parity).
  !> Computes max_abs, rel_l2, worst 1-based index, and checks max_abs <= tol.
  pure subroutine ft_compare_tensors(name, layer, ours, ref, tol, diff)
    character(len=*), intent(in) :: name
    integer, intent(in) :: layer
    real(real32), contiguous, intent(in) :: ours(:), ref(:)
    real(real64), intent(in) :: tol
    type(ft_op_diff_t), intent(out) :: diff
    real(real64) :: d, max_d, sum_sq_d, sum_sq_r
    integer :: i, n, worst
    logical :: has_nan

    diff%name = name
    diff%layer = layer
    diff%tol = tol
    n = min(size(ours), size(ref))
    diff%n = n

    if (size(ours) /= size(ref) .or. n <= 0) then
      diff%max_abs = huge(1.0_real64)
      diff%rel_l2 = huge(1.0_real64)
      diff%worst_idx = 0
      diff%passed = .false.
      return
    end if

    max_d = 0.0_real64
    sum_sq_d = 0.0_real64
    sum_sq_r = 0.0_real64
    worst = 1
    has_nan = .false.
    do i = 1, n
      d = abs(real(ours(i), real64) - real(ref(i), real64))
      if (ieee_is_nan(d)) then
        if (.not. has_nan) worst = i
        has_nan = .true.
      else if (d > max_d .and. .not. has_nan) then
        max_d = d
        worst = i
      end if
      sum_sq_d = sum_sq_d + d * d
      sum_sq_r = sum_sq_r + real(ref(i), real64) * real(ref(i), real64)
    end do

    if (has_nan) then
      diff%max_abs = huge(1.0_real64)
      diff%rel_l2 = huge(1.0_real64)
      diff%worst_idx = worst
      diff%passed = .false.
      return
    end if

    diff%max_abs = max_d
    diff%worst_idx = worst
    if (sum_sq_r > 0.0_real64) then
      diff%rel_l2 = sqrt(sum_sq_d) / sqrt(sum_sq_r)
    else
      diff%rel_l2 = sqrt(sum_sq_d)
    end if
    diff%passed = (max_d <= tol) .and. (.not. ieee_is_nan(max_d))
  end subroutine ft_compare_tensors

  !> Return 1-based index of the first failing op diff, or 0 if all pass.
  pure function ft_find_first_drift(diffs) result(idx)
    type(ft_op_diff_t), intent(in) :: diffs(:)
    integer :: idx, i

    idx = 0
    do i = 1, size(diffs)
      if (.not. diffs(i)%passed) then
        idx = i
        return
      end if
    end do
  end function ft_find_first_drift

  !> Compare full binary32 logit vectors for Ladder Steps 3 & 4:
  !>   - max_abs, rel_l2
  !>   - KL(p_ref || p_ours) full vocabulary in real64 via log-sum-exp
  !>   - KL(p_ref || p_ours) truncated at p_log_base > -16.0 matching llama-perplexity
  !>     (tools/perplexity/perplexity.cpp:191-238, Issue #20)
  !>   - Flip-lemma classification (docs/math/04-decoding.md section 4.1):
  !>       MATCH if top1_agree and logit_gate_pass
  !>       CERTIFIED_TIE if logit_gate_pass and ref_margin <= 2 * eps_t3
  !>       FAILURE otherwise (including any disagreement when eps_t3 == 0).
  pure subroutine ft_compare_logits(ours, ref, eps_t3, stats)
    real(real32), contiguous, intent(in) :: ours(:), ref(:)
    real(real64), intent(in) :: eps_t3
    type(ft_logit_stats_t), intent(out) :: stats
    real(real64) :: d, max_d, sum_sq_d, sum_sq_r
    real(real64) :: mx_r, mx_o, sum_er, sum_eo, lse_r, lse_o
    real(real64) :: log_pr, log_po, pr, term, kl_all, kl_t16
    integer(int32) :: ref_id1, ref_id2, ours_id1, ours_id2
    real(real32) :: ref_v1, ref_v2, ours_v1, ours_v2
    integer :: i, n
    logical :: has_nan

    n = min(size(ours), size(ref))
    stats%n_vocab = n
    if (size(ours) /= size(ref) .or. n <= 0) then
      stats%max_abs = huge(1.0_real64)
      stats%rel_l2 = huge(1.0_real64)
      stats%logit_gate_pass = .false.
      stats%tie_class = FT_TIE_FAILURE
      return
    end if

    max_d = 0.0_real64
    sum_sq_d = 0.0_real64
    sum_sq_r = 0.0_real64
    mx_r = real(ref(1), real64)
    mx_o = real(ours(1), real64)
    has_nan = .false.
    do i = 1, n
      d = abs(real(ours(i), real64) - real(ref(i), real64))
      if (ieee_is_nan(d) .or. ieee_is_nan(ours(i)) .or. ieee_is_nan(ref(i))) then
        has_nan = .true.
      else if (d > max_d) then
        max_d = d
      end if
      sum_sq_d = sum_sq_d + d * d
      sum_sq_r = sum_sq_r + real(ref(i), real64) * real(ref(i), real64)
      if (real(ref(i), real64) > mx_r) mx_r = real(ref(i), real64)
      if (real(ours(i), real64) > mx_o) mx_o = real(ours(i), real64)
    end do

    if (has_nan) then
      stats%max_abs = huge(1.0_real64)
      stats%rel_l2 = huge(1.0_real64)
      stats%kl_full = huge(1.0_real64)
      stats%kl_trunc16 = huge(1.0_real64)
      stats%top1_agree = .false.
      stats%logit_gate_pass = .false.
      stats%tie_class = FT_TIE_FAILURE
      return
    end if

    stats%max_abs = max_d
    if (sum_sq_r > 0.0_real64) then
      stats%rel_l2 = sqrt(sum_sq_d) / sqrt(sum_sq_r)
    else
      stats%rel_l2 = sqrt(sum_sq_d)
    end if

    sum_er = 0.0_real64
    sum_eo = 0.0_real64
    do i = 1, n
      sum_er = sum_er + exp(real(ref(i), real64) - mx_r)
      sum_eo = sum_eo + exp(real(ours(i), real64) - mx_o)
    end do
    lse_r = mx_r + log(sum_er)
    lse_o = mx_o + log(sum_eo)

    kl_all = 0.0_real64
    kl_t16 = 0.0_real64
    do i = 1, n
      log_pr = real(ref(i), real64) - lse_r
      log_po = real(ours(i), real64) - lse_o
      pr = exp(log_pr)
      term = pr * (log_pr - log_po)
      kl_all = kl_all + term
      if (real(log_pr, real32) > -16.0_real32) then
        kl_t16 = kl_t16 + term
      end if
    end do
    stats%kl_full = kl_all
    stats%kl_trunc16 = kl_t16

    call ft_argmax_f32_ref(ref, n, ref_id1, ref_v1, ref_id2, ref_v2)
    call ft_argmax_f32_ref(ours, n, ours_id1, ours_v1, ours_id2, ours_v2)

    stats%ref_top1 = ref_id1
    stats%ours_top1 = ours_id1
    if (n >= 2) then
      stats%ref_margin = ref_v1 - ref_v2
    else
      stats%ref_margin = huge(1.0_real32)
    end if
    stats%top1_agree = (ref_id1 == ours_id1)
    stats%logit_gate_pass = (max_d <= eps_t3) .and. (.not. ieee_is_nan(max_d))

    if (.not. stats%logit_gate_pass) then
      stats%tie_class = FT_TIE_FAILURE
    else if (stats%top1_agree) then
      stats%tie_class = FT_TIE_MATCH
    else if (eps_t3 > 0.0_real64 .and. &
             real(stats%ref_margin, real64) <= 2.0_real64 * eps_t3) then
      stats%tie_class = FT_TIE_CERTIFIED
    else
      stats%tie_class = FT_TIE_FAILURE
    end if
  end subroutine ft_compare_logits

  !> Print the uniform 80-column parity receipt defined in docs/parity.md section 5.
  subroutine ft_parity_print_report(rep, unit)
    type(ft_parity_report_t), intent(in) :: rep
    integer, intent(in) :: unit
    logical :: all_pass
    integer :: ladder_step
    character(len=:), allocatable :: drift_str

    all_pass = rep%step1_pass .and. rep%step2_pass .and. &
               rep%step3_pass .and. rep%step4_pass
    if (all_pass) then
      ladder_step = 4
    else if (rep%step1_pass .and. rep%step2_pass .and. rep%step3_pass) then
      ladder_step = 3
    else if (rep%step1_pass .and. rep%step2_pass) then
      ladder_step = 2
    else if (rep%step1_pass) then
      ladder_step = 1
    else
      ladder_step = 0
    end if

    if (allocated(rep%first_drift)) then
      drift_str = rep%first_drift
    else
      drift_str = "none"
    end if

    write (unit, '(a)') "=============================================================================="
    write (unit, '(a)') "FORTRANSFORMER PARITY REPORT"
    write (unit, '(a)') "=============================================================================="
    write (unit, '(a,a,a,a)') "  model          ", opt_str(rep%model_name, "<unset>"), &
      "   sha256 ", opt_str(rep%model_sha256, "<offline-synthetic>")
    write (unit, '(a,a)') "  reference      ", opt_str(rep%reference_desc, "llama.cpp 6606b17d (b13043)")
    write (unit, '(a,a)') "  build          ", opt_str(rep%build_desc, "gfortran -std=f2018 -O2 -ffp-contract=off")
    write (unit, '(a,a)') "  mode           ", opt_str(rep%mode_desc, "reference")
    write (unit, '(a,a,a,i0,a,i0,a)') "  step 1 tok     ", &
      pass_fail(rep%step1_pass), "   (cases=", rep%tok_cases, &
      ", mismatches=", rep%tok_mismatches, ")"
    write (unit, '(a,a,a,i0,a,es9.2,a,a,a)') "  step 2 ops     ", &
      pass_fail(rep%step2_pass), "   (ops=", rep%ops_checked, &
      ", max_abs=", rep%ops_max_abs, ", first_drift=", drift_str, ")"
    write (unit, '(a,a,a,i0,a,es9.2,a,es9.2,a,es9.2,a)') "  step 3 logits  ", &
      pass_fail(rep%step3_pass), "   (pos=", rep%logit_positions, &
      ", max_abs=", rep%logit_max_abs, ", rel_l2=", rep%logit_rel_l2, &
      ", kl=", rep%logit_kl_full, ")"
    write (unit, '(a,es9.2,a)') "                 (kl_trunc16=", rep%logit_kl_trunc16, &
      " for p_log_base > -16)"
    write (unit, '(a,a,a,i0,a,i0,a,i0,a,i0,a)') "  step 4 greedy  ", &
      pass_fail(rep%step4_pass), "   (prompts=", rep%greedy_prompts, &
      ", tokens=", rep%greedy_tokens, ", ties=", rep%greedy_ties, &
      ", failures=", rep%greedy_failures, ")"
    write (unit, '(a,a,a,i0,a)') "  verdict        ", &
      pass_fail(all_pass), "   (ladder step ", ladder_step, ")"
    write (unit, '(a)') "=============================================================================="
  end subroutine ft_parity_print_report

  pure function pass_fail(ok) result(lbl)
    logical, intent(in) :: ok
    character(len=4) :: lbl

    if (ok) then
      lbl = "PASS"
    else
      lbl = "FAIL"
    end if
  end function pass_fail

  pure function opt_str(val, fallback) result(res)
    character(len=:), allocatable, intent(in) :: val
    character(len=*), intent(in) :: fallback
    character(len=:), allocatable :: res

    if (allocated(val)) then
      if (len(val) > 0) then
        res = val
        return
      end if
    end if
    res = fallback
  end function opt_str

end module ft_parity

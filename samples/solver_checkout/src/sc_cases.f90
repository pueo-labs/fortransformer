!> Fixed fault fixtures and the threshold scan. The held-out half never enters
!> sc_tune. Truth comes from sc_truth, never from the diagnosis or a model.
module sc_cases
  use, intrinsic :: iso_fortran_env, only: real64
  use sc_solver, only: sc_config_t, sc_fault_t, sc_run_t, sc_start, sc_advance, sc_truth
  use sc_diagnose, only: sc_evidence_t, sc_check_all, sc_classify
  implicit none
  private
  integer, parameter, public :: SC_N_CASES = 18

  type, public :: sc_case_t
    character(24) :: name = ""
    logical :: held_out = .false.
    type(sc_config_t) :: cfg
    type(sc_fault_t) :: fault
  end type sc_case_t

  public :: sc_case_list, sc_run_case, sc_tune

contains

  function sc_case_list() result(c)
    type(sc_case_t) :: c(SC_N_CASES)
    c(10:)%held_out = .true.
    ! Tuning cases
    c(1)%name = "reference"
    c(2)%name = "coarse-grid"
    c(2)%cfg = sc_config_t(n=16, steps=4, dt=0.0625_real64)
    c(3)%name = "tiny-relaxation"
    c(3)%cfg%omega = 0.02_real64
    c(4)%name = "frozen-row"
    c(4)%fault%frozen_row = 11
    c(5)%name = "nan-in-source"
    c(5)%fault%nan_step = 3
    c(6)%name = "divergent-relaxation"
    c(6)%cfg%omega = 2.2_real64
    c(7)%name = "short-budget"
    c(7)%cfg%max_iter = 30
    c(8)%name = "slow-but-moving"
    c(8)%cfg%omega = 0.9_real64
    c(9)%name = "changed-alpha"
    c(9)%cfg%alpha = 1.5_real64
    ! Held-out combinations
    c(10)%name = "new-grid-and-omega"
    c(10)%cfg = sc_config_t(n=24, omega=1.6_real64)
    c(11)%name = "low-omega-fine-grid"
    c(11)%cfg = sc_config_t(n=48, omega=0.3_real64)
    c(12)%name = "frozen-row-new-omega"
    c(12)%cfg%omega = 1.2_real64
    c(12)%fault%frozen_row = 25
    c(13)%name = "explicit-unstable-step"
    c(13)%cfg = sc_config_t(theta=0.0_real64, steps=16)
    c(14)%name = "late-nan-coarse-grid"
    c(14)%cfg = sc_config_t(n=20, omega=1.3_real64)
    c(14)%fault%nan_step = 7
    c(15)%name = "short-budget-fine-grid"
    c(15)%cfg = sc_config_t(n=48, max_iter=40)
    c(16)%name = "medium-omega"
    c(16)%cfg%omega = 0.6_real64
    c(17)%name = "scaled-source"
    c(17)%fault%source_scale = 1.1_real64
    c(18)%name = "scaled-initial-state"
    c(18)%cfg%steps = 2
    c(18)%fault%initial_scale = 1.2_real64
  end function sc_case_list

  subroutine sc_run_case(c, run, ev, truth, l2)
    type(sc_case_t), intent(in) :: c
    type(sc_run_t), intent(out) :: run
    type(sc_evidence_t), intent(out) :: ev
    integer, intent(out) :: truth
    real(real64), intent(out) :: l2
    type(sc_config_t) :: good
    good = sc_config_t()
    call sc_start(c%cfg, c%fault, run)
    call sc_advance(run, c%fault, c%cfg%steps)
    call sc_check_all(run, good, ev)
    call sc_truth(run, c%fault, truth, l2)
  end subroutine sc_run_case

  !> Scan stall thresholds 0.05, 0.10 ... 0.95 over the tuning cases and return
  !> the middle of the best-scoring range.
  subroutine sc_tune(stall, hits, lowest, highest)
    real(real64), intent(out) :: stall, lowest, highest
    integer, intent(out) :: hits
    type(sc_case_t) :: c(SC_N_CASES)
    type(sc_run_t) :: run
    type(sc_evidence_t), allocatable :: ev(:)
    integer :: truth(SC_N_CASES), i, k, score, lo, hi
    real(real64) :: l2
    c = sc_case_list()
    allocate (ev(SC_N_CASES))
    truth = 0
    do i = 1, SC_N_CASES
      if (.not. c(i)%held_out) call sc_run_case(c(i), run, ev(i), truth(i), l2)
    end do
    hits = -1
    lo = 0
    hi = 0
    do k = 1, 19
      score = 0
      do i = 1, SC_N_CASES
        if (c(i)%held_out) cycle
        if (sc_classify(ev(i), 0.05_real64 * k) == truth(i)) score = score + 1
      end do
      if (score > hits) then
        hits = score
        lo = k
        hi = k
      else if (score == hits .and. hi == k - 1) then
        hi = k
      end if
    end do
    lowest = 0.05_real64 * lo
    highest = 0.05_real64 * hi
    stall = 0.05_real64 * ((lo + hi) / 2)
  end subroutine sc_tune

end module sc_cases

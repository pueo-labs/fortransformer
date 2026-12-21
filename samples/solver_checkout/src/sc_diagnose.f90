!> Read-only diagnostics over a checkpoint. Each check copies a few scalars
!> into bounded evidence. Nothing here sees the known solution or the injected
!> fault, and every run argument is intent(in).
module sc_diagnose
  use, intrinsic :: iso_fortran_env, only: real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sc_text, only: sc_itoa, sc_real, sc_add
  use sc_namelist, only: sc_settings_t, sc_change_t, sc_nml_parse, sc_nml_diff
  use sc_solver, only: sc_config_t, sc_run_t, sc_residual, SC_LABEL, &
                       SC_COMPLETE, SC_MAX_ITER, SC_NONFINITE, &
                       SC_HEALTHY, SC_STAGNATING, SC_INVALID, SC_AMBIGUOUS
  implicit none
  private

  integer, parameter, public :: SC_CHECK_NAMELIST = 1, SC_CHECK_HISTORY = 2, &
                                SC_CHECK_STATE = 3, SC_DECLINE = 4
  character(17), parameter, public :: SC_CHECK_NAME(4) = [character(17) :: &
    "compare-namelist", "residual-history", "measure-state", "decline"]
  integer, parameter, public :: SC_MAX_FACTS = 24
  integer, parameter, public :: SC_WINDOW = 10

  !> Residual ratio over SC_WINDOW iterations at or above which a stopped solve
  !> is called stagnating. Chosen by sc_tune on the tuning cases only.
  real(real64), parameter, public :: SC_STALL = 0.85_real64
  real(real64), parameter :: GROWTH = 10.0_real64      ! fixed in advance, not tuned
  real(real64), parameter :: MISMATCH = 100.0_real64   ! fixed in advance, not tuned

  type, public :: sc_fact_t
    character(32) :: name = ""
    character(72) :: val = ""
    character(40) :: source = ""
  end type sc_fact_t

  !> The only thing a model or a report ever receives.
  type, public :: sc_evidence_t
    integer :: n = 0
    integer :: dropped = 0
    type(sc_fact_t) :: fact(SC_MAX_FACTS)
    logical :: ran(3) = .false.
    integer :: status = 0, n_hist = 0, nonfinite = 0, n_changed = 0
    logical :: equation_changed = .false., rebuilt_differs = .false.
    real(real64) :: ratio = 0.0_real64, growth = 0.0_real64
  end type sc_evidence_t

  public :: sc_config_text, sc_status, sc_check, sc_check_all, sc_classify, sc_report

contains

  function sc_config_text(c) result(t)
    type(sc_config_t), intent(in) :: c
    character(:), allocatable :: t
    t = ""
    call sc_add(t, "&solver")
    call sc_add(t, " n = " // sc_itoa(c%n))
    call sc_add(t, " steps = " // sc_itoa(c%steps))
    call sc_add(t, " max_iter = " // sc_itoa(c%max_iter))
    call sc_add(t, " dt = " // sc_real(c%dt))
    call sc_add(t, " alpha = " // sc_real(c%alpha))
    call sc_add(t, " theta = " // sc_real(c%theta))
    call sc_add(t, " omega = " // sc_real(c%omega))
    call sc_add(t, " tol = " // sc_real(c%tol))
    call sc_add(t, "/")
  end function sc_config_text

  subroutine note(ev, name, val, source)
    type(sc_evidence_t), intent(inout) :: ev
    character(*), intent(in) :: name, val, source
    if (ev%n == SC_MAX_FACTS) then
      ev%dropped = ev%dropped + 1
      return
    end if
    ev%n = ev%n + 1
    ev%fact(ev%n)%name = name
    ev%fact(ev%n)%val = val
    ev%fact(ev%n)%source = source
  end subroutine note

  !> Run one named check. SC_DECLINE and unknown numbers do nothing.
  subroutine sc_check(which, run, good, ev)
    integer, intent(in) :: which
    type(sc_run_t), intent(in) :: run
    type(sc_config_t), intent(in) :: good
    type(sc_evidence_t), intent(inout) :: ev
    if (which < SC_CHECK_NAMELIST .or. which > SC_CHECK_STATE) return
    if (ev%ran(which)) return
    ev%ran(which) = .true.
    call sc_status(run, ev)
    select case (which)
    case (SC_CHECK_NAMELIST)
      call check_namelist(run, good, ev)
    case (SC_CHECK_HISTORY)
      call check_history(run, ev)
    case (SC_CHECK_STATE)
      call check_state(run, ev)
    end select
  end subroutine sc_check

  subroutine sc_check_all(run, good, ev)
    type(sc_run_t), intent(in) :: run
    type(sc_config_t), intent(in) :: good
    type(sc_evidence_t), intent(out) :: ev
    integer :: i
    do i = SC_CHECK_NAMELIST, SC_CHECK_STATE
      call sc_check(i, run, good, ev)
    end do
  end subroutine sc_check_all

  subroutine check_namelist(run, good, ev)
    type(sc_run_t), intent(in) :: run
    type(sc_config_t), intent(in) :: good
    type(sc_evidence_t), intent(inout) :: ev
    character(*), parameter :: src = "namelist:known-good-vs-run"
    type(sc_settings_t), allocatable :: a, b
    type(sc_change_t), allocatable :: c(:)
    integer :: i
    allocate (a, b)
    call sc_nml_parse(sc_config_text(good), a)
    call sc_nml_parse(sc_config_text(run%cfg), b)
    call sc_nml_diff(a, b, c, ev%n_changed)
    call note(ev, "settings_changed", sc_itoa(ev%n_changed), src)
    do i = 1, ev%n_changed
      call note(ev, trim(c(i)%key), trim(c(i)%a) // " -> " // trim(c(i)%b), src)
      select case (trim(c(i)%key))
      case ("solver%alpha", "solver%theta", "solver%dt")
        ev%equation_changed = .true.
      end select
    end do
  end subroutine check_namelist

  !> Four values every report and question starts from.
  subroutine sc_status(run, ev)
    type(sc_run_t), intent(in) :: run
    type(sc_evidence_t), intent(inout) :: ev
    character(*), parameter :: src = "solver:status"
    if (ev%n > 0) return
    ev%status = run%status
    select case (run%status)
    case (SC_COMPLETE)
      call note(ev, "stop_reason", "all steps met the tolerance", src)
    case (SC_MAX_ITER)
      call note(ev, "stop_reason", "iteration limit reached", src)
    case (SC_NONFINITE)
      call note(ev, "stop_reason", "residual is not finite", src)
    case default
      call note(ev, "stop_reason", "none, checkpoint between steps", src)
    end select
    call note(ev, "steps_completed", sc_itoa(run%step) // " of " // sc_itoa(run%cfg%steps), src)
    call note(ev, "tolerance", sc_real(run%cfg%tol), "namelist:run")
    if (run%n_hist > 0) call note(ev, "last_relative_residual", sc_real(run%history(run%n_hist)), src)
  end subroutine sc_status

  subroutine check_history(run, ev)
    type(sc_run_t), intent(in) :: run
    type(sc_evidence_t), intent(inout) :: ev
    character(*), parameter :: src = "solver:residual-history"
    integer :: n
    n = run%n_hist
    ev%n_hist = n
    call note(ev, "iterations_this_step", sc_itoa(run%iterations), src)
    if (n == 0) return
    if (n == run%iterations) call note(ev, "first_relative_residual", sc_real(run%history(1)), src)
    if (n > SC_WINDOW) then
      if (ieee_is_finite(run%history(n)) .and. run%history(n - SC_WINDOW) > 0) then
        ev%ratio = run%history(n) / run%history(n - SC_WINDOW)
        call note(ev, "ratio_last_10_iterations", sc_real(ev%ratio), src)
      end if
    end if
  end subroutine check_history

  subroutine check_state(run, ev)
    type(sc_run_t), intent(in) :: run
    type(sc_evidence_t), intent(inout) :: ev
    character(*), parameter :: src = "host:checkpoint-measurement"
    real(real64) :: r
    ev%nonfinite = count(.not. ieee_is_finite(run%u))
    call note(ev, "nonfinite_cells", sc_itoa(ev%nonfinite) // " of " // sc_itoa(size(run%u)), src)
    if (ev%nonfinite > 0) return
    ev%growth = maxval(abs(run%u)) / max(run%amax0, tiny(1.0_real64))
    call note(ev, "max_abs_over_initial", sc_real(ev%growth), src)
    r = sc_residual(run)
    call note(ev, "independent_residual", sc_real(r), "host:rebuilt-equation")
    ev%rebuilt_differs = run%status == SC_COMPLETE .and. r > MISMATCH * run%cfg%tol
  end subroutine check_state

  !> Rule-based reading of the evidence. It is a label for triage, not a cause.
  pure integer function sc_classify(ev, stall) result(label)
    type(sc_evidence_t), intent(in) :: ev
    real(real64), intent(in) :: stall
    label = SC_AMBIGUOUS
    if (.not. all(ev%ran)) return
    if (ev%nonfinite > 0 .or. ev%status == SC_NONFINITE .or. ev%growth > GROWTH) then
      label = SC_INVALID
    else if (ev%status == SC_MAX_ITER) then
      if (ev%n_hist > SC_WINDOW .and. ev%ratio >= stall) label = SC_STAGNATING
    else if (ev%status == SC_COMPLETE) then
      if (.not. (ev%equation_changed .or. ev%rebuilt_differs)) label = SC_HEALTHY
    end if
  end function sc_classify

  !> Deterministic report. It needs no model.
  function sc_report(ev) result(t)
    type(sc_evidence_t), intent(in) :: ev
    character(:), allocatable :: t
    character(:), allocatable :: used
    integer :: i, label
    used = ""
    do i = 1, 3
      if (ev%ran(i)) used = used // " " // trim(SC_CHECK_NAME(i))
    end do
    if (len(used) == 0) used = " none"
    t = ""
    call sc_add(t, "CHECKS USED:" // used)
    call sc_add(t, "OBSERVED VALUES")
    do i = 1, ev%n
      call sc_add(t, "  " // trim(ev%fact(i)%name) // " = " // trim(ev%fact(i)%val) // &
                  "  [source: " // trim(ev%fact(i)%source) // "]")
    end do
    if (ev%dropped > 0) call sc_add(t, "  " // sc_itoa(ev%dropped) // " further values not shown")
    if (.not. all(ev%ran)) then
      call sc_add(t, "CLASSIFICATION: none, not every check was run")
      return
    end if
    label = sc_classify(ev, SC_STALL)
    call sc_add(t, "CLASSIFICATION: " // trim(SC_LABEL(label)) // "  [source: host:fixed-rules]")
    select case (label)
    case (SC_HEALTHY)
      call say("every step met its tolerance and the rebuilt equation agrees.", &
               "the run is usable. A residual cannot expose bad initial data.", &
               "decline, nothing further in this menu")
    case (SC_STAGNATING)
      call say("the solve stopped above tolerance and its residual has almost stopped falling.", &
               "more iterations alone will not reach the tolerance.", &
               "compare-namelist, looking for a relaxation change")
    case (SC_INVALID)
      call say("the state is not finite or has grown far beyond its initial size.", &
               "an unstable step or bad data entered before this checkpoint.", &
               "measure-state on an earlier checkpoint")
    case default
      if (ev%status == SC_MAX_ITER) then
        call say("the solve stopped above tolerance while its residual was still falling.", &
                 "the iteration budget was too small.", "residual-history over a longer record")
      else if (ev%equation_changed) then
        call say("a setting that defines the discrete equation differs from the known-good run.", &
                 "the solver converged to a different problem.", "compare-namelist")
      else if (ev%rebuilt_differs) then
        call say("the recorded residual met tolerance but the rebuilt equation does not.", &
                 "the solver used different source data from the reference.", "measure-state")
      else
        call say("this checkpoint lies between steps.", "the run has not failed.", "decline")
      end if
    end select
  contains
    subroutine say(seen, guess, next)
      character(*), intent(in) :: seen, guess, next
      call sc_add(t, "OBSERVATION: " // seen)
      call sc_add(t, "HYPOTHESIS, NOT VERIFIED: " // guess)
      call sc_add(t, "SUGGESTED NEXT CHECK: " // next)
    end subroutine say
  end function sc_report

end module sc_diagnose

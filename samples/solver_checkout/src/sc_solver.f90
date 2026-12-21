!> Toy 2D heat equation with a manufactured solution, theta time stepping and
!> SOR. Faults are injected here on purpose and are passed separately from the
!> run, so the diagnostics cannot read them.
!>
!>   u_t = alpha (u_xx + u_yy) + s   on the unit square, reference alpha = 1
!>   u   = exp(-t) sin(pi x + 0.4) exp(y)
!>
!> Method of manufactured solutions: Salari and Knupp, SAND2000-1444,
!> doi 10.2172/759450.
module sc_solver
  use, intrinsic :: iso_fortran_env, only: real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_value, ieee_quiet_nan
  implicit none
  private

  integer, parameter, public :: SC_HIST_MAX = 512
  integer, parameter, public :: SC_RUNNING = 0, SC_COMPLETE = 1, SC_MAX_ITER = 2, SC_NONFINITE = 3
  integer, parameter, public :: SC_HEALTHY = 1, SC_STAGNATING = 2, SC_INVALID = 3, SC_AMBIGUOUS = 4
  character(10), parameter, public :: SC_LABEL(4) = &
    [character(10) :: "healthy", "stagnating", "invalid", "ambiguous"]
  real(real64), parameter :: PI = acos(-1.0_real64)

  !> Everything a user can set in the &solver namelist.
  type, public :: sc_config_t
    integer :: n = 32
    integer :: steps = 8
    integer :: max_iter = 200
    real(real64) :: dt = 0.03125_real64
    real(real64) :: alpha = 1.0_real64
    real(real64) :: theta = 0.5_real64
    real(real64) :: omega = 1.7_real64
    real(real64) :: tol = 1.0e-8_real64
  end type sc_config_t

  !> Coding or data faults that no namelist shows.
  type, public :: sc_fault_t
    integer :: frozen_row = 0
    integer :: nan_step = 0
    real(real64) :: source_scale = 1.0_real64
    real(real64) :: initial_scale = 1.0_real64
  end type sc_fault_t

  type, public :: sc_run_t
    type(sc_config_t) :: cfg
    integer :: status = SC_RUNNING
    integer :: step = 0             ! completed steps
    logical :: pending = .false.    ! u holds an unfinished iterate for step+1
    integer :: iterations = 0       ! iterations spent on the latest step
    integer :: n_hist = 0
    real(real64) :: history(SC_HIST_MAX) = 0.0_real64
    real(real64) :: amax0 = 0.0_real64
    real(real64), allocatable :: u(:, :), u_old(:, :)
  end type sc_run_t

  public :: sc_config_ok, sc_start, sc_advance, sc_exact, sc_errors, sc_truth, &
            sc_residual, sc_same_bits

contains

  logical function sc_config_ok(c) result(ok)
    type(sc_config_t), intent(in) :: c
    ok = .false.
    if (.not. all(ieee_is_finite([c%dt, c%alpha, c%theta, c%omega, c%tol]))) return
    ok = c%n >= 4 .and. c%n <= 128 .and. c%steps >= 1 .and. c%steps <= 1000 .and. &
         c%max_iter >= 1 .and. c%max_iter <= 20000 .and. c%dt > 0 .and. c%dt <= 1 .and. &
         c%alpha >= 0 .and. c%alpha <= 1000 .and. c%theta >= 0 .and. c%theta <= 1 .and. &
         c%omega > 0 .and. c%omega <= 4 .and. c%tol > 0 .and. c%tol < 1
  end function sc_config_ok

  elemental real(real64) function sc_exact(x, y, t) result(u)
    real(real64), intent(in) :: x, y, t
    u = exp(-t) * sin(PI * x + 0.4_real64) * exp(y)
  end function sc_exact

  subroutine fill_exact(u, n, t)
    integer, intent(in) :: n
    real(real64), intent(out) :: u(0:, 0:)
    real(real64), intent(in) :: t
    integer :: i, j
    do j = 0, n
      do i = 0, n
        u(i, j) = sc_exact(real(i, real64) / n, real(j, real64) / n, t)
      end do
    end do
  end subroutine fill_exact

  subroutine sc_start(cfg, fault, run)
    type(sc_config_t), intent(in) :: cfg
    type(sc_fault_t), intent(in) :: fault
    type(sc_run_t), intent(out) :: run
    run%cfg = cfg
    allocate (run%u(0:cfg%n, 0:cfg%n))
    call fill_exact(run%u, cfg%n, 0.0_real64)
    run%u = run%u * fault%initial_scale
    run%u_old = run%u
    run%amax0 = maxval(abs(run%u))
  end subroutine sc_start

  !> Right-hand side of the implicit system for the step that starts at t.
  !> The reference source belongs to alpha = 1 whatever the namelist says.
  subroutine build_rhs(cfg, u_old, t, source_scale, b)
    type(sc_config_t), intent(in) :: cfg
    real(real64), intent(in) :: u_old(0:, 0:), t, source_scale
    real(real64), intent(out) :: b(0:, 0:)
    real(real64) :: lam, src, mix, x, y
    integer :: i, j
    lam = cfg%alpha * cfg%dt * real(cfg%n, real64)**2
    b = 0.0_real64
    do j = 1, cfg%n - 1
      y = real(j, real64) / cfg%n
      do i = 1, cfg%n - 1
        x = real(i, real64) / cfg%n
        mix = cfg%theta * sc_exact(x, y, t + cfg%dt) + (1 - cfg%theta) * sc_exact(x, y, t)
        src = source_scale * (PI**2 - 2) * mix
        b(i, j) = u_old(i, j) + cfg%dt * src + (1 - cfg%theta) * lam * &
          (u_old(i - 1, j) + u_old(i + 1, j) + u_old(i, j - 1) + u_old(i, j + 1) - 4 * u_old(i, j))
      end do
    end do
  end subroutine build_rhs

  real(real64) function relative_residual(cfg, u, b) result(r)
    type(sc_config_t), intent(in) :: cfg
    real(real64), intent(in) :: u(0:, 0:), b(0:, 0:)
    real(real64) :: lam, d, rr, bb
    integer :: i, j
    lam = cfg%theta * cfg%alpha * cfg%dt * real(cfg%n, real64)**2
    rr = 0.0_real64
    bb = 0.0_real64
    do j = 1, cfg%n - 1
      do i = 1, cfg%n - 1
        d = b(i, j) - (1 + 4 * lam) * u(i, j) + &
            lam * (u(i - 1, j) + u(i + 1, j) + u(i, j - 1) + u(i, j + 1))
        rr = rr + d * d
        bb = bb + b(i, j) * b(i, j)
      end do
    end do
    r = sqrt(rr) / max(sqrt(bb), tiny(bb))
  end function relative_residual

  !> Complete up to nsteps steps, or resume an unfinished one. Stops at the
  !> first step that misses its tolerance and leaves that iterate in place.
  subroutine sc_advance(run, fault, nsteps, iter_budget)
    type(sc_run_t), intent(inout) :: run
    type(sc_fault_t), intent(in) :: fault
    integer, intent(in) :: nsteps
    integer, intent(in), optional :: iter_budget
    real(real64), allocatable :: b(:, :)
    real(real64) :: lam, t, r, gs
    integer :: s, k, i, j, n, budget
    n = run%cfg%n
    budget = run%cfg%max_iter
    if (present(iter_budget)) budget = iter_budget
    allocate (b(0:n, 0:n))
    lam = run%cfg%theta * run%cfg%alpha * run%cfg%dt * real(n, real64)**2
    do s = 1, nsteps
      if (run%step >= run%cfg%steps) exit
      t = run%step * run%cfg%dt
      if (.not. run%pending) then
        run%u_old = run%u
        call set_boundary(run%u, n, t + run%cfg%dt)
        run%n_hist = 0
        run%iterations = 0
        run%pending = .true.
      end if
      run%status = SC_RUNNING
      call build_rhs(run%cfg, run%u_old, t, fault%source_scale, b)
      if (fault%nan_step == run%step + 1) b(n / 2, n / 2) = ieee_value(1.0_real64, ieee_quiet_nan)
      do k = 1, budget
        do j = 1, n - 1
          if (j == fault%frozen_row) cycle
          do i = 1, n - 1
            gs = (b(i, j) + lam * (run%u(i - 1, j) + run%u(i + 1, j) + &
                  run%u(i, j - 1) + run%u(i, j + 1))) / (1 + 4 * lam)
            run%u(i, j) = run%u(i, j) + run%cfg%omega * (gs - run%u(i, j))
          end do
        end do
        r = relative_residual(run%cfg, run%u, b)
        call remember(run, r)
        if (.not. ieee_is_finite(r)) then
          run%status = SC_NONFINITE
          return
        end if
        if (r <= run%cfg%tol) exit
      end do
      if (r > run%cfg%tol) then
        run%status = SC_MAX_ITER
        return
      end if
      run%pending = .false.
      run%step = run%step + 1
    end do
    if (run%step >= run%cfg%steps) run%status = SC_COMPLETE
  end subroutine sc_advance

  !> Keep the most recent residuals in time order.
  subroutine remember(run, r)
    type(sc_run_t), intent(inout) :: run
    real(real64), intent(in) :: r
    integer :: i
    run%iterations = run%iterations + 1
    if (run%n_hist == SC_HIST_MAX) then
      do i = 1, SC_HIST_MAX - 1
        run%history(i) = run%history(i + 1)
      end do
    else
      run%n_hist = run%n_hist + 1
    end if
    run%history(run%n_hist) = r
  end subroutine remember

  subroutine set_boundary(u, n, t)
    integer, intent(in) :: n
    real(real64), intent(inout) :: u(0:, 0:)
    real(real64), intent(in) :: t
    integer :: i
    real(real64) :: z
    do i = 0, n
      z = real(i, real64) / n
      u(i, 0) = sc_exact(z, 0.0_real64, t)
      u(i, n) = sc_exact(z, 1.0_real64, t)
      u(0, i) = sc_exact(0.0_real64, z, t)
      u(n, i) = sc_exact(1.0_real64, z, t)
    end do
  end subroutine set_boundary

  !> Residual of the checkpoint against a right-hand side rebuilt from the
  !> reference equation, not from the arrays the solver used.
  real(real64) function sc_residual(run) result(r)
    type(sc_run_t), intent(in) :: run
    real(real64), allocatable :: b(:, :)
    integer :: first
    first = run%step
    if (.not. run%pending) first = first - 1
    r = 0.0_real64
    if (first < 0) return
    allocate (b(0:run%cfg%n, 0:run%cfg%n))
    call build_rhs(run%cfg, run%u_old, first * run%cfg%dt, 1.0_real64, b)
    r = relative_residual(run%cfg, run%u, b)
  end function sc_residual

  !> Relative L2 and maximum error against the manufactured solution.
  subroutine sc_errors(run, l2, amax_ratio)
    type(sc_run_t), intent(in) :: run
    real(real64), intent(out) :: l2, amax_ratio
    real(real64), allocatable :: e(:, :)
    integer :: k, n
    n = run%cfg%n
    k = run%step
    if (run%pending) k = k + 1
    allocate (e(0:n, 0:n))
    call fill_exact(e, n, k * run%cfg%dt)
    l2 = norm2(run%u - e) / norm2(e)
    amax_ratio = maxval(abs(run%u)) / maxval(abs(e))
  end subroutine sc_errors

  !> Fixture label from the known solution and host residuals. A run that
  !> stopped on max_iter gets four times its iteration budget on a copy. If it
  !> still misses the tolerance it is stagnating, otherwise the stop was early.
  subroutine sc_truth(run, fault, label, l2)
    type(sc_run_t), intent(in) :: run
    type(sc_fault_t), intent(in) :: fault
    integer, intent(out) :: label
    real(real64), intent(out) :: l2
    type(sc_run_t) :: more
    real(real64) :: ratio
    label = SC_INVALID
    l2 = ieee_value(1.0_real64, ieee_quiet_nan)
    if (.not. all(ieee_is_finite(run%u))) return
    call sc_errors(run, l2, ratio)
    if (ratio > 100) return
    if (run%status == SC_COMPLETE) then
      label = merge(SC_HEALTHY, SC_AMBIGUOUS, l2 <= 2 / real(run%cfg%n, real64)**2)
      return
    end if
    more = run
    call sc_advance(more, fault, 1, 4 * run%cfg%max_iter)
    label = merge(SC_STAGNATING, SC_AMBIGUOUS, more%pending)
  end subroutine sc_truth

  !> Bitwise equality of the full solver state, including any NaN payloads.
  logical function sc_same_bits(a, b) result(same)
    type(sc_run_t), intent(in) :: a, b
    same = .false.
    if (a%status /= b%status .or. a%step /= b%step .or. (a%pending .neqv. b%pending)) return
    if (a%iterations /= b%iterations .or. a%n_hist /= b%n_hist) return
    if (a%cfg%n /= b%cfg%n .or. a%cfg%steps /= b%cfg%steps .or. a%cfg%max_iter /= b%cfg%max_iter) return
    if (any(shape(a%u) /= shape(b%u)) .or. any(shape(a%u_old) /= shape(b%u_old))) return
    same = same_reals([a%cfg%dt, a%cfg%alpha, a%cfg%theta, a%cfg%omega, a%cfg%tol, a%amax0], &
                      [b%cfg%dt, b%cfg%alpha, b%cfg%theta, b%cfg%omega, b%cfg%tol, b%amax0]) .and. &
           same_reals(a%history, b%history) .and. &
           same_reals(reshape(a%u, [size(a%u)]), reshape(b%u, [size(b%u)])) .and. &
           same_reals(reshape(a%u_old, [size(a%u_old)]), reshape(b%u_old, [size(b%u_old)]))
  end function sc_same_bits

  logical function same_reals(x, y) result(same)
    use, intrinsic :: iso_fortran_env, only: int64
    real(real64), intent(in) :: x(:), y(:)
    integer :: i
    same = .true.
    do i = 1, size(x)
      if (transfer(x(i), 0_int64) /= transfer(y(i), 0_int64)) same = .false.
    end do
  end function same_reals

end module sc_solver

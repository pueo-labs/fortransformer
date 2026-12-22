!> Wave 16: Native Pure-Fortran Scientific Numerical Tool Pack.
!>
!> Verifiable real64 numerical computing tools in 100% standard Fortran 2018
!> (zero C, zero LAPACK/FFTW dependencies) designed for neuro-symbolic Fortran
!> agent, team, pi, and MCP workflows:
!>   1. integrate: adaptive Simpson quadrature over real64 math expressions in x
!>   2. solve:     Ax = b Gaussian elimination with partial pivoting + residual
!>   3. fft:       radix-2 Cooley-Tukey FFT power spectrum & Parseval energy
!>   4. units:     SI / engineering dimensional unit converter
!>   5. signal:    scale-safe mean, RMS and absolute peak of a resident array
module ft_sci_tools
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32, int64, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT, FT_ERR_LIMIT
  implicit none
  private

  integer, parameter :: EVAL_MAX_DEPTH = 64
  integer, parameter :: SIMP_MAX_DEPTH = 14
  ! Characters parsed by one integral. Each evaluation reads the expression again.
  integer(int64), parameter :: SIMP_MAX_WORK = 8000000_int64
  integer, parameter :: SOLVE_MAX_N    = 64
  integer, parameter :: FFT_MAX_N      = 4096
  real(real64), parameter :: PI_F64 = 3.1415926535897932384626433832795_real64
  real(real64), parameter :: E_F64  = 2.7182818284590452353602874713527_real64

  public :: ft_sci_eval_expr_x, ft_sci_integrate, ft_sci_integrate_str
  public :: ft_sci_solve_linear, ft_sci_solve_str
  public :: ft_sci_fft_power, ft_sci_fft_str
  public :: ft_sci_convert_units, ft_sci_units_str
  public :: ft_sci_signal_stats

contains

  !> Summarize a finite, nonempty signal in its original units. A common
  !> power-of-two scale keeps both the totals and the squares representable.
  !> The peak bounds both outputs even if the final division rounds upward.
  pure subroutine ft_sci_signal_stats(x, average, rms, peak, status)
    real(real64), intent(in) :: x(:)
    real(real64), intent(out) :: average, rms, peak
    type(ft_status_t), intent(out) :: status
    real(real64) :: total, squares, bound, count
    integer(int64) :: n, i
    integer :: e

    average = 0.0_real64
    rms = 0.0_real64
    peak = 0.0_real64
    n = size(x, kind=int64)
    if (n == 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "empty signal")
      return
    end if
    do i = 1, n
      if (.not. ieee_is_finite(x(i))) then
        peak = 0.0_real64
        status = ft_status_err(FT_ERR_INVALID_ARG, "nonfinite signal")
        return
      end if
      peak = max(peak,abs(x(i)))
    end do
    status = ft_status_ok()
    if (peak <= 0.0_real64) return
    e = exponent(peak)
    bound = scale(peak,-e)
    count = real(n,real64)
    call signal_moments(x, e, total, squares)
    average = scale(max(-bound,min(bound,total/count)), e)
    rms = scale(min(bound,sqrt(squares/count)), e)
  end subroutine ft_sci_signal_stats

  !> A fixed split tree limits rounding depth without scratch arrays.
  pure recursive subroutine signal_moments(x, e, total, squares)
    real(real64), intent(in) :: x(:)
    integer, intent(in) :: e
    real(real64), intent(out) :: total, squares
    integer(int64) :: n, i, mid
    real(real64) :: left, right, left_sq, right_sq, v

    n = size(x, kind=int64)
    if (n > 64) then
      mid = n/2
      call signal_moments(x(:mid), e, left, left_sq)
      call signal_moments(x(mid+1:), e, right, right_sq)
      total = left + right
      squares = left_sq + right_sq
    else
      total = 0.0_real64
      squares = 0.0_real64
      do i = 1, n
        v = scale(x(i),-e)
        total = total + v
        squares = squares + v*v
      end do
    end if
  end subroutine signal_moments

  pure character(len=1) function to_lower_ch(ch) result(r)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    if (c >= iachar('A') .and. c <= iachar('Z')) then
      r = achar(c + 32)
    else
      r = ch
    end if
  end function to_lower_ch

  pure subroutine skip_ws(s, p)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    do while (p <= len(s))
      if (s(p:p) == ' ' .or. s(p:p) == achar(9) .or. s(p:p) == achar(10) .or. s(p:p) == achar(13)) then
        p = p + 1
      else
        exit
      end if
    end do
  end subroutine skip_ws

  !> Evaluate a real64 math expression in variable x (e.g. "sin(x)^2 + exp(-x)").
  subroutine ft_sci_eval_expr_x(expr, x_val, val, status)
    character(len=*), intent(in) :: expr
    real(real64), intent(in) :: x_val
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: status
    integer :: p

    val = 0.0_real64
    p = 1
    call parse_add(expr, p, x_val, 0, val, status)
    if (.not. ft_is_ok(status)) return
    call skip_ws(expr, p)
    if (p <= len_trim(expr)) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected trailing token in math expression")
      return
    end if
    if (.not. ieee_is_finite(val)) then
      val = 0.0_real64
      status = ft_status_err(FT_ERR_LIMIT, "math expression overflowed to non-finite value")
      return
    end if
    status = ft_status_ok()
  end subroutine ft_sci_eval_expr_x

  recursive subroutine parse_add(s, p, x_val, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    real(real64), intent(in) :: x_val
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: st
    real(real64) :: rhs
    character(len=1) :: op

    val = 0.0_real64
    if (depth > EVAL_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting limit exceeded")
      return
    end if
    call parse_mul(s, p, x_val, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    do
      call skip_ws(s, p)
      if (p > len(s)) exit
      op = s(p:p)
      if (op /= '+' .and. op /= '-') exit
      p = p + 1
      call parse_mul(s, p, x_val, depth + 1, rhs, st)
      if (.not. ft_is_ok(st)) return
      if (op == '+') then
        val = val + rhs
      else
        val = val - rhs
      end if
    end do
    st = ft_status_ok()
  end subroutine parse_add

  recursive subroutine parse_mul(s, p, x_val, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    real(real64), intent(in) :: x_val
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: st
    real(real64) :: rhs
    character(len=1) :: op

    val = 0.0_real64
    if (depth > EVAL_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting limit exceeded")
      return
    end if
    call parse_unary(s, p, x_val, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    do
      call skip_ws(s, p)
      if (p > len(s)) exit
      op = s(p:p)
      if (op /= '*' .and. op /= '/') exit
      p = p + 1
      call parse_unary(s, p, x_val, depth + 1, rhs, st)
      if (.not. ft_is_ok(st)) return
      if (op == '*') then
        val = val * rhs
      else
        if (abs(rhs) <= 1.0e-300_real64) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "division by zero in math expression")
          return
        end if
        val = val / rhs
      end if
    end do
    st = ft_status_ok()
  end subroutine parse_mul

  recursive subroutine parse_pow(s, p, x_val, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    real(real64), intent(in) :: x_val
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: st
    real(real64) :: expo

    val = 0.0_real64
    if (depth > EVAL_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting limit exceeded")
      return
    end if
    call parse_atom(s, p, x_val, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    call skip_ws(s, p)
    if (p <= len(s)) then
      if (s(p:p) == '^') then
        p = p + 1
        call parse_unary(s, p, x_val, depth + 1, expo, st)
        if (.not. ft_is_ok(st)) return
        if (val < 0.0_real64) then
          if (abs(expo - anint(expo)) > 1.0e-12_real64 .or. abs(expo) > 1.0e9_real64) then
            st = ft_status_err(FT_ERR_INVALID_ARG, "negative base with non-integer or huge exponent")
            return
          end if
          val = val ** int(anint(expo), int64)
        else if (abs(val) <= 0.0_real64 .and. expo < 0.0_real64) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "zero raised to negative power")
          return
        else
          val = val ** expo
        end if
        if (.not. ieee_is_finite(val)) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "exponentiation overflow")
          return
        end if
      end if
    end if
    st = ft_status_ok()
  end subroutine parse_pow

  recursive subroutine parse_unary(s, p, x_val, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    real(real64), intent(in) :: x_val
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: st

    val = 0.0_real64
    if (depth > EVAL_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting limit exceeded")
      return
    end if
    call skip_ws(s, p)
    if (p > len(s)) then
      st = ft_status_err(FT_ERR_FORMAT, "unexpected end of math expression")
      return
    end if
    if (s(p:p) == '+') then
      p = p + 1
      call parse_unary(s, p, x_val, depth + 1, val, st)
      return
    else if (s(p:p) == '-') then
      p = p + 1
      call parse_unary(s, p, x_val, depth + 1, val, st)
      val = -val
      return
    end if
    call parse_pow(s, p, x_val, depth + 1, val, st)
  end subroutine parse_unary

  recursive subroutine parse_atom(s, p, x_val, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: p
    real(real64), intent(in) :: x_val
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: st
    integer :: p0, ios, n_id, i
    real(real64) :: arg
    character(len=16) :: ident
    character(len=1) :: c

    val = 0.0_real64
    call skip_ws(s, p)
    if (p > len(s)) then
      st = ft_status_err(FT_ERR_FORMAT, "missing operand in math expression")
      return
    end if
    if (s(p:p) == '(') then
      p = p + 1
      call parse_add(s, p, x_val, depth + 1, val, st)
      if (.not. ft_is_ok(st)) return
      call skip_ws(s, p)
      if (p > len(s)) then
        st = ft_status_err(FT_ERR_FORMAT, "missing closing parenthesis")
        return
      end if
      if (s(p:p) /= ')') then
        st = ft_status_err(FT_ERR_FORMAT, "missing closing parenthesis")
        return
      end if
      p = p + 1
      st = ft_status_ok()
      return
    end if

    c = to_lower_ch(s(p:p))
    if (c >= 'a' .and. c <= 'z') then
      p0 = p
      do while (p <= len(s))
        c = to_lower_ch(s(p:p))
        if ((c >= 'a' .and. c <= 'z') .or. (c >= '0' .and. c <= '9') .or. c == '_') then
          p = p + 1
        else
          exit
        end if
      end do
      n_id = min(16, p - p0)
      ident = ""
      do i = 1, n_id
        ident(i:i) = to_lower_ch(s(p0 + i - 1:p0 + i - 1))
      end do

      if (trim(ident) == "x") then
        val = x_val; st = ft_status_ok(); return
      else if (trim(ident) == "pi") then
        val = PI_F64; st = ft_status_ok(); return
      else if (trim(ident) == "e") then
        val = E_F64; st = ft_status_ok(); return
      end if

      call skip_ws(s, p)
      if (p > len(s)) then
        st = ft_status_err(FT_ERR_FORMAT, "unknown identifier: " // trim(ident))
        return
      end if
      if (s(p:p) /= '(') then
        st = ft_status_err(FT_ERR_FORMAT, "unknown identifier: " // trim(ident))
        return
      end if
      p = p + 1
      call parse_add(s, p, x_val, depth + 1, arg, st)
      if (.not. ft_is_ok(st)) return
      call skip_ws(s, p)
      if (p > len(s)) then
        st = ft_status_err(FT_ERR_FORMAT, "missing ')' after function argument")
        return
      end if
      if (s(p:p) /= ')') then
        st = ft_status_err(FT_ERR_FORMAT, "missing ')' after function argument")
        return
      end if
      p = p + 1

      select case (trim(ident))
      case ("sin");  val = sin(arg)
      case ("cos");  val = cos(arg)
      case ("tan");  val = tan(arg)
      case ("exp");  val = exp(arg)
      case ("sinh"); val = sinh(arg)
      case ("cosh"); val = cosh(arg)
      case ("tanh"); val = tanh(arg)
      case ("abs");  val = abs(arg)
      case ("sqrt")
        if (arg < 0.0_real64) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "sqrt of negative value")
          return
        end if
        val = sqrt(arg)
      case ("log", "ln")
        if (arg <= 0.0_real64) then
          st = ft_status_err(FT_ERR_INVALID_ARG, "log of non-positive value")
          return
        end if
        val = log(arg)
      case default
        st = ft_status_err(FT_ERR_FORMAT, "unsupported function: " // trim(ident))
        return
      end select
      st = ft_status_ok()
      return
    end if

    ! Numeric literal
    p0 = p
    do while (p <= len(s))
      c = s(p:p)
      if ((c >= '0' .and. c <= '9') .or. c == '.') then
        p = p + 1
      else if ((c == 'e' .or. c == 'E') .and. p > p0) then
        p = p + 1
        if (p <= len(s)) then
          if (s(p:p) == '+' .or. s(p:p) == '-') p = p + 1
        end if
      else
        exit
      end if
    end do
    if (p == p0) then
      st = ft_status_err(FT_ERR_FORMAT, "expected number or function")
      return
    end if
    read (s(p0:p - 1), *, iostat=ios) val
    if (ios /= 0) then
      st = ft_status_err(FT_ERR_FORMAT, "invalid numeric literal")
      return
    end if
    st = ft_status_ok()
  end subroutine parse_atom

  !> Adaptive Simpson's quadrature of expr(x) on [a, b] to tolerance tol.
  subroutine ft_sci_integrate(expr, a, b, val, err_est, n_evals, status, tol)
    character(len=*), intent(in) :: expr
    real(real64), intent(in) :: a, b
    real(real64), intent(out) :: val, err_est
    integer, intent(out) :: n_evals
    type(ft_status_t), intent(out) :: status
    real(real64), intent(in), optional :: tol
    real(real64) :: eps, fa, fb, fm, m, s0

    val = 0.0_real64
    err_est = 0.0_real64
    n_evals = 0
    eps = 1.0e-10_real64
    if (present(tol)) eps = max(1.0e-14_real64, tol)

    if (.not. (ieee_is_finite(a) .and. ieee_is_finite(b))) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "integration bounds must be finite")
      return
    end if
    if (abs(b - a) <= 0.0_real64) then
      status = ft_status_ok()
      return
    end if
    m = 0.5_real64 * (a + b)
    call ft_sci_eval_expr_x(expr, a, fa, status); if (.not. ft_is_ok(status)) return
    call ft_sci_eval_expr_x(expr, m, fm, status); if (.not. ft_is_ok(status)) return
    call ft_sci_eval_expr_x(expr, b, fb, status); if (.not. ft_is_ok(status)) return
    n_evals = 3
    s0 = (b - a) * (fa + 4.0_real64 * fm + fb) / 6.0_real64
    call adapt_simpson(expr, a, b, fa, fm, fb, s0, eps, 0, val, err_est, n_evals, status)
  end subroutine ft_sci_integrate

  recursive subroutine adapt_simpson(expr, a, b, fa, fm, fb, s0, eps, depth, val, err_est, n_evals, st)
    character(len=*), intent(in) :: expr
    real(real64), intent(in) :: a, b, fa, fm, fb, s0, eps
    integer, intent(in) :: depth
    real(real64), intent(out) :: val, err_est
    integer, intent(inout) :: n_evals
    type(ft_status_t), intent(out) :: st
    real(real64) :: m, lm, rm, flm, frm, sl, sr, diff, vl, vr, el, er

    val = 0.0_real64
    err_est = 0.0_real64
    if (int(n_evals, int64) * int(len(expr), int64) > SIMP_MAX_WORK) then
      st = ft_status_err(FT_ERR_LIMIT, "the integral needs too much work. Use a shorter expression or a smaller range")
      return
    end if
    m  = 0.5_real64 * (a + b)
    lm = 0.5_real64 * (a + m)
    rm = 0.5_real64 * (m + b)
    call ft_sci_eval_expr_x(expr, lm, flm, st); if (.not. ft_is_ok(st)) return
    call ft_sci_eval_expr_x(expr, rm, frm, st); if (.not. ft_is_ok(st)) return
    n_evals = n_evals + 2

    sl = (m - a) * (fa + 4.0_real64 * flm + fm) / 6.0_real64
    sr = (b - m) * (fm + 4.0_real64 * frm + fb) / 6.0_real64
    diff = (sl + sr) - s0

    if (depth >= SIMP_MAX_DEPTH .or. abs(diff) <= 15.0_real64 * eps) then
      val = sl + sr + diff / 15.0_real64
      err_est = abs(diff) / 15.0_real64
      st = ft_status_ok()
      return
    end if

    call adapt_simpson(expr, a, m, fa, flm, fm, sl, 0.5_real64 * eps, depth + 1, vl, el, n_evals, st)
    if (.not. ft_is_ok(st)) return
    call adapt_simpson(expr, m, b, fm, frm, fb, sr, 0.5_real64 * eps, depth + 1, vr, er, n_evals, st)
    if (.not. ft_is_ok(st)) return
    val = vl + vr
    err_est = el + er
    st = ft_status_ok()
  end subroutine adapt_simpson

  !> String interface: "expr ; a ; b" (e.g. "sin(x) ; 0 ; pi").
  subroutine ft_sci_integrate_str(spec, out_text, status)
    character(len=*), intent(in) :: spec
    character(len=:), allocatable, intent(out) :: out_text
    type(ft_status_t), intent(out) :: status
    integer :: p1, p2, n_ev
    real(real64) :: a, b, val, err_est
    character(len=160) :: buf

    p1 = index(spec, ";")
    if (p1 <= 1) then
      out_text = ""
      status = ft_status_err(FT_ERR_FORMAT, "integrate expects 'expr ; a ; b'")
      return
    end if
    p2 = index(spec(p1 + 1:), ";")
    if (p2 <= 1) then
      out_text = ""
      status = ft_status_err(FT_ERR_FORMAT, "integrate expects 'expr ; a ; b'")
      return
    end if
    p2 = p1 + p2

    call ft_sci_eval_expr_x(trim(adjustl(spec(p1 + 1:p2 - 1))), 0.0_real64, a, status)
    if (.not. ft_is_ok(status)) then
      out_text = ""; return
    end if
    call ft_sci_eval_expr_x(trim(adjustl(spec(p2 + 1:))), 0.0_real64, b, status)
    if (.not. ft_is_ok(status)) then
      out_text = ""; return
    end if
    call ft_sci_integrate(trim(adjustl(spec(1:p1 - 1))), a, b, val, err_est, n_ev, status)
    if (.not. ft_is_ok(status)) then
      out_text = ""; return
    end if
    write (buf, '(a,es18.11,a,es9.2,a,i0)') "integral=", val, " err_est=", err_est, " evals=", n_ev
    out_text = trim(buf)
  end subroutine ft_sci_integrate_str

  !> Gaussian elimination with partial pivoting in real64 + backward residual.
  subroutine ft_sci_solve_linear(a_in, b_in, x_out, rel_res, status)
    real(real64), intent(in) :: a_in(:, :), b_in(:)
    real(real64), intent(out) :: x_out(:), rel_res
    type(ft_status_t), intent(out) :: status
    integer :: n, i, j, k, piv
    real(real64), allocatable :: a(:, :), b(:)
    real(real64) :: max_v, factor, tmp, b_norm, r_norm, s, a_norm, piv_tol

    n = size(b_in)
    if (n <= 0 .or. n > SOLVE_MAX_N .or. size(a_in, 1) /= n .or. &
        size(a_in, 2) /= n .or. size(x_out) /= n) then
      x_out = 0.0_real64; rel_res = 0.0_real64
      status = ft_status_err(FT_ERR_INVALID_ARG, "linear system must be square (1..64)")
      return
    end if

    a_norm = 0.0_real64
    do j = 1, n
      if (.not. ieee_is_finite(b_in(j))) then
        x_out = 0.0_real64; rel_res = 0.0_real64
        status = ft_status_err(FT_ERR_INVALID_ARG, "non-finite RHS entry in linear system")
        return
      end if
      do i = 1, n
        if (.not. ieee_is_finite(a_in(i, j))) then
          x_out = 0.0_real64; rel_res = 0.0_real64
          status = ft_status_err(FT_ERR_INVALID_ARG, "non-finite matrix entry in linear system")
          return
        end if
        if (abs(a_in(i, j)) > a_norm) a_norm = abs(a_in(i, j))
      end do
    end do
    if (a_norm <= 0.0_real64) then
      x_out = 0.0_real64; rel_res = 0.0_real64
      status = ft_status_err(FT_ERR_INVALID_ARG, "zero matrix is singular")
      return
    end if
    piv_tol = max(tiny(1.0_real64), 1.0e-14_real64 * a_norm)

    allocate (a(n, n), b(n))
    a = a_in
    b = b_in

    do k = 1, n
      piv = k
      max_v = abs(a(k, k))
      do i = k + 1, n
        if (abs(a(i, k)) > max_v) then
          max_v = abs(a(i, k))
          piv = i
        end if
      end do
      if (.not. ieee_is_finite(max_v) .or. max_v <= piv_tol) then
        deallocate (a, b)
        x_out = 0.0_real64; rel_res = 0.0_real64
        status = ft_status_err(FT_ERR_INVALID_ARG, "matrix is singular or nearly singular")
        return
      end if
      if (piv /= k) then
        do j = k, n
          tmp = a(k, j); a(k, j) = a(piv, j); a(piv, j) = tmp
        end do
        tmp = b(k); b(k) = b(piv); b(piv) = tmp
      end if
      do i = k + 1, n
        factor = a(i, k) / a(k, k)
        a(i, k) = 0.0_real64
        do j = k + 1, n
          a(i, j) = a(i, j) - factor * a(k, j)
        end do
        b(i) = b(i) - factor * b(k)
      end do
    end do

    do i = n, 1, -1
      s = b(i)
      do j = i + 1, n
        s = s - a(i, j) * x_out(j)
      end do
      x_out(i) = s / a(i, i)
    end do

    b_norm = 0.0_real64
    r_norm = 0.0_real64
    do i = 1, n
      b_norm = max(b_norm, abs(b_in(i)))
      s = 0.0_real64
      do j = 1, n
        s = s + a_in(i, j) * x_out(j)
      end do
      r_norm = max(r_norm, abs(s - b_in(i)))
    end do
    rel_res = r_norm / max(b_norm, 1.0e-300_real64)
    deallocate (a, b)
    status = ft_status_ok()
  end subroutine ft_sci_solve_linear

  !> String interface: "a11,a12;a21,a22 | b1,b2".
  subroutine ft_sci_solve_str(spec, out_text, status)
    character(len=*), intent(in) :: spec
    character(len=:), allocatable, intent(out) :: out_text
    type(ft_status_t), intent(out) :: status
    integer :: bar, n, i, j, p0, p1, ios, cnt
    real(real64), allocatable :: a(:, :), b(:), x(:)
    real(real64) :: rel_res
    character(len=:), allocatable :: mat_s, rhs_s, row_s
    character(len=64) :: num_buf

    out_text = ""
    bar = index(spec, "|")
    if (bar <= 1 .or. bar >= len_trim(spec)) then
      status = ft_status_err(FT_ERR_FORMAT, "solve expects 'a11,a12;a21,a22 | b1,b2'")
      return
    end if
    mat_s = trim(adjustl(spec(1:bar - 1)))
    rhs_s = trim(adjustl(spec(bar + 1:)))

    ! Count rows in mat_s
    n = 1
    do i = 1, len(mat_s)
      if (mat_s(i:i) == ';') n = n + 1
    end do
    if (n <= 0 .or. n > SOLVE_MAX_N) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "linear system dimension must be 1..64")
      return
    end if
    allocate (a(n, n), b(n), x(n))

    p0 = 1
    do i = 1, n
      p1 = index(mat_s(p0:), ";")
      if (p1 == 0) then
        row_s = mat_s(p0:)
      else
        row_s = mat_s(p0:p0 + p1 - 2)
        p0 = p0 + p1
      end if
      call parse_csv_f64(row_s, a(i, :), cnt, ios)
      if (ios /= 0 .or. cnt /= n) then
        deallocate (a, b, x)
        status = ft_status_err(FT_ERR_FORMAT, "matrix row length mismatch in solve")
        return
      end if
    end do

    call parse_csv_f64(rhs_s, b, cnt, ios)
    if (ios /= 0 .or. cnt /= n) then
      deallocate (a, b, x)
      status = ft_status_err(FT_ERR_FORMAT, "RHS vector length mismatch in solve")
      return
    end if

    call ft_sci_solve_linear(a, b, x, rel_res, status)
    if (.not. ft_is_ok(status)) then
      deallocate (a, b, x)
      return
    end if

    out_text = "x=["
    do j = 1, n
      write (num_buf, '(g0.10)') x(j)
      if (j > 1) out_text = out_text // ", "
      out_text = out_text // trim(adjustl(num_buf))
    end do
    write (num_buf, '(es9.2)') rel_res
    out_text = out_text // "] rel_residual=" // trim(adjustl(num_buf))
    deallocate (a, b, x)
  end subroutine ft_sci_solve_str

  subroutine parse_csv_f64(s, arr, cnt, ios)
    character(len=*), intent(in) :: s
    real(real64), intent(out) :: arr(:)
    integer, intent(out) :: cnt, ios
    integer :: p0, p1, n_lim
    character(len=:), allocatable :: tok

    cnt = 0; ios = 0
    n_lim = size(arr)
    p0 = 1
    do while (p0 <= len_trim(s))
      p1 = index(s(p0:), ",")
      if (p1 == 0) then
        tok = trim(adjustl(s(p0:)))
        p0 = len_trim(s) + 1
      else
        tok = trim(adjustl(s(p0:p0 + p1 - 2)))
        p0 = p0 + p1
      end if
      if (len(tok) == 0) then
        ios = 1; return
      end if
      cnt = cnt + 1
      if (cnt > n_lim) then
        ios = 1; return
      end if
      read (tok, *, iostat=ios) arr(cnt)
      if (ios /= 0) return
    end do
  end subroutine parse_csv_f64

  !> Radix-2 Cooley-Tukey FFT in real64 (power-of-2 length 2..4096).
  !> Returns dominant non-DC frequency bin (or DC if constant), peak power, and
  !> normalized Parseval total energy (sum |X_k|^2 / N == sum |x_n|^2).
  subroutine ft_sci_fft_power(samples, n_in, peak_bin, peak_power, parseval_energy, status)
    real(real64), intent(in) :: samples(:)
    integer, intent(in) :: n_in
    integer, intent(out) :: peak_bin
    real(real64), intent(out) :: peak_power, parseval_energy
    type(ft_status_t), intent(out) :: status
    integer :: n, i, j, bit, len_h, step, k
    real(real64), allocatable :: xr(:), xi(:)
    real(real64) :: ang, wr, wi, wpr, wpi, tr, ti, pwr, tmp

    peak_bin = 0; peak_power = 0.0_real64; parseval_energy = 0.0_real64
    if (n_in < 2 .or. n_in > FFT_MAX_N .or. size(samples) < n_in) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "FFT input length must be 2..4096")
      return
    end if
    ! Next power of 2 >= n_in
    n = 1
    do while (n < n_in)
      n = n * 2
    end do
    if (n > FFT_MAX_N) then
      status = ft_status_err(FT_ERR_LIMIT, "FFT padded length exceeds 4096")
      return
    end if

    allocate (xr(n), xi(n))
    xr = 0.0_real64; xi = 0.0_real64
    xr(1:n_in) = samples(1:n_in)

    ! Bit-reversal permutation (0-based indices mapped to 1..n)
    j = 0
    do i = 1, n - 1
      bit = n / 2
      do while (iand(j, bit) /= 0)
        j = ieor(j, bit)
        bit = bit / 2
      end do
      j = ieor(j, bit)
      if (i < j) then
        tmp = xr(i + 1); xr(i + 1) = xr(j + 1); xr(j + 1) = tmp
        tmp = xi(i + 1); xi(i + 1) = xi(j + 1); xi(j + 1) = tmp
      end if
    end do

    ! Iterative Cooley-Tukey butterflies
    step = 2
    do while (step <= n)
      len_h = step / 2
      ang = -2.0_real64 * PI_F64 / real(step, real64)
      wpr = cos(ang)
      wpi = sin(ang)
      do i = 0, n - 1, step
        wr = 1.0_real64
        wi = 0.0_real64
        do k = 0, len_h - 1
          tr = wr * xr(i + k + len_h + 1) - wi * xi(i + k + len_h + 1)
          ti = wr * xi(i + k + len_h + 1) + wi * xr(i + k + len_h + 1)
          xr(i + k + len_h + 1) = xr(i + k + 1) - tr
          xi(i + k + len_h + 1) = xi(i + k + 1) - ti
          xr(i + k + 1)         = xr(i + k + 1) + tr
          xi(i + k + 1)         = xi(i + k + 1) + ti
          tmp = wr * wpr - wi * wpi
          wi  = wr * wpi + wi * wpr
          wr  = tmp
        end do
      end do
      step = step * 2
    end do

    parseval_energy = 0.0_real64
    do k = 0, n - 1
      pwr = xr(k + 1) * xr(k + 1) + xi(k + 1) * xi(k + 1)
      parseval_energy = parseval_energy + pwr
    end do
    parseval_energy = parseval_energy / real(n, real64)

    peak_bin = 0
    peak_power = xr(1) * xr(1) + xi(1) * xi(1)
    block
      integer :: ac_bin
      real(real64) :: ac_pwr
      ac_bin = -1
      ac_pwr = -1.0_real64
      do k = 1, n / 2
        pwr = xr(k + 1) * xr(k + 1) + xi(k + 1) * xi(k + 1)
        if (pwr > ac_pwr) then
          ac_bin = k
          ac_pwr = pwr
        end if
      end do
      if (ac_bin >= 1 .and. ac_pwr > 1.0e-12_real64) then
        peak_bin = ac_bin
        peak_power = ac_pwr
      end if
    end block

    deallocate (xr, xi)
    status = ft_status_ok()
  end subroutine ft_sci_fft_power

  !> String interface: "x0,x1,x2,..."
  subroutine ft_sci_fft_str(spec, out_text, status)
    character(len=*), intent(in) :: spec
    character(len=:), allocatable, intent(out) :: out_text
    type(ft_status_t), intent(out) :: status
    real(real64) :: vals(FFT_MAX_N), peak_p, energy
    integer :: cnt, ios, pbin
    character(len=160) :: buf

    out_text = ""
    call parse_csv_f64(spec, vals, cnt, ios)
    if (ios /= 0 .or. cnt < 2) then
      status = ft_status_err(FT_ERR_FORMAT, "fft expects comma-separated numbers (at least 2)")
      return
    end if
    call ft_sci_fft_power(vals, cnt, pbin, peak_p, energy, status)
    if (.not. ft_is_ok(status)) return
    write (buf, '(a,i0,a,es12.5,a,es12.5)') "peak_bin=", pbin, " peak_power=", peak_p, " parseval_energy=", energy
    out_text = trim(buf)
  end subroutine ft_sci_fft_str

  !> Verified SI and engineering dimensional unit converter.
  subroutine ft_sci_convert_units(val, from_u, to_u, out_val, status)
    real(real64), intent(in) :: val
    character(len=*), intent(in) :: from_u, to_u
    real(real64), intent(out) :: out_val
    type(ft_status_t), intent(out) :: status
    character(len=16) :: fu, tu
    real(real64) :: si_val, f_scale, t_scale
    integer :: f_dim, t_dim

    out_val = 0.0_real64
    si_val = 0.0_real64
    fu = norm_unit(from_u)
    tu = norm_unit(to_u)

    ! Temperature (affine conversion)
    if (is_temp_unit(fu) .and. is_temp_unit(tu)) then
      select case (trim(fu))
      case ("k"); si_val = val
      case ("c"); si_val = val + 273.15_real64
      case ("f"); si_val = (val - 32.0_real64) * 5.0_real64 / 9.0_real64 + 273.15_real64
      end select
      select case (trim(tu))
      case ("k"); out_val = si_val
      case ("c"); out_val = si_val - 273.15_real64
      case ("f"); out_val = (si_val - 273.15_real64) * 9.0_real64 / 5.0_real64 + 32.0_real64
      end select
      status = ft_status_ok()
      return
    end if

    call linear_unit_factor(fu, f_dim, f_scale)
    call linear_unit_factor(tu, t_dim, t_scale)
    if (f_dim == 0 .or. t_dim == 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "unsupported unit: " // trim(from_u) // " -> " // trim(to_u))
      return
    end if
    if (f_dim /= t_dim) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "incompatible physical dimensions: " // &
                             trim(from_u) // " vs " // trim(to_u))
      return
    end if
    out_val = (val * f_scale) / t_scale
    status = ft_status_ok()
  end subroutine ft_sci_convert_units

  pure character(len=16) function norm_unit(u) result(r)
    character(len=*), intent(in) :: u
    integer :: i, n
    character(len=:), allocatable :: t
    t = trim(adjustl(u))
    r = ""
    n = min(16, len(t))
    do i = 1, n
      r(i:i) = to_lower_ch(t(i:i))
    end do
  end function norm_unit

  pure logical function is_temp_unit(u) result(ok)
    character(len=*), intent(in) :: u
    ok = (trim(u) == "k" .or. trim(u) == "c" .or. trim(u) == "f")
  end function is_temp_unit

  pure subroutine linear_unit_factor(u, dim_id, to_si)
    character(len=*), intent(in) :: u
    integer, intent(out) :: dim_id
    real(real64), intent(out) :: to_si
    dim_id = 0; to_si = 1.0_real64
    select case (trim(u))
    ! dim 1: length (base: meter)
    case ("m");    dim_id = 1; to_si = 1.0_real64
    case ("mm");   dim_id = 1; to_si = 1.0e-3_real64
    case ("cm");   dim_id = 1; to_si = 1.0e-2_real64
    case ("km");   dim_id = 1; to_si = 1000.0_real64
    case ("in");   dim_id = 1; to_si = 0.0254_real64
    case ("ft");   dim_id = 1; to_si = 0.3048_real64
    case ("mi");   dim_id = 1; to_si = 1609.344_real64
    ! dim 2: pressure (base: Pascal)
    case ("pa");   dim_id = 2; to_si = 1.0_real64
    case ("kpa");  dim_id = 2; to_si = 1000.0_real64
    case ("bar");  dim_id = 2; to_si = 1.0e5_real64
    case ("atm");  dim_id = 2; to_si = 101325.0_real64
    case ("psi");  dim_id = 2; to_si = 6894.757293168361_real64
    ! dim 3: energy (base: Joule)
    case ("j");    dim_id = 3; to_si = 1.0_real64
    case ("kj");   dim_id = 3; to_si = 1000.0_real64
    case ("ev");   dim_id = 3; to_si = 1.602176634e-19_real64
    case ("cal");  dim_id = 3; to_si = 4.184_real64
    case ("kwh");  dim_id = 3; to_si = 3.6e6_real64
    ! dim 4: speed (base: m/s)
    case ("m/s");  dim_id = 4; to_si = 1.0_real64
    case ("km/h"); dim_id = 4; to_si = 1.0_real64 / 3.6_real64
    case ("knot"); dim_id = 4; to_si = 1852.0_real64 / 3600.0_real64
    case ("mph");  dim_id = 4; to_si = 0.44704_real64
    ! dim 5: angle (base: radian)
    case ("rad");  dim_id = 5; to_si = 1.0_real64
    case ("deg");  dim_id = 5; to_si = PI_F64 / 180.0_real64
    ! dim 6: mass (base: kg)
    case ("kg");   dim_id = 6; to_si = 1.0_real64
    case ("g");    dim_id = 6; to_si = 1.0e-3_real64
    case ("lb");   dim_id = 6; to_si = 0.45359237_real64
    end select
  end subroutine linear_unit_factor

  !> String interface: "value from_unit to_unit" (e.g. "100 C K" or "10 m/s km/h").
  !> Uses explicit whitespace tokenization so "/" in units like m/s or km/h is
  !> never misread as a Fortran list-directed input terminator.
  subroutine ft_sci_units_str(spec, out_text, status)
    character(len=*), intent(in) :: spec
    character(len=:), allocatable, intent(out) :: out_text
    type(ft_status_t), intent(out) :: status
    real(real64) :: v_in, v_out
    character(len=64) :: tok1, u_from, u_to
    character(len=128) :: buf
    integer :: ios, p, s0, slen, t_idx
    character(len=1) :: ch

    out_text = ""
    tok1 = ""
    u_from = ""
    u_to = ""
    slen = len_trim(spec)
    p = 1
    t_idx = 0
    do while (p <= slen .and. t_idx < 3)
      do while (p <= slen)
        ch = spec(p:p)
        if (ch /= ' ' .and. ch /= char(9)) exit
        p = p + 1
      end do
      if (p > slen) exit
      s0 = p
      do while (p <= slen)
        ch = spec(p:p)
        if (ch == ' ' .or. ch == char(9)) exit
        p = p + 1
      end do
      t_idx = t_idx + 1
      select case (t_idx)
      case (1); tok1   = spec(s0:p - 1)
      case (2); u_from = spec(s0:p - 1)
      case (3); u_to   = spec(s0:p - 1)
      end select
    end do
    if (t_idx < 3) then
      status = ft_status_err(FT_ERR_FORMAT, "units expects '<value> <from_unit> <to_unit>'")
      return
    end if
    v_in = 0.0_real64
    read (tok1, *, iostat=ios) v_in
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_FORMAT, "units expects finite numeric '<value>'")
      return
    end if
    if (.not. ieee_is_finite(v_in)) then
      status = ft_status_err(FT_ERR_FORMAT, "units expects finite numeric '<value>'")
      return
    end if
    call ft_sci_convert_units(v_in, trim(u_from), trim(u_to), v_out, status)
    if (.not. ft_is_ok(status)) return
    write (buf, '(g0.12,1x,a)') v_out, trim(u_to)
    out_text = trim(buf)
  end subroutine ft_sci_units_str

end module ft_sci_tools

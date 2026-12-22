!> Pure standard Fortran 2018 Agentic Harness, Context Manager, Scientific
!> Calculator, Sandboxed Tool Registry, and Structured Eval Runner.
!>
!> Zero C, zero shell escapes, zero network calls, zero external dependencies.
module ft_agent
  use, intrinsic :: iso_fortran_env, only: output_unit
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: ieee_exceptions, only: ieee_get_flag, ieee_set_flag, ieee_all
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT, FT_ERR_LIMIT, FT_ERR_IO
  use ft_utf8, only: ft_terminal_text
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, ft_gguf_get_string
  use ft_sha256, only: ft_sha256_file
  use ft_sci_tools, only: ft_sci_integrate_str, ft_sci_solve_str, ft_sci_fft_str, ft_sci_units_str
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_encode, ft_tokenizer_detokenize
  use ft_chat, only: ft_chat_find_call, ft_chat_opens_reasoning, FT_CHAT_AUTO, ft_chat_msg_t, ft_chat_detect_template, &
                     ft_chat_format_tokens
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset, ft_kv_cache_rewind
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_rng, only: ft_rng_t
  use ft_sampler, only: ft_sampler_params_t
  use ft_forward, only: ft_gen_stats_t, ft_token_cb_iface, ft_generate_sampled_ref
  use ft_eval, only: ft_json_escape, ft_json_extract_string
  implicit none
  private

  public :: FT_AGENT_MAX_MEM, FT_AGENT_MAX_STEPS, path_is_safe_relative, path_is_hidden
  public :: ft_mem_entry_t, ft_context_t, ft_tool_call_t, ft_agent_step_t, &
            ft_agent_result_t, ft_eval_case_t, ft_eval_suite_result_t
  public :: ft_calc_eval, ft_context_init, ft_context_add_msg, &
            ft_context_set_memory, ft_context_get_memory, &
            ft_context_render_tokens, ft_context_meter, ft_cap_tool_output, &
            ft_agent_default_system_prompt, ft_parse_tool_call, &
            ft_agent_exec_tool, ft_agent_run, ft_eval_run_suite, ft_progress_iface, &
            ft_print_agent_report, ft_print_eval_suite_report

  !> Called with one short line at each step of an agent or team.
  abstract interface
    subroutine ft_progress_iface(text)
      implicit none
      character(len=*), intent(in) :: text
    end subroutine ft_progress_iface
  end interface

  integer, parameter :: FT_AGENT_MAX_MEM   = 32
  integer, parameter :: FT_AGENT_MAX_STEPS = 16
  real(real64), parameter :: LOG_HUGE = log(huge(1.0_real64))
  integer, parameter :: CALC_MAX_DEPTH     = 32
  integer(int64), parameter :: MAX_READ_TOOL_BYTES = 2048_int64

  type :: ft_mem_entry_t
    character(len=:), allocatable :: key
    character(len=:), allocatable :: val
  end type ft_mem_entry_t

  !> Structured agentic context window manager with pinned scratchpad memory
  !> and KV-cache-friendly discrete Epoch-Based compaction.
  type :: ft_context_t
    character(len=:), allocatable :: system_prompt
    character(len=:), allocatable :: epoch_summary
    integer :: n_msgs = 0
    type(ft_chat_msg_t), allocatable :: msgs(:)
    integer :: n_mem = 0
    type(ft_mem_entry_t) :: mem(FT_AGENT_MAX_MEM)
    integer :: n_compactions = 0
    integer :: n_dropped_turns = 0
    integer :: epoch_num = 0
    real(real64) :: compact_watermark = 0.85_real64
    integer :: max_tool_output_chars = 1024
  end type ft_context_t

  type :: ft_tool_call_t
    logical :: valid = .false.
    character(len=:), allocatable :: name
    character(len=:), allocatable :: arg_expr
    character(len=:), allocatable :: arg_path
    character(len=:), allocatable :: arg_text
    character(len=:), allocatable :: arg_key
    character(len=:), allocatable :: arg_value
    character(len=:), allocatable :: raw_json
  end type ft_tool_call_t

  type :: ft_agent_step_t
    integer :: step_num = 0
    logical :: called_tool = .false.
    logical :: tool_ok = .false.
    character(len=:), allocatable :: model_text
    character(len=:), allocatable :: tool_name
    character(len=:), allocatable :: tool_output
    integer :: prompt_tokens = 0
    integer :: cached_tokens = 0
    integer :: generated_tokens = 0
  end type ft_agent_step_t

  type :: ft_agent_result_t
    integer :: n_steps = 0
    integer :: n_tool_calls = 0
    integer :: n_tool_ok = 0
    integer :: total_generated = 0
    integer :: total_cached = 0
    integer :: final_ctx_tokens = 0
    integer :: ctx_limit = 0
    integer :: n_compactions = 0
    real(real64) :: elapsed_secs = 0.0_real64
    character(len=:), allocatable :: final_answer
    type(ft_agent_step_t), allocatable :: steps(:)
  end type ft_agent_result_t

  type :: ft_eval_case_t
    character(len=:), allocatable :: id
    character(len=:), allocatable :: prompt
    character(len=:), allocatable :: expected
    logical :: use_agent = .false.
  end type ft_eval_case_t

  type :: ft_eval_suite_result_t
    integer :: n_total = 0
    integer :: n_passed = 0
    integer :: total_gen_tokens = 0
    integer :: total_tool_calls = 0
    real(real64) :: total_secs = 0.0_real64
    logical, allocatable :: passed(:)
    integer, allocatable :: tool_calls(:)
    real(real64), allocatable :: secs(:)
  end type ft_eval_suite_result_t

  real(real64), parameter :: PI_F64 = 3.14159265358979323846_real64
  real(real64), parameter :: E_F64  = 2.71828182845904523536_real64

contains

  !===========================================================================
  ! 1. Pure-Fortran Recursive-Descent Scientific Calculator (IEEE 754 real64)
  !===========================================================================

  !> Evaluate a mathematical expression in real64:
  !> supports +, -, *, /, ^, **, unary +/-, (), constants pi/e, and functions
  !> sin, cos, tan, asin, acos, atan, sqrt, abs, exp, log/ln, log10, floor, ceil.
  subroutine ft_calc_eval(expr, val, status)
    character(len=*), intent(in) :: expr
    real(real64), intent(out) :: val
    type(ft_status_t), intent(out) :: status
    integer :: pos, n, i
    logical :: caller_flags(size(ieee_all))

    val = 0.0_real64
    pos = 1
    n = len_trim(expr)
    if (n == 0) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "empty math expression")
      return
    end if
    status = ft_status_ok()
    ! Overflow is found before each operation, so this is safe when a host
    ! enables IEEE traps. Flags raised here, such as inexact, do not leak.
    call ieee_get_flag(ieee_all, caller_flags)
    call parse_expr(expr(1:n), pos, 0, val, status)
    do i = 1, size(ieee_all)
      if (.not. caller_flags(i)) call ieee_set_flag(ieee_all(i), .false.)
    end do
    if (.not. ft_is_ok(status)) return
    call skip_ws(expr(1:n), pos)
    if (pos <= n) then
      status = ft_status_err(FT_ERR_FORMAT, "unexpected trailing token in expression")
      return
    end if
    if (.not. ieee_is_finite(val)) then
      status = ft_status_err(FT_ERR_LIMIT, "expression evaluated to non-finite value")
    end if
  end subroutine ft_calc_eval

  subroutine calc_overflow(val, st)
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st
    st = ft_status_err(FT_ERR_LIMIT, "non-finite arithmetic result")
    val = 0.0_real64
  end subroutine calc_overflow

  !> a * b or a / b. The product of the fractions rounds like the full result,
  !> so its exponent tells exactly whether the result fits.
  subroutine scale_by(val, rhs, divide, st)
    real(real64), intent(inout) :: val
    real(real64), intent(in) :: rhs
    logical, intent(in) :: divide
    type(ft_status_t), intent(inout) :: st
    real(real64) :: f
    integer :: e

    if (divide) then
      f = fraction(val) / fraction(rhs)
      e = exponent(val) - exponent(rhs)
    else
      f = fraction(val) * fraction(rhs)
      e = exponent(val) + exponent(rhs)
    end if
    if (abs(f) > 0.0_real64 .and. exponent(f) + e > maxexponent(f)) then
      call calc_overflow(val, st)
    else if (divide) then
      val = val / rhs
    else
      val = val * rhs
    end if
  end subroutine scale_by

  subroutine raise_to(val, expo, st)
    real(real64), intent(inout) :: val
    real(real64), intent(in) :: expo
    type(ft_status_t), intent(inout) :: st
    real(real64) :: power, log_size
    logical :: negative

    power = expo
    negative = val < 0.0_real64
    if (negative) then
      if (abs(expo - anint(expo)) > 1.0e-12_real64 .or. abs(expo) > 1.0e9_real64) then
        st = ft_status_err(FT_ERR_LIMIT, "negative base with fractional or huge exponent")
        return
      end if
      power = anint(expo)
      negative = modulo(power, 2.0_real64) > 0.5_real64
      val = abs(val)
    else if (val <= 0.0_real64) then
      if (expo < 0.0_real64) st = ft_status_err(FT_ERR_LIMIT, "zero raised to negative power")
      if (expo < 0.0_real64) return
    end if
    if (val > 0.0_real64) then
      log_size = log(val)
      if (abs(log_size) > 0.0_real64 .and. (log_size > 0.0_real64 .eqv. power > 0.0_real64)) then
        ! The margin covers rounding in the logarithm and the division. It also refuses
        ! finite powers within about one part in 1e12 of the largest real64.
        if (abs(power) >= LOG_HUGE / abs(log_size) * (1.0_real64 - 4.0_real64 * epsilon(val))) then
          call calc_overflow(val, st)
          return
        end if
      end if
    end if
    val = val ** power
    if (negative) val = -val
  end subroutine raise_to

  !> True when an unsigned decimal literal is too large for real64.
  pure logical function literal_too_large(s) result(yes)
    character(len=*), intent(in) :: s
    ! Halfway from the largest real64 to the next power of two. This and above round to infinity.
    character(len=*), parameter :: LIMIT = "179769313486231580793728971405"
    character(len=len(LIMIT)) :: digits
    integer(int64) :: power, ten
    integer :: i, n
    logical :: point, below

    digits = repeat("0", len(digits))
    n = 0
    power = 0
    point = .false.
    do i = 1, len(s)
      if (s(i:i) == '.') then
        point = .true.
      else if (.not. is_digit(s(i:i))) then
        exit
      else if (n > 0 .or. s(i:i) /= '0') then
        n = n + 1
        if (n <= len(digits)) digits(n:n) = s(i:i)
        if (.not. point) power = power + 1
      else if (point) then
        power = power - 1
      end if
    end do
    ten = 0
    below = .false.
    do i = i + 1, len(s)
      if (s(i:i) == '-') below = .true.
      if (is_digit(s(i:i))) ten = min(ten * 10 + iachar(s(i:i)) - iachar('0'), 100000000_int64)
    end do
    power = power + merge(-ten, ten, below)
    yes = n > 0 .and. (power > 309 .or. (power == 309 .and. digits >= LIMIT))
  end function literal_too_large

  pure subroutine skip_ws(s, pos)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    do while (pos <= len(s))
      if (s(pos:pos) /= ' ' .and. s(pos:pos) /= char(9) .and. &
          s(pos:pos) /= char(10) .and. s(pos:pos) /= char(13)) exit
      pos = pos + 1
    end do
  end subroutine skip_ws

  recursive subroutine parse_expr(s, pos, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st
    real(real64) :: rhs
    character(len=1) :: op

    val = 0.0_real64
    if (depth > CALC_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting too deep")
      return
    end if
    call parse_term(s, pos, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    do
      call skip_ws(s, pos)
      if (pos > len(s)) exit
      op = s(pos:pos)
      if (op /= '+' .and. op /= '-') exit
      pos = pos + 1
      call parse_term(s, pos, depth + 1, rhs, st)
      if (.not. ft_is_ok(st)) return
      if (op == '-') rhs = -rhs
      if (abs(0.5_real64 * val + 0.5_real64 * rhs) > 0.5_real64 * huge(val)) then
        call calc_overflow(val, st)
      else
        val = val + rhs
      end if
      if (.not. ft_is_ok(st)) return
    end do
  end subroutine parse_expr

  recursive subroutine parse_term(s, pos, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st
    real(real64) :: rhs
    character(len=1) :: op

    val = 0.0_real64
    if (depth > CALC_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting too deep")
      return
    end if
    call parse_unary(s, pos, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    do
      call skip_ws(s, pos)
      if (pos > len(s)) exit
      op = s(pos:pos)
      if (op /= '*' .and. op /= '/') exit
      if (op == '*' .and. pos + 1 <= len(s)) then
        if (s(pos + 1:pos + 1) == '*') exit
      end if
      pos = pos + 1
      call parse_unary(s, pos, depth + 1, rhs, st)
      if (.not. ft_is_ok(st)) return
      if (op == '/') then
        if (abs(rhs) <= tiny(1.0_real64)) then
          st = ft_status_err(FT_ERR_LIMIT, "division by zero")
          return
        end if
      end if
      call scale_by(val, rhs, op == '/', st)
      if (.not. ft_is_ok(st)) return
    end do
  end subroutine parse_term

  recursive subroutine parse_power(s, pos, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st
    real(real64) :: expo

    val = 0.0_real64
    if (depth > CALC_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting too deep")
      return
    end if
    call parse_primary(s, pos, depth + 1, val, st)
    if (.not. ft_is_ok(st)) return
    call skip_ws(s, pos)
    if (pos <= len(s)) then
      if (s(pos:pos) == '^') then
        pos = pos + 1
        call parse_unary(s, pos, depth + 1, expo, st)
        if (.not. ft_is_ok(st)) return
        call raise_to(val, expo, st)
      else if (pos + 1 <= len(s)) then
        if (s(pos:pos + 1) == '**') then
          pos = pos + 2
          call parse_unary(s, pos, depth + 1, expo, st)
          if (.not. ft_is_ok(st)) return
          call raise_to(val, expo, st)
        end if
      end if
    end if
  end subroutine parse_power

  recursive subroutine parse_unary(s, pos, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st

    val = 0.0_real64
    if (depth > CALC_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting too deep")
      return
    end if
    call skip_ws(s, pos)
    if (pos > len(s)) then
      st = ft_status_err(FT_ERR_FORMAT, "unexpected end of expression")
      return
    end if
    if (s(pos:pos) == '+') then
      pos = pos + 1
      call parse_unary(s, pos, depth + 1, val, st)
    else if (s(pos:pos) == '-') then
      pos = pos + 1
      call parse_unary(s, pos, depth + 1, val, st)
      val = -val
    else
      call parse_power(s, pos, depth + 1, val, st)
    end if
  end subroutine parse_unary

  pure logical function is_alpha(ch)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    is_alpha = (c >= 65 .and. c <= 90) .or. (c >= 97 .and. c <= 122) .or. (ch == '_')
  end function is_alpha

  pure logical function is_digit(ch)
    character(len=1), intent(in) :: ch
    integer :: c
    c = iachar(ch)
    is_digit = (c >= 48 .and. c <= 57)
  end function is_digit

  pure function to_lower_ascii(str) result(out)
    character(len=*), intent(in) :: str
    character(len=len(str)) :: out
    integer :: i, c
    do i = 1, len(str)
      c = iachar(str(i:i))
      if (c >= 65 .and. c <= 90) then
        out(i:i) = achar(c + 32)
      else
        out(i:i) = str(i:i)
      end if
    end do
  end function to_lower_ascii

  recursive subroutine parse_primary(s, pos, depth, val, st)
    character(len=*), intent(in) :: s
    integer, intent(inout) :: pos
    integer, intent(in) :: depth
    real(real64), intent(out) :: val
    type(ft_status_t), intent(inout) :: st
    integer :: start_p, ios
    real(real64) :: arg_v
    character(len=:), allocatable :: ident
    logical :: has_lparen

    val = 0.0_real64
    if (depth > CALC_MAX_DEPTH) then
      st = ft_status_err(FT_ERR_LIMIT, "expression nesting too deep")
      return
    end if
    call skip_ws(s, pos)
    if (pos > len(s)) then
      st = ft_status_err(FT_ERR_FORMAT, "unexpected end of expression")
      return
    end if

    if (s(pos:pos) == '(') then
      pos = pos + 1
      call parse_expr(s, pos, depth + 1, val, st)
      if (.not. ft_is_ok(st)) return
      call skip_ws(s, pos)
      if (pos > len(s)) then
        st = ft_status_err(FT_ERR_FORMAT, "missing closing parenthesis")
        return
      end if
      if (s(pos:pos) /= ')') then
        st = ft_status_err(FT_ERR_FORMAT, "missing closing parenthesis")
        return
      end if
      pos = pos + 1
      return
    end if

    if (is_alpha(s(pos:pos))) then
      start_p = pos
      do while (pos <= len(s))
        if (.not. (is_alpha(s(pos:pos)) .or. is_digit(s(pos:pos)))) exit
        pos = pos + 1
      end do
      ident = to_lower_ascii(s(start_p:pos - 1))
      call skip_ws(s, pos)
      has_lparen = .false.
      if (pos <= len(s)) has_lparen = (s(pos:pos) == '(')
      if (has_lparen) then
        pos = pos + 1
        call parse_expr(s, pos, depth + 1, arg_v, st)
        if (.not. ft_is_ok(st)) return
        call skip_ws(s, pos)
        if (pos > len(s)) then
          st = ft_status_err(FT_ERR_FORMAT, "missing ')' after function argument")
          return
        end if
        if (s(pos:pos) /= ')') then
          st = ft_status_err(FT_ERR_FORMAT, "missing ')' after function argument")
          return
        end if
        pos = pos + 1
        select case (ident)
        case ("sin")
          val = sin(arg_v)
        case ("cos")
          val = cos(arg_v)
        case ("tan")
          val = tan(arg_v)
        case ("asin")
          if (arg_v < -1.0_real64 .or. arg_v > 1.0_real64) then
            st = ft_status_err(FT_ERR_LIMIT, "asin domain error"); return
          end if
          val = asin(arg_v)
        case ("acos")
          if (arg_v < -1.0_real64 .or. arg_v > 1.0_real64) then
            st = ft_status_err(FT_ERR_LIMIT, "acos domain error"); return
          end if
          val = acos(arg_v)
        case ("atan")
          val = atan(arg_v)
        case ("sqrt")
          if (arg_v < 0.0_real64) then
            st = ft_status_err(FT_ERR_LIMIT, "sqrt of negative number"); return
          end if
          val = sqrt(arg_v)
        case ("abs")
          val = abs(arg_v)
        case ("exp")
          if (arg_v > LOG_HUGE) then
            call calc_overflow(val, st); return
          end if
          val = exp(arg_v)
        case ("log", "ln")
          if (arg_v <= 0.0_real64) then
            st = ft_status_err(FT_ERR_LIMIT, "log of non-positive number"); return
          end if
          val = log(arg_v)
        case ("log10")
          if (arg_v <= 0.0_real64) then
            st = ft_status_err(FT_ERR_LIMIT, "log10 of non-positive number"); return
          end if
          val = log10(arg_v)
        case ("floor")
          if (abs(arg_v) > 9.0e15_real64) then
            val = arg_v
          else
            val = real(floor(arg_v, int64), real64)
          end if
        case ("ceil")
          if (abs(arg_v) > 9.0e15_real64) then
            val = arg_v
          else
            val = real(ceiling(arg_v, int64), real64)
          end if
        case default
          st = ft_status_err(FT_ERR_FORMAT, "unknown math function: " // ident)
        end select
        return
      else
        select case (ident)
        case ("pi")
          val = PI_F64
        case ("e")
          val = E_F64
        case default
          st = ft_status_err(FT_ERR_FORMAT, "unknown math constant: " // ident)
        end select
        return
      end if
    end if

    ! Numeric literal (integer, decimal, or scientific notation)
    start_p = pos
    do while (pos <= len(s))
      if (.not. (is_digit(s(pos:pos)) .or. s(pos:pos) == '.')) exit
      pos = pos + 1
    end do
    if (pos <= len(s)) then
      if (s(pos:pos) == 'e' .or. s(pos:pos) == 'E') then
        pos = pos + 1
        if (pos <= len(s)) then
          if (s(pos:pos) == '+' .or. s(pos:pos) == '-') pos = pos + 1
        end if
        do while (pos <= len(s))
          if (.not. is_digit(s(pos:pos))) exit
          pos = pos + 1
        end do
      end if
    end if
    if (pos == start_p) then
      st = ft_status_err(FT_ERR_FORMAT, "expected number or '('")
      return
    end if
    if (literal_too_large(s(start_p:pos - 1))) then
      call calc_overflow(val, st)
      return
    end if
    read (s(start_p:pos - 1), *, iostat=ios) val
    if (ios /= 0) st = ft_status_err(FT_ERR_FORMAT, "malformed number: " // s(start_p:pos - 1))
  end subroutine parse_primary

  !===========================================================================
  ! 2. Pure-Fortran Agentic Context Manager & Budget Compaction
  !===========================================================================

  pure function ft_agent_default_system_prompt() result(s)
    character(len=:), allocatable :: s

    s = "You are a precise scientific assistant running inside a 100% Fortran 2018 harness. " // &
        "You have access to exact local tools. To call a tool, output ONLY:" // new_line('a') // &
        "<tool_call>{""name"":""TOOL_NAME"",""arguments"":{...}}</tool_call>" // new_line('a') // &
        "Available tools:" // new_line('a') // &
        "1. calculator: {""expr"":""math expression using + - * / ^ () sqrt sin cos exp log pi e""}" // new_line('a') // &
        "2. integrate: {""expr"":""f(x) ; a ; b""} (adaptive Simpson real64 quadrature)" // new_line('a') // &
        "3. solve: {""expr"":""a11,a12;a21,a22 | b1,b2""} (real64 linear solver Ax=b)" // new_line('a') // &
        "4. fft: {""expr"":""x0,x1,x2,...""} (radix-2 Cooley-Tukey power spectrum)" // new_line('a') // &
        "5. units: {""expr"":""value from_unit to_unit""} (SI/engineering converter)" // new_line('a') // &
        "6. token_count: {""text"":""string to count tokens""}" // new_line('a') // &
        "7. memory_store: {""key"":""name"",""value"":""note""}" // new_line('a') // &
        "8. memory_recall: {""key"":""name""}" // new_line('a') // &
        "9. read_file: {""path"":""relative/path.txt""}" // new_line('a') // &
        "10. model_info: {""path"":""local.gguf""}" // new_line('a') // &
        "Use calculator/integrate/solve/fft/units for exact math. After receiving <tool_response>, " // &
        "give a clear, concise final answer without further tool calls."
  end function ft_agent_default_system_prompt

  subroutine ft_context_init(ctx, system_prompt)
    type(ft_context_t), intent(out) :: ctx
    character(len=*), intent(in), optional :: system_prompt

    if (present(system_prompt)) then
      ctx%system_prompt = system_prompt
    else
      ctx%system_prompt = ft_agent_default_system_prompt()
    end if
    ctx%epoch_summary = ""
    ctx%n_msgs = 0
    ctx%n_mem = 0
    ctx%n_compactions = 0
    ctx%n_dropped_turns = 0
    ctx%epoch_num = 0
    ctx%compact_watermark = 0.85_real64
    ctx%max_tool_output_chars = 1024
  end subroutine ft_context_init

  subroutine ft_context_add_msg(ctx, role, content)
    type(ft_context_t), intent(inout) :: ctx
    character(len=*), intent(in) :: role, content
    type(ft_chat_msg_t), allocatable :: tmp(:)
    integer :: n

    n = ctx%n_msgs
    allocate (tmp(n + 1))
    if (n > 0) tmp(1:n) = ctx%msgs(1:n)
    tmp(n + 1)%role = role
    tmp(n + 1)%content = content
    call move_alloc(tmp, ctx%msgs)
    ctx%n_msgs = n + 1
  end subroutine ft_context_add_msg

  subroutine ft_context_set_memory(ctx, key, val, ok)
    type(ft_context_t), intent(inout) :: ctx
    character(len=*), intent(in) :: key, val
    logical, intent(out) :: ok
    integer :: i

    ok = .false.
    if (len_trim(key) == 0) return
    do i = 1, ctx%n_mem
      if (ctx%mem(i)%key == trim(key)) then
        ctx%mem(i)%val = trim(val)
        ok = .true.
        return
      end if
    end do
    if (ctx%n_mem >= FT_AGENT_MAX_MEM) return
    ctx%n_mem = ctx%n_mem + 1
    ctx%mem(ctx%n_mem)%key = trim(key)
    ctx%mem(ctx%n_mem)%val = trim(val)
    ok = .true.
  end subroutine ft_context_set_memory

  subroutine ft_context_get_memory(ctx, key, val, found)
    type(ft_context_t), intent(in) :: ctx
    character(len=*), intent(in) :: key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    integer :: i

    found = .false.
    val = ""
    do i = 1, ctx%n_mem
      if (ctx%mem(i)%key == trim(key)) then
        val = ctx%mem(i)%val
        found = .true.
        return
      end if
    end do
  end subroutine ft_context_get_memory

  !> Format a crisp ASCII context-window budget meter.
  pure function ft_context_meter(used, limit) result(bar)
    integer, intent(in) :: used, limit
    character(len=64) :: bar
    integer :: filled, lim_eff
    real(real64) :: pct
    character(len=20) :: cells

    lim_eff = max(1, limit)
    pct = min(100.0_real64, max(0.0_real64, 100.0_real64 * real(used, real64) / real(lim_eff, real64)))
    filled = min(20, max(0, nint(pct / 5.0_real64)))
    cells = repeat("#", filled) // repeat(".", 20 - filled)
    write (bar, '(a,a,a,i0,a,i0,a,f5.1,a)') "[", cells, "] ", used, "/", lim_eff, " (", pct, "%)"
  end function ft_context_meter

  !> Deterministically cap verbose tool outputs using head+tail budgeting so
  !> tool results never explode context or bust downstream KV cache blocks.
  pure function ft_cap_tool_output(raw, max_chars) result(out)
    character(len=*), intent(in) :: raw
    integer, intent(in) :: max_chars
    character(len=:), allocatable :: out
    integer :: n, lim, head_n, tail_n, omitted
    character(len=48) :: mid

    n = len(raw)
    lim = max(64, max_chars)
    if (n <= lim) then
      out = raw
      return
    end if
    head_n = max(16, (lim - 32) / 2)
    tail_n = max(16, lim - 32 - head_n)
    omitted = max(0, n - head_n - tail_n)
    write (mid, '(a,i0,a)') " [... ", omitted, " chars omitted ...] "
    out = raw(1:head_n) // trim(mid) // raw(n - tail_n + 1:n)
  end function ft_cap_tool_output

  !> Render context turns + pinned memory into chat-formatted token IDs,
  !> applying KV-cache-friendly discrete Epoch-Based compaction when crossing
  !> the watermark or exceeding the hard context budget.
  subroutine ft_context_render_tokens(ctx, tok, chat_fmt, no_think, ctx_limit, reserve_gen, &
                                      ids, compacted, status)
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    integer, intent(in) :: chat_fmt, ctx_limit, reserve_gen
    logical, intent(in) :: no_think
    integer(int32), allocatable, intent(out) :: ids(:)
    logical, intent(out) :: compacted
    type(ft_status_t), intent(out) :: status
    type(ft_chat_msg_t), allocatable :: full_msgs(:), shrunk(:)
    character(len=:), allocatable :: sys_text, snippet
    character(len=32) :: num_s, ep_s
    integer :: i, fmt_eff, budget, wm_budget, drop_n, k

    compacted = .false.
    fmt_eff = chat_fmt
    if (fmt_eff == FT_CHAT_AUTO) fmt_eff = ft_chat_detect_template(tok)
    budget = max(32, ctx_limit - max(16, reserve_gen))
    wm_budget = max(32, int(real(budget, real64) * min(1.0_real64, max(0.5_real64, ctx%compact_watermark))))

    do
      sys_text = ctx%system_prompt
      if (ctx%n_mem > 0) then
        sys_text = sys_text // new_line('a') // "[Pinned memory]"
        do i = 1, ctx%n_mem
          sys_text = sys_text // new_line('a') // "- " // ctx%mem(i)%key // ": " // ctx%mem(i)%val
        end do
      end if
      if (ctx%n_dropped_turns > 0) then
        write (ep_s, '(i0)') ctx%epoch_num
        write (num_s, '(i0)') ctx%n_dropped_turns
        sys_text = sys_text // new_line('a') // "[Epoch " // trim(ep_s) // &
                   " summary (" // trim(num_s) // " turns archived)]"
        if (allocated(ctx%epoch_summary)) then
          if (len(ctx%epoch_summary) > 0) sys_text = sys_text // " " // ctx%epoch_summary
        end if
      end if

      allocate (full_msgs(1 + ctx%n_msgs))
      full_msgs(1)%role = "system"
      full_msgs(1)%content = sys_text
      do i = 1, ctx%n_msgs
        full_msgs(1 + i)%role = ctx%msgs(i)%role
        full_msgs(1 + i)%content = ctx%msgs(i)%content
      end do

      call ft_chat_format_tokens(tok, fmt_eff, full_msgs, .true., ids, status, no_think=no_think)
      deallocate (full_msgs)
      if (.not. ft_is_ok(status)) return

      if ((size(ids) <= budget .and. (compacted .or. size(ids) <= wm_budget)) .or. ctx%n_msgs <= 1) exit

      ! Discrete Epoch Cut: archive oldest batch in one clean cut instead of rolling mutation
      drop_n = max(1, ctx%n_msgs / 2)
      if (drop_n >= ctx%n_msgs) drop_n = ctx%n_msgs - 1
      if (.not. compacted) ctx%epoch_num = ctx%epoch_num + 1
      do k = 1, drop_n
        snippet = ctx%msgs(k)%role // ":" // ctx%msgs(k)%content(1:min(48, len(ctx%msgs(k)%content)))
        if (.not. allocated(ctx%epoch_summary)) ctx%epoch_summary = ""
        if (len(ctx%epoch_summary) < 240) then
          if (len(ctx%epoch_summary) > 0) ctx%epoch_summary = ctx%epoch_summary // " | "
          ctx%epoch_summary = ctx%epoch_summary // snippet
        end if
      end do

      allocate (shrunk(ctx%n_msgs - drop_n))
      shrunk(1:ctx%n_msgs - drop_n) = ctx%msgs(drop_n + 1:ctx%n_msgs)
      call move_alloc(shrunk, ctx%msgs)
      ctx%n_msgs = ctx%n_msgs - drop_n
      ctx%n_dropped_turns = ctx%n_dropped_turns + drop_n
      compacted = .true.
    end do
    if (compacted) ctx%n_compactions = ctx%n_compactions + 1
  end subroutine ft_context_render_tokens

  !===========================================================================
  ! 3. Pure-Fortran JSON Tool-Call Parser & Sandboxed Tool Execution
  !===========================================================================

  !> Extract a JSON string field value for key "field_name" via the O(N)
  !> string-aware JSON scanner (immune to key smuggling inside string values).
  pure subroutine extract_json_field(json_str, field_name, val, found)
    character(len=*), intent(in) :: json_str, field_name
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    call ft_json_extract_string(json_str, field_name, val, found)
  end subroutine extract_json_field

  !> Parse <tool_call>{...}</tool_call> from assistant text. A call inside a
  !> <think> block is a thought and is passed over.
  pure subroutine ft_parse_tool_call(text, call_out, found)
    character(len=*), intent(in) :: text
    type(ft_tool_call_t), intent(out) :: call_out
    logical, intent(out) :: found
    integer :: p_open, p_close
    character(len=:), allocatable :: body, tmp
    logical :: ok_f

    found = .false.
    call_out%valid = .false.
    call_out%name = ""
    call_out%arg_expr = ""
    call_out%arg_path = ""
    call_out%arg_text = ""
    call_out%arg_key = ""
    call_out%arg_value = ""
    call_out%raw_json = ""

    call ft_chat_find_call(text, p_open, p_close)
    if (p_open == 0) return
    if (p_close == 0) p_close = len_trim(text)
    if (p_close < p_open) return

    body = trim(adjustl(text(p_open:p_close)))
    call_out%raw_json = body
    call extract_json_field(body, "name", tmp, ok_f)
    if (.not. ok_f .or. len_trim(tmp) == 0) return
    call_out%name = to_lower_ascii(trim(tmp))

    call extract_json_field(body, "expr", tmp, ok_f)
    if (.not. ok_f) call extract_json_field(body, "expression", tmp, ok_f)
    if (ok_f) call_out%arg_expr = tmp

    call extract_json_field(body, "path", tmp, ok_f)
    if (ok_f) call_out%arg_path = tmp

    call extract_json_field(body, "text", tmp, ok_f)
    if (ok_f) call_out%arg_text = tmp

    call extract_json_field(body, "key", tmp, ok_f)
    if (ok_f) call_out%arg_key = tmp

    call extract_json_field(body, "value", tmp, ok_f)
    if (ok_f) call_out%arg_value = tmp

    call_out%valid = .true.
    found = .true.
  end subroutine ft_parse_tool_call

  pure logical function path_is_safe_relative(p)
    character(len=*), intent(in) :: p
    character(len=:), allocatable :: trimmed, seg_l
    integer :: i, c, n, seg_s, seg_e, dot_p
    path_is_safe_relative = .false.
    n = len_trim(p)
    if (n == 0) return
    if (p(1:1) == ' ' .or. p(1:1) == char(9)) return
    trimmed = p(1:n)
    if (index(trimmed, "..") > 0) return
    if (index(trimmed, "\") > 0) return
    if (trimmed(1:1) == "/" .or. trimmed(1:1) == "~") return
    if (trimmed(n:n) == "/") return
    if (index(trimmed, "//") > 0) return
    if (index(trimmed, ":") > 0) return
    do i = 1, n
      c = iachar(trimmed(i:i))
      if (c < 32 .or. c == 127) return
    end do
    ! Block Windows reserved device names on every path segment
    seg_s = 1
    do while (seg_s <= n)
      seg_e = index(trimmed(seg_s:n), "/")
      if (seg_e > 0) then
        seg_e = seg_s + seg_e - 2
      else
        seg_e = n
      end if
      if (seg_e < seg_s) return
      seg_l = to_lower_ascii(trimmed(seg_s:seg_e))
      dot_p = index(seg_l, ".")
      if (dot_p > 1) seg_l = trim(seg_l(1:dot_p - 1))
      if (seg_l == "con" .or. seg_l == "prn" .or. seg_l == "aux" .or. seg_l == "nul" .or. &
          seg_l == "conin$" .or. seg_l == "conout$" .or. seg_l == "com1" .or. seg_l == "com2" .or. seg_l == "com3" .or. &
          seg_l == "com4" .or. seg_l == "com5" .or. seg_l == "com6" .or. &
          seg_l == "com7" .or. seg_l == "com8" .or. seg_l == "com9" .or. &
          seg_l == "lpt1" .or. seg_l == "lpt2" .or. seg_l == "lpt3" .or. &
          seg_l == "lpt4" .or. seg_l == "lpt5" .or. seg_l == "lpt6" .or. &
          seg_l == "lpt7" .or. seg_l == "lpt8" .or. seg_l == "lpt9") return
      seg_s = seg_e + 2
    end do
    path_is_safe_relative = .true.
  end function path_is_safe_relative

  !> Names that start with a dot hold keys and settings more often than notes.
  pure logical function path_is_hidden(p) result(yes)
    character(len=*), intent(in) :: p
    integer :: i

    yes = .false.
    if (len_trim(p) == 0) return
    ! Windows can open .env by a short name such as ENV~1.
    do i = 1, len(p) - 1
      if (p(i:i) == "~" .and. is_digit(p(i+1:i+1))) yes = .true.
    end do
    if (p(1:1) == ".") yes = index(p, "./") /= 1
    if (index(p, "/.") > 0) yes = .true.
  end function path_is_hidden

  !> Execute a parsed tool call inside the pure-Fortran sandbox.
  subroutine ft_agent_exec_tool(call_in, ctx, tok, result_text, ok, allow_files)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: result_text
    logical, intent(out) :: ok
    logical, optional, intent(in) :: allow_files
    type(ft_status_t) :: st
    real(real64) :: val
    character(len=64) :: num_buf, sha_buf
    integer(int32), allocatable :: ids(:)
    type(ft_gguf_info_t) :: ginfo
    character(len=:), allocatable :: arch_s, fbuf, mem_v
    logical :: fnd
    integer :: u, ios
    integer(int64) :: fsz, nread

    ok = .false.
    result_text = ""
    if (.not. call_in%valid) then
      result_text = "error: invalid tool call"
      return
    end if

    if (present(allow_files)) then
      if (.not. allow_files) then
        if (call_in%name == "read_file" .or. call_in%name == "model_info") then
          result_text = "error: file tools are disabled for this session"
          return
        end if
      end if
    end if
    select case (call_in%name)
    case ("calculator", "calc", "math")
      call ft_calc_eval(call_in%arg_expr, val, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      write (num_buf, '(g0.15)') val
      result_text = trim(adjustl(num_buf))
      ok = .true.

    case ("integrate")
      call ft_sci_integrate_str(call_in%arg_expr, result_text, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      ok = .true.

    case ("solve", "solve_linear")
      call ft_sci_solve_str(call_in%arg_expr, result_text, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      ok = .true.

    case ("fft")
      call ft_sci_fft_str(call_in%arg_expr, result_text, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      ok = .true.

    case ("units", "convert_units")
      call ft_sci_units_str(call_in%arg_expr, result_text, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      ok = .true.

    case ("token_count")
      call ft_tokenizer_encode(tok, call_in%arg_text, tok%add_bos_default, .false., ids, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      write (num_buf, '(i0," tokens (",i0," bytes)")') size(ids), len(call_in%arg_text)
      result_text = trim(num_buf)
      deallocate (ids)
      ok = .true.

    case ("memory_store")
      call ft_context_set_memory(ctx, call_in%arg_key, call_in%arg_value, ok)
      if (ok) then
        result_text = "stored key '" // trim(call_in%arg_key) // "'"
      else
        result_text = "error: memory full or empty key"
      end if

    case ("memory_recall")
      call ft_context_get_memory(ctx, call_in%arg_key, mem_v, fnd)
      if (fnd) then
        result_text = mem_v
        ok = .true.
      else
        result_text = "not found: " // trim(call_in%arg_key)
      end if

    case ("read_file")
      if (.not. path_is_safe_relative(call_in%arg_path)) then
        result_text = "error: read_file only permits safe relative paths without '..'"
        return
      end if
      if (path_is_hidden(call_in%arg_path)) then
        result_text = "error: read_file does not open names that start with a dot, or short names such as A~1"
        return
      end if
      open (newunit=u, file=trim(call_in%arg_path), access="stream", form="unformatted", &
            status="old", action="read", iostat=ios)
      if (ios /= 0) then
        result_text = "error: cannot open file: " // trim(call_in%arg_path)
        return
      end if
      fsz = -1_int64
      inquire (unit=u, size=fsz, iostat=ios)
      if (ios /= 0 .or. fsz < 0_int64) then
        close (u)
        result_text = "error: cannot determine size of file: " // trim(call_in%arg_path)
        return
      end if
      nread = min(fsz, MAX_READ_TOOL_BYTES)
      allocate (character(len=int(nread)) :: fbuf)
      if (nread > 0_int64) then
        read (u, iostat=ios) fbuf
        if (ios /= 0) then
          close (u)
          result_text = "error: failed reading file"
          return
        end if
      end if
      close (u)
      result_text = ft_cap_tool_output(fbuf, ctx%max_tool_output_chars)
      ok = .true.

    case ("model_info")
      if (.not. path_is_safe_relative(call_in%arg_path)) then
        result_text = "error: model_info only permits safe relative paths without '..'"
        return
      end if
      if (path_is_hidden(call_in%arg_path)) then
        result_text = "error: model_info does not open hidden names"
        return
      end if
      call ft_gguf_inspect(trim(call_in%arg_path), ginfo, st)
      if (.not. ft_is_ok(st)) then
        result_text = "error: " // st%message
        return
      end if
      call ft_gguf_get_string(ginfo, "general.architecture", arch_s, fnd)
      if (.not. fnd) arch_s = "unknown"
      call ft_sha256_file(trim(call_in%arg_path), sha_buf, st)
      if (.not. ft_is_ok(st)) sha_buf = "unavailable"
      write (num_buf, '(i0," tensors, ",i0," bytes")') ginfo%tensor_count, ginfo%file_size
      result_text = "arch=" // arch_s // ", " // trim(num_buf) // ", sha256=" // sha_buf(1:16) // "..."
      call ft_gguf_free(ginfo)
      ok = .true.

    case default
      result_text = "error: unknown tool '" // trim(call_in%name) // "'"
    end select
  end subroutine ft_agent_exec_tool

  !===========================================================================
  ! 4. Multi-Step ReAct Agentic Execution Loop (KV-Prefix Reusing)
  !===========================================================================

  subroutine ft_agent_run(model, kv, ws, ctx, user_goal, max_steps, max_step_tokens, &
                          sp, rng, res, status, chat_fmt, no_think, use_opt, use_par, &
                          deterministic, on_token, allow_tools, allow_files, on_progress)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_context_t), intent(inout) :: ctx
    character(len=*), intent(in) :: user_goal
    integer, intent(in) :: max_steps, max_step_tokens
    type(ft_sampler_params_t), intent(in) :: sp
    type(ft_rng_t), intent(inout) :: rng
    type(ft_agent_result_t), intent(out) :: res
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: chat_fmt
    logical, intent(in), optional :: no_think, use_opt, use_par, deterministic
    procedure(ft_token_cb_iface), optional :: on_token
    logical, optional, intent(in) :: allow_tools, allow_files
    procedure(ft_progress_iface), optional :: on_progress
    logical :: tools_enabled
    character(len=96) :: note

    integer :: fmt_eff, n_lim, step, n_prev, n_match, i, start_p0, n_kv_gen
    logical :: do_nt, do_opt, do_par, do_det, compacted, has_call, tool_ok
    integer(int32), allocatable :: prompt_ids(:), prev_ids(:), delta_ids(:), gen_ids(:)
    character(len=:), allocatable :: reply_text, tool_out, tool_msg, opening
    type(ft_tool_call_t) :: tcall
    type(ft_gen_stats_t) :: gstats
    type(ft_agent_step_t), allocatable :: sbuf(:)
    integer(int64) :: c0, c1, crate

    fmt_eff = FT_CHAT_AUTO
    if (present(chat_fmt)) fmt_eff = chat_fmt
    do_nt = .false.
    if (present(no_think)) do_nt = no_think
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par
    do_det = .false.
    if (present(deterministic)) do_det = deterministic

    tools_enabled = .true.
    if (present(allow_tools)) tools_enabled = allow_tools
    n_lim = max(1, min(max_steps, FT_AGENT_MAX_STEPS))
    res = ft_agent_result_t()
    res%ctx_limit = kv%n_ctx
    res%final_answer = ""
    allocate (sbuf(n_lim))
    ! Some templates end the prompt inside a thought.
    opening = ""
    if (ft_chat_opens_reasoning(model%tok, fmt_eff, do_nt)) opening = "<think>"

    call ft_context_add_msg(ctx, "user", user_goal)
    call ft_kv_cache_reset(kv)
    allocate (prev_ids(0))

    call system_clock(c0, crate)

    do step = 1, n_lim
      call ft_context_render_tokens(ctx, model%tok, fmt_eff, do_nt, kv%n_ctx, &
                                    max_step_tokens, prompt_ids, compacted, status)
      if (.not. ft_is_ok(status)) goto 900
      res%final_ctx_tokens = size(prompt_ids)

      ! Compute exact KV prefix reuse against previous step
      n_prev = size(prev_ids)
      n_match = 0
      if (.not. compacted .and. n_prev > 0) then
        do i = 1, min(n_prev, min(size(prompt_ids) - 1, kv%n_used))
          if (prev_ids(i) /= prompt_ids(i)) exit
          n_match = i
        end do
      end if
      if (n_match > 0) then
        call ft_kv_cache_rewind(kv, n_match, start_p0)
      else
        call ft_kv_cache_reset(kv)
        start_p0 = 0
      end if

      allocate (delta_ids(size(prompt_ids) - start_p0))
      delta_ids = prompt_ids(start_p0 + 1:)

      if (present(on_progress)) then
        write (note, '(a,i0,a,i0,a)') "step ", step, ": reading ", size(delta_ids), " tokens"
        call on_progress(trim(note))
      end if

      if (present(on_token)) then
        call ft_generate_sampled_ref(model, kv, ws, delta_ids, max_step_tokens, sp, rng, gen_ids, &
                                     status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                     start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                     on_token=on_token, gen_stats=gstats, call_after=opening)
      else
        call ft_generate_sampled_ref(model, kv, ws, delta_ids, max_step_tokens, sp, rng, gen_ids, &
                                     status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                     start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                     gen_stats=gstats, call_after=opening)
      end if
      deallocate (delta_ids)
      if (.not. ft_is_ok(status)) goto 900

      ! Track only tokens physically evaluated into kv (final emitted token is not forwarded)
      n_kv_gen = max(0, min(size(gen_ids), kv%n_used - size(prompt_ids)))
      deallocate (prev_ids)
      allocate (prev_ids(size(prompt_ids) + n_kv_gen))
      prev_ids(1:size(prompt_ids)) = prompt_ids
      if (n_kv_gen > 0) prev_ids(size(prompt_ids) + 1:) = gen_ids(1:n_kv_gen)

      call ft_tokenizer_detokenize(model%tok, gen_ids, reply_text, status)
      if (.not. ft_is_ok(status)) reply_text = ""
      if (gstats%stopped_by_seq .and. index(reply_text, "</tool_call>") == 0) then
        reply_text = reply_text // "</tool_call>"
      end if

      res%n_steps = step
      res%total_generated = res%total_generated + gstats%n_generated
      res%total_cached = res%total_cached + gstats%n_cached
      sbuf(step)%step_num = step
      sbuf(step)%model_text = reply_text
      sbuf(step)%prompt_tokens = size(prompt_ids)
      sbuf(step)%cached_tokens = gstats%n_cached
      sbuf(step)%generated_tokens = gstats%n_generated
      sbuf(step)%tool_name = ""
      sbuf(step)%tool_output = ""

      has_call = .false.
      if (tools_enabled) call ft_parse_tool_call(opening // reply_text, tcall, has_call)
      if (has_call) then
        call ft_agent_exec_tool(tcall, ctx, model%tok, tool_out, tool_ok, allow_files)
        sbuf(step)%called_tool = .true.
        sbuf(step)%tool_ok = tool_ok
        sbuf(step)%tool_name = tcall%name
        sbuf(step)%tool_output = tool_out
        res%n_tool_calls = res%n_tool_calls + 1
        if (tool_ok) res%n_tool_ok = res%n_tool_ok + 1
        if (present(on_progress)) then
          write (note, '(a,i0,a)') "step ", step, ": called "
          call on_progress(trim(note) // " " // trim(tcall%name) // trim(merge("        ", ", failed", tool_ok)))
        end if

        call ft_context_add_msg(ctx, "assistant", reply_text)
        tool_msg = '<tool_response>{"tool":"' // ft_json_escape(tcall%name) // &
                   '","result":"' // ft_json_escape(tool_out) // '"}</tool_response>'
        call ft_context_add_msg(ctx, "user", tool_msg)
      else
        call ft_context_add_msg(ctx, "assistant", reply_text)
        res%final_answer = reply_text
        exit
      end if

      deallocate (prompt_ids, gen_ids)
    end do

    if (len(res%final_answer) == 0 .and. res%n_steps > 0) then
      res%final_answer = sbuf(res%n_steps)%model_text
    end if

    call system_clock(c1)
    if (crate > 0_int64 .and. c1 > c0) then
      res%elapsed_secs = real(c1 - c0, real64) / real(crate, real64)
    end if
    res%n_compactions = ctx%n_compactions
    allocate (res%steps(res%n_steps))
    do i = 1, res%n_steps
      res%steps(i) = sbuf(i)
    end do
    status = ft_status_ok()

900 continue
    if (allocated(sbuf)) deallocate (sbuf)
    if (allocated(prev_ids)) deallocate (prev_ids)
    if (allocated(prompt_ids)) deallocate (prompt_ids)
    if (allocated(gen_ids)) deallocate (gen_ids)
  end subroutine ft_agent_run

  !===========================================================================
  ! 5. Pure-Fortran Structured Eval Suite Runner & Reports
  !===========================================================================

  subroutine ft_eval_run_suite(model, kv, ws, cases, max_tokens, sp, rng, &
                               suite_res, status, chat_fmt, no_think, use_opt, use_par)
    type(ft_model_t), intent(in) :: model
    type(ft_kv_cache_t), intent(inout) :: kv
    type(ft_workspace_t), intent(inout) :: ws
    type(ft_eval_case_t), intent(in) :: cases(:)
    integer, intent(in) :: max_tokens
    type(ft_sampler_params_t), intent(in) :: sp
    type(ft_rng_t), intent(inout) :: rng
    type(ft_eval_suite_result_t), intent(out) :: suite_res
    type(ft_status_t), intent(out) :: status
    integer, intent(in), optional :: chat_fmt
    logical, intent(in), optional :: no_think, use_opt, use_par
    integer :: n, i, fmt_eff
    logical :: do_nt, do_opt, do_par
    type(ft_context_t) :: ctx
    type(ft_agent_result_t) :: ares
    type(ft_chat_msg_t) :: msg(1)
    type(ft_gen_stats_t) :: gstats
    integer(int32), allocatable :: pids(:), gids(:)
    character(len=:), allocatable :: ans_txt
    integer(int64) :: c0, c1, crate
    real(real64) :: dt

    n = size(cases)
    suite_res%n_total = n
    suite_res%n_passed = 0
    suite_res%total_gen_tokens = 0
    suite_res%total_tool_calls = 0
    suite_res%total_secs = 0.0_real64
    if (allocated(suite_res%passed)) deallocate (suite_res%passed)
    if (allocated(suite_res%tool_calls)) deallocate (suite_res%tool_calls)
    if (allocated(suite_res%secs)) deallocate (suite_res%secs)
    allocate (suite_res%passed(n), suite_res%tool_calls(n), suite_res%secs(n))
    suite_res%passed = .false.
    suite_res%tool_calls = 0
    suite_res%secs = 0.0_real64

    fmt_eff = FT_CHAT_AUTO
    if (present(chat_fmt)) fmt_eff = chat_fmt
    do_nt = .false.
    if (present(no_think)) do_nt = no_think
    do_opt = .false.
    if (present(use_opt)) do_opt = use_opt
    do_par = .false.
    if (present(use_par)) do_par = use_par

    do i = 1, n
      call system_clock(c0, crate)
      if (cases(i)%use_agent) then
        call ft_context_init(ctx)
        call ft_agent_run(model, kv, ws, ctx, cases(i)%prompt, 4, max_tokens, sp, rng, &
                          ares, status, chat_fmt=fmt_eff, no_think=do_nt, &
                          use_opt=do_opt, use_par=do_par)
        if (.not. ft_is_ok(status)) return
        ans_txt = ares%final_answer
        suite_res%tool_calls(i) = ares%n_tool_calls
        suite_res%total_tool_calls = suite_res%total_tool_calls + ares%n_tool_calls
        suite_res%total_gen_tokens = suite_res%total_gen_tokens + ares%total_generated
      else
        call ft_kv_cache_reset(kv)
        msg(1)%role = "user"
        msg(1)%content = cases(i)%prompt
        if (fmt_eff == FT_CHAT_AUTO) fmt_eff = ft_chat_detect_template(model%tok)
        call ft_chat_format_tokens(model%tok, fmt_eff, msg, .true., pids, status, no_think=do_nt)
        if (.not. ft_is_ok(status)) return
        call ft_generate_sampled_ref(model, kv, ws, pids, max_tokens, sp, rng, gids, status, &
                                     use_opt=do_opt, use_par=do_par, gen_stats=gstats)
        if (.not. ft_is_ok(status)) return
        call ft_tokenizer_detokenize(model%tok, gids, ans_txt, status)
        if (.not. ft_is_ok(status)) ans_txt = ""
        suite_res%total_gen_tokens = suite_res%total_gen_tokens + gstats%n_generated
        deallocate (pids, gids)
      end if
      call system_clock(c1)
      dt = 0.0_real64
      if (crate > 0_int64 .and. c1 > c0) dt = real(c1 - c0, real64) / real(crate, real64)
      suite_res%secs(i) = dt
      suite_res%total_secs = suite_res%total_secs + dt

      if (index(to_lower_ascii(ans_txt), to_lower_ascii(trim(cases(i)%expected))) > 0) then
        suite_res%passed(i) = .true.
        suite_res%n_passed = suite_res%n_passed + 1
      end if
    end do

    status = ft_status_ok()
  end subroutine ft_eval_run_suite

  subroutine ft_print_agent_report(model_name, res, unit)
    character(len=*), intent(in) :: model_name
    type(ft_agent_result_t), intent(in) :: res
    integer, intent(in), optional :: unit
    integer :: u, i

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER AGENTIC HARNESS TRACE (100% STANDARD FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,a)') "  context        ", trim(ft_context_meter(res%final_ctx_tokens, res%ctx_limit))
    write (u, '(a,i0,a,i0,a,i0,a,i0,a,f0.2,a)') "  summary        steps=", res%n_steps, &
      "  tools=", res%n_tool_ok, "/", res%n_tool_calls, "  gen_tok=", res%total_generated, &
      "  elapsed=", res%elapsed_secs, " s"
    write (u, '(a,i0,a,i0)') "  kv_reuse       cached_tokens=", res%total_cached, &
      "   compactions=", res%n_compactions
    write (u, '(a)') repeat("-", 78)
    do i = 1, res%n_steps
      write (u, '(a,i0,a,i0,a,i0,a,i0,a)') "  [step ", res%steps(i)%step_num, &
        "] prompt=", res%steps(i)%prompt_tokens, " (cached=", res%steps(i)%cached_tokens, &
        ") gen=", res%steps(i)%generated_tokens, ""
      if (res%steps(i)%called_tool) then
        write (u, '(a,a,a,l1,a,a)') "    tool_call  ", ft_terminal_text(trim(res%steps(i)%tool_name)), &
          "  ok=", res%steps(i)%tool_ok, "  -> ", ft_terminal_text(trim(res%steps(i)%tool_output))
      else
        write (u, '(a,a)') "    final      ", ft_terminal_text(trim(res%steps(i)%model_text))
      end if
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_agent_report

  subroutine ft_print_eval_suite_report(model_name, cases, res, unit)
    character(len=*), intent(in) :: model_name
    type(ft_eval_case_t), intent(in) :: cases(:)
    type(ft_eval_suite_result_t), intent(in) :: res
    integer, intent(in), optional :: unit
    integer :: u, i
    real(real64) :: pct
    character(len=4) :: ver_s
    character(len=5) :: mode_s

    u = output_unit
    if (present(unit)) u = unit
    pct = 0.0_real64
    if (res%n_total > 0) pct = 100.0_real64 * real(res%n_passed, real64) / real(res%n_total, real64)
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER AGENTIC EVAL SUITE SCORECARD (PURE FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,i0,a,i0,a,f5.1,a,i0,a,f6.2,a)') "  score          ", res%n_passed, "/", &
      res%n_total, " (", pct, "%)   tools=", res%total_tool_calls, "   time=", res%total_secs, " s"
    write (u, '(a)') repeat("-", 78)
    write (u, '(a)') "  id                 mode   status  tools   secs    expected"
    write (u, '(a)') repeat("-", 78)
    do i = 1, res%n_total
      if (res%passed(i)) then
        ver_s = "PASS"
      else
        ver_s = "FAIL"
      end if
      if (cases(i)%use_agent) then
        mode_s = "agent"
      else
        mode_s = "chat "
      end if
      write (u, '(2x,a18,1x,a5,2x,a4,2x,i5,2x,f8.2,2x,a)') &
        cases(i)%id, mode_s, ver_s, res%tool_calls(i), res%secs(i), trim(cases(i)%expected)
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_eval_suite_report

end module ft_agent

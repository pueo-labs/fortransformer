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
                       FT_ERR_INVALID_ARG, FT_ERR_FORMAT, FT_ERR_LIMIT, FT_ERR_IO, &
                       FT_ERR_CANCELLED
  use ft_utf8, only: ft_terminal_text
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, ft_gguf_get_string
  use ft_sha256, only: ft_sha256_file, ft_sha256_string
  use ft_sci_tools, only: ft_sci_integrate_str, ft_sci_solve_str, ft_sci_fft_str, ft_sci_units_str
  use ft_tokenizer, only: ft_tokenizer_t, ft_tokenizer_encode, ft_tokenizer_detokenize
  use ft_chat, only: ft_chat_find_call, ft_chat_opens_reasoning, FT_CHAT_AUTO, ft_chat_msg_t, ft_chat_detect_template, &
                     ft_chat_format_tokens
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset, ft_kv_cache_rewind
  use ft_kv_pool, only: ft_kv_pool_t, ft_kv_pool_state_key, ft_kv_pool_restore, ft_kv_pool_store
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_rng, only: ft_rng_t
  use ft_sampler, only: ft_sampler_params_t
  use ft_forward, only: ft_gen_stats_t, ft_token_cb_iface, ft_generate_sampled_ref, ft_receipt_replay
  use ft_receipt, only: FT_RECEIPT_SAME_BITS, FT_RECEIPT_SAME_TOKENS, FT_RECEIPT_DIFFERENT, &
                        FT_RUN_KIND_TEAM, FT_RUN_DIVERGE_NONE, FT_RUN_DIVERGE_MODEL, &
                        FT_RUN_DIVERGE_TOOL, FT_RUN_DIVERGE_FILE, FT_RUN_DIVERGE_BOARD, &
                        ft_receipt_t, ft_receipt_diff_t, ft_receipt_begin, ft_receipt_compare, &
                        ft_run_step_receipt_t, ft_run_receipt_t, ft_run_receipt_diff_t, &
                        ft_run_receipt_add_step
  use ft_eval, only: ft_json_escape, ft_json_real64, ft_json_extract_string
  implicit none
  private

  public :: FT_AGENT_MAX_MEM, FT_AGENT_MAX_STEPS, FT_AGENT_MAX_CALL_RETRIES, &
            path_is_safe_relative, path_is_hidden
  public :: FT_STOP_NONE, FT_STOP_ANSWERED, FT_STOP_STEP_LIMIT, &
            FT_STOP_MALFORMED_CALL, FT_STOP_TRUNCATED_CALL, FT_STOP_TOOL_ERROR, &
            FT_STOP_CONTEXT_FULL, FT_STOP_CANCELLED
  public :: FT_TOOL_MAX_TOOLS, FT_TOOL_MAX_ARGS, FT_TOOL_MAX_ALIASES, &
            FT_TOOL_SCOPE_AGENT, FT_TOOL_SCOPE_MCP, FT_TOOL_SCOPE_BOTH
  public :: ft_mem_entry_t, ft_context_t, ft_tool_call_t, ft_agent_step_t, &
            ft_agent_result_t, ft_eval_case_t, ft_eval_suite_result_t
  public :: ft_tool_arg_t, ft_tool_entry_t, ft_tool_registry_t
  public :: ft_tool_handler_iface, ft_progress_iface, ft_step_reply_iface
  public :: ft_tool_arg, ft_tool_registry_init, ft_tool_register, &
            ft_tool_registry_find, ft_tool_registry_count, ft_tools_mcp_list_json, &
            ft_json_extract_object
  public :: ft_agent_stop_name, ft_agent_format_json
  public :: ft_calc_eval, ft_context_init, ft_context_add_msg, &
            ft_context_set_memory, ft_context_get_memory, &
            ft_context_render_tokens, ft_context_meter, ft_cap_tool_output, &
            ft_agent_default_system_prompt, ft_parse_tool_call, &
            ft_agent_exec_tool, ft_agent_run, ft_eval_run_suite, &
            ft_print_agent_report, ft_print_eval_suite_report, &
            ft_agent_tool_args_json, ft_run_receipt_replay

  !> Called with one short line at each step of an agent or team.
  abstract interface
    subroutine ft_progress_iface(text)
      implicit none
      character(len=*), intent(in) :: text
    end subroutine ft_progress_iface
  end interface

  !> Execute a registered tool against its JSON arguments object.
  abstract interface
    subroutine ft_tool_handler_iface(args_json, output, ok)
      implicit none
      character(len=*), intent(in) :: args_json
      character(len=:), allocatable, intent(out) :: output
      logical, intent(out) :: ok
    end subroutine ft_tool_handler_iface
  end interface

  integer, parameter :: FT_AGENT_MAX_MEM          = 32
  integer, parameter :: FT_AGENT_MAX_STEPS        = 16
  integer, parameter :: FT_AGENT_MAX_CALL_RETRIES = 2
  real(real64), parameter :: LOG_HUGE = log(huge(1.0_real64))
  integer, parameter :: CALC_MAX_DEPTH            = 32
  integer(int64), parameter :: MAX_READ_TOOL_BYTES = 2048_int64

  !> Typed stop reasons for ft_agent_run.
  integer(int32), parameter :: FT_STOP_NONE           = 0_int32
  integer(int32), parameter :: FT_STOP_ANSWERED       = 1_int32
  integer(int32), parameter :: FT_STOP_STEP_LIMIT     = 2_int32
  integer(int32), parameter :: FT_STOP_MALFORMED_CALL = 3_int32
  integer(int32), parameter :: FT_STOP_TRUNCATED_CALL = 4_int32
  integer(int32), parameter :: FT_STOP_TOOL_ERROR     = 5_int32
  integer(int32), parameter :: FT_STOP_CONTEXT_FULL   = 6_int32
  integer(int32), parameter :: FT_STOP_CANCELLED      = 7_int32

  !> Unified tool registry limits and scope bitmask flags.
  integer, parameter :: FT_TOOL_MAX_TOOLS   = 64
  integer, parameter :: FT_TOOL_MAX_ARGS    = 8
  integer, parameter :: FT_TOOL_MAX_ALIASES = 4
  integer(int32), parameter :: FT_TOOL_SCOPE_AGENT = 1_int32
  integer(int32), parameter :: FT_TOOL_SCOPE_MCP   = 2_int32
  integer(int32), parameter :: FT_TOOL_SCOPE_BOTH  = 3_int32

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
    logical :: stable_prefix = .false.
  end type ft_context_t

  type :: ft_tool_call_t
    logical :: valid = .false.
    logical :: has_tag = .false.
    logical :: truncated = .false.
    logical :: malformed = .false.
    character(len=:), allocatable :: error_msg
    character(len=:), allocatable :: name
    character(len=:), allocatable :: arg_expr
    character(len=:), allocatable :: arg_path
    character(len=:), allocatable :: arg_text
    character(len=:), allocatable :: arg_key
    character(len=:), allocatable :: arg_value
    character(len=:), allocatable :: raw_json
  end type ft_tool_call_t

  !> Internal context-aware handler interface for session-bound built-in agent tools.
  abstract interface
    subroutine ft_agent_tool_handler_iface(call_in, ctx, tok, output, ok)
      import :: ft_tool_call_t, ft_context_t, ft_tokenizer_t
      implicit none
      type(ft_tool_call_t), intent(in) :: call_in
      type(ft_context_t), intent(inout) :: ctx
      type(ft_tokenizer_t), intent(in) :: tok
      character(len=:), allocatable, intent(out) :: output
      logical, intent(out) :: ok
    end subroutine ft_agent_tool_handler_iface
  end interface

  !> Optional step-level reply provider for deterministic harness testing or replay.
  abstract interface
    subroutine ft_step_reply_iface(step, ctx, reply_text, gstats, status)
      import :: ft_context_t, ft_gen_stats_t, ft_status_t
      implicit none
      integer, intent(in) :: step
      type(ft_context_t), intent(in) :: ctx
      character(len=:), allocatable, intent(out) :: reply_text
      type(ft_gen_stats_t), intent(out) :: gstats
      type(ft_status_t), intent(out) :: status
    end subroutine ft_step_reply_iface
  end interface

  !> One argument descriptor in a registered tool's input schema.
  type :: ft_tool_arg_t
    character(len=:), allocatable :: name
    character(len=:), allocatable :: json_type
    character(len=:), allocatable :: description
    logical :: required = .true.
  end type ft_tool_arg_t

  !> One registered tool shared by ft_agent and ft_mcp.
  type :: ft_tool_entry_t
    character(len=:), allocatable :: name
    character(len=:), allocatable :: description
    character(len=:), allocatable :: prompt_example
    integer(int32) :: scope = FT_TOOL_SCOPE_BOTH
    logical :: requires_files = .false.
    logical :: requires_model = .false.
    integer :: n_args = 0
    type(ft_tool_arg_t) :: args(FT_TOOL_MAX_ARGS)
    integer :: n_aliases = 0
    character(len=32) :: aliases(FT_TOOL_MAX_ALIASES) = ""
    procedure(ft_tool_handler_iface), pointer, nopass :: handler => null()
    procedure(ft_agent_tool_handler_iface), pointer, nopass :: agent_handler => null()
  end type ft_tool_entry_t

  !> Ordered tool registry shared across agent prompts, agent dispatch, and MCP.
  type :: ft_tool_registry_t
    logical :: initialized = .false.
    integer :: n_tools = 0
    type(ft_tool_entry_t) :: tools(FT_TOOL_MAX_TOOLS)
  end type ft_tool_registry_t

  type :: ft_agent_step_t
    integer :: step_num = 0
    logical :: called_tool = .false.
    logical :: tool_ok = .false.
    logical :: malformed_call = .false.
    logical :: truncated_call = .false.
    character(len=:), allocatable :: model_text
    character(len=:), allocatable :: tool_name
    character(len=:), allocatable :: tool_output
    integer :: prompt_tokens = 0
    integer :: cached_tokens = 0
    integer :: generated_tokens = 0
  end type ft_agent_step_t

  type :: ft_agent_result_t
    integer(int32) :: stop_reason = FT_STOP_NONE
    integer :: n_steps = 0
    integer :: n_tool_calls = 0
    integer :: n_tool_ok = 0
    integer :: n_malformed_calls = 0
    integer :: n_truncated_calls = 0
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
    integer(int32), allocatable :: stop_reasons(:)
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

  !> Strip leading and trailing ASCII spaces via index scan (portable across nvfortran).
  pure function trim_spaces(s) result(out)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: out
    integer :: i0, i1

    i1 = len_trim(s)
    if (i1 == 0) then
      out = ""
      return
    end if
    i0 = 1
    do while (i0 <= i1)
      if (s(i0:i0) /= " ") exit
      i0 = i0 + 1
    end do
    if (i0 > i1) then
      out = ""
    else
      out = s(i0:i1)
    end if
  end function trim_spaces

  pure function trim_lower_spaces(s) result(out)
    character(len=*), intent(in) :: s
    character(len=:), allocatable :: out
    character(len=:), allocatable :: trimmed

    trimmed = trim_spaces(s)
    out = to_lower_ascii(trimmed)
  end function trim_lower_spaces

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
  ! 2. Pure-Fortran Agentic Context Manager, Stop Reasons & Tool Prompt
  !===========================================================================

  !> Return the canonical lowercase name of an agent stop reason.
  pure function ft_agent_stop_name(reason) result(name)
    integer(int32), intent(in) :: reason
    character(len=:), allocatable :: name

    select case (reason)
    case (FT_STOP_ANSWERED)
      name = "answered"
    case (FT_STOP_STEP_LIMIT)
      name = "step_limit"
    case (FT_STOP_MALFORMED_CALL)
      name = "malformed_call"
    case (FT_STOP_TRUNCATED_CALL)
      name = "truncated_call"
    case (FT_STOP_TOOL_ERROR)
      name = "tool_error"
    case (FT_STOP_CONTEXT_FULL)
      name = "context_full"
    case (FT_STOP_CANCELLED)
      name = "cancelled"
    case default
      name = "none"
    end select
  end function ft_agent_stop_name

  !> Format an ft_agent_result_t as an RFC 8259 JSON object for CLI and hosts.
  pure function ft_agent_format_json(model_name, goal, res) result(out)
    character(len=*), intent(in) :: model_name, goal
    type(ft_agent_result_t), intent(in) :: res
    character(len=:), allocatable :: out, ans_s
    character(len=20) :: s_st, s_tc, s_to, s_mc, s_tr, s_gt, s_ct

    write (s_st, '(i0)') res%n_steps
    write (s_tc, '(i0)') res%n_tool_calls
    write (s_to, '(i0)') res%n_tool_ok
    write (s_mc, '(i0)') res%n_malformed_calls
    write (s_tr, '(i0)') res%n_truncated_calls
    write (s_gt, '(i0)') res%total_generated
    write (s_ct, '(i0)') res%total_cached
    ans_s = ""
    if (allocated(res%final_answer)) ans_s = res%final_answer

    out = '{"model":"' // ft_json_escape(model_name) // &
          '","goal":"' // ft_json_escape(goal) // &
          '","stop_reason":"' // ft_agent_stop_name(res%stop_reason) // &
          '","steps":' // trim(s_st) // &
          ',"tool_calls":' // trim(s_tc) // &
          ',"tool_ok":' // trim(s_to) // &
          ',"malformed_calls":' // trim(s_mc) // &
          ',"truncated_calls":' // trim(s_tr) // &
          ',"generated_tokens":' // trim(s_gt) // &
          ',"cached_tokens":' // trim(s_ct) // &
          ',"elapsed_secs":' // ft_json_real64(res%elapsed_secs) // &
          ',"final_answer":"' // ft_json_escape(ans_s) // '"}'
  end function ft_agent_format_json

  !> Construct a tool argument descriptor with sensible defaults.
  pure function ft_tool_arg(name, json_type, description, required) result(arg)
    character(len=*), intent(in) :: name
    character(len=*), intent(in), optional :: json_type, description
    logical, intent(in), optional :: required
    type(ft_tool_arg_t) :: arg

    arg%name = trim_spaces(name)
    if (present(json_type)) then
      if (len_trim(json_type) > 0) then
        arg%json_type = trim_lower_spaces(json_type)
      else
        arg%json_type = "string"
      end if
    else
      arg%json_type = "string"
    end if
    if (present(description)) then
      arg%description = trim(description)
    else
      arg%description = ""
    end if
    arg%required = .true.
    if (present(required)) arg%required = required
  end function ft_tool_arg

  !> Render the deterministic system prompt tool list. When registry is supplied
  !> and initialized, lists all agent-scoped tools in registration order; when
  !> omitted, renders the exact built-in agent tool prompt.
  pure function ft_agent_default_system_prompt(registry) result(s)
    type(ft_tool_registry_t), intent(in), optional :: registry
    character(len=:), allocatable :: s, arg_list, hint_s
    character(len=16) :: idx_buf
    integer :: i, j, k

    if (present(registry)) then
      if (registry%initialized) then
        s = "You are a precise scientific assistant running inside a 100% Fortran 2018 harness. " // &
            "You have access to exact local tools. To call a tool, output ONLY:" // new_line('a') // &
            "<tool_call>{""name"":""TOOL_NAME"",""arguments"":{...}}</tool_call>" // new_line('a') // &
            "Available tools:" // new_line('a')
        k = 0
        do i = 1, registry%n_tools
          if (iand(registry%tools(i)%scope, FT_TOOL_SCOPE_AGENT) == 0_int32) cycle
          k = k + 1
          write (idx_buf, '(i0)') k
          hint_s = ""
          if (allocated(registry%tools(i)%prompt_example)) then
            if (len_trim(registry%tools(i)%prompt_example) > 0) then
              hint_s = trim(registry%tools(i)%prompt_example)
            end if
          end if
          if (len(hint_s) == 0) then
            arg_list = "{"
            do j = 1, registry%tools(i)%n_args
              if (j > 1) arg_list = arg_list // ","
              arg_list = arg_list // '"' // ft_json_escape(registry%tools(i)%args(j)%name) // '":"'
              if (allocated(registry%tools(i)%args(j)%description)) then
                if (len_trim(registry%tools(i)%args(j)%description) > 0) then
                  arg_list = arg_list // ft_json_escape(registry%tools(i)%args(j)%description)
                else
                  arg_list = arg_list // ft_json_escape(registry%tools(i)%args(j)%json_type)
                end if
              else
                arg_list = arg_list // ft_json_escape(registry%tools(i)%args(j)%json_type)
              end if
              arg_list = arg_list // '"'
            end do
            arg_list = arg_list // "}"
            if (allocated(registry%tools(i)%description)) then
              if (len_trim(registry%tools(i)%description) > 0) then
                hint_s = arg_list // " (" // trim(registry%tools(i)%description) // ")"
              else
                hint_s = arg_list
              end if
            else
              hint_s = arg_list
            end if
          end if
          s = s // trim(idx_buf) // ". " // trim(registry%tools(i)%name) // ": " // &
              hint_s // new_line('a')
        end do
        s = s // "Use calculator/integrate/solve/fft/units for exact math. After receiving <tool_response>, " // &
            "give a clear, concise final answer without further tool calls."
        return
      end if
    end if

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

  subroutine ft_context_init(ctx, system_prompt, registry, stable_prefix)
    type(ft_context_t), intent(out) :: ctx
    character(len=*), intent(in), optional :: system_prompt
    type(ft_tool_registry_t), intent(in), optional :: registry
    logical, intent(in), optional :: stable_prefix

    if (present(system_prompt)) then
      ctx%system_prompt = system_prompt
    else if (present(registry)) then
      ctx%system_prompt = ft_agent_default_system_prompt(registry)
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
    ctx%stable_prefix = .false.
    if (present(stable_prefix)) ctx%stable_prefix = stable_prefix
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
    character(len=:), allocatable :: sys_text, snippet, mem_text, epoch_text
    character(len=32) :: num_s, ep_s
    integer :: i, fmt_eff, budget, wm_budget, drop_n, k, n_full, pos_m

    compacted = .false.
    fmt_eff = chat_fmt
    if (fmt_eff == FT_CHAT_AUTO) fmt_eff = ft_chat_detect_template(tok)
    budget = max(32, ctx_limit - max(16, reserve_gen))
    wm_budget = max(32, int(real(budget, real64) * min(1.0_real64, max(0.5_real64, ctx%compact_watermark))))

    do
      mem_text = ""
      if (ctx%n_mem > 0) then
        mem_text = "[Pinned memory]"
        do i = 1, ctx%n_mem
          mem_text = mem_text // new_line('a') // "- " // ctx%mem(i)%key // ": " // ctx%mem(i)%val
        end do
      end if
      epoch_text = ""
      if (ctx%n_dropped_turns > 0) then
        write (ep_s, '(i0)') ctx%epoch_num
        write (num_s, '(i0)') ctx%n_dropped_turns
        epoch_text = "[Epoch " // trim(ep_s) // " summary (" // trim(num_s) // " turns archived)]"
        if (allocated(ctx%epoch_summary)) then
          if (len(ctx%epoch_summary) > 0) epoch_text = epoch_text // " " // ctx%epoch_summary
        end if
      end if

      if (ctx%stable_prefix) then
        ! Keep full_msgs(1) byte-stable so memory_store and compaction never invalidate the
        ! leading system prompt + tool schema prefix in the KV cache.
        n_full = 1 + ctx%n_msgs
        if (len(epoch_text) > 0) n_full = n_full + 1
        if (len(mem_text) > 0) n_full = n_full + 1
        allocate (full_msgs(n_full))
        pos_m = 1
        full_msgs(pos_m)%role = "system"
        full_msgs(pos_m)%content = ctx%system_prompt
        if (len(epoch_text) > 0) then
          pos_m = pos_m + 1
          full_msgs(pos_m)%role = "user"
          full_msgs(pos_m)%content = epoch_text
        end if
        do i = 1, ctx%n_msgs
          pos_m = pos_m + 1
          full_msgs(pos_m)%role = ctx%msgs(i)%role
          full_msgs(pos_m)%content = ctx%msgs(i)%content
        end do
        if (len(mem_text) > 0) then
          pos_m = pos_m + 1
          full_msgs(pos_m)%role = "user"
          full_msgs(pos_m)%content = mem_text
        end if
      else
        sys_text = ctx%system_prompt
        if (len(mem_text) > 0) sys_text = sys_text // new_line('a') // mem_text
        if (len(epoch_text) > 0) sys_text = sys_text // new_line('a') // epoch_text
        allocate (full_msgs(1 + ctx%n_msgs))
        full_msgs(1)%role = "system"
        full_msgs(1)%content = sys_text
        do i = 1, ctx%n_msgs
          full_msgs(1 + i)%role = ctx%msgs(i)%role
          full_msgs(1 + i)%content = ctx%msgs(i)%content
        end do
      end if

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
  ! 3. Pure-Fortran JSON Tool-Call Parser, Unified Registry & Sandboxed Tools
  !===========================================================================

  !> Extract a JSON string field value for key "field_name" via the O(N)
  !> string-aware JSON scanner (immune to key smuggling inside string values).
  pure subroutine extract_json_field(json_str, field_name, val, found, target_depth)
    character(len=*), intent(in) :: json_str, field_name
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    integer, intent(in), optional :: target_depth
    if (present(target_depth)) then
      call ft_json_extract_string(json_str, field_name, val, found, target_depth=target_depth)
    else
      call ft_json_extract_string(json_str, field_name, val, found)
    end if
  end subroutine extract_json_field

  !> Return true if s is a syntactically balanced JSON object ({...}) with
  !> no unclosed strings, unbalanced braces/brackets, or trailing non-whitespace.
  pure logical function is_balanced_json_object(s) result(ok)
    character(len=*), intent(in) :: s
    integer :: n, i, obj_d, arr_d
    logical :: in_str, esc, closed_root
    character(len=1) :: c

    ok = .false.
    n = len(s)
    if (n < 2) return
    if (s(1:1) /= '{' .or. s(n:n) /= '}') return

    obj_d = 0
    arr_d = 0
    in_str = .false.
    esc = .false.
    closed_root = .false.

    do i = 1, n
      c = s(i:i)
      if (in_str) then
        if (esc) then
          esc = .false.
        else if (c == '\') then
          esc = .true.
        else if (c == '"') then
          in_str = .false.
        end if
      else
        if (closed_root) then
          if (c /= ' ' .and. c /= achar(9) .and. c /= achar(10) .and. c /= achar(13)) return
          cycle
        end if
        select case (c)
        case ('"')
          in_str = .true.
        case ('{')
          obj_d = obj_d + 1
        case ('}')
          obj_d = obj_d - 1
          if (obj_d < 0) return
          if (obj_d == 0) then
            if (arr_d /= 0) return
            closed_root = .true.
          end if
        case ('[')
          arr_d = arr_d + 1
        case (']')
          arr_d = arr_d - 1
          if (arr_d < 0) return
        end select
      end if
    end do

    ok = (.not. in_str) .and. (obj_d == 0) .and. (arr_d == 0) .and. closed_root
  end function is_balanced_json_object

  !> Extract a JSON object value ({...}) for key "field_name" at optional nesting depth.
  pure subroutine ft_json_extract_object(js, key, obj_json, found, target_depth)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: obj_json
    logical, intent(out) :: found
    integer, intent(in), optional :: target_depth
    integer :: n, i, j, k, depth, obj_d, arr_d, key_start, key_end
    logical :: in_str, esc, depth_ok
    character(len=1) :: c

    found = .false.
    obj_json = ""
    n = len(js)
    depth = 0
    i = 1
    do while (i <= n)
      c = js(i:i)
      if (c == '{' .or. c == '[') then
        depth = depth + 1
        i = i + 1
      else if (c == '}' .or. c == ']') then
        depth = max(0, depth - 1)
        i = i + 1
      else if (c == '"') then
        key_start = i + 1
        j = i + 1
        esc = .false.
        do while (j <= n)
          if (esc) then
            esc = .false.
          else if (js(j:j) == '\') then
            esc = .true.
          else if (js(j:j) == '"') then
            exit
          end if
          j = j + 1
        end do
        if (j > n) return
        key_end = j - 1
        k = j + 1
        call skip_ws(js, k)
        if (k <= n) then
          if (js(k:k) == ':') then
            depth_ok = (depth >= 1)
            if (present(target_depth)) depth_ok = (depth == target_depth)
            if (depth_ok .and. key_end - key_start + 1 == len_trim(key)) then
              if (js(key_start:key_end) == trim(key)) then
                k = k + 1
                call skip_ws(js, k)
                if (k <= n) then
                  if (js(k:k) == '{') then
                    obj_d = 0
                    arr_d = 0
                    in_str = .false.
                    esc = .false.
                    j = k
                    do while (j <= n)
                      c = js(j:j)
                      if (in_str) then
                        if (esc) then
                          esc = .false.
                        else if (c == '\') then
                          esc = .true.
                        else if (c == '"') then
                          in_str = .false.
                        end if
                      else
                        select case (c)
                        case ('"')
                          in_str = .true.
                        case ('{')
                          obj_d = obj_d + 1
                        case ('}')
                          obj_d = obj_d - 1
                          if (obj_d == 0 .and. arr_d == 0) then
                            obj_json = js(k:j)
                            found = .true.
                            return
                          end if
                        case ('[')
                          arr_d = arr_d + 1
                        case (']')
                          arr_d = arr_d - 1
                        end select
                      end if
                      j = j + 1
                    end do
                    return
                  end if
                end if
              end if
            end if
          end if
        end if
        i = j + 1
      else
        i = i + 1
      end if
    end do
  end subroutine ft_json_extract_object

  !> Parse <tool_call>{...}</tool_call> from assistant text. A call inside a
  !> <think> block is a thought and is passed over.
  !> Sets has_tag when <tool_call> appears outside <think>, truncated when the
  !> closing </tool_call> tag is missing, and malformed when the closed body is
  !> not a valid JSON object with a non-empty "name" field.
  pure subroutine ft_parse_tool_call(text, call_out, found)
    character(len=*), intent(in) :: text
    type(ft_tool_call_t), intent(out) :: call_out
    logical, intent(out) :: found
    integer :: p_open, p_close
    character(len=:), allocatable :: body, tmp, args_src
    logical :: ok_f, has_args_obj

    found = .false.
    call_out%valid = .false.
    call_out%has_tag = .false.
    call_out%truncated = .false.
    call_out%malformed = .false.
    call_out%error_msg = ""
    call_out%name = ""
    call_out%arg_expr = ""
    call_out%arg_path = ""
    call_out%arg_text = ""
    call_out%arg_key = ""
    call_out%arg_value = ""
    call_out%raw_json = ""

    call ft_chat_find_call(text, p_open, p_close)
    if (p_open == 0) return
    call_out%has_tag = .true.

    if (p_close == 0) then
      call_out%truncated = .true.
      call_out%error_msg = "truncated tool call: missing closing </tool_call> tag"
      p_close = len_trim(text)
      if (p_close < p_open) return
      body = trim_spaces(text(p_open:p_close))
      call_out%raw_json = body
      call extract_json_field(body, "name", tmp, ok_f, target_depth=1)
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
      found = .true.
      return
    end if

    if (p_close < p_open) then
      call_out%malformed = .true.
      call_out%error_msg = "malformed tool call: empty body"
      return
    end if

    body = trim_spaces(text(p_open:p_close))
    call_out%raw_json = body
    if (.not. is_balanced_json_object(body)) then
      call_out%malformed = .true.
      call_out%error_msg = "malformed tool call: body is not a valid JSON object"
      return
    end if

    call extract_json_field(body, "name", tmp, ok_f, target_depth=1)
    if (.not. ok_f .or. len_trim(tmp) == 0) then
      call_out%malformed = .true.
      call_out%error_msg = "malformed tool call: missing tool name"
      return
    end if
    call_out%name = to_lower_ascii(trim(tmp))

    call ft_json_extract_object(body, "arguments", args_src, has_args_obj, target_depth=1)
    if (.not. has_args_obj) args_src = body

    call extract_json_field(args_src, "expr", tmp, ok_f)
    if (.not. ok_f) call extract_json_field(args_src, "expression", tmp, ok_f)
    if (ok_f) call_out%arg_expr = tmp

    call extract_json_field(args_src, "path", tmp, ok_f)
    if (ok_f) call_out%arg_path = tmp

    call extract_json_field(args_src, "text", tmp, ok_f)
    if (ok_f) call_out%arg_text = tmp

    call extract_json_field(args_src, "key", tmp, ok_f)
    if (ok_f) call_out%arg_key = tmp

    call extract_json_field(args_src, "value", tmp, ok_f)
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

  !---------------------------------------------------------------------------
  ! Built-in tool handlers registered into the unified ft_tool_registry_t
  !---------------------------------------------------------------------------

  subroutine builtin_tool_calculator(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_expr
    real(real64) :: val
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "expr", arg_expr, fnd)
    if (.not. fnd) call extract_json_field(args_json, "expression", arg_expr, fnd)
    if (.not. fnd) then
      output = "error: missing expr"
      return
    end if
    call ft_calc_eval(arg_expr, val, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    output = ft_json_real64(val)
    ok = .true.
  end subroutine builtin_tool_calculator

  subroutine builtin_tool_integrate(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_expr
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "expr", arg_expr, fnd)
    if (.not. fnd) call extract_json_field(args_json, "expression", arg_expr, fnd)
    if (.not. fnd) then
      output = "error: missing expr"
      return
    end if
    call ft_sci_integrate_str(arg_expr, output, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    ok = .true.
  end subroutine builtin_tool_integrate

  subroutine builtin_tool_solve(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_expr
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "expr", arg_expr, fnd)
    if (.not. fnd) call extract_json_field(args_json, "expression", arg_expr, fnd)
    if (.not. fnd) then
      output = "error: missing expr"
      return
    end if
    call ft_sci_solve_str(arg_expr, output, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    ok = .true.
  end subroutine builtin_tool_solve

  subroutine builtin_tool_fft(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_expr
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "expr", arg_expr, fnd)
    if (.not. fnd) call extract_json_field(args_json, "expression", arg_expr, fnd)
    if (.not. fnd) then
      output = "error: missing expr"
      return
    end if
    call ft_sci_fft_str(arg_expr, output, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    ok = .true.
  end subroutine builtin_tool_fft

  subroutine builtin_tool_units(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_expr
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "expr", arg_expr, fnd)
    if (.not. fnd) call extract_json_field(args_json, "expression", arg_expr, fnd)
    if (.not. fnd) then
      output = "error: missing expr"
      return
    end if
    call ft_sci_units_str(arg_expr, output, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    ok = .true.
  end subroutine builtin_tool_units

  subroutine builtin_tool_gguf_info(args_json, output, ok)
    character(len=*), intent(in) :: args_json
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: arg_path, arch_s
    character(len=64) :: nbuf, sha_buf
    type(ft_gguf_info_t) :: ginfo
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    call extract_json_field(args_json, "path", arg_path, fnd)
    if (.not. fnd .or. .not. path_is_safe_relative(arg_path) .or. path_is_hidden(arg_path)) then
      output = "error: gguf_info requires a safe relative path without '..' or hidden names"
      return
    end if
    call ft_gguf_inspect(trim(arg_path), ginfo, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    call ft_gguf_get_string(ginfo, "general.architecture", arch_s, fnd)
    if (.not. fnd) arch_s = "unknown"
    call ft_sha256_file(trim(arg_path), sha_buf, st)
    if (.not. ft_is_ok(st)) sha_buf = "unavailable"
    write (nbuf, '(i0," tensors, ",i0," bytes")') ginfo%tensor_count, ginfo%file_size
    output = "arch=" // arch_s // ", " // trim(nbuf) // ", sha256=" // sha_buf
    call ft_gguf_free(ginfo)
    ok = .true.
  end subroutine builtin_tool_gguf_info

  subroutine builtin_tool_token_count(call_in, ctx, tok, output, ok)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    integer(int32), allocatable :: ids(:)
    character(len=64) :: num_buf
    character(len=:), allocatable :: txt
    type(ft_status_t) :: st

    ok = .false.
    if (ctx%n_msgs < 0) continue
    txt = ""
    if (allocated(call_in%arg_text)) txt = call_in%arg_text
    call ft_tokenizer_encode(tok, txt, tok%add_bos_default, .false., ids, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    write (num_buf, '(i0," tokens (",i0," bytes)")') size(ids), len(txt)
    output = trim(num_buf)
    deallocate (ids)
    ok = .true.
  end subroutine builtin_tool_token_count

  subroutine builtin_tool_memory_store(call_in, ctx, tok, output, ok)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: k_s, v_s

    if (tok%loaded) continue
    k_s = ""; v_s = ""
    if (allocated(call_in%arg_key)) k_s = call_in%arg_key
    if (allocated(call_in%arg_value)) v_s = call_in%arg_value
    call ft_context_set_memory(ctx, k_s, v_s, ok)
    if (ok) then
      output = "stored key '" // trim(k_s) // "'"
    else
      output = "error: memory full or empty key"
    end if
  end subroutine builtin_tool_memory_store

  subroutine builtin_tool_memory_recall(call_in, ctx, tok, output, ok)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: k_s, mem_v
    logical :: fnd

    ok = .false.
    if (tok%loaded) continue
    k_s = ""
    if (allocated(call_in%arg_key)) k_s = call_in%arg_key
    call ft_context_get_memory(ctx, k_s, mem_v, fnd)
    if (fnd) then
      output = mem_v
      ok = .true.
    else
      output = "not found: " // trim(k_s)
    end if
  end subroutine builtin_tool_memory_recall

  subroutine builtin_tool_read_file(call_in, ctx, tok, output, ok)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: p_s, fbuf
    integer :: u, ios
    integer(int64) :: fsz, nread

    ok = .false.
    if (tok%loaded) continue
    p_s = ""
    if (allocated(call_in%arg_path)) p_s = call_in%arg_path
    if (.not. path_is_safe_relative(p_s)) then
      output = "error: read_file only permits safe relative paths without '..'"
      return
    end if
    if (path_is_hidden(p_s)) then
      output = "error: read_file does not open names that start with a dot, or short names such as A~1"
      return
    end if
    open (newunit=u, file=trim(p_s), access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      output = "error: cannot open file: " // trim(p_s)
      return
    end if
    fsz = -1_int64
    inquire (unit=u, size=fsz, iostat=ios)
    if (ios /= 0 .or. fsz < 0_int64) then
      close (u)
      output = "error: cannot determine size of file: " // trim(p_s)
      return
    end if
    nread = min(fsz, MAX_READ_TOOL_BYTES)
    allocate (character(len=int(nread)) :: fbuf)
    if (nread > 0_int64) then
      read (u, iostat=ios) fbuf
      if (ios /= 0) then
        close (u)
        output = "error: failed reading file"
        return
      end if
    end if
    close (u)
    output = ft_cap_tool_output(fbuf, ctx%max_tool_output_chars)
    ok = .true.
  end subroutine builtin_tool_read_file

  subroutine builtin_tool_model_info(call_in, ctx, tok, output, ok)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: output
    logical, intent(out) :: ok
    character(len=:), allocatable :: p_s, arch_s
    character(len=64) :: num_buf, sha_buf
    type(ft_gguf_info_t) :: ginfo
    type(ft_status_t) :: st
    logical :: fnd

    ok = .false.
    if (ctx%n_msgs < 0 .or. tok%loaded) continue
    p_s = ""
    if (allocated(call_in%arg_path)) p_s = call_in%arg_path
    if (.not. path_is_safe_relative(p_s)) then
      output = "error: model_info only permits safe relative paths without '..'"
      return
    end if
    if (path_is_hidden(p_s)) then
      output = "error: model_info does not open hidden names"
      return
    end if
    call ft_gguf_inspect(trim(p_s), ginfo, st)
    if (.not. ft_is_ok(st)) then
      output = "error: " // st%message
      return
    end if
    call ft_gguf_get_string(ginfo, "general.architecture", arch_s, fnd)
    if (.not. fnd) arch_s = "unknown"
    call ft_sha256_file(trim(p_s), sha_buf, st)
    if (.not. ft_is_ok(st)) sha_buf = "unavailable"
    write (num_buf, '(i0," tensors, ",i0," bytes")') ginfo%tensor_count, ginfo%file_size
    output = "arch=" // arch_s // ", " // trim(num_buf) // ", sha256=" // sha_buf(1:16) // "..."
    call ft_gguf_free(ginfo)
    ok = .true.
  end subroutine builtin_tool_model_info

  !---------------------------------------------------------------------------
  ! Unified Tool Registry API (shared by ft_agent and ft_mcp)
  !---------------------------------------------------------------------------

  pure logical function valid_tool_name(name) result(ok)
    character(len=*), intent(in) :: name
    integer :: i, n, c

    ok = .false.
    n = len(name)
    if (n == 0 .or. n > 64) return
    do i = 1, n
      c = iachar(name(i:i))
      if (.not. ((c >= 97 .and. c <= 122) .or. (c >= 48 .and. c <= 57) .or. &
                 name(i:i) == '_' .or. name(i:i) == '-')) return
    end do
    ok = .true.
  end function valid_tool_name

  !> Internal helper to append a built-in tool entry directly.
  subroutine add_builtin_entry(reg, name, description, prompt_example, scope, &
                               args, handler, agent_handler, aliases, &
                               requires_files, requires_model)
    type(ft_tool_registry_t), intent(inout) :: reg
    character(len=*), intent(in) :: name, description, prompt_example
    integer(int32), intent(in) :: scope
    type(ft_tool_arg_t), intent(in) :: args(:)
    procedure(ft_tool_handler_iface), optional :: handler
    procedure(ft_agent_tool_handler_iface), optional :: agent_handler
    character(len=*), intent(in), optional :: aliases(:)
    logical, intent(in), optional :: requires_files, requires_model
    integer :: idx, j

    if (reg%n_tools >= FT_TOOL_MAX_TOOLS) return
    reg%n_tools = reg%n_tools + 1
    idx = reg%n_tools
    reg%tools(idx)%name = trim_lower_spaces(name)
    reg%tools(idx)%description = trim(description)
    reg%tools(idx)%prompt_example = trim(prompt_example)
    reg%tools(idx)%scope = scope
    reg%tools(idx)%requires_files = .false.
    if (present(requires_files)) reg%tools(idx)%requires_files = requires_files
    reg%tools(idx)%requires_model = .false.
    if (present(requires_model)) reg%tools(idx)%requires_model = requires_model
    reg%tools(idx)%n_args = min(size(args), FT_TOOL_MAX_ARGS)
    do j = 1, reg%tools(idx)%n_args
      reg%tools(idx)%args(j) = args(j)
    end do
    reg%tools(idx)%n_aliases = 0
    reg%tools(idx)%aliases = ""
    if (present(aliases)) then
      reg%tools(idx)%n_aliases = min(size(aliases), FT_TOOL_MAX_ALIASES)
      do j = 1, reg%tools(idx)%n_aliases
        reg%tools(idx)%aliases(j) = trim_lower_spaces(aliases(j))
      end do
    end if
    reg%tools(idx)%handler => null()
    reg%tools(idx)%agent_handler => null()
    if (present(handler)) reg%tools(idx)%handler => handler
    if (present(agent_handler)) reg%tools(idx)%agent_handler => agent_handler
  end subroutine add_builtin_entry

  !> Initialize a unified tool registry. By default registers all built-in
  !> agent and MCP tools in deterministic order. Pass include_builtins=.false.
  !> to start an empty host-controlled registry.
  subroutine ft_tool_registry_init(reg, include_builtins)
    type(ft_tool_registry_t), intent(out) :: reg
    logical, intent(in), optional :: include_builtins
    logical :: do_builtins

    reg%n_tools = 0
    reg%initialized = .true.
    do_builtins = .true.
    if (present(include_builtins)) do_builtins = include_builtins
    if (.not. do_builtins) return

    ! Shared scientific tools (both Agent and MCP)
    call add_builtin_entry(reg, "calculator", &
      "Exact IEEE 754 real64 Fortran scientific calculator", &
      '{"expr":"math expression using + - * / ^ () sqrt sin cos exp log pi e"}', &
      FT_TOOL_SCOPE_BOTH, [ft_tool_arg("expr", "string")], &
      handler=builtin_tool_calculator, &
      aliases=[character(len=16) :: "calc", "math"])

    call add_builtin_entry(reg, "integrate", &
      "Adaptive Simpson real64 quadrature: expr ; a ; b", &
      '{"expr":"f(x) ; a ; b"} (adaptive Simpson real64 quadrature)', &
      FT_TOOL_SCOPE_BOTH, [ft_tool_arg("expr", "string")], &
      handler=builtin_tool_integrate)

    call add_builtin_entry(reg, "solve", &
      "Dense real64 linear system solver Ax=b with residual: a11,a12;a21,a22 | b1,b2", &
      '{"expr":"a11,a12;a21,a22 | b1,b2"} (real64 linear solver Ax=b)', &
      FT_TOOL_SCOPE_BOTH, [ft_tool_arg("expr", "string")], &
      handler=builtin_tool_solve, &
      aliases=[character(len=16) :: "solve_linear"])

    call add_builtin_entry(reg, "fft", &
      "Radix-2 Cooley-Tukey real64 FFT power spectrum & Parseval energy", &
      '{"expr":"x0,x1,x2,..."} (radix-2 Cooley-Tukey power spectrum)', &
      FT_TOOL_SCOPE_BOTH, [ft_tool_arg("expr", "string")], &
      handler=builtin_tool_fft)

    call add_builtin_entry(reg, "units", &
      "SI and engineering dimensional unit converter: value from_unit to_unit", &
      '{"expr":"value from_unit to_unit"} (SI/engineering converter)', &
      FT_TOOL_SCOPE_BOTH, [ft_tool_arg("expr", "string")], &
      handler=builtin_tool_units, &
      aliases=[character(len=16) :: "convert_units"])

    ! Agent-scoped session & sandboxed local tools
    call add_builtin_entry(reg, "token_count", &
      "Count tokens and bytes for text using the active tokenizer", &
      '{"text":"string to count tokens"}', &
      FT_TOOL_SCOPE_AGENT, [ft_tool_arg("text", "string")], &
      agent_handler=builtin_tool_token_count)

    call add_builtin_entry(reg, "memory_store", &
      "Pin a key-value note in agent session memory", &
      '{"key":"name","value":"note"}', &
      FT_TOOL_SCOPE_AGENT, [ft_tool_arg("key", "string"), ft_tool_arg("value", "string")], &
      agent_handler=builtin_tool_memory_store)

    call add_builtin_entry(reg, "memory_recall", &
      "Recall a pinned key from agent session memory", &
      '{"key":"name"}', &
      FT_TOOL_SCOPE_AGENT, [ft_tool_arg("key", "string")], &
      agent_handler=builtin_tool_memory_recall)

    call add_builtin_entry(reg, "read_file", &
      "Read up to 2048 bytes from a safe relative local file", &
      '{"path":"relative/path.txt"}', &
      FT_TOOL_SCOPE_AGENT, [ft_tool_arg("path", "string")], &
      agent_handler=builtin_tool_read_file, requires_files=.true.)

    call add_builtin_entry(reg, "model_info", &
      "Inspect a local GGUF model header and SHA-256 prefix", &
      '{"path":"local.gguf"}', &
      FT_TOOL_SCOPE_AGENT, [ft_tool_arg("path", "string")], &
      agent_handler=builtin_tool_model_info, requires_files=.true.)

    ! MCP-scoped server tools
    call add_builtin_entry(reg, "gguf_info", &
      "Inspect a local GGUF v3 file header and SHA-256 digest", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("path", "string")], &
      handler=builtin_tool_gguf_info)

    call add_builtin_entry(reg, "tokenize", &
      "Tokenize text using the active loaded GGUF model", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("text", "string")], &
      requires_model=.true.)

    call add_builtin_entry(reg, "generate", &
      "Run deterministic pure-Fortran inference on the loaded model", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("prompt", "string")], &
      requires_model=.true.)

    call add_builtin_entry(reg, "eval_probs", &
      "Top-5 next-token probabilities and Shannon entropy (bits)", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("prompt", "string")], &
      requires_model=.true.)

    call add_builtin_entry(reg, "agent_run", &
      "Run the pure-Fortran ReAct agent loop with local tools", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("goal", "string")], &
      requires_model=.true.)

    call add_builtin_entry(reg, "team_run", &
      "Run Planner -> Executor -> Verifier bot team on a goal", &
      "", FT_TOOL_SCOPE_MCP, [ft_tool_arg("goal", "string")], &
      requires_model=.true.)
  end subroutine ft_tool_registry_init

  !> Find a registered tool by canonical name or alias, optionally restricted
  !> to a scope bitmask (FT_TOOL_SCOPE_AGENT or FT_TOOL_SCOPE_MCP).
  pure subroutine ft_tool_registry_find(reg, name, idx, found, scope)
    type(ft_tool_registry_t), intent(in) :: reg
    character(len=*), intent(in) :: name
    integer, intent(out) :: idx
    logical, intent(out) :: found
    integer(int32), intent(in), optional :: scope
    character(len=:), allocatable :: key
    integer :: i, j

    idx = 0
    found = .false.
    if (.not. reg%initialized .or. reg%n_tools <= 0) return
    key = trim_lower_spaces(name)
    if (len(key) == 0) return

    do i = 1, reg%n_tools
      if (present(scope)) then
        if (iand(reg%tools(i)%scope, scope) == 0_int32) cycle
      end if
      if (reg%tools(i)%name == key) then
        idx = i
        found = .true.
        return
      end if
      do j = 1, reg%tools(i)%n_aliases
        if (trim(reg%tools(i)%aliases(j)) == key) then
          idx = i
          found = .true.
          return
        end if
      end do
    end do
  end subroutine ft_tool_registry_find

  !> Count registered tools matching an optional scope bitmask.
  pure integer function ft_tool_registry_count(reg, scope) result(cnt)
    type(ft_tool_registry_t), intent(in) :: reg
    integer(int32), intent(in), optional :: scope
    integer :: i

    cnt = 0
    if (.not. reg%initialized) return
    do i = 1, reg%n_tools
      if (present(scope)) then
        if (iand(reg%tools(i)%scope, scope) == 0_int32) cycle
      end if
      cnt = cnt + 1
    end do
  end function ft_tool_registry_count

  !> Register a custom Fortran tool in the unified registry so both ft_agent
  !> and ft_mcp can list and invoke it without editing src/engine/.
  subroutine ft_tool_register(reg, name, description, handler, status, &
                              args, scope, prompt_example, requires_files)
    type(ft_tool_registry_t), intent(inout) :: reg
    character(len=*), intent(in) :: name, description
    procedure(ft_tool_handler_iface) :: handler
    type(ft_status_t), intent(out) :: status
    type(ft_tool_arg_t), intent(in), optional :: args(:)
    integer(int32), intent(in), optional :: scope
    character(len=*), intent(in), optional :: prompt_example
    logical, intent(in), optional :: requires_files
    character(len=:), allocatable :: norm_name
    integer(int32) :: sc_eff
    integer :: idx, j, existing_idx
    logical :: exists

    if (.not. reg%initialized) then
      reg%n_tools = 0
      reg%initialized = .true.
    end if

    norm_name = trim_lower_spaces(name)
    if (.not. valid_tool_name(norm_name)) then
      status = ft_status_err(FT_ERR_INVALID_ARG, &
        "invalid tool name (use 1..64 lowercase letters, digits, '_' or '-')")
      return
    end if

    call ft_tool_registry_find(reg, norm_name, existing_idx, exists)
    if (exists) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tool already registered: " // norm_name)
      return
    end if

    sc_eff = FT_TOOL_SCOPE_BOTH
    if (present(scope)) sc_eff = scope
    if (iand(sc_eff, FT_TOOL_SCOPE_BOTH) == 0_int32) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "tool scope must include agent and/or mcp")
      return
    end if

    if (reg%n_tools >= FT_TOOL_MAX_TOOLS) then
      status = ft_status_err(FT_ERR_LIMIT, "tool registry is full")
      return
    end if

    if (present(args)) then
      if (size(args) > FT_TOOL_MAX_ARGS) then
        status = ft_status_err(FT_ERR_LIMIT, "tool exceeds maximum argument count")
        return
      end if
      do j = 1, size(args)
        if (.not. allocated(args(j)%name)) then
          status = ft_status_err(FT_ERR_INVALID_ARG, "tool argument name is not allocated")
          return
        end if
        if (len_trim(args(j)%name) == 0) then
          status = ft_status_err(FT_ERR_INVALID_ARG, "tool argument name must not be empty")
          return
        end if
      end do
    end if

    reg%n_tools = reg%n_tools + 1
    idx = reg%n_tools
    reg%tools(idx)%name = norm_name
    reg%tools(idx)%description = trim(description)
    if (present(prompt_example)) then
      reg%tools(idx)%prompt_example = trim(prompt_example)
    else
      reg%tools(idx)%prompt_example = ""
    end if
    reg%tools(idx)%scope = sc_eff
    reg%tools(idx)%requires_files = .false.
    if (present(requires_files)) reg%tools(idx)%requires_files = requires_files
    reg%tools(idx)%requires_model = .false.
    reg%tools(idx)%n_args = 0
    if (present(args)) then
      reg%tools(idx)%n_args = size(args)
      do j = 1, size(args)
        reg%tools(idx)%args(j)%name = trim_spaces(args(j)%name)
        if (allocated(args(j)%json_type)) then
          if (len_trim(args(j)%json_type) > 0) then
            reg%tools(idx)%args(j)%json_type = trim_lower_spaces(args(j)%json_type)
          else
            reg%tools(idx)%args(j)%json_type = "string"
          end if
        else
          reg%tools(idx)%args(j)%json_type = "string"
        end if
        if (allocated(args(j)%description)) then
          reg%tools(idx)%args(j)%description = trim(args(j)%description)
        else
          reg%tools(idx)%args(j)%description = ""
        end if
        reg%tools(idx)%args(j)%required = args(j)%required
      end do
    end if
    reg%tools(idx)%n_aliases = 0
    reg%tools(idx)%aliases = ""
    reg%tools(idx)%handler => handler
    reg%tools(idx)%agent_handler => null()
    status = ft_status_ok()
  end subroutine ft_tool_register

  !> Render MCP tools/list JSON deterministically from the unified registry.
  pure function ft_tools_mcp_list_json(reg) result(out)
    type(ft_tool_registry_t), intent(in) :: reg
    character(len=:), allocatable :: out, props, reqs, t_s
    integer :: i, j, n_out, n_req

    out = '{"tools":['
    if (.not. reg%initialized) then
      out = out // ']}'
      return
    end if

    n_out = 0
    do i = 1, reg%n_tools
      if (iand(reg%tools(i)%scope, FT_TOOL_SCOPE_MCP) == 0_int32) cycle
      if (n_out > 0) out = out // ','
      n_out = n_out + 1

      props = '{'
      reqs = '['
      n_req = 0
      do j = 1, reg%tools(i)%n_args
        if (j > 1) props = props // ','
        t_s = "string"
        if (allocated(reg%tools(i)%args(j)%json_type)) then
          if (len_trim(reg%tools(i)%args(j)%json_type) > 0) t_s = trim(reg%tools(i)%args(j)%json_type)
        end if
        props = props // '"' // ft_json_escape(reg%tools(i)%args(j)%name) // &
                '":{"type":"' // ft_json_escape(t_s) // '"}'
        if (reg%tools(i)%args(j)%required) then
          if (n_req > 0) reqs = reqs // ','
          n_req = n_req + 1
          reqs = reqs // '"' // ft_json_escape(reg%tools(i)%args(j)%name) // '"'
        end if
      end do
      props = props // '}'
      reqs = reqs // ']'

      out = out // '{"name":"' // ft_json_escape(reg%tools(i)%name) // &
            '","description":"' // ft_json_escape(reg%tools(i)%description) // &
            '","inputSchema":{"type":"object","properties":' // props // &
            ',"required":' // reqs // '}}'
    end do
    out = out // ']}'
  end function ft_tools_mcp_list_json

  !> Public helper returning canonical JSON arguments for a parsed tool call.
  pure function ft_agent_tool_args_json(call_in) result(js)
    type(ft_tool_call_t), intent(in) :: call_in
    character(len=:), allocatable :: js
    js = tool_call_args_json(call_in)
  end function ft_agent_tool_args_json

  !> Build the JSON arguments payload passed to a tool handler from ft_tool_call_t.
  pure function tool_call_args_json(call_in) result(js)
    type(ft_tool_call_t), intent(in) :: call_in
    character(len=:), allocatable :: js, sub_obj
    logical :: has_sub, first

    if (allocated(call_in%raw_json)) then
      if (len_trim(call_in%raw_json) > 0) then
        call ft_json_extract_object(call_in%raw_json, "arguments", sub_obj, has_sub, target_depth=1)
        if (has_sub) then
          js = sub_obj
        else
          js = call_in%raw_json
        end if
        return
      end if
    end if

    ! Fallback for callers that construct ft_tool_call_t fields directly without raw_json.
    js = "{"
    first = .true.
    if (allocated(call_in%arg_expr)) then
      if (len(call_in%arg_expr) > 0) then
        js = js // '"expr":"' // ft_json_escape(call_in%arg_expr) // '"'
        first = .false.
      end if
    end if
    if (allocated(call_in%arg_path)) then
      if (len(call_in%arg_path) > 0) then
        if (.not. first) js = js // ","
        js = js // '"path":"' // ft_json_escape(call_in%arg_path) // '"'
        first = .false.
      end if
    end if
    if (allocated(call_in%arg_text)) then
      if (len(call_in%arg_text) > 0) then
        if (.not. first) js = js // ","
        js = js // '"text":"' // ft_json_escape(call_in%arg_text) // '"'
        first = .false.
      end if
    end if
    if (allocated(call_in%arg_key)) then
      if (len(call_in%arg_key) > 0) then
        if (.not. first) js = js // ","
        js = js // '"key":"' // ft_json_escape(call_in%arg_key) // '"'
        first = .false.
      end if
    end if
    if (allocated(call_in%arg_value)) then
      if (len(call_in%arg_value) > 0) then
        if (.not. first) js = js // ","
        js = js // '"value":"' // ft_json_escape(call_in%arg_value) // '"'
      end if
    end if
    js = js // "}"
  end function tool_call_args_json

  !> Execute a parsed tool call through the unified pure-Fortran tool registry.
  subroutine ft_agent_exec_tool(call_in, ctx, tok, result_text, ok, allow_files, registry)
    type(ft_tool_call_t), intent(in) :: call_in
    type(ft_context_t), intent(inout) :: ctx
    type(ft_tokenizer_t), intent(in) :: tok
    character(len=:), allocatable, intent(out) :: result_text
    logical, intent(out) :: ok
    logical, optional, intent(in) :: allow_files
    type(ft_tool_registry_t), intent(in), optional :: registry
    type(ft_tool_registry_t) :: default_reg
    character(len=:), allocatable :: args_json, tname
    integer :: tidx
    logical :: found, use_custom

    ok = .false.
    result_text = ""
    if (call_in%truncated) then
      if (allocated(call_in%error_msg)) then
        if (len_trim(call_in%error_msg) > 0) then
          result_text = "error: " // trim(call_in%error_msg)
          return
        end if
      end if
      result_text = "error: truncated tool call: missing closing </tool_call> tag"
      return
    end if
    if (call_in%malformed) then
      if (allocated(call_in%error_msg)) then
        if (len_trim(call_in%error_msg) > 0) then
          result_text = "error: " // trim(call_in%error_msg)
          return
        end if
      end if
      result_text = "error: malformed tool call"
      return
    end if
    if (.not. call_in%valid) then
      result_text = "error: invalid tool call"
      return
    end if

    tname = ""
    if (allocated(call_in%name)) tname = trim(call_in%name)
    use_custom = .false.
    if (present(registry)) use_custom = registry%initialized

    if (use_custom) then
      call ft_tool_registry_find(registry, tname, tidx, found, scope=FT_TOOL_SCOPE_AGENT)
      if (.not. found) then
        result_text = "error: unknown tool '" // tname // "'"
        return
      end if
      if (registry%tools(tidx)%requires_files .and. present(allow_files)) then
        if (.not. allow_files) then
          result_text = "error: file tools are disabled for this session"
          return
        end if
      end if
      if (associated(registry%tools(tidx)%agent_handler)) then
        call registry%tools(tidx)%agent_handler(call_in, ctx, tok, result_text, ok)
      else if (associated(registry%tools(tidx)%handler)) then
        args_json = tool_call_args_json(call_in)
        call registry%tools(tidx)%handler(args_json, result_text, ok)
      else
        result_text = "error: tool '" // trim(registry%tools(tidx)%name) // "' has no handler"
      end if
    else
      call ft_tool_registry_init(default_reg)
      call ft_tool_registry_find(default_reg, tname, tidx, found, scope=FT_TOOL_SCOPE_AGENT)
      if (.not. found) then
        result_text = "error: unknown tool '" // tname // "'"
        return
      end if
      if (default_reg%tools(tidx)%requires_files .and. present(allow_files)) then
        if (.not. allow_files) then
          result_text = "error: file tools are disabled for this session"
          return
        end if
      end if
      if (associated(default_reg%tools(tidx)%agent_handler)) then
        call default_reg%tools(tidx)%agent_handler(call_in, ctx, tok, result_text, ok)
      else if (associated(default_reg%tools(tidx)%handler)) then
        args_json = tool_call_args_json(call_in)
        call default_reg%tools(tidx)%handler(args_json, result_text, ok)
      else
        result_text = "error: tool '" // trim(default_reg%tools(tidx)%name) // "' has no handler"
      end if
    end if
  end subroutine ft_agent_exec_tool

  !===========================================================================
  ! 4. Multi-Step ReAct Agentic Execution Loop (KV-Prefix Reusing)
  !===========================================================================

  subroutine ft_agent_run(model, kv, ws, ctx, user_goal, max_steps, max_step_tokens, &
                          sp, rng, res, status, chat_fmt, no_think, use_opt, use_par, &
                          deterministic, on_token, allow_tools, allow_files, on_progress, &
                          registry, max_call_retries, step_reply, run_receipt, receipt_role, &
                          receipt_round, receipt_seed, kv_pool, pool_state_id)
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
    type(ft_tool_registry_t), intent(in), optional :: registry
    integer, intent(in), optional :: max_call_retries
    procedure(ft_step_reply_iface), optional :: step_reply
    type(ft_run_receipt_t), intent(inout), optional :: run_receipt
    character(len=*), intent(in), optional :: receipt_role
    integer, intent(in), optional :: receipt_round
    integer(int64), intent(in), optional :: receipt_seed
    type(ft_kv_pool_t), intent(inout), optional :: kv_pool
    character(len=64), intent(in), optional :: pool_state_id
    logical :: tools_enabled, rec_active, pool_active
    character(len=96) :: note
    character(len=:), allocatable :: role_eff
    integer :: round_eff, pool_match, n_pool_stored
    integer(int64) :: seed_eff
    type(ft_receipt_t) :: step_model_rec
    type(ft_run_step_receipt_t) :: step_rec
    type(ft_status_t) :: st_rec, st_file, st_pool
    character(len=64) :: f_sha, sid_eff

    integer :: fmt_eff, n_lim, retry_lim, step, n_prev, n_match, i, start_p0, n_kv_gen
    integer :: p_open, p_close, avail_tok, step_tok, bad_call_streak, tool_err_streak
    logical :: do_nt, do_opt, do_par, do_det, compacted, has_call, tool_ok
    integer(int32), allocatable :: prompt_ids(:), prev_ids(:), delta_ids(:), gen_ids(:)
    character(len=:), allocatable :: reply_text, tool_out, tool_msg, opening, obs_name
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
    rec_active = present(run_receipt) .and. (.not. present(step_reply))
    pool_active = .false.
    sid_eff = ""
    if (present(kv_pool)) then
      pool_active = kv_pool%initialized .and. (.not. present(step_reply))
      if (pool_active) then
        if (present(pool_state_id)) then
          sid_eff = pool_state_id
        else
          call ft_kv_pool_state_key(model%hp%name, "none", 1.0_real32, 0, kv%kv_type, sid_eff)
        end if
      end if
    end if
    role_eff = "agent"
    if (present(receipt_role)) then
      if (len_trim(receipt_role) > 0) role_eff = trim(receipt_role)
    end if
    round_eff = 0
    if (present(receipt_round)) round_eff = max(0, receipt_round)
    seed_eff = 0_int64
    if (present(run_receipt)) seed_eff = run_receipt%seed
    if (present(receipt_seed)) seed_eff = receipt_seed
    n_lim = max(1, min(max_steps, FT_AGENT_MAX_STEPS))
    retry_lim = FT_AGENT_MAX_CALL_RETRIES
    if (present(max_call_retries)) retry_lim = max(0, max_call_retries)

    res = ft_agent_result_t()
    res%stop_reason = FT_STOP_NONE
    res%ctx_limit = kv%n_ctx
    res%final_answer = ""
    allocate (sbuf(n_lim))
    ! Some templates end the prompt inside a thought.
    opening = ""
    if (ft_chat_opens_reasoning(model%tok, fmt_eff, do_nt)) opening = "<think>"

    call ft_context_add_msg(ctx, "user", user_goal)
    if (.not. present(step_reply)) call ft_kv_cache_reset(kv)
    allocate (prev_ids(0))

    bad_call_streak = 0
    tool_err_streak = 0
    call system_clock(c0, crate)

    do step = 1, n_lim
      step_model_rec%n_steps = 0
      if (present(step_reply)) then
        gstats = ft_gen_stats_t()
        call step_reply(step, ctx, reply_text, gstats, status)
        if (.not. ft_is_ok(status)) then
          if (status%code == FT_ERR_LIMIT) then
            res%stop_reason = FT_STOP_CONTEXT_FULL
            exit
          else if (status%code == FT_ERR_CANCELLED) then
            res%stop_reason = FT_STOP_CANCELLED
            exit
          end if
          goto 900
        end if
        if (.not. allocated(reply_text)) reply_text = ""
        if (gstats%stopped_by_seq) then
          call ft_chat_find_call(opening // reply_text, p_open, p_close)
          if (p_open > 0 .and. p_close == 0) reply_text = reply_text // "</tool_call>"
        end if
        allocate (prompt_ids(0), gen_ids(0))
      else
        call ft_context_render_tokens(ctx, model%tok, fmt_eff, do_nt, kv%n_ctx, &
                                      max_step_tokens, prompt_ids, compacted, status)
        if (.not. ft_is_ok(status)) goto 900
        res%final_ctx_tokens = size(prompt_ids)

        avail_tok = kv%n_ctx - size(prompt_ids)
        if (avail_tok <= 0) then
          res%stop_reason = FT_STOP_CONTEXT_FULL
          exit
        end if
        step_tok = min(max_step_tokens, avail_tok)

        ! Compute exact KV prefix reuse against previous step (including stable start after compaction)
        n_prev = size(prev_ids)
        n_match = 0
        if (n_prev > 0) then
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
        if (pool_active .and. start_p0 == 0) then
          call ft_kv_pool_restore(kv_pool, kv, prompt_ids, sid_eff, pool_match, st_pool)
          if (ft_is_ok(st_pool) .and. pool_match > 0) start_p0 = pool_match
        end if

        allocate (delta_ids(size(prompt_ids) - start_p0))
        delta_ids = prompt_ids(start_p0 + 1:)

        if (present(on_progress)) then
          write (note, '(a,i0,a,i0,a)') "step ", step, ": reading ", size(delta_ids), " tokens"
          call on_progress(trim(note))
        end if

        if (rec_active) then
          call ft_receipt_begin(step_model_rec, run_receipt%model_sha256, prompt_ids, step_tok, &
                                seed_eff, sp, kv%kv_type, do_opt, do_par, do_det, st_rec)
          if (.not. ft_is_ok(st_rec)) then
            status = st_rec
            deallocate (delta_ids)
            goto 900
          end if
          if (present(on_token)) then
            call ft_generate_sampled_ref(model, kv, ws, delta_ids, step_tok, sp, rng, gen_ids, &
                                         status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                         start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                         on_token=on_token, gen_stats=gstats, receipt=step_model_rec, call_after=opening)
          else
            call ft_generate_sampled_ref(model, kv, ws, delta_ids, step_tok, sp, rng, gen_ids, &
                                         status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                         start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                         gen_stats=gstats, receipt=step_model_rec, call_after=opening)
          end if
        else if (present(on_token)) then
          call ft_generate_sampled_ref(model, kv, ws, delta_ids, step_tok, sp, rng, gen_ids, &
                                       status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                       start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                       on_token=on_token, gen_stats=gstats, call_after=opening)
        else
          call ft_generate_sampled_ref(model, kv, ws, delta_ids, step_tok, sp, rng, gen_ids, &
                                       status, use_opt=do_opt, use_par=do_par, deterministic=do_det, &
                                       start_pos0=start_p0, cached_ids=prompt_ids(:start_p0), stop_str="</tool_call>", &
                                       gen_stats=gstats, call_after=opening)
        end if
        deallocate (delta_ids)
        if (.not. ft_is_ok(status)) then
          if (status%code == FT_ERR_LIMIT) then
            res%stop_reason = FT_STOP_CONTEXT_FULL
            exit
          else if (status%code == FT_ERR_CANCELLED) then
            res%stop_reason = FT_STOP_CANCELLED
            exit
          end if
          goto 900
        end if

        ! Track only tokens physically evaluated into kv (final emitted token is not forwarded)
        n_kv_gen = max(0, min(size(gen_ids), kv%n_used - size(prompt_ids)))
        deallocate (prev_ids)
        allocate (prev_ids(size(prompt_ids) + n_kv_gen))
        prev_ids(1:size(prompt_ids)) = prompt_ids
        if (n_kv_gen > 0) prev_ids(size(prompt_ids) + 1:) = gen_ids(1:n_kv_gen)
        if (pool_active) then
          call ft_kv_pool_store(kv_pool, kv, prev_ids, sid_eff, n_pool_stored, st_pool)
        end if

        call ft_tokenizer_detokenize(model%tok, gen_ids, reply_text, status)
        if (.not. ft_is_ok(status)) reply_text = ""
        if (gstats%stopped_by_seq) then
          call ft_chat_find_call(opening // reply_text, p_open, p_close)
          if (p_open > 0 .and. p_close == 0) reply_text = reply_text // "</tool_call>"
        end if
      end if

      res%n_steps = step
      res%total_generated = res%total_generated + gstats%n_generated
      res%total_cached = res%total_cached + gstats%n_cached
      sbuf(step)%step_num = step
      sbuf(step)%model_text = reply_text
      sbuf(step)%prompt_tokens = size(prompt_ids)
      if (present(step_reply)) sbuf(step)%prompt_tokens = gstats%n_prompt
      sbuf(step)%cached_tokens = gstats%n_cached
      sbuf(step)%generated_tokens = gstats%n_generated
      sbuf(step)%tool_name = ""
      sbuf(step)%tool_output = ""
      sbuf(step)%called_tool = .false.
      sbuf(step)%tool_ok = .false.
      sbuf(step)%malformed_call = .false.
      sbuf(step)%truncated_call = .false.

      if (gstats%stopped_by_cb) then
        if (rec_active .and. step_model_rec%n_steps > 0) then
          call init_step_rec(step_rec, round_eff, step, role_eff, start_p0, step_model_rec)
          call ft_run_receipt_add_step(run_receipt, step_rec, st_rec)
          if (.not. ft_is_ok(st_rec)) then
            status = st_rec
            goto 900
          end if
        end if
        res%stop_reason = FT_STOP_CANCELLED
        exit
      end if

      has_call = .false.
      tcall = ft_tool_call_t()
      if (tools_enabled) call ft_parse_tool_call(opening // reply_text, tcall, has_call)

      if (rec_active .and. step_model_rec%n_steps > 0) then
        call init_step_rec(step_rec, round_eff, step, role_eff, start_p0, step_model_rec)
      end if

      if (tools_enabled .and. tcall%has_tag .and. .not. tcall%valid) then
        bad_call_streak = bad_call_streak + 1
        tool_err_streak = 0
        if (tcall%truncated) then
          sbuf(step)%truncated_call = .true.
          res%n_truncated_calls = res%n_truncated_calls + 1
        else
          sbuf(step)%malformed_call = .true.
          res%n_malformed_calls = res%n_malformed_calls + 1
        end if
        if (allocated(tcall%name)) sbuf(step)%tool_name = tcall%name
        if (allocated(tcall%error_msg) .and. len_trim(tcall%error_msg) > 0) then
          tool_out = "error: " // trim(tcall%error_msg)
        else if (tcall%truncated) then
          tool_out = "error: truncated tool call: missing closing </tool_call> tag"
        else
          tool_out = "error: malformed tool call"
        end if
        sbuf(step)%tool_output = tool_out

        obs_name = "invalid"
        if (allocated(tcall%name)) then
          if (len_trim(tcall%name) > 0) obs_name = trim(tcall%name)
        end if
        if (present(on_progress)) then
          write (note, '(a,i0,a)') "step ", step, ": "
          call on_progress(trim(note) // trim(merge("truncated_call", "malformed_call", tcall%truncated)))
        end if

        call ft_context_add_msg(ctx, "assistant", reply_text)
        tool_msg = '<tool_response>{"tool":"' // ft_json_escape(obs_name) // &
                   '","result":"' // ft_json_escape(tool_out) // '"}</tool_response>'
        call ft_context_add_msg(ctx, "user", tool_msg)

        if (bad_call_streak > retry_lim .or. step == n_lim) then
          if (rec_active .and. step_model_rec%n_steps > 0) then
            call ft_run_receipt_add_step(run_receipt, step_rec, st_rec)
            if (.not. ft_is_ok(st_rec)) then
              status = st_rec
              goto 900
            end if
          end if
          if (tcall%truncated) then
            res%stop_reason = FT_STOP_TRUNCATED_CALL
          else
            res%stop_reason = FT_STOP_MALFORMED_CALL
          end if
          exit
        end if
      else if (has_call .and. tcall%valid) then
        bad_call_streak = 0
        if (present(registry)) then
          call ft_agent_exec_tool(tcall, ctx, model%tok, tool_out, tool_ok, allow_files, registry)
        else
          call ft_agent_exec_tool(tcall, ctx, model%tok, tool_out, tool_ok, allow_files)
        end if
        sbuf(step)%called_tool = .true.
        sbuf(step)%tool_ok = tool_ok
        sbuf(step)%tool_name = tcall%name
        sbuf(step)%tool_output = tool_out
        res%n_tool_calls = res%n_tool_calls + 1
        if (tool_ok) then
          res%n_tool_ok = res%n_tool_ok + 1
          tool_err_streak = 0
        else
          tool_err_streak = tool_err_streak + 1
        end if
        if (rec_active .and. step_model_rec%n_steps > 0) then
          step_rec%has_tool = .true.
          step_rec%tool_ok = tool_ok
          step_rec%tool_name = tcall%name
          step_rec%tool_args_json = tool_call_args_json(tcall)
          call ft_sha256_string(tool_out, step_rec%tool_result_sha256)
          if (tcall%name == "read_file" .and. allocated(tcall%arg_path)) then
            if (len_trim(tcall%arg_path) > 0 .and. &
                path_is_safe_relative(tcall%arg_path) .and. .not. path_is_hidden(tcall%arg_path)) then
              call ft_sha256_file(trim(tcall%arg_path), f_sha, st_file)
              if (ft_is_ok(st_file)) then
                step_rec%has_file = .true.
                step_rec%file_path = trim(tcall%arg_path)
                step_rec%file_sha256 = f_sha
              end if
            end if
          end if
        end if
        if (present(on_progress)) then
          write (note, '(a,i0,a)') "step ", step, ": called "
          call on_progress(trim(note) // " " // trim(tcall%name) // trim(merge("        ", ", failed", tool_ok)))
        end if

        call ft_context_add_msg(ctx, "assistant", reply_text)
        tool_msg = '<tool_response>{"tool":"' // ft_json_escape(tcall%name) // &
                   '","result":"' // ft_json_escape(tool_out) // '"}</tool_response>'
        call ft_context_add_msg(ctx, "user", tool_msg)

        if (.not. tool_ok .and. (tool_err_streak > retry_lim .or. step == n_lim)) then
          if (rec_active .and. step_model_rec%n_steps > 0) then
            call ft_run_receipt_add_step(run_receipt, step_rec, st_rec)
            if (.not. ft_is_ok(st_rec)) then
              status = st_rec
              goto 900
            end if
          end if
          res%stop_reason = FT_STOP_TOOL_ERROR
          exit
        end if
      else
        if (rec_active .and. step_model_rec%n_steps > 0) then
          call ft_run_receipt_add_step(run_receipt, step_rec, st_rec)
          if (.not. ft_is_ok(st_rec)) then
            status = st_rec
            goto 900
          end if
        end if
        call ft_context_add_msg(ctx, "assistant", reply_text)
        res%final_answer = reply_text
        res%stop_reason = FT_STOP_ANSWERED
        exit
      end if

      if (rec_active .and. step_model_rec%n_steps > 0) then
        call ft_run_receipt_add_step(run_receipt, step_rec, st_rec)
        if (.not. ft_is_ok(st_rec)) then
          status = st_rec
          goto 900
        end if
      end if

      deallocate (prompt_ids, gen_ids)
    end do

    if (res%stop_reason == FT_STOP_NONE) then
      res%stop_reason = FT_STOP_STEP_LIMIT
    end if
    if (present(run_receipt)) run_receipt%stop_reason = res%stop_reason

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
  contains
    subroutine init_step_rec(dst, rd, sn, rl, pfx, mstep)
      type(ft_run_step_receipt_t), intent(out) :: dst
      integer, intent(in) :: rd, sn, pfx
      character(len=*), intent(in) :: rl
      type(ft_receipt_t), intent(in) :: mstep
      dst%round = rd
      dst%step_num = sn
      dst%role = rl
      dst%reused_prefix = pfx
      dst%model_step = mstep
      dst%has_tool = .false.
      dst%tool_ok = .false.
      dst%tool_name = ""
      dst%tool_args_json = "{}"
      dst%tool_result_sha256 = ""
      dst%has_file = .false.
      dst%file_path = ""
      dst%file_sha256 = ""
    end subroutine init_step_rec
  end subroutine ft_agent_run

  !===========================================================================
  ! 5. Pure-Fortran Structured Eval Suite Runner & Reports
  !===========================================================================

  subroutine ft_eval_run_suite(model, kv, ws, cases, max_tokens, sp, rng, &
                               suite_res, status, chat_fmt, no_think, use_opt, use_par, &
                               registry)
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
    type(ft_tool_registry_t), intent(in), optional :: registry
    integer :: n, i, fmt_eff
    logical :: do_nt, do_opt, do_par, can_pass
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
    if (allocated(suite_res%stop_reasons)) deallocate (suite_res%stop_reasons)
    if (allocated(suite_res%secs)) deallocate (suite_res%secs)
    allocate (suite_res%passed(n), suite_res%tool_calls(n), suite_res%stop_reasons(n), suite_res%secs(n))
    suite_res%passed = .false.
    suite_res%tool_calls = 0
    suite_res%stop_reasons = FT_STOP_NONE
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
      can_pass = .true.
      if (cases(i)%use_agent) then
        if (present(registry)) then
          call ft_context_init(ctx, registry=registry)
          call ft_agent_run(model, kv, ws, ctx, cases(i)%prompt, 4, max_tokens, sp, rng, &
                            ares, status, chat_fmt=fmt_eff, no_think=do_nt, &
                            use_opt=do_opt, use_par=do_par, registry=registry)
        else
          call ft_context_init(ctx)
          call ft_agent_run(model, kv, ws, ctx, cases(i)%prompt, 4, max_tokens, sp, rng, &
                            ares, status, chat_fmt=fmt_eff, no_think=do_nt, &
                            use_opt=do_opt, use_par=do_par)
        end if
        if (.not. ft_is_ok(status)) return
        ans_txt = ares%final_answer
        suite_res%tool_calls(i) = ares%n_tool_calls
        suite_res%stop_reasons(i) = ares%stop_reason
        suite_res%total_tool_calls = suite_res%total_tool_calls + ares%n_tool_calls
        suite_res%total_gen_tokens = suite_res%total_gen_tokens + ares%total_generated
        can_pass = (ares%stop_reason == FT_STOP_ANSWERED)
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
        if (gstats%stopped_by_cb) then
          suite_res%stop_reasons(i) = FT_STOP_CANCELLED
          can_pass = .false.
        else
          suite_res%stop_reasons(i) = FT_STOP_ANSWERED
        end if
        deallocate (pids, gids)
      end if
      call system_clock(c1)
      dt = 0.0_real64
      if (crate > 0_int64 .and. c1 > c0) dt = real(c1 - c0, real64) / real(crate, real64)
      suite_res%secs(i) = dt
      suite_res%total_secs = suite_res%total_secs + dt

      if (can_pass .and. index(to_lower_ascii(ans_txt), to_lower_ascii(trim(cases(i)%expected))) > 0) then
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
    character(len=:), allocatable :: s_name, s_out, s_txt
    integer :: u, i

    u = output_unit
    if (present(unit)) u = unit
    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER AGENTIC HARNESS TRACE (100% STANDARD FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,a)') "  stop_reason    ", ft_agent_stop_name(res%stop_reason)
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
      s_name = ""; s_out = ""; s_txt = ""
      if (allocated(res%steps(i)%tool_name)) s_name = res%steps(i)%tool_name
      if (allocated(res%steps(i)%tool_output)) s_out = res%steps(i)%tool_output
      if (allocated(res%steps(i)%model_text)) s_txt = res%steps(i)%model_text
      if (res%steps(i)%called_tool) then
        write (u, '(a,a,a,l1,a,a)') "    tool_call  ", ft_terminal_text(trim(s_name)), &
          "  ok=", res%steps(i)%tool_ok, "  -> ", ft_terminal_text(trim(s_out))
      else if (res%steps(i)%truncated_call) then
        write (u, '(a,a)') "    truncated  ", ft_terminal_text(trim(s_out))
      else if (res%steps(i)%malformed_call) then
        write (u, '(a,a)') "    malformed  ", ft_terminal_text(trim(s_out))
      else
        write (u, '(a,a)') "    final      ", ft_terminal_text(trim(s_txt))
      end if
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_agent_report

  subroutine ft_print_eval_suite_report(model_name, cases, res, unit)
    character(len=*), intent(in) :: model_name
    type(ft_eval_case_t), intent(in) :: cases(:)
    type(ft_eval_suite_result_t), intent(in) :: res
    integer, intent(in), optional :: unit
    integer :: u, i, counts(0:7)
    real(real64) :: pct
    character(len=4) :: ver_s
    character(len=5) :: mode_s
    character(len=14) :: stop_s
    character(len=:), allocatable :: summary_s
    character(len=16) :: nbuf

    u = output_unit
    if (present(unit)) u = unit
    pct = 0.0_real64
    if (res%n_total > 0) pct = 100.0_real64 * real(res%n_passed, real64) / real(res%n_total, real64)
    counts = 0
    if (allocated(res%stop_reasons)) then
      do i = 1, min(res%n_total, size(res%stop_reasons))
        if (res%stop_reasons(i) >= 0_int32 .and. res%stop_reasons(i) <= 7_int32) then
          counts(res%stop_reasons(i)) = counts(res%stop_reasons(i)) + 1
        end if
      end do
    end if
    summary_s = ""
    do i = 1, 7
      if (counts(i) > 0) then
        write (nbuf, '(i0)') counts(i)
        if (len(summary_s) > 0) summary_s = summary_s // "  "
        summary_s = summary_s // ft_agent_stop_name(int(i, int32)) // "=" // trim(nbuf)
      end if
    end do
    if (len(summary_s) == 0) summary_s = "none"

    write (u, '(a)') repeat("=", 78)
    write (u, '(a)') "FORTRANSFORMER AGENTIC EVAL SUITE SCORECARD (PURE FORTRAN 2018)"
    write (u, '(a)') repeat("=", 78)
    write (u, '(a,a)') "  model          ", trim(model_name)
    write (u, '(a,i0,a,i0,a,f5.1,a,i0,a,f6.2,a)') "  score          ", res%n_passed, "/", &
      res%n_total, " (", pct, "%)   tools=", res%total_tool_calls, "   time=", res%total_secs, " s"
    write (u, '(a,a)') "  stop_reasons   ", summary_s
    write (u, '(a)') repeat("-", 78)
    write (u, '(a)') "  id                 mode   status  stop            tools   secs    expected"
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
      if (allocated(res%stop_reasons) .and. i <= size(res%stop_reasons)) then
        stop_s = ft_agent_stop_name(res%stop_reasons(i))
      else
        stop_s = "none"
      end if
      write (u, '(2x,a18,1x,a5,2x,a4,2x,a14,2x,i5,2x,f8.2,2x,a)') &
        cases(i)%id, mode_s, ver_s, stop_s, res%tool_calls(i), res%secs(i), trim(cases(i)%expected)
    end do
    write (u, '(a)') repeat("=", 78)
  end subroutine ft_print_eval_suite_report

  !===========================================================================
  ! 6. Multi-Step Agent / Team Run Receipt Replay (Model + Tools + Files + Board)
  !===========================================================================

  !> Replay every recorded model step from an empty KV cache, check recorded file
  !> SHA-256 digests, re-execute deterministic tools against their recorded arguments,
  !> verify team blackboard digests, and report the first divergence.
  subroutine ft_run_receipt_replay(model, recorded, diff, status, use_opt, use_par, &
                                   deterministic, registry)
    type(ft_model_t), intent(in) :: model
    type(ft_run_receipt_t), intent(in) :: recorded
    type(ft_run_receipt_diff_t), intent(out) :: diff
    type(ft_status_t), intent(out) :: status
    logical, intent(in), optional :: use_opt, use_par, deterministic
    type(ft_tool_registry_t), intent(in), optional :: registry

    integer, parameter :: MAX_ROUNDS_TRACK = 8
    integer :: s, j, r_idx, prev_round
    logical :: do_opt, do_par, do_det, parsed, tool_ok, check_post
    type(ft_receipt_t) :: replayed_step
    type(ft_receipt_diff_t) :: step_diff
    type(ft_context_t) :: replay_ctx
    type(ft_tool_call_t) :: tcall
    type(ft_status_t) :: st_loc
    integer(int32), allocatable :: tok_ids(:)
    character(len=:), allocatable :: prev_role, cur_role, step_text, call_payload
    character(len=:), allocatable :: tool_out, plan_txt, final_draft
    character(len=64) :: actual_sha
    type :: round_track_t
      character(len=:), allocatable :: draft
      character(len=:), allocatable :: evidence
      character(len=:), allocatable :: verdict
    end type round_track_t
    type(round_track_t) :: rounds(MAX_ROUNDS_TRACK)

    diff = ft_run_receipt_diff_t()
    diff%first_role = ""
    diff%first_tool = ""
    diff%detail = ""

    if (.not. model%loaded .or. .not. allocated(recorded%steps) .or. recorded%n_steps < 1) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "run replay needs a loaded model and at least one recorded step")
      return
    end if
    if (model%has_lora) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "a run receipt names one model file, so replay refuses an adapter")
      return
    end if

    do_opt = recorded%use_opt
    do_par = recorded%use_par
    do_det = recorded%deterministic
    if (present(use_opt)) do_opt = use_opt
    if (present(use_par)) do_par = use_par
    if (present(deterministic)) do_det = deterministic

    plan_txt = ""
    final_draft = ""
    do r_idx = 1, MAX_ROUNDS_TRACK
      rounds(r_idx)%draft = ""
      rounds(r_idx)%evidence = ""
      rounds(r_idx)%verdict = ""
    end do

    call ft_context_init(replay_ctx)
    prev_role = ""
    prev_round = -1

    do s = 1, recorded%n_steps
      cur_role = "agent"
      if (allocated(recorded%steps(s)%role)) cur_role = recorded%steps(s)%role
      if (cur_role /= prev_role .or. recorded%steps(s)%round /= prev_round) then
        call ft_context_init(replay_ctx)
        prev_role = cur_role
        prev_round = recorded%steps(s)%round
      end if

      call ft_receipt_replay(model, recorded%steps(s)%model_step, replayed_step, status, &
                             use_opt=do_opt, use_par=do_par, deterministic=do_det)
      if (.not. ft_is_ok(status)) return

      call ft_receipt_compare(recorded%steps(s)%model_step, replayed_step, step_diff)
      diff%model_steps_checked = diff%model_steps_checked + 1
      diff%tokens_compared = diff%tokens_compared + step_diff%compared
      diff%same_digests = diff%same_digests + step_diff%same_digests

      if (step_diff%outcome == FT_RECEIPT_DIFFERENT) then
        diff%outcome = FT_RECEIPT_DIFFERENT
        diff%divergence_kind = FT_RUN_DIVERGE_MODEL
        diff%first_step = s
        diff%first_round = recorded%steps(s)%round
        diff%first_token = step_diff%token_step
        diff%first_role = cur_role
        diff%detail = "model token diverged during fresh-cache replay"
        status = ft_status_ok()
        return
      else if (step_diff%outcome == FT_RECEIPT_SAME_TOKENS .and. diff%outcome == FT_RECEIPT_SAME_BITS) then
        diff%outcome = FT_RECEIPT_SAME_TOKENS
        diff%divergence_kind = FT_RUN_DIVERGE_MODEL
        diff%first_step = s
        diff%first_round = recorded%steps(s)%round
        diff%first_token = step_diff%bits_step
        diff%first_role = cur_role
        diff%detail = "model logits differed while tokens matched"
      end if

      allocate (tok_ids(replayed_step%n_steps))
      do j = 1, replayed_step%n_steps
        tok_ids(j) = replayed_step%steps(j)%token
      end do
      call ft_tokenizer_detokenize(model%tok, tok_ids, step_text, st_loc)
      if (.not. ft_is_ok(st_loc)) step_text = ""
      deallocate (tok_ids)

      if (recorded%steps(s)%has_file) then
        diff%files_checked = diff%files_checked + 1
        if (.not. path_is_safe_relative(recorded%steps(s)%file_path) .or. &
            path_is_hidden(recorded%steps(s)%file_path)) then
          diff%outcome = FT_RECEIPT_DIFFERENT
          diff%divergence_kind = FT_RUN_DIVERGE_FILE
          diff%first_step = s
          diff%first_round = recorded%steps(s)%round
          diff%first_token = 0
          diff%first_role = cur_role
          diff%first_tool = recorded%steps(s)%tool_name
          diff%detail = "unsafe file path in receipt: " // recorded%steps(s)%file_path
          status = ft_status_ok()
          return
        end if
        call ft_sha256_file(recorded%steps(s)%file_path, actual_sha, st_loc)
        if (.not. ft_is_ok(st_loc) .or. actual_sha /= recorded%steps(s)%file_sha256) then
          diff%outcome = FT_RECEIPT_DIFFERENT
          diff%divergence_kind = FT_RUN_DIVERGE_FILE
          diff%first_step = s
          diff%first_round = recorded%steps(s)%round
          diff%first_token = 0
          diff%first_role = cur_role
          diff%first_tool = recorded%steps(s)%tool_name
          diff%detail = "file changed or missing: " // recorded%steps(s)%file_path
          status = ft_status_ok()
          return
        end if
      end if

      if (recorded%steps(s)%has_tool) then
        diff%tool_calls_checked = diff%tool_calls_checked + 1
        call_payload = '<tool_call>{"name":"' // ft_json_escape(recorded%steps(s)%tool_name) // &
                       '","arguments":' // recorded%steps(s)%tool_args_json // '}</tool_call>'
        call ft_parse_tool_call(call_payload, tcall, parsed)
        if (.not. parsed .or. .not. tcall%valid) then
          diff%outcome = FT_RECEIPT_DIFFERENT
          diff%divergence_kind = FT_RUN_DIVERGE_TOOL
          diff%first_step = s
          diff%first_round = recorded%steps(s)%round
          diff%first_token = 0
          diff%first_role = cur_role
          diff%first_tool = recorded%steps(s)%tool_name
          diff%detail = "recorded tool arguments could not be parsed"
          status = ft_status_ok()
          return
        end if
        if (present(registry)) then
          call ft_agent_exec_tool(tcall, replay_ctx, model%tok, tool_out, tool_ok, &
                                  recorded%allow_files, registry)
        else
          call ft_agent_exec_tool(tcall, replay_ctx, model%tok, tool_out, tool_ok, &
                                  recorded%allow_files)
        end if
        call ft_sha256_string(tool_out, actual_sha)
        if ((tool_ok .neqv. recorded%steps(s)%tool_ok) .or. &
            actual_sha /= recorded%steps(s)%tool_result_sha256) then
          diff%outcome = FT_RECEIPT_DIFFERENT
          diff%divergence_kind = FT_RUN_DIVERGE_TOOL
          diff%first_step = s
          diff%first_round = recorded%steps(s)%round
          diff%first_token = 0
          diff%first_role = cur_role
          diff%first_tool = recorded%steps(s)%tool_name
          diff%detail = "tool output digest mismatch for " // recorded%steps(s)%tool_name
          status = ft_status_ok()
          return
        end if
        r_idx = recorded%steps(s)%round
        if (cur_role == "executor" .and. r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) then
          if (len(rounds(r_idx)%evidence) > 0) rounds(r_idx)%evidence = rounds(r_idx)%evidence // "; "
          rounds(r_idx)%evidence = rounds(r_idx)%evidence // trim(recorded%steps(s)%tool_name) // &
                                   " -> " // trim(tool_out)
        end if
      else
        if (cur_role == "planner") then
          plan_txt = step_text
        else if (cur_role == "executor") then
          r_idx = recorded%steps(s)%round
          if (r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) rounds(r_idx)%draft = step_text
          final_draft = step_text
        else if (cur_role == "verifier") then
          r_idx = recorded%steps(s)%round
          if (r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) rounds(r_idx)%verdict = step_text
        end if
      end if
    end do

    if (recorded%run_kind == FT_RUN_KIND_TEAM .and. allocated(recorded%posts)) then
      do j = 1, recorded%n_posts
        r_idx = recorded%posts(j)%round
        check_post = .false.
        actual_sha = ""
        if (recorded%posts(j)%author == "planner" .and. recorded%posts(j)%key == "plan") then
          call ft_sha256_string(plan_txt, actual_sha)
          check_post = .true.
        else if (recorded%posts(j)%author == "executor" .and. recorded%posts(j)%key == "evidence" .and. &
                 r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) then
          call ft_sha256_string(rounds(r_idx)%evidence, actual_sha)
          check_post = .true.
        else if (recorded%posts(j)%author == "executor" .and. recorded%posts(j)%key == "draft" .and. &
                 r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) then
          call ft_sha256_string(rounds(r_idx)%draft, actual_sha)
          check_post = .true.
        else if (recorded%posts(j)%author == "verifier" .and. recorded%posts(j)%key == "verdict" .and. &
                 r_idx >= 1 .and. r_idx <= MAX_ROUNDS_TRACK) then
          call ft_sha256_string(rounds(r_idx)%verdict, actual_sha)
          check_post = .true.
        else if (recorded%posts(j)%author == "team" .and. recorded%posts(j)%key == "final") then
          call ft_sha256_string(final_draft, actual_sha)
          check_post = .true.
        end if
        if (check_post) then
          diff%posts_checked = diff%posts_checked + 1
          if (actual_sha /= recorded%posts(j)%value_sha256) then
            diff%outcome = FT_RECEIPT_DIFFERENT
            diff%divergence_kind = FT_RUN_DIVERGE_BOARD
            diff%first_step = recorded%posts(j)%seq
            diff%first_round = r_idx
            diff%first_token = 0
            diff%first_role = recorded%posts(j)%author
            diff%first_tool = recorded%posts(j)%key
            diff%detail = "blackboard post digest mismatch: " // recorded%posts(j)%author // &
                          "/" // recorded%posts(j)%key
            status = ft_status_ok()
            return
          end if
        end if
      end do
    end if

    status = ft_status_ok()
  end subroutine ft_run_receipt_replay

end module ft_agent

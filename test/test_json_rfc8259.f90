!> Offline RFC 8259 section 6 JSON serialization verification (Issue #42):
!>   - Confirms legacy F8.2 field-width overflow on 100000.00 (8 columns vs 9 needed)
!>   - Verifies ft_json_real64 on 0, -0, sub-unit, large finite, extreme scientific,
!>     and nonfinite NaN / +-Inf (-> "null") values
!>   - Verifies full-object ordinary and draft run --json fixtures using synthetic
!>     stats with zero model loading or slow timing
program test_json_rfc8259
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
                                           ieee_positive_inf, ieee_negative_inf
  use, intrinsic :: iso_fortran_env, only: error_unit, output_unit
  use ft_kinds, only: real64
  use ft_forward, only: ft_gen_stats_t
  use ft_speculative, only: ft_spec_stats_t
  use ft_eval, only: ft_json_escape, ft_json_real64, ft_json_format_run_object
  implicit none

  call test_f82_overflow_repro()
  call test_json_real64_contract()
  call test_full_run_json_objects()

  write (output_unit, '(a)') "test_json_rfc8259: all RFC 8259 section 6 numeric & full-object checks passed"

contains

  subroutine assert_true(cond, msg)
    logical, intent(in) :: cond
    character(len=*), intent(in) :: msg
    if (.not. cond) then
      write (error_unit, '(a,a)') "FAIL: ", msg
      stop 1
    end if
  end subroutine assert_true

  !> Confirm the exact source-level F8.2 overflow concern documented in Issue #42.
  subroutine test_f82_overflow_repro()
    character(len=8) :: narrow
    integer :: ios

    narrow = ""
    write (narrow, '(f8.2)', iostat=ios) 100000.0_real64
    call assert_true(narrow == "********" .or. ios /= 0, &
                     "confirm F8.2 overflows on 100000.00 (needs 9 columns)")
    call assert_true(ft_json_real64(100000.0_real64) == "100000", &
                     "ft_json_real64 handles 100000.00 cleanly without overflow")
  end subroutine test_f82_overflow_repro

  pure logical function is_valid_rfc8259_number(tok) result(ok)
    character(len=*), intent(in) :: tok
    integer :: n, i

    ok = .false.
    n = len(tok)
    if (n == 0) return
    i = 1
    if (tok(i:i) == '-') then
      i = i + 1
      if (i > n) return
    end if
    ! Integer part: either '0' or [1-9][0-9]*
    if (tok(i:i) == '0') then
      i = i + 1
    else if (tok(i:i) >= '1' .and. tok(i:i) <= '9') then
      i = i + 1
      do while (i <= n)
        if (tok(i:i) < '0' .or. tok(i:i) > '9') exit
        i = i + 1
      end do
    else
      return
    end if
    ! Optional fraction
    if (i <= n) then
      if (tok(i:i) == '.') then
        i = i + 1
        if (i > n) return
        if (tok(i:i) < '0' .or. tok(i:i) > '9') return
        do while (i <= n)
          if (tok(i:i) < '0' .or. tok(i:i) > '9') exit
          i = i + 1
        end do
      end if
    end if
    ! Optional exponent
    if (i <= n) then
      if (tok(i:i) == 'e' .or. tok(i:i) == 'E') then
        i = i + 1
        if (i > n) return
        if (tok(i:i) == '+' .or. tok(i:i) == '-') then
          i = i + 1
          if (i > n) return
        end if
        if (tok(i:i) < '0' .or. tok(i:i) > '9') return
        do while (i <= n)
          if (tok(i:i) < '0' .or. tok(i:i) > '9') exit
          i = i + 1
        end do
      end if
    end if
    ok = (i == n + 1)
  end function is_valid_rfc8259_number

  subroutine test_json_real64_contract()
    real(real64) :: qnan, pinf, ninf
    character(len=:), allocatable :: s

    qnan = ieee_value(1.0_real64, ieee_quiet_nan)
    pinf = ieee_value(1.0_real64, ieee_positive_inf)
    ninf = ieee_value(1.0_real64, ieee_negative_inf)

    call assert_true(ft_json_real64(0.0_real64) == "0", "zero -> 0")
    call assert_true(ft_json_real64(-0.0_real64) == "0", "neg zero -> 0")
    call assert_true(ft_json_real64(qnan) == "null", "NaN -> null")
    call assert_true(ft_json_real64(pinf) == "null", "+Inf -> null")
    call assert_true(ft_json_real64(ninf) == "null", "-Inf -> null")

    s = ft_json_real64(0.00025_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. s == "0.00025", "sub-unit 0.00025")
    s = ft_json_real64(-0.5_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. s == "-0.5", "sub-unit -0.5")
    s = ft_json_real64(1.25e-9_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. index(s, '*') == 0, "tiny scientific 1.25e-9")
    s = ft_json_real64(123456789.25_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. s == "123456789.25", "large finite 123456789.25")
    s = ft_json_real64(1.0e18_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. index(s, '*') == 0, "huge finite 1e18")
    s = ft_json_real64(-1.0e18_real64)
    call assert_true(is_valid_rfc8259_number(s) .and. index(s, '*') == 0, "huge neg finite -1e18")
  end subroutine test_json_real64_contract

  !> Strict RFC 8259 flat JSON object validator (keys, escaped strings, numbers, null).
  subroutine validate_flat_json_object(js, ok)
    character(len=*), intent(in) :: js
    logical, intent(out) :: ok
    integer :: n, i, vstart

    ok = .false.
    n = len(js)
    if (n < 2) return
    if (js(1:1) /= '{' .or. js(n:n) /= '}') return
    i = 2
    do
      if (i >= n) return
      ! Expect quoted key
      if (js(i:i) /= '"') return
      i = i + 1
      do while (i < n)
        if (js(i:i) == '\') then
          i = i + 2
        else if (js(i:i) == '"') then
          exit
        else if (iachar(js(i:i)) < 32) then
          return
        else
          i = i + 1
        end if
      end do
      if (i >= n .or. js(i:i) /= '"') return
      i = i + 1
      if (i >= n .or. js(i:i) /= ':') return
      i = i + 1
      if (i >= n) return

      ! Value: string, null, or RFC 8259 number
      if (js(i:i) == '"') then
        i = i + 1
        do while (i < n)
          if (js(i:i) == '\') then
            i = i + 2
          else if (js(i:i) == '"') then
            exit
          else if (iachar(js(i:i)) < 32) then
            return
          else
            i = i + 1
          end if
        end do
        if (i >= n .or. js(i:i) /= '"') return
        i = i + 1
      else
        vstart = i
        do while (i < n)
          if (js(i:i) == ',' .or. js(i:i) == '}') exit
          i = i + 1
        end do
        if (js(vstart:i - 1) /= "null") then
          if (.not. is_valid_rfc8259_number(js(vstart:i - 1))) return
        end if
      end if

      if (i == n .and. js(i:i) == '}') then
        ok = .true.
        return
      else if (i < n .and. js(i:i) == ',') then
        i = i + 1
      else
        return
      end if
    end do
  end subroutine validate_flat_json_object

  subroutine test_full_run_json_objects()
    type(ft_gen_stats_t) :: gs
    type(ft_spec_stats_t) :: ss
    character(len=:), allocatable :: j_ord, j_draft, j_nonfin
    real(real64) :: qnan, pinf
    logical :: ok

    qnan = ieee_value(1.0_real64, ieee_quiet_nan)
    pinf = ieee_value(1.0_real64, ieee_positive_inf)

    ! Ordinary run object with >100000 ms TTFT and sub-unit decode rate
    gs%n_prompt = 64
    gs%n_cached = 16
    gs%n_generated = 12
    gs%ttft_secs = 123.45678_real64   ! 123456.78 ms (would overflow F8.2!)
    gs%prefill_tok_s = 0.00042_real64 ! sub-unit
    gs%decode_tok_s = 100500.75_real64
    j_ord = ft_json_format_run_object('Synth "Model"', "llama", &
              "Line1" // new_line('a') // "Tab" // char(9) // "Quote""", &
              "Result \ ok", 64, gs, .false.)
    call validate_flat_json_object(j_ord, ok)
    call assert_true(ok, "ordinary run JSON object valid RFC 8259")
    call assert_true(index(j_ord, '"ttft_ms":123456.78') > 0, "ordinary ttft_ms exact without overflow")
    call assert_true(index(j_ord, '"prefill_tok_s":0.00042') > 0, "ordinary sub-unit prefill_tok_s")
    call assert_true(index(j_ord, '*') == 0, "ordinary JSON contains no overflow asterisks")

    ! Draft speculative run object with large finite stats + sub-unit accept_rate
    ss%n_drafted = 40
    ss%n_accepted = 35
    ss%accept_rate = 0.875_real64
    j_draft = ft_json_format_run_object("Target-1.7B", "qwen3", "Hello", "World", 8, gs, .true., ss)
    call validate_flat_json_object(j_draft, ok)
    call assert_true(ok, "draft speculative run JSON object valid RFC 8259")
    call assert_true(index(j_draft, '"spec_drafted":40') > 0, "draft spec_drafted present")
    call assert_true(index(j_draft, '"spec_accept_rate":0.875') > 0, "draft accept_rate exact")

    ! Nonfinite / unavailable telemetry -> explicit JSON null policy
    gs%ttft_secs = qnan
    gs%prefill_tok_s = pinf
    gs%decode_tok_s = 0.0_real64
    ss%accept_rate = qnan
    j_nonfin = ft_json_format_run_object("Unavailable", "llama", "p", "c", 1, gs, .true., ss)
    call validate_flat_json_object(j_nonfin, ok)
    call assert_true(ok, "nonfinite telemetry JSON object valid RFC 8259")
    call assert_true(index(j_nonfin, '"ttft_ms":null') > 0, "NaN ttft_ms -> null")
    call assert_true(index(j_nonfin, '"prefill_tok_s":null') > 0, "+Inf prefill_tok_s -> null")
    call assert_true(index(j_nonfin, '"spec_accept_rate":null') > 0, "NaN accept_rate -> null")
  end subroutine test_full_run_json_objects

end program test_json_rfc8259
